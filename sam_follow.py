"""Follow one plate or face through its whole pass with SAM 2.1.

One box on one frame is enough: SAM tracks the object forwards and backwards
until it leaves the picture. Each frame is cropped around where the object is
expected, because SAM sees frames at 1024px and a 15px plate on a 2560px frame
would shrink to 6px; in the crop it is enlarged instead.
"""
import cv2
import numpy as np

import model_store


def model_dir():
    return model_store.MODEL_DIR / "sam2.1-hiera-large"


class SamFollower:
    def __init__(self, folder=None, device=None):
        import torch  # loaded on first use, not when Studio starts
        from transformers import Sam2VideoModel, Sam2VideoProcessor
        folder = str(folder or model_dir())
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.processor = Sam2VideoProcessor.from_pretrained(folder)
        self.model = Sam2VideoModel.from_pretrained(folder).to(self.device, dtype=self.dtype)
        self.model.eval()

    def follow(self, frames, box, crop_factor=8.0, min_crop=256, patience=6, min_score=0.0,
               keep=16):
        """Track `box` (x1, y1, x2, y2 on the first frame) through `frames`.

        `frames` yields (index, BGR image) in the order to track - forwards or
        backwards. Yields (index, image, box, score) for each frame the object
        was seen on; stop iterating to stop the follow.
        """
        session = self.processor.init_video_session(inference_device=self.device, dtype=self.dtype)
        missing, velocity = 0, (0.0, 0.0)
        last = [float(v) for v in box]
        prompted = False
        for step, (index, image) in enumerate(frames):
            height, width = image.shape[:2]
            size = max(last[2] - last[0], last[3] - last[1], 4.0)
            side = int(min(max(size * crop_factor, min_crop), width, height))
            cx = (last[0] + last[2]) / 2 + velocity[0] * (missing + 1)
            cy = (last[1] + last[3]) / 2 + velocity[1] * (missing + 1)
            x0 = int(min(max(cx - side / 2, 0), width - side))
            y0 = int(min(max(cy - side / 2, 0), height - side))
            crop = cv2.cvtColor(image[y0:y0 + side, x0:x0 + side], cv2.COLOR_BGR2RGB)
            inputs = self.processor(images=crop, device=self.device, return_tensors="pt")
            if not prompted:
                local = [[[last[0] - x0, last[1] - y0, last[2] - x0, last[3] - y0]]]
                self.processor.add_inputs_to_inference_session(
                    inference_session=session, frame_idx=0, obj_ids=1,
                    input_boxes=local, original_size=inputs.original_sizes[0])
                prompted = True
            result = self.model(inference_session=session, frame=inputs.pixel_values[0],
                                frame_idx=step)
            _forget(session, step - keep)
            score = float(result.object_score_logits.flatten()[0])
            mask = self.processor.post_process_masks(
                [result.pred_masks], original_sizes=inputs.original_sizes, binarize=True)[0]
            found = _mask_box(mask[0, 0].cpu().numpy()) if score > min_score else None
            if found is None:
                missing += 1
                if missing > patience:
                    break
                continue
            found = [found[0] + x0, found[1] + y0, found[2] + x0, found[3] + y0]
            gap = missing + 1
            velocity = (((found[0] + found[2]) - (last[0] + last[2])) / 2 / gap,
                        ((found[1] + found[3]) - (last[1] + last[3])) / 2 / gap)
            if step == 0:
                velocity = (0.0, 0.0)
            last, missing = found, 0
            yield index, image, found, score


def _forget(session, before):
    """Drop frames and outputs older than `before`, keeping the prompted one.

    The session keeps every frame it has seen, and on a 13s follow that filled
    the 12GB card and slowed it tenfold; SAM's memory only reads the last 7.
    """
    if before <= 1:
        return
    stores = [session.processed_frames or {}]
    for outputs in session.output_dict_per_obj.values():
        stores.append(outputs.get("non_cond_frame_outputs", {}))
    stores += list(session.frames_tracked_per_obj.values())
    for store in stores:
        for index in [i for i in store if 0 < i < before]:
            del store[index]


def rigid(region, shape, min_width=0.0):
    """SAM's box re-drawn in a plate's own shape: its centre and width only.

    A plate is rigid, while SAM's box on a 12px plate swings from a sliver to a
    square; a distant speck also rounds to 9x2px, hence the minimum width.
    """
    cx, cy = (region[0] + region[2]) / 2, (region[1] + region[3]) / 2
    half = max((region[2] - region[0]) / 2, min_width / 2)
    return [cx - half, cy - half / shape, cx + half, cy + half / shape]


def _mask_box(mask):
    """Box of the largest blob in a binary mask, or None when it is empty."""
    mask = mask.astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[best, :4]
    return [float(x), float(y), float(x + w), float(y + h)]


def read_forward(capture, start, stop):
    """Frames start..stop-1, decoded in order."""
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    for index in range(start, stop):
        ok, frame = capture.read()
        if not ok:
            return
        yield index, frame


def read_backward(capture, start, stop, block=30):
    """Frames start, start-1, ... stop+1, decoded a block at a time."""
    end = start + 1
    while end > stop + 1:
        begin = max(stop + 1, end - block)
        chunk = list(read_forward(capture, begin, end))
        yield from reversed(chunk)
        end = begin


def follow_both_ways(follower, capture, frame_index, box, max_frames, patience=15,
                     shape=None, min_width=0.0):
    """Track from `frame_index` both ways; returns {frame: box}.

    With `shape` (a plate's width/height) the boxes keep that shape.
    """
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    seen = {}
    for frames in (read_forward(capture, frame_index, min(total, frame_index + max_frames)),
                   read_backward(capture, frame_index, max(-1, frame_index - max_frames))):
        for index, _image, region, _score in follower.follow(frames, box, patience=patience):
            if shape:
                region = rigid(region, shape, min_width)
            seen[index] = [round(min(max(region[0], 0), width), 1),
                           round(min(max(region[1], 0), height), 1),
                           round(min(max(region[2], 0), width), 1),
                           round(min(max(region[3], 0), height), 1)]
    seen[frame_index] = [float(v) for v in box]
    return seen
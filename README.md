# Blur Studio

Blurs faces and licence plates in dashcam and travel videos. Click each one once, and
it is followed until it leaves the picture. Check the result, then render.

**[Download for Windows](https://github.com/Heitem/blur-studio/releases/latest)**

## Install

You need Windows 10 or 11, an NVIDIA graphics card with a recent driver (CUDA 13), and
about 10 GB of free space.

1. Download the zip and unpack it into a folder with a short path, such as `C:\BlurStudio`.
2. Start `Blur Studio.exe`. Windows may warn that it does not know the app: click
   **More info**, then **Run anyway**.
3. The first time, a window downloads what it runs on, about 3.8 GB: PyTorch with CUDA,
   ffmpeg and the models. You do not need to install Python.

## Use

1. Open a video and press **M** to mark.
2. Click each plate (**1**) or face (**2**), even while the video plays.
3. Press **Track** (Ctrl+T). Each one is followed in both directions.
4. Check the blurs on the timeline, and move, resize, trim or delete them.
5. Press **Ctrl+S** to save, then **Render**.

**Analyse** finds plates and faces in a whole video without marking, which takes hours on
a long one. Markers from DaVinci Resolve work too.

No detector finds everything, so check the result before you publish a video.

## More in the wiki

- [Using Blur Studio](https://github.com/Heitem/blur-studio/wiki/Using-Blur-Studio): reviewing, rendering, keyboard shortcuts, problems
- [Command line](https://github.com/Heitem/blur-studio/wiki/Command-line)
- [Models and settings](https://github.com/Heitem/blur-studio/wiki/Models-and-settings)
- [Rendering](https://github.com/Heitem/blur-studio/wiki/Rendering) and [performance and benchmarks](https://github.com/Heitem/blur-studio/wiki/Performance-and-benchmarks)
- [Development](https://github.com/Heitem/blur-studio/wiki/Development): running from source, tests, releases
- [Training a plate model](https://github.com/Heitem/blur-studio/wiki/Training-a-plate-model) on your own videos

## Contributing

Pull requests are welcome. Run `tests\run_all.py` first, and say what you changed and why.

## Licence

[GNU AGPL-3.0](LICENSE). The models it downloads keep their own licences. Blur Studio
began as part of a fork of [mazsola2k/ai-video-editor](https://github.com/mazsola2k/ai-video-editor).
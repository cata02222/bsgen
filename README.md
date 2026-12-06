<p align="center"><img src="assets/logo.svg" width="280" alt="bsgen"></p>

<p align="center">Beat Saber maps from any song, and a model that plays them.</p>

<p align="center"><a href="https://colab.research.google.com/github/cata02222/bsgen/blob/main/colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a> <a href="https://discord.gg/DCFdQYAQV4"><img src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white" alt="Discord"></a></p>

<p align="center">
<img src="assets/clip-a.webp" width="49%"> <img src="assets/clip-b.webp" width="49%">
<img src="assets/clip-c.webp" width="49%"> <img src="assets/clip-d.webp" width="49%">
</p>

## Run it

Easiest: the Colab button above. Run both cells, open the link.

On your own machine (Python 3.10+ and ffmpeg):

```
git clone https://github.com/GalaxyFSRP1/bsgen
cd bsgen
pip install -e .
python scripts/webui.py
```

## Web UI

<img src="assets/webui.png" width="420" alt="the web page">

Switch to **Stars** to request up to 16★ with the v1.5 map model. The final rating can differ from the target.

## Replays

Tick "Also make replays" and the player model plays each difficulty. The `.bsor` replay lands next
to the map; open both in a web replay viewer to watch it. Without the web page:

```
python scripts/generate.py --audio song.mp3 --stars 10 --replay
python scripts/play.py --map "out/song 10star.zip" --diff ExpertPlus
```

## Models

The [bsgen-1.0](https://huggingface.co/cata121/bsgen-1.0) models:
- rhythm model: 47M parameters, picks when the notes come
- map model: 65M parameters, ~2 hours of training, fills them in
- lighting model: 11M parameters, the lightshow
- player model: 38M parameters, ~1 hour on one H100

Older map models are still in the menu under Expert.

## Fine-tune the v1.5 rhythm and replay models

The trainer downloads the starting weights from the [v1.5 Hugging Face branch](https://huggingface.co/cata121/bsgen-1.0/tree/v1.5). It scores the starting model and each epoch on held-out data, then saves the weights and JSON sidecar for the best epoch if its validation loss improves. Use a fresh output directory for each run.

For rhythm training, make a UTF-8 CSV of Standard map ZIPs with known star ratings. Keep every version and difficulty of a song in the same split. ZIP paths are relative to the CSV. An optional `style` column accepts `acc`, `tech`, `midspeed`, or `speed`.

```csv
zip,difficulty,stars,split,song
maps/first.zip,ExpertPlus,9.5,train,first-song
maps/second.zip,Expert,7,val,second-song
```

```sh
python scripts/train.py rhythm --data charts.csv --output out/tuned-rhythm
python scripts/generate.py --audio song.mp3 --stars 10 --rhythm out/tuned-rhythm/rhythm.safetensors
```

For replay training, use a prepared `MotionData` directory containing `replays.npy`, `maps.npy`, `objects.npy`, and `motion.f16`. The v1.5 player requires a replay `accuracy` fraction between zero and one. Assign the replay `val` flags by song before training.

```sh
python scripts/train.py player --data prepared-replays --output out/tuned-player
python scripts/play.py --map song.zip --ckpt out/tuned-player/player.safetensors
```

For the web UI, set the `BSGEN_FINETUNED` environment variable to a directory containing either or both checkpoint pairs before launching. The app downloads the released version of any model absent from that directory unless a local default is already installed.

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## Star it

If bsgen made you a map you liked, a star on this repo helps a lot ⭐

## License

AGPL-3.0

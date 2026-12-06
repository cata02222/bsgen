"""Fine-tune released checkpoints on local, labeled examples."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bsgen import beatmap, botplay, hub, player, rhythm, sample, tokens

REVISION = "v1.5"


class RhythmWindows:
    def __init__(self, manifest, vocab, beats):
        self.windows = {"train": [], "val": []}
        self.splits = {}
        with manifest.open(encoding="utf-8-sig", newline="") as source:
            rows = csv.DictReader(source)
            required = {"zip", "difficulty", "stars", "split", "song"}
            if not required.issubset(rows.fieldnames or []):
                raise ValueError("Manifest requires zip,difficulty,stars,split,song columns")
            for row in rows:
                self.add(row, manifest.parent, vocab, beats)

    def add(self, row, root, vocab, beats):
        split, song = row["split"].strip(), row["song"].strip().casefold()
        stars = float(row["stars"])
        if split not in self.windows or not song or not 0 <= stars <= 16:
            raise ValueError("Each row needs a train/val split, song ID, and stars from 0 to 16")
        path = root / row["zip"]
        with beatmap.open_map(path) as archive:
            info = beatmap.read_info(archive)
            diff = beatmap.read_difficulty(archive, info, "Standard", row["difficulty"])
            audio, rate = beatmap.read_audio(archive, info)
        for key in (("song", song), ("audio", hashlib.sha256(audio.tobytes()).digest())):
            if self.splits.setdefault(key, split) != split:
                raise ValueError(f"{path}: a song appears in both splits")
        if not len(diff.notes) or len(audio) < rate:
            raise ValueError(f"{path}: need notes and at least one second of audio")
        offset, _ = beatmap.grid_offset(diff.notes["beat"])
        count = max(1, math.ceil(float(diff.tempo.to_beats(len(audio) / rate)) - offset))
        grid = diff.tempo.to_seconds(np.arange(count + 2) + offset)
        mel, fps = sample.song_mel(audio, rate)
        frames = rhythm.song_frames(mel, fps, grid, 0.0, count)
        seconds = rhythm.beat_seconds(grid, 0.0, count)
        ticks = np.unique(rhythm.snap(np.rint((diff.notes["beat"] - offset) * tokens.TICKS)))
        ids = vocab.ids(tuple((ticks[(ticks >= left) & (ticks < left + tokens.TICKS)] - left).tolist())
                        for left in range(0, count * tokens.TICKS, tokens.TICKS))
        for start in range(0, count, beats):
            end = min(start + beats, count)
            prev = np.r_[vocab.bos, ids[start:end - 1]]
            self.windows[split].append((
                frames[start * rhythm.PER_BEAT:end * rhythm.PER_BEAT].astype(np.float32),
                seconds[start:end], np.float32(stars),
                rhythm.style_index(row.get("style")), prev, ids[start:end],
            ))


def rhythm_collate(rows):
    frames, seconds, stars, style, prev, targets = zip(*rows)
    pad = torch.nn.utils.rnn.pad_sequence

    def padded(arrays, value=0):
        return pad([torch.from_numpy(x) for x in arrays], batch_first=True, padding_value=value)

    frames, seconds = padded(frames), padded(seconds)
    targets, prev = padded(targets, -100), padded(prev)
    return (frames, seconds, torch.tensor(stars), torch.tensor(style), prev, targets)


def rhythm_loss(model, batch, device, generator):
    frames, seconds, stars, style, prev, targets = (v.to(device) for v in batch)
    logits = model(frames, seconds, stars, style, prev, pad=(targets == -100))
    return F.cross_entropy(logits.transpose(1, 2), targets)


def player_loss(model, batch, device, generator):
    batch = {key: value.to(device) for key, value in batch.items()}
    return model.loss(batch, generator)


def checkpoint(kind, local):
    if local is not None:
        return local
    for ext in ("json", "safetensors"):
        path = hf_hub_download(hub.REPO, f"{kind}.{ext}", revision=REVISION)
    return Path(path)


def validate(model, loader, loss, device, seed):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        value = sum(loss(model, batch, device, generator).item() for batch in loader) / len(loader)
    if not math.isfinite(value):
        raise ValueError("Validation produced a non-finite loss")
    return value


def train(args):
    torch.manual_seed(args.seed)
    path = checkpoint(args.model, args.checkpoint)
    if path.suffix != ".safetensors":
        raise ValueError("Expected a .safetensors checkpoint with a matching .json sidecar")
    metadata = path.with_suffix(".json").read_text(encoding="utf-8")
    if args.model == "rhythm":
        model = rhythm.load(path, dev=args.device)
        windows = RhythmWindows(args.data, model.vocab, args.window_beats).windows
        training, validation = windows["train"], windows["val"]
        loss, collate = rhythm_loss, rhythm_collate
    else:
        model = botplay.load_player(path, dev=args.device)
        accuracy = model.config["conds"] == 3
        training = player.MotionData(args.data, size=args.steps_per_epoch * args.batch_size, accuracy=accuracy)
        validation = player.MotionData(args.data, val=True, size=args.validation_samples, accuracy=accuracy)
        if not len(training.reps) or not len(validation.reps):
            raise ValueError("Replay data needs usable training and validation recordings")
        if np.intersect1d(training.reps["map"], validation.reps["map"]).size:
            raise ValueError("A map appears in both replay splits")
        loss, collate = player_loss, None
    if not len(training) or not len(validation):
        raise ValueError("Need at least one training window and one validation window")
    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=args.model == "rhythm", collate_fn=collate)
    val_loader = DataLoader(validation, batch_size=args.batch_size, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    baseline = best = validate(model, val_loader, loss, args.device, args.seed)
    print(f"baseline validation loss: {baseline:.6f}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            value = loss(model, batch, args.device, None)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        score = validate(model, val_loader, loss, args.device, args.seed)
        print(f"epoch {epoch}: validation loss {score:.6f}", flush=True)
        if score < best:
            if best == baseline:
                args.output.mkdir(parents=True)
            best = score
            target = args.output / f"{args.model}.safetensors"
            temp = target.with_suffix(".tmp")
            save_file({key: value.detach().contiguous().cpu() for key, value in model.state_dict().items()}, temp)
            target.with_suffix(".json").write_text(metadata, encoding="utf-8")
            temp.replace(target)
            print(f"saved {target}", flush=True)
    if best == baseline:
        print("No checkpoint beat the starting validation loss.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["rhythm", "player"])
    parser.add_argument("--data", type=Path, required=True, help="rhythm CSV manifest or prepared replay directory")
    parser.add_argument("--output", type=Path, required=True, help="new directory for the best checkpoint")
    parser.add_argument("--checkpoint", type=Path, help="optional local starting weights, defaults to Hugging Face v1.5")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window-beats", type=int, default=128)
    parser.add_argument("--steps-per-epoch", type=int, default=200, help="player optimization steps per epoch")
    parser.add_argument("--validation-samples", type=int, default=64, help="player validation windows")
    args = parser.parse_args()
    if not (1 <= args.window_beats <= rhythm.MAX_BEATS and
            min(args.epochs, args.batch_size, args.steps_per_epoch, args.validation_samples) > 0 and
            math.isfinite(args.lr) and args.lr > 0):
        parser.error("expected positive training settings and a supported window size")
    if args.output.exists():
        parser.error("--output must be a new directory")
    try:
        train(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"training failed: {error}\n")


if __name__ == "__main__":
    main()

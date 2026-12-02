"""Build an opt-in, content-bound comfort-range profile from accepted F0 tracks."""
from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from pathlib import Path

import numpy as np

if __package__:
    from .rvc_pitch import voiced_f0
else:
    from rvc_pitch import voiced_f0

VERSION = "voiced-quantiles-v1"
PROFILE_KEYS = ("p10", "median", "p95", "p99")
MIN_VOICED_FRAMES = 50


def _checkpoint_sha256(checkpoint: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(checkpoint).open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_pitch_calibration(checkpoint: str | Path, f0_tracks_hz: Iterable) -> dict:
    """Pass F0 from accepted notes rendered by this checkpoint, in Hz."""
    tracks = [voiced_f0(track) for track in f0_tracks_hz]
    if sum(track.size for track in tracks) < MIN_VOICED_FRAMES:
        raise ValueError(f"calibration requires at least {MIN_VOICED_FRAMES} voiced frames")
    valid = np.concatenate(tracks)
    values = [round(float(value), 1) for value in np.percentile(valid, [10, 50, 95, 99])]
    return {
        "version": VERSION,
        "checkpoint_sha256": _checkpoint_sha256(checkpoint),
        "voiced_frames": int(valid.size),
        "profile": dict(zip(PROFILE_KEYS, values)),
    }


def validate_pitch_calibration(checkpoint: str | Path, payload: dict) -> dict[str, float]:
    """Return the profile if the algorithm version and checkpoint content match."""
    if not isinstance(payload, dict) or payload.get("version") != VERSION:
        raise ValueError("invalid pitch calibration version")
    count = payload.get("voiced_frames")
    if type(count) is not int or count < MIN_VOICED_FRAMES:
        raise ValueError("invalid pitch calibration voiced_frames")
    profile = payload.get("profile")
    if not isinstance(profile, dict) or any(type(profile.get(k)) not in (int, float) for k in PROFILE_KEYS):
        raise ValueError("invalid pitch calibration profile")
    values = [float(profile[k]) for k in PROFILE_KEYS]
    if not all(math.isfinite(v) and v > 0 for v in values) or values != sorted(values):
        raise ValueError("invalid pitch calibration profile")
    if payload.get("checkpoint_sha256") != _checkpoint_sha256(checkpoint):
        raise ValueError("pitch calibration checkpoint SHA-256 mismatch")
    return dict(zip(PROFILE_KEYS, values))


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Calibrate pitch from reviewed F0 tracks rendered by this checkpoint.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tracks", type=Path, nargs="+", help="One-dimensional .npy F0 tracks in Hz")
    parser.add_argument("--output", type=Path, help="Write a new sidecar. With no output, print JSON for review.")
    args = parser.parse_args()
    if args.checkpoint.suffix.lower() != ".pth" or not args.checkpoint.is_file():
        parser.error("checkpoint must be an existing .pth file")
    try:
        tracks = [np.load(path, allow_pickle=False) for path in args.tracks]
        if any(not isinstance(track, np.ndarray) or track.ndim != 1 for track in tracks):
            raise ValueError("all tracks must be one-dimensional F0 arrays")
        payload = json.dumps(build_pitch_calibration(args.checkpoint, tracks), indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
        else:
            print(payload)
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

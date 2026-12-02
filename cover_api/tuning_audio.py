"""FFmpeg loudness measurements and aligned, level-matched audition WAVs."""
import hashlib
import json
import math
import re
import stat
import subprocess
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

_TRACKS = frozenset({"source", "input", "separated", "dry", "mix", "qq", "qq_soft"})
_RATE = 48_000
_TARGET_LUFS = -20.0
_PEAK_CEILING = -1.0
_PEAK_MARGIN = 0.1
_MAX_BOOST = 12.0
_EMPTY_METRICS = {"lufs_i": None, "true_peak_dbtp": None}
_LOUDNORM_REPORT = re.compile(r'\{\s*"input_i"\s*:[^{}]*\}')


def _run_ffmpeg(ffmpeg: str, *args: str) -> subprocess.CompletedProcess | None:
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-xerror", *args],
            capture_output=True, text=True, errors="replace", timeout=180,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result if result.returncode == 0 else None


def _finite_metric(value) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def _measure(ffmpeg: str, source: Path, filters: tuple[str, ...] = ()) -> dict | None:
    graph = ",".join((*filters, "loudnorm=print_format=json"))
    result = _run_ffmpeg(
        ffmpeg, "-loglevel", "info", "-i", str(source), "-map", "0:a:0",
        "-af", graph, "-f", "null", "-",
    )
    if result is None:
        return None
    reports = _LOUDNORM_REPORT.findall(result.stderr)
    if not reports:
        return None
    try:
        report = json.loads(reports[-1])
        return {
            "lufs_i": _finite_metric(report["input_i"]),
            "true_peak_dbtp": _finite_metric(report["input_tp"]),
        }
    except (KeyError, TypeError, ValueError):
        return None


def measure_audio(ffmpeg: str, source: Path, *, mono: bool = False) -> dict:
    """Return finite LUFS-I and dBTP for the first audio stream, or None per metric.

    With mono=True, downmix to mono before measuring. A gated/silent or
    unreadable stream can have unmeasurable loudness or peak.
    """
    try:
        source = source.resolve(strict=True)
        if not source.is_file():
            return _EMPTY_METRICS.copy()
    except (OSError, RuntimeError):
        return _EMPTY_METRICS.copy()
    filters = ("aformat=channel_layouts=mono",) if mono else ()
    return _measure(ffmpeg, source, filters) or _EMPTY_METRICS.copy()


def _input_identity(source: Path) -> tuple[Path, tuple | None]:
    try:
        source = source.resolve()
        info = source.stat()
        if stat.S_ISREG(info.st_mode):
            return source, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    except (OSError, RuntimeError):
        pass
    return source, None


def _extract(ffmpeg: str, source: Path, start: float, samples: int, raw: Path) -> bool:
    return _run_ffmpeg(
        ffmpeg, "-loglevel", "error", "-abort_on", "empty_output_stream",
        "-ss", f"{start:.6f}", "-i", str(source), "-map", "0:a:0",
        "-af", f"aresample={_RATE}:osf=flt:ochl=stereo,atrim=end_sample={samples}",
        "-c:a", "pcm_f32le", str(raw),
    ) is not None


def _render(ffmpeg: str, raw: Path, filters: tuple[str, ...], gain: float, output: Path) -> dict | None:
    graph = ",".join((*filters, f"volume={gain:.8f}dB:precision=double"))
    if _run_ffmpeg(
        ffmpeg, "-loglevel", "error", "-i", str(raw), "-map", "0:a:0",
        "-af", graph, "-c:a", "pcm_s16le", str(output),
    ) is None:
        return None
    metrics = _measure(ffmpeg, output)
    if metrics is not None:
        peak = metrics["true_peak_dbtp"]
        if peak is None or peak <= _PEAK_CEILING:
            return metrics
    return None


def _load_manifest(bundle: Path) -> dict | None:
    try:
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        for name, track in manifest["tracks"].items():
            if name not in _TRACKS:
                return None
            if track["state"] == "ready":
                path = bundle / f"{name}.wav"
                if not path.is_file() or path.stat().st_size <= 44:
                    return None
                track["path"] = str(path)
        return manifest
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return None


def _cache_slot(workdir: Path, cache_key: str) -> tuple[Path, dict | None]:
    name = f"comparison-{cache_key}"
    for revision in count():
        # Skip damaged bundles without removing paths an endpoint may be serving.
        bundle = workdir / (name if revision == 0 else f"{name}-{revision}")
        if not bundle.exists():
            return bundle, None
        cached = _load_manifest(bundle)
        if cached is not None:
            return bundle, cached


def peek_comparison(
    ffmpeg: str,
    tracks: dict[str, Path],
    workdir: Path,
    start: float,
    seconds: float,
    *,
    offsets: dict[str, float] | None = None,
) -> dict | None:
    """只读探测同句对照缓存是否已完整就绪，命中时零 FFmpeg/零信号量阻塞直接返回。"""
    if not math.isfinite(start) or not math.isfinite(seconds):
        raise ValueError("comparison start and seconds must be finite")
    start, seconds = max(0.0, float(start)), min(15.0, max(5.0, float(seconds)))
    offsets = offsets or {}
    inputs = {}
    source_starts = {}
    for name in sorted(_TRACKS.intersection(tracks)):
        source_start = start + float(offsets.get(name, 0.0))
        if not math.isfinite(source_start):
            raise ValueError(f"comparison source time for {name} must be finite")
        inputs[name] = _input_identity(tracks[name])
        source_starts[name] = source_start
    cache_key = hashlib.sha256(json.dumps([
        "comparison-v1", ffmpeg, start, seconds,
        [(name, str(path), identity, source_starts[name]) for name, (path, identity) in inputs.items()],
    ]).encode("utf-8")).hexdigest()
    _, cached = _cache_slot(workdir.resolve(), cache_key)
    return cached


def prepare_comparison(
    ffmpeg: str,
    tracks: dict[str, Path],
    workdir: Path,
    start: float,
    seconds: float,
    *,
    offsets: dict[str, float] | None = None,
) -> dict:
    """Return {state, start, seconds, cache_key, tracks} for a logical timeline.

    Read each first audio stream at start + offsets.get(name, 0). Clamp start
    to zero and seconds to 5–15. Pad the leading/trailing portion outside a
    file with silence when some audio overlaps. Only supplied, supported names
    appear in tracks. Each contains state, path, lufs_i, true_peak_dbtp, and
    gain_db. A ready track points to an absolute stereo 48 kHz PCM16 WAV path
    and its metrics describe that WAV. Unavailable tracks have null path and
    metrics. The overall state is ready for all tracks, partial for some, or
    unavailable for none. The cache key includes inputs, bounds, and offsets.
    """
    if not math.isfinite(start) or not math.isfinite(seconds):
        raise ValueError("comparison start and seconds must be finite")
    start, seconds = max(0.0, float(start)), min(15.0, max(5.0, float(seconds)))
    samples = round(seconds * _RATE)
    offsets = offsets or {}
    inputs = {}
    source_starts = {}
    for name in sorted(_TRACKS.intersection(tracks)):
        source_start = start + float(offsets.get(name, 0.0))
        if not math.isfinite(source_start):
            raise ValueError(f"comparison source time for {name} must be finite")
        inputs[name] = _input_identity(tracks[name])
        source_starts[name] = source_start

    cache_key = hashlib.sha256(json.dumps([
        "comparison-v1", ffmpeg, start, seconds,
        [(name, str(path), identity, source_starts[name]) for name, (path, identity) in inputs.items()],
    ]).encode("utf-8")).hexdigest()
    workdir = workdir.resolve()
    destination, cached = _cache_slot(workdir, cache_key)
    if cached is not None:
        return cached

    manifests = {
        name: dict(state="unavailable", path=None, gain_db=None, **_EMPTY_METRICS)
        for name in inputs
    }
    result = dict(state="unavailable", start=start, seconds=seconds, cache_key=cache_key, tracks=manifests)
    if not any(identity is not None for _, identity in inputs.values()):
        return result

    workdir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=workdir, prefix=".comparison-") as temporary:
        staging = Path(temporary)
        bundle = staging / "bundle"
        bundle.mkdir()
        excerpts = {}
        # Use one target the whole set can reach with constant gain and headroom.
        target = _TARGET_LUFS
        for name, (path, identity) in inputs.items():
            source_start = source_starts[name]
            leading = round(min(seconds, max(0.0, -source_start)) * _RATE)
            if identity is None or leading >= samples:
                continue
            raw = staging / f"{name}.wav"
            if not _extract(ffmpeg, path, max(0.0, source_start), samples - leading, raw):
                continue
            pad = (f"apad=whole_len={samples}",)
            if leading:
                pad = (f"adelay={leading}S:all=1", *pad)
            metrics = _measure(ffmpeg, raw, pad)
            if metrics is None:
                continue
            peak = metrics["true_peak_dbtp"]
            gain_limit = _MAX_BOOST if peak is None else min(
                _MAX_BOOST, _PEAK_CEILING - _PEAK_MARGIN - peak,
            )
            loudness = metrics["lufs_i"]
            if loudness is not None:
                target = min(target, loudness + gain_limit)
            excerpts[name] = (raw, pad, loudness, gain_limit)

        ready = 0
        for name, (raw, pad, loudness, gain_limit) in excerpts.items():
            gain = min(gain_limit, 0.0 if loudness is None else target - loudness)
            output = bundle / f"{name}.wav"
            metrics = _render(ffmpeg, raw, pad, gain, output)
            if metrics is None:
                output.unlink(missing_ok=True)
                continue
            manifests[name].update(state="ready", gain_db=gain, **metrics)
            ready += 1
        if not ready:
            return result
        result["state"] = "ready" if ready == len(manifests) else "partial"
        (bundle / "manifest.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        try:
            bundle.rename(destination)
        except OSError:
            # Concurrent callers publish the same request under one name.
            cached = _load_manifest(destination)
            if cached is not None:
                return cached
            raise
        for name, track in manifests.items():
            if track["state"] == "ready":
                track["path"] = str(destination / f"{name}.wav")
        return result

"""Real FFmpeg checks for the tuning backend (unittest discover -s tests)."""
import json
import math
import os
import shutil
import tempfile
import unittest
import wave
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from cover_api import tuning_audio

FFMPEG = shutil.which("ffmpeg")
RATE = 48_000


def _tone(freq, level):
    return array("h", (
        round(32767 * level * math.sin(math.tau * freq * n / RATE))
        for n in range(RATE)
    ))


def _write(path, samples, channels=1):
    with wave.open(str(path), "wb") as out:
        out.setparams((channels, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(samples.tobytes())
    return path


def _read_left(path):
    with wave.open(path, "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (2, 2, RATE):
            raise AssertionError("Expected stereo 48 kHz PCM16")
        return array("h", source.readframes(source.getnframes()))[::2]


@unittest.skipUnless(FFMPEG, "FFmpeg is required for generated-WAV checks")
class TuningAudioTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.workdir = self.root / "compare"

    def compare(self, tracks, start=0, seconds=5, **kwargs):
        return tuning_audio.prepare_comparison(FFMPEG, tracks, self.workdir, start, seconds, **kwargs)

    def test_measurement_stereo_and_mono_cancellation(self):
        tone = _tone(440, 0.5) * 2
        source = _write(self.root / "out of phase.wav", array("h", (
            value for sample in tone for value in (sample, -sample)
        )), channels=2)
        stereo = tuning_audio.measure_audio(FFMPEG, source)
        mono = tuning_audio.measure_audio(FFMPEG, source, mono=True)
        self.assertTrue(math.isfinite(stereo["lufs_i"]))
        self.assertAlmostEqual(stereo["true_peak_dbtp"], -6.02, delta=0.15)
        self.assertEqual(mono, {"lufs_i": None, "true_peak_dbtp": None})
        quiet = _write(self.root / "below gate.wav", _tone(440, 0.0001) * 2)
        metrics = tuning_audio.measure_audio(FFMPEG, quiet)
        self.assertIsNone(metrics["lufs_i"])
        self.assertTrue(math.isfinite(metrics["true_peak_dbtp"]))

    def test_missing_or_invalid_audio_has_null_measurements(self):
        invalid = self.root / "invalid.wav"
        invalid.write_bytes(b"invalid audio")
        for source in (self.root / "missing.wav", invalid):
            with self.subTest(source=source.name):
                self.assertEqual(tuning_audio.measure_audio(FFMPEG, source),
                                 {"lufs_i": None, "true_peak_dbtp": None})
        result = self.compare({"dry": invalid})
        self.assertEqual(result["state"], "unavailable")
        self.assertIsNone(result["tracks"]["dry"]["path"])

    def test_alignment_and_level_across_source_and_preview_offsets(self):
        phrase = array("h")
        for freq in (180, 240, 315, 430, 560, 675, 790, 925):
            phrase.extend(_tone(freq, 0.4))
        original = _write(self.root / "original.wav", phrase)
        preview = _write(self.root / "preview.wav", array("h", (n // 4 for n in phrase[RATE * 3 // 2:])))
        result = self.compare({"input": original, "dry": preview}, 0.25,
                              offsets={"input": 1.5})
        self.assertEqual(result["state"], "ready")
        self.assertEqual((result["start"], result["seconds"]), (0.25, 5.0))
        json.dumps(result, allow_nan=False)
        a, b = (result["tracks"][name] for name in ("input", "dry"))
        self.assertAlmostEqual(a["lufs_i"], b["lufs_i"], delta=0.1)
        self.assertAlmostEqual(b["gain_db"] - a["gain_db"], 12.04, delta=0.15)
        left_a, left_b = (_read_left(track["path"]) for track in (a, b))
        self.assertEqual(len(left_a), 5 * RATE)
        self.assertEqual(len(left_b), 5 * RATE)
        self.assertLess(max(abs(x - y) for x, y in zip(left_a, left_b)), 40)
        # Check the actual offset independently of the two rendered clips agreeing.
        expected = phrase[RATE * 7 // 4:RATE * 27 // 4]
        anchor = RATE // 4 + 40
        scale = left_a[anchor] / expected[anchor]
        self.assertGreater(scale, 0)
        self.assertLess(max(abs(a - b * scale) for a, b in zip(left_a, expected)), 3)

    def test_padding_bounds_and_allowlist(self):
        source = _write(self.root / "short.wav", _tone(440, 0.4))
        result = self.compare({"source": source, "qq": source, "mix": self.root / "missing.wav",
                               "../untrusted": source}, -3, 3,
                              offsets={"qq": 2, "source": -0.25, "../untrusted": float("nan")})
        self.assertEqual((result["state"], result["start"], result["seconds"]), ("partial", 0, 5))
        self.assertEqual(set(result["tracks"]), {"source", "qq", "mix"})
        for key in ("mix", "qq"):
            self.assertEqual(result["tracks"][key], dict(
                state="unavailable", path=None, lufs_i=None, true_peak_dbtp=None, gain_db=None,
            ))
        clip = _read_left(result["tracks"]["source"]["path"])
        self.assertEqual(len(clip), 5 * RATE)
        self.assertTrue(all(sample == 0 for sample in clip[:RATE // 4]))
        self.assertTrue(any(clip[RATE // 4:5 * RATE // 4]))
        self.assertTrue(all(sample == 0 for sample in clip[5 * RATE // 4:]))
        self.assertEqual(self.compare({}, seconds=30)["seconds"], 15)
        with self.assertRaises(ValueError):
            self.compare({"source": source}, start=float("nan"))
        with self.assertRaises(ValueError):
            self.compare({"source": source}, offsets={"source": float("inf")})

    def test_intersample_peak_limits_shared_loudness(self):
        samples = _tone(440, 0.011) * 5
        # 12 kHz at pi/4 can exceed full scale between samples without clipping any PCM samples.
        samples[2 * RATE:2 * RATE + 480] = array("h", [27804, 27804, -27804, -27804]) * 120
        peak_source = _write(self.root / "peak.wav", samples)
        quiet_source = _write(self.root / "smooth.wav", _tone(440, 0.04) * 5)
        input_peak = tuning_audio.measure_audio(FFMPEG, peak_source)["true_peak_dbtp"]
        self.assertGreater(input_peak, 0)
        result = self.compare({"separated": peak_source, "mix": quiet_source})
        self.assertEqual(result["state"], "ready")
        peak, smooth = (result["tracks"][name] for name in ("separated", "mix"))
        self.assertAlmostEqual(peak["lufs_i"], smooth["lufs_i"], delta=0.2)
        self.assertLess(peak["gain_db"], -1)
        for track in (peak, smooth):
            output = tuning_audio.measure_audio(FFMPEG, Path(track["path"]))
            self.assertLessEqual(output["true_peak_dbtp"], -1)
            self.assertEqual(output["true_peak_dbtp"], track["true_peak_dbtp"])

    def test_both_qq_variants_have_separate_cached_wavs(self):
        classic = _write(self.root / "classic.wav", _tone(440, 0.3) * 5)
        soft = _write(self.root / "soft.wav", _tone(440, 0.15) * 5)
        tracks = {"qq": classic, "qq_soft": soft}
        result = self.compare(tracks)
        self.assertEqual(result["state"], "ready")
        self.assertEqual(set(result["tracks"]), set(tracks))
        for name, track in result["tracks"].items():
            self.assertEqual(Path(track["path"]).name, f"{name}.wav")
            self.assertEqual(len(_read_left(track["path"])), 5 * RATE)
        with patch.object(tuning_audio, "_run_ffmpeg", side_effect=AssertionError("expected a cache hit")):
            self.assertEqual(self.compare(tracks), result)

    def test_cache_reuses_partial_bundle_and_keys_bounds_offsets_and_inputs(self):
        source = _write(self.root / "source.wav", _tone(440, 0.3) * 6)
        tracks = {"source": source, "mix": self.root / "missing.wav"}
        first = self.compare(tracks)
        self.assertEqual(first["state"], "partial")
        with patch.object(tuning_audio, "_run_ffmpeg", side_effect=AssertionError("expected a cache hit")):
            self.assertEqual(self.compare(dict(reversed(list(tracks.items())))), first)
        for kwargs in ({"start": 0.1}, {"seconds": 5.1}, {"offsets": {"source": 0.1}}):
            with self.subTest(kwargs=kwargs):
                self.assertNotEqual(self.compare(tracks, **kwargs)["cache_key"], first["cache_key"])
        stat = source.stat()
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        second = self.compare(tracks)
        self.assertNotEqual(first["cache_key"], second["cache_key"])
        self.assertNotEqual(first["tracks"]["source"]["path"], second["tracks"]["source"]["path"])
        self.assertTrue(Path(first["tracks"]["source"]["path"]).is_file())
        self.assertFalse(any(self.workdir.glob(".comparison-*")))

    def test_concurrent_builds_publish_one_bundle_and_missing_wav_can_be_rebuilt(self):
        source = _write(self.root / "source.wav", _tone(440, 0.3) * 5)
        tracks = {"source": source}
        barrier = Barrier(2, timeout=10)
        extract = tuning_audio._extract

        def concurrent_extract(*args):
            barrier.wait()
            return extract(*args)

        with patch.object(tuning_audio, "_extract", side_effect=concurrent_extract):
            with ThreadPoolExecutor(max_workers=2) as pool:
                a = pool.submit(self.compare, tracks)
                b = pool.submit(self.compare, tracks)
                first = a.result()
                self.assertEqual(first, b.result())
        self.assertEqual(len(list(self.workdir.glob("comparison-*"))), 1)
        Path(first["tracks"]["source"]["path"]).unlink()
        rebuilt = self.compare(tracks)
        self.assertEqual(rebuilt["cache_key"], first["cache_key"])
        self.assertEqual(len(_read_left(rebuilt["tracks"]["source"]["path"])), 5 * RATE)
        with patch.object(tuning_audio, "_run_ffmpeg", side_effect=AssertionError("expected a cache hit")):
            self.assertEqual(self.compare(tracks), rebuilt)

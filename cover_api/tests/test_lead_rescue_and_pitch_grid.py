"""Tests for Karaoke lead vocal rescue and cost-grid smart pitch selection."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch

import numpy as np
import soundfile as sf

from cover_api.lead_rescue import rescue_lead
from cover_api.rvc_pitch import select_smart_pitch, validate_pitch_cost_curve


FEMALE_PROFILE = {"p10": 205.0, "median": 290.0, "p95": 480.0, "p99": 540.0}
MALE_PROFILE = {"p10": 110.0, "median": 150.0, "p95": 260.0, "p99": 300.0}


def _sine(freq: float, seconds: float, sr: int = 16000, amp: float = 0.5, channels: int = 2) -> np.ndarray:
    t = np.arange(int(round(seconds * sr)), dtype=np.float32) / sr
    mono = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    if channels == 1:
        return mono
    return np.repeat(mono[:, None], channels, axis=1)


class LeadRescueTests(unittest.TestCase):
    sr = 16000

    def test_rescues_duet_lost_lead_and_mutes_harmony_ghost(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 6s total: [0..2s] normal lead, [2..5s] lead misclassified into back (-24dB in lead), [5..6s] normal lead
            voc = _sine(330.0, 6.0, self.sr, amp=0.5, channels=2)
            lead = voc.copy()
            back = _sine(440.0, 6.0, self.sr, amp=0.12, channels=2)
            s, e = 2 * self.sr, 5 * self.sr
            lead[s:e] *= 0.05  # -26 dB drop
            back[s:e] = voc[s:e]

            vp, lp, bp = root / "voc.wav", root / "lead.wav", root / "back.wav"
            sf.write(vp, voc, self.sr, subtype="PCM_16")
            sf.write(lp, lead, self.sr, subtype="PCM_16")
            sf.write(bp, back, self.sr, subtype="PCM_16")

            info = rescue_lead(vp, lp, bp)
            json.dumps(info, allow_nan=False)
            self.assertEqual(info["reason"], "rescued")
            self.assertEqual(info["span_count"], 1)
            self.assertGreaterEqual(info["rescued_seconds"], 2.8)
            self.assertLessEqual(info["rescued_seconds"], 3.3)

            lead_after, _ = sf.read(lp, dtype="float32")
            back_after, _ = sf.read(bp, dtype="float32")
            # Middle of rescued span should match voc and silence back
            mid_s, mid_e = int(2.5 * self.sr), int(4.5 * self.sr)
            lead_rms = float(np.sqrt(np.mean(lead_after[mid_s:mid_e] ** 2)))
            voc_rms = float(np.sqrt(np.mean(voc[mid_s:mid_e] ** 2)))
            back_rms = float(np.sqrt(np.mean(back_after[mid_s:mid_e] ** 2)))
            self.assertAlmostEqual(lead_rms, voc_rms, delta=0.02)
            self.assertLess(back_rms, 1e-3)
            # Untouched region keeps original backing harmony
            orig_back_rms = float(np.sqrt(np.mean(back_after[: self.sr] ** 2)))
            self.assertGreater(orig_back_rms, 0.05)

    def test_short_harmony_transient_is_not_rescued_but_bridged_span_is(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            voc = _sine(300.0, 5.0, self.sr, amp=0.5, channels=1)
            # Only a 0.6s dip -> below 1.0s threshold, must not rescue
            lead_short = voc.copy()
            lead_short[int(1.0 * self.sr):int(1.6 * self.sr)] *= 0.05
            vp, lp1 = root / "voc.wav", root / "lead_short.wav"
            sf.write(vp, voc, self.sr)
            sf.write(lp1, lead_short, self.sr)
            info_short = rescue_lead(vp, lp1, None)
            self.assertEqual(info_short["rescued_seconds"], 0.0)
            self.assertEqual(info_short["reason"], "no_lost_spans")

            # Two 0.7s dips separated by 0.3s (<0.5s bridge) -> total 1.7s, must rescue
            lead_bridge = voc.copy()
            lead_bridge[int(1.0 * self.sr):int(1.7 * self.sr)] *= 0.05
            lead_bridge[int(2.0 * self.sr):int(2.7 * self.sr)] *= 0.05
            lp2 = root / "lead_bridge.wav"
            sf.write(lp2, lead_bridge, self.sr)
            info_bridge = rescue_lead(vp, lp2, None)
            self.assertEqual(info_bridge["reason"], "rescued")
            self.assertEqual(info_bridge["span_count"], 1)
            self.assertGreaterEqual(info_bridge["rescued_seconds"], 1.5)

    def test_guards_sample_rate_mismatch_silence_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Sample rate mismatch
            vp, lp = root / "v16.wav", root / "l44.wav"
            sf.write(vp, _sine(300.0, 2.0, 16000, channels=1), 16000)
            sf.write(lp, _sine(300.0, 2.0, 44100, channels=1), 44100)
            self.assertEqual(rescue_lead(vp, lp)["reason"], "sample_rate_mismatch")

            # Silent vocals
            sv, sl = root / "sv.wav", root / "sl.wav"
            sf.write(sv, np.zeros(self.sr * 3, dtype=np.float32), self.sr)
            sf.write(sl, np.zeros(self.sr * 3, dtype=np.float32), self.sr)
            self.assertEqual(rescue_lead(sv, sl)["reason"], "silent_vocals")

            # CLI roundtrip with stereo voc + mono lead channel alignment
            v_st = root / "vst.wav"
            l_mo = root / "lmo.wav"
            voc = _sine(320.0, 3.0, self.sr, amp=0.5, channels=2)
            lead = _sine(320.0, 3.0, self.sr, amp=0.02, channels=1)
            sf.write(v_st, voc, self.sr)
            sf.write(l_mo, lead, self.sr)
            script = Path(__file__).resolve().parents[1] / "lead_rescue.py"
            proc = subprocess.run(
                [sys.executable, str(script), "--vocals", str(v_st), "--lead", str(l_mo)],
                capture_output=True, text=True, check=True, timeout=20,
            )
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(payload["reason"], "rescued")
            self.assertGreater(payload["rescued_seconds"], 2.5)

    def test_preserves_original_track_lengths_and_rolls_back_on_second_write_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Codex repro: voc & lead are 24,000 frames (1.5s @ 16k), back is shorter (23,200 frames)
            sr = 16000
            t_full = np.arange(24000, dtype=np.float32) / sr
            voc = (0.5 * np.sin(2.0 * np.pi * 330.0 * t_full)).astype(np.float32)
            lead = voc.copy()
            # Drop middle 1.1s so rescue triggers
            lead[int(0.2 * sr):int(1.3 * sr)] *= 0.05
            back = voc[:23200].copy()

            vp, lp, bp = root / "v.wav", root / "l.wav", root / "b.wav"
            l_out, b_out = root / "l_out.wav", root / "b_out.wav"
            sf.write(vp, voc, sr, subtype="PCM_16")
            sf.write(lp, lead, sr, subtype="PCM_16")
            sf.write(bp, back, sr, subtype="PCM_16")

            info = rescue_lead(vp, lp, bp, lead_out_path=l_out, back_out_path=b_out)
            self.assertEqual(info["reason"], "rescued")
            self.assertTrue(info["modified"])
            l_res, _ = sf.read(l_out, dtype="float32")
            b_res, _ = sf.read(b_out, dtype="float32")
            # Lead MUST keep all 24,000 frames (never truncated to 23,200); back keeps 23,200
            self.assertEqual(len(l_res), 24000)
            self.assertEqual(len(b_res), 23200)

            # Fault injection: second os.replace fails during in-place write -> first track rolls back cleanly
            orig_lead_bytes = lp.read_bytes()
            orig_back_bytes = bp.read_bytes()
            real_replace = __import__("os").replace
            calls = {"n": 0}

            def flaky_replace(src, dst):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("injected second track replace failure")
                return real_replace(src, dst)

            with patch("cover_api.lead_rescue.os.replace", side_effect=flaky_replace):
                with self.assertRaises(OSError):
                    rescue_lead(vp, lp, bp)
            self.assertEqual(lp.read_bytes(), orig_lead_bytes)
            self.assertEqual(bp.read_bytes(), orig_back_bytes)

            # Double fault: second replace fails AND rollback replace fails -> backup must be preserved
            calls["n"] = 0

            def double_fault_replace(src, dst):
                calls["n"] += 1
                if calls["n"] >= 2:
                    raise OSError("injected double fault")
                return real_replace(src, dst)

            with patch("cover_api.lead_rescue.os.replace", side_effect=double_fault_replace):
                with self.assertRaises(OSError):
                    rescue_lead(vp, lp, bp)
            backups = list(root.glob(".*.bak.wav"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_bytes(), orig_lead_bytes)


class CostGridPitchSelectionTests(unittest.TestCase):
    @staticmethod
    def _synth_f0(p10: float, med: float, p95: float, n: int = 400) -> np.ndarray:
        """生成平滑对数分布的人声 F0 序列。"""
        lo = np.geomspace(p10 * 0.96, med, n // 2)
        hi = np.geomspace(med, p95 * 1.02, n - n // 2)
        return np.concatenate([lo, hi]).astype(np.float64)

    def test_standard_female_song_stays_at_original_key(self):
        f0 = self._synth_f0(215.0, 295.0, 455.0)
        key, med, p95, details = select_smart_pitch(f0, FEMALE_PROFILE)
        self.assertEqual(key, 0)
        self.assertEqual(details["algorithm"], "cost_grid_v2")
        self.assertEqual(details["cost_source"], "model_f0_profile")
        self.assertTrue(len(details["top_candidates"]) >= 1)
        json.dumps(details, allow_nan=False)

    def test_standard_male_to_female_snaps_to_plus_octave(self):
        f0 = self._synth_f0(112.0, 148.0, 232.0)
        key, _, _, details = select_smart_pitch(f0, FEMALE_PROFILE)
        self.assertEqual(key, 12, details)

    def test_high_tenor_avoids_harsh_plus_12_and_picks_sweet_spot(self):
        # +12 would push p95=325Hz to 650Hz (well past p99=540Hz cliff)
        f0 = self._synth_f0(135.0, 188.0, 325.0)
        key, _, _, details = select_smart_pitch(f0, FEMALE_PROFILE)
        self.assertGreaterEqual(key, 4, details)
        self.assertLessEqual(key, 8, details)

    def test_low_female_song_lifts_gently_out_of_hoarse_floor(self):
        # Yorushika-like low female song dipping well below p10=205Hz
        f0 = self._synth_f0(155.0, 205.0, 345.0)
        key, _, _, details = select_smart_pitch(f0, FEMALE_PROFILE)
        self.assertGreaterEqual(key, 2, details)
        self.assertLessEqual(key, 6, details)

    def test_extreme_high_female_drops_gently_off_p99_cliff(self):
        # Song with sustained chorus around 590Hz > model p99=540Hz
        f0 = self._synth_f0(245.0, 355.0, 595.0)
        key, _, _, details = select_smart_pitch(f0, FEMALE_PROFILE)
        self.assertLessEqual(key, -2, details)
        self.assertGreaterEqual(key, -5, details)

    def test_female_to_male_model_snaps_to_minus_octave(self):
        f0 = self._synth_f0(215.0, 295.0, 460.0)
        key, _, _, details = select_smart_pitch(f0, MALE_PROFILE)
        self.assertEqual(key, -12, details)

    def test_edge_trimming_ignores_rare_outlier_spikes(self):
        base = self._synth_f0(220.0, 295.0, 450.0, n=380)
        outliers = np.concatenate([np.full(10, 820.0), np.full(10, 85.0)])
        key, _, _, details = select_smart_pitch(np.concatenate([base, outliers]), FEMALE_PROFILE)
        self.assertEqual(key, 0, details)

    def test_measured_cost_curve_override_and_degenerate_profile_safety(self):
        # Measured curve: clean only around MIDI 64..74 (E4..D5), very hoarse elsewhere
        costs = [0.8] * 44
        for idx in range(64 - 42, 75 - 42):
            costs[idx] = 0.03
        curve = {"midi_from": 42, "costs": costs}
        # Song centered at MIDI 57 (A3=220Hz), needs +8..+12 to land cleanly inside 64..74
        f0 = self._synth_f0(196.0, 220.0, 262.0)
        key, _, _, details = select_smart_pitch(f0, FEMALE_PROFILE, cost_curve=curve)
        self.assertEqual(details["cost_source"], "measured_cost_curve")
        self.assertGreaterEqual(key, 8, details)

        # Degenerate single-frequency calibration profile (all 350Hz) must not crash
        flat_prof = {"p10": 350.0, "median": 350.0, "p95": 350.0, "p99": 350.0}
        key2, _, _, details2 = select_smart_pitch(np.full(80, 350.0), flat_prof)
        self.assertEqual(key2, 0, details2)

        # Insufficient voiced frames returns 0 safely
        key3, med3, p95_3, details3 = select_smart_pitch(np.full(10, 220.0), FEMALE_PROFILE)
        self.assertEqual((key3, med3, p95_3), (0, 0.0, 0.0))
        self.assertEqual(details3["reason"], "insufficient_voiced_frames")

    def test_cost_curve_out_of_range_notes_penalized_and_invalid_entries_rejected(self):
        # Codex repro: MIDI 60..71 table with low edge cost encountering MIDI 84 (~1046.5Hz) must shift -12, not 0
        curve = {"midi_from": 60, "costs": [0.03] * 12}
        midi_84_hz = 440.0 * (2.0 ** ((84 - 69) / 12.0))
        key, _, _, details = select_smart_pitch(np.full(120, midi_84_hz), FEMALE_PROFILE, cost_curve=curve)
        self.assertEqual(key, -12, details)

        # Validation rejects invalid entries, huge int overflow, and checkpoint mismatch
        for bad in (
            {"midi_from": 60, "costs": [0.1] * 5},
            {"midi_from": 60, "costs": [0.1] * 11 + [float("nan")]},
            {"midi_from": 60, "costs": [0.1] * 11 + [10 ** 400]},
            {"midi_from": 60, "costs": [0.1] * 11 + [-0.5]},
            {"midi_from": 60, "costs": [0.1] * 11 + [True]},
            {"midi_from": 60, "costs": [0.1] * 12, "version": "bad"},
        ):
            with self.assertRaises(ValueError):
                validate_pitch_cost_curve(bad)
        with self.assertRaises(ValueError):
            validate_pitch_cost_curve(
                {"midi_from": 60, "costs": [0.1] * 12, "checkpoint_sha256": "a" * 64},
                expected_checkpoint_sha256="b" * 64,
            )

    def test_octave_only_keys_keep_instrumental_unshifted_for_male_and_high_songs(self):
        from cover_api.rvc_pitch import OCTAVE_PITCH_KEYS

        # 周杰伦《晴天》风格低中男声（194Hz ~ 294Hz）：纯八度模式下绝不出 +3/+8 半音，伴奏 0 变调
        sunny_day = np.linspace(160.0, 294.0, 240)
        k1, _, _, d1 = select_smart_pitch(sunny_day, FEMALE_PROFILE, keys=OCTAVE_PITCH_KEYS)
        self.assertIn(k1, (-12, 0, 12), d1)
        self.assertEqual(k1 % 12, 0)
        self.assertEqual(d1["top_candidates"][0]["inst_shift"], 0)

        # 《大鱼》风格高音歌（235Hz ~ 627Hz）：纯八度模式下同样只选 0/±12，不把伴奏降 -3 变味
        big_fish = np.concatenate([np.linspace(235.0, 440.0, 180), np.linspace(480.0, 627.0, 60)])
        k2, _, _, d2 = select_smart_pitch(big_fish, FEMALE_PROFILE, keys=OCTAVE_PITCH_KEYS)
        self.assertIn(k2, (-12, 0, 12), d2)
        self.assertEqual(k2 % 12, 0)


if __name__ == "__main__":
    unittest.main()

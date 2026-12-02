import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cover_api.rvc_pitch import process_f0, resolve_pitch_request, summarize_f0
from cover_api.rvc_pitch_calibration import build_pitch_calibration, validate_pitch_calibration


class PitchRequestTest(unittest.TestCase):
    def test_legacy_precedence_and_default_repair(self):
        cases = [({}, 'auto', 0), ({'auto_pitch': False}, 'original', 0),
                 ({'pitch': '5', 'auto_pitch': True}, 'manual', 5),
                 ({'pitch': -5, 'auto_pitch': False}, 'manual', -5)]
        for msg, mode, pitch in cases:
            with self.subTest(msg=msg):
                self.assertEqual(resolve_pitch_request(msg), (mode, pitch, 'legacy', 'legacy'))

    def test_explicit_mode_overrides_legacy_fields(self):
        self.assertEqual(resolve_pitch_request({'pitch_mode': 'auto', 'pitch': -9, 'auto_pitch': False}),
                         ('auto', 0, 'explicit', 'legacy'))
        self.assertEqual(resolve_pitch_request({'pitch_mode': 'original', 'pitch': -9}),
                         ('original', 0, 'explicit', 'legacy'))
        self.assertEqual(resolve_pitch_request({'pitch_mode': 'manual', 'pitch': 0, 'octave_repair': 'off'}),
                         ('manual', 0, 'explicit', 'off'))
        self.assertEqual(resolve_pitch_request({'pitch_mode': 'manual', 'pitch': 7, 'auto_pitch': True}),
                         ('manual', 7, 'explicit', 'legacy'))

    def test_invalid_enum_or_explicit_manual_pitch(self):
        for msg in ({'pitch_mode': None}, {'pitch_mode': 'AUTO'}, {'pitch_mode': []},
                    {'octave_repair': None}, {'octave_repair': 'on'}, {'octave_repair': {}},
                    {'pitch_mode': 'manual'}, {'pitch_mode': 'manual', 'pitch': 1.5},
                    {'pitch_mode': 'manual', 'pitch': True}, {'pitch_mode': 'manual', 'pitch': '2'}):
            with self.subTest(msg=msg), self.assertRaises(ValueError):
                resolve_pitch_request(msg)

    def test_summary_counts_unvoiced_and_invalid_without_nonfinite_json(self):
        summary = summarize_f0(np.array([0.0, np.nan, np.inf, 220, 440]))
        self.assertEqual(summary['frames'], 5)
        self.assertEqual(summary['voiced_frames'], 2)
        self.assertEqual(summary['median_hz'], 330.0)
        self.assertIsNone(summarize_f0(np.zeros(40))['p95_hz'])
        json.dumps(summary, allow_nan=False)


class PitchOctaveTest(unittest.TestCase):
    sr = 16000
    hop = 160
    f5, g5 = 698.456, 783.991

    def tone(self, f0, samples):
        phase = 2 * np.pi * f0 * np.arange(samples) / self.sr
        return 0.5 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)

    def check_diagnostic(self, f0, audio, continuity=0, supported=0, **kwargs):
        original = f0.copy()
        out, info = process_f0(f0, audio, 'conservative', **kwargs)
        np.testing.assert_array_equal(out, original)
        np.testing.assert_array_equal(f0, original)
        self.assertEqual(info['status'], 'diagnostic_only')
        self.assertEqual(info['changed_frames'], 0)
        self.assertEqual(info['continuity_candidates'], continuity)
        self.assertEqual(info['audio_supported_candidates'], supported)
        json.dumps(info, allow_nan=False)
        return info

    def test_sustained_genuine_highs_and_octave_jumps(self):
        for high in (self.f5, self.g5):
            for low in (293.665, high / 2):
                track = np.repeat([low, high, low], [40, 80, 40])
                audio = np.concatenate([self.tone(p, n * self.hop)
                                        for p, n in ((low, 40), (high, 80), (low, 40))])
                with self.subTest(high=high, low=low):
                    self.check_diagnostic(track, audio)
                    legacy, _ = process_f0(track, audio, 'legacy')
                    if high > max(650, min(720, low * 2.15)):
                        self.assertAlmostEqual(legacy[60], high / 2, places=3)

    def test_warm_legacy_second_pass_replays_threshold_change(self):
        # 600 Hz dominates on the first pass. Despiking drops the median,
        # after which the second pass folds the otherwise untouched F5.
        track = np.concatenate((np.tile([300.0, 600.0], 20), [300.0, 600.0, 600.0, 600.0, 600.0], np.full(20, self.f5)))
        sample = np.zeros(track.size * self.hop)
        cold, _ = process_f0(track, sample, 'legacy')
        warm, info = process_f0(track, sample, 'legacy', legacy_passes=2)
        np.testing.assert_allclose(cold[-20:], self.f5)
        np.testing.assert_allclose(warm[-20:], self.f5 / 2)
        self.assertEqual(info['passes'], 2)
        self.assertEqual(info['folded_frames'], 20)

    def test_octave_high_glitch_has_continuity_and_harmonic_support(self):
        for high in (self.f5, self.g5):
            track = np.full(100, high / 2)
            track[48:52] *= 2
            with self.subTest(high=high):
                info = self.check_diagnostic(track, self.tone(high / 2, 100 * self.hop), 1, 1)
                self.assertEqual(info['audio_supported_frames'], 4)
                bypass, info = process_f0(track, np.zeros(100 * self.hop), 'off')
                self.assertIs(bypass, track)
                self.assertEqual(info['status'], 'bypassed')
                self.assertEqual(info['changed_frames'], 0)

    def test_true_short_octave_and_ambiguous_or_silent_audio_are_not_confirmed(self):
        high = self.g5
        track = np.full(100, high / 2)
        track[48:52] = high
        audio = self.tone(high / 2, 100 * self.hop)
        audio[47 * self.hop + 80:51 * self.hop + 80] = self.tone(high, 4 * self.hop)
        self.check_diagnostic(track, audio, 1)
        self.check_diagnostic(track, np.zeros_like(audio), 1)
        noise = np.random.default_rng(16).normal(0, 0.2, len(audio))
        self.check_diagnostic(track, noise, 1)
        self.check_diagnostic(track, np.array([]), 1)
        self.check_diagnostic(np.zeros(100), np.zeros_like(audio))
        track[47] = 0
        self.check_diagnostic(track, audio)

    def test_low_reading_is_flagged_as_continuity_only(self):
        track = np.full(100, self.f5)
        track[48:52] /= 2
        self.check_diagnostic(track, self.tone(self.f5, 100 * self.hop), 1)

    def test_seams_and_reflection_boundary_cannot_supply_anchors(self):
        track = np.full(100, self.f5 / 2)
        track[48:52] *= 2
        audio = self.tone(self.f5 / 2, 100 * self.hop)
        self.check_diagnostic(track, audio, frame_breaks=(50,))
        self.check_diagnostic(track, audio, frame_slice=slice(46, 100))
        self.check_diagnostic(track, audio, frame_slice=slice(10, 90), continuity=1, supported=1)

    def test_vibrato_and_glissando(self):
        frames = np.arange(200)
        vibrato = self.g5 * 2 ** (0.5 * np.sin(2 * np.pi * frames / 18) / 12)
        glide = np.geomspace(250, self.g5, len(frames))
        self.check_diagnostic(vibrato, np.zeros(len(frames) * self.hop))
        self.check_diagnostic(glide, np.zeros(len(frames) * self.hop))


class PitchCalibrationTest(unittest.TestCase):
    def test_checkpoint_content_and_version_bind_json_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'test.pth'
            checkpoint.write_bytes(b'fake-checkpoint-A')
            payload = build_pitch_calibration(checkpoint, [np.full(50, 300), [0, np.nan, 600]])
            payload = json.loads(json.dumps(payload, allow_nan=False))
            prof = validate_pitch_calibration(checkpoint, payload)
            self.assertEqual(prof['median'], 300.0)
            self.assertEqual(payload['voiced_frames'], 51)
            same = Path(directory) / 'renamed.pth'
            same.write_bytes(checkpoint.read_bytes())
            self.assertEqual(validate_pitch_calibration(same, payload), prof)
            with self.assertRaisesRegex(ValueError, 'version'):
                validate_pitch_calibration(checkpoint, {**payload, 'version': 'unknown'})
            with self.assertRaisesRegex(ValueError, 'profile'):
                validate_pitch_calibration(checkpoint, {**payload, 'profile': {**prof, 'p95': float('inf')}})
            checkpoint.write_bytes(b'fake-checkpoint-B')
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                validate_pitch_calibration(checkpoint, payload)
            with self.assertRaisesRegex(ValueError, '50'):
                build_pitch_calibration(checkpoint, [np.zeros(100), [400]])


if __name__ == '__main__':
    unittest.main()

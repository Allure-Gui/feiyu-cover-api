"""Run the script's JSON-lines protocol with an offline Applio stand-in."""
import hashlib
import json
import os
import runpy
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from cover_api.rvc_pitch_calibration import build_pitch_calibration

WORKER = Path(__file__).resolve().parents[1] / 'rvc_worker.py'


class WorkerPitchIPC(unittest.TestCase):
    def run_worker(self, commands, *, profile=None, training_f0=False, expected_index_reads=()):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / 'test.pth'
            checkpoint.write_bytes(b'synthetic checkpoint')
            if profile:
                checkpoint.with_name('f0_profile.json').write_text(json.dumps(profile), encoding='utf-8')
            if training_f0:
                checkpoint.with_name('f0').mkdir()
                np.save(checkpoint.with_name('f0') / 'track.npy', np.full(60, 310.0))
            calibration = build_pitch_calibration(checkpoint, [np.full(60, 350.0)])
            commands = [{'cmd': 'infer', 'input': 'synthetic', 'output': 'discarded',
                         'model': str(checkpoint), **cmd} for cmd in commands]
            for cmd in commands:
                if cmd.get('pitch_calibration') == 'valid':
                    cmd['pitch_calibration'] = calibration
                elif cmd.get('pitch_calibration') == 'other_checkpoint':
                    cmd['pitch_calibration'] = {**calibration, 'checkpoint_sha256': '0' * 64}
            commands.append({'cmd': 'quit'})
            result = subprocess.run(
                [sys.executable, '-B', '-m', 'cover_api.tests.test_rvc_worker_pitch_ipc', '--pitch-worker-stub'],
                input=''.join(json.dumps(cmd, ensure_ascii=False) + '\n' for cmd in commands), text=True,
                encoding='utf-8', errors='replace', capture_output=True, timeout=20, check=True, cwd=WORKER.parents[1],
                env={**os.environ, 'FEIYU_RVC_NICE': '0', 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'},
            )
            responses = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(len(responses), len(commands) + 1, result.stderr)
            read_prefix = 'faiss-read: '
            index_reads = [line.removeprefix(read_prefix) for line in result.stderr.splitlines()
                           if line.startswith(read_prefix)]
            self.assertEqual(index_reads, list(expected_index_reads), result.stderr)
        json.dumps(responses, allow_nan=False)
        self.assertTrue(responses[0]['ready'])
        self.assertEqual(responses[-1], {'ok': True})
        return responses[1:-1]

    def test_warm_worker_modes_and_error_recovery(self):
        cold, legacy, failed, off, conservative, warm, explicit = self.run_worker([
            {},
            {'pitch': 0, 'auto_pitch': False},
            {'pitch_mode': 'manual', 'pitch': 12, 'octave_repair': 'legacy', 'volume_envelope': -1},
            {'pitch_mode': 'manual', 'pitch': 12, 'octave_repair': 'off'},
            {'pitch_mode': 'original', 'pitch': -7, 'octave_repair': 'conservative'},
            {},
            {'pitch_mode': 'auto', 'pitch': -7, 'auto_pitch': False},
        ])
        self.assertFalse(failed['ok'])
        for response in (cold, legacy, off, conservative, warm, explicit):
            self.assertTrue(response['ok'], response)
        self.assertEqual(cold['octave_repair']['auto_selection']['passes'], 1)
        self.assertEqual(warm['octave_repair']['auto_selection']['passes'], 1)
        self.assertEqual(explicit['octave_repair']['auto_selection']['passes'], 1)
        self.assertEqual(warm['effective_pitch'], cold['effective_pitch'])
        self.assertEqual(explicit['pitch_mode_source'], 'explicit')
        self.assertEqual(explicit['pitch_mode'], 'auto')
        self.assertEqual(explicit['effective_pitch'], cold['effective_pitch'])
        self.assertEqual(cold['pitch_mode_source'], 'legacy')
        self.assertEqual(cold['model_f0_profile_source'], 'default_female')
        self.assertEqual(legacy['octave_repair']['inference']['folded_frames'], 60)
        self.assertEqual(off['effective_pitch'], 12)
        self.assertEqual(off['octave_repair']['inference']['status'], 'bypassed')
        self.assertEqual(off['f0_summary']['inference']['p95_hz'], 1396.9)
        self.assertEqual(off['f0_summary']['inference']['frames'], 120)
        self.assertEqual(off['model_f0_profile_source'], 'not_used')
        self.assertIsNone(off['f0_summary']['auto_selection'])
        self.assertEqual(conservative['effective_pitch'], 0)
        self.assertEqual(conservative['f0_summary']['inference']['p95_hz'], 698.5)
        self.assertEqual(conservative['octave_repair']['inference']['status'], 'diagnostic_only')
        self.assertEqual(conservative['octave_repair']['inference']['changed_frames'], 0)

    def test_calibration_is_opt_in_and_invalid_worker_requests_fail(self):
        plan = {'pitch_mode': 'auto', 'octave_repair': 'off'}
        ok, mismatch, invalid, nonauto, baseline = self.run_worker([
            {**plan, 'pitch_calibration': 'valid'},
            {**plan, 'pitch_calibration': 'other_checkpoint'},
            {'pitch_mode': 'manual'},
            {'pitch_mode': 'original', 'pitch_calibration': 'valid'},
            plan,
        ], profile={'p10': 200, 'median': 320, 'p95': 450, 'p99': 500})
        self.assertEqual(ok['model_f0_profile_source'], 'checkpoint_calibration')
        self.assertEqual(ok['model_f0_profile']['median'], 350)
        self.assertIn('SHA-256 mismatch', mismatch['error'])
        self.assertIn('requires an integer', invalid['error'])
        self.assertIn('requires auto', nonauto['error'])
        self.assertEqual(baseline['model_f0_profile_source'], 'legacy_sidecar')
        self.assertEqual(baseline['model_f0_profile']['median'], 320)

    def test_training_profile_and_unsupported_predictor_metadata(self):
        auto, original, unguided = self.run_worker([
            {'pitch_mode': 'auto', 'f0_method': 'fcpe', 'octave_repair': 'off'},
            {'pitch_mode': 'original', 'f0_method': 'fcpe', 'octave_repair': 'conservative'},
            {'pitch_mode': 'original', 'input': 'unguided'},
        ], training_f0=True)
        self.assertEqual(auto['model_f0_profile_source'], 'legacy_training_f0')
        self.assertEqual(auto['octave_repair']['auto_selection']['status'], 'bypassed')
        self.assertEqual(original['octave_repair']['inference']['status'], 'unsupported_predictor')
        self.assertEqual(original['f0_summary']['inference']['median_hz'], 220.0)
        self.assertEqual(unguided['octave_repair']['inference']['status'], 'pitch_guidance_disabled')
        self.assertIsNone(unguided['f0_summary']['inference'])

    def test_index_digest_invalidates_same_path_and_reuses_unchanged_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            index = Path(folder) / 'voice.index'
            index.write_bytes(b'index-a')
            first = {'index': str(index), 'index_digest': hashlib.sha256(b'index-a').hexdigest()}
            second = {**first, 'index_digest': hashlib.sha256(b'index-b').hexdigest()}
            responses = self.run_worker([
                first,
                first,
                {**second, 'input': f'replace-index:index-b:{index}'},
                second,
                {**second, 'index_digest': 'no-index'},
            ], expected_index_reads=('index-a', 'index-b'))
        for response in responses:
            self.assertTrue(response['ok'], response)

    def test_legacy_index_uses_local_file_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            index = Path(folder) / 'voice.index'
            index.write_bytes(b'index-a')
            legacy = {'index': str(index)}
            responses = self.run_worker([
                legacy,
                legacy,
                {**legacy, 'input': f'replace-index:index-longer:{index}'},
                legacy,
            ], expected_index_reads=('index-a', 'index-longer'))
        for response in responses:
            self.assertTrue(response['ok'], response)

    def test_unguided_model_zeroes_auto_and_rejects_nonzero_manual(self):
        auto_u, manual_zero, manual_nonzero = self.run_worker([
            {'pitch_mode': 'auto', 'input': 'unguided'},
            {'pitch_mode': 'manual', 'pitch': 0, 'input': 'unguided'},
            {'pitch_mode': 'manual', 'pitch': 3, 'input': 'unguided'},
        ])
        self.assertTrue(auto_u['ok'], auto_u)
        self.assertFalse(auto_u['use_f0'])
        self.assertEqual(auto_u['effective_pitch'], 0)
        self.assertEqual(auto_u['pitch_selection']['reason'], 'pitch_guidance_disabled')
        self.assertTrue(manual_zero['ok'], manual_zero)
        self.assertEqual(manual_zero['effective_pitch'], 0)
        self.assertFalse(manual_nonzero['ok'])
        self.assertIn('未启用音高引导', manual_nonzero['error'])

    def test_index_same_size_same_mtime_swap_rejected_by_sha256(self):
        with tempfile.TemporaryDirectory() as folder:
            index = Path(folder) / 'voice.index'
            index.write_bytes(b'index-a')
            digest_a = hashlib.sha256(b'index-a').hexdigest()
            # Swap file to equal-length equal-mtime 'index-b' before worker reads under digest_a
            ok_a, tampered = self.run_worker([
                {'index': str(index), 'index_digest': digest_a},
                {'index': str(index), 'index_digest': digest_a, 'input': f'replace-index:index-b:{index}'},
            ], expected_index_reads=('index-a',))
        self.assertTrue(ok_a['ok'], ok_a)
        self.assertFalse(tampered['ok'])
        self.assertIn('SHA-256 不匹配', tampered['error'])

    def test_cost_curve_hot_reload_tracks_content_changes(self):
        # First call has no curve; second call writes valid curve via explicit payload and changes selection
        curve = {'midi_from': 42, 'costs': [0.8] * 44}
        for idx in range(72 - 42, 82 - 42):
            curve['costs'][idx] = 0.02
        base_resp, curved_resp = self.run_worker([
            {'pitch_mode': 'auto', 'octave_repair': 'legacy', 'auto_pitch_allow_semitone': True},
            {'pitch_mode': 'auto', 'octave_repair': 'legacy', 'auto_pitch_allow_semitone': True, 'pitch_cost_curve': curve},
        ])
        self.assertTrue(base_resp['ok'], base_resp)
        self.assertTrue(curved_resp['ok'], curved_resp)
        self.assertEqual(base_resp['pitch_selection']['cost_source'], 'model_f0_profile')
        self.assertEqual(curved_resp['pitch_selection']['cost_source'], 'measured_cost_curve')
        self.assertGreater(curved_resp['effective_pitch'], base_resp['effective_pitch'])

    def test_missing_dispatched_index_errors_and_request_f0_profile_used(self):
        missing_idx, req_prof = self.run_worker([
            {'index': '/nonexistent/missing.index', 'index_digest': 'a' * 64},
            {'pitch_mode': 'auto', 'model_f0_profile': {'p10': 190.0, 'median': 280.0, 'p95': 460.0, 'p99': 520.0}},
        ])
        self.assertFalse(missing_idx['ok'])
        self.assertIn('已缺失', missing_idx['error'])
        self.assertTrue(req_prof['ok'], req_prof)
        self.assertEqual(req_prof['model_f0_profile_source'], 'request_f0_profile')
        self.assertEqual(req_prof['model_f0_profile']['median'], 280.0)


def serve_stub():
    def module(name, **attrs):
        obj = types.ModuleType(name)
        vars(obj).update(attrs)
        sys.modules[name] = obj

    class Predictor:
        def __init__(self, **kwargs):
            pass

        def get_f0(self, audio, filter_radius=0.03):
            track = np.full(len(audio) // 160, 293.665, dtype=np.float32)
            midpoint = len(track) // 2
            track[midpoint - 30:midpoint + 30] = 698.456
            return track

    class Engine:
        window = 160
        t_pad = 480
        sample_rate = 16000
        device = 'cpu'

        def __init__(self):
            self.f0_models = {}

        def get_f0(self, x, f0_method, pitch):
            if f0_method == 'rmvpe':
                fine = self.f0_models['rmvpe'].get_f0(x)
            else:
                fine = np.full(len(x) // self.window, 220.0)
            fine *= 2 ** (pitch / 12)
            return np.zeros_like(fine), fine

        def pipeline(self, **kwargs):
            if kwargs['file_index'] and kwargs['index_rate'] > 0:
                import faiss
                faiss.read_index(kwargs['file_index'])
            if kwargs['pitch_guidance']:
                padded = np.pad(kwargs['audio'], (self.t_pad, self.t_pad), mode='reflect')
                self.get_f0(padded, kwargs['f0_method'], kwargs['pitch'])
            if kwargs['volume_envelope'] < 0:
                raise RuntimeError('synthetic inference failure')
            return kwargs['audio']

    class Converter:
        config = types.SimpleNamespace(device='cpu', gpu_name='')
        cpt, hubert_model = {}, None
        net_g, last_embedder_model, version, tgt_sr = None, None, 'v2', 16000
        use_f0 = True

        def get_vc(self, *args):
            self.vc = Engine()

        def load_hubert(self, *args):
            self.hubert_model = object()

    def audio(path, *args, **kwargs):
        if path.startswith('replace-index:'):
            _, index_content, index_path = path.split(':', 2)
            index = Path(index_path)
            stat = index.stat()
            index.write_bytes(index_content.encode('ascii'))
            # Keep mtime fixed so the tests can isolate digest and file-size changes.
            os.utime(index, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        Converter.use_f0 = path != 'unguided'
        return np.zeros(120 * 160, dtype=np.float32)

    def read_index(path):
        print(f'faiss-read: {Path(path).read_text(encoding="ascii")}', file=sys.stderr)
        return types.SimpleNamespace(ntotal=1, reconstruct_n=lambda start, count: np.zeros((count, 1)))

    module('rvc.infer.infer', VoiceConverter=Converter)
    module('rvc.lib.utils', load_audio_infer=audio)
    module('rvc.lib.predictors.f0', RMVPE=Predictor)
    module('torch', set_num_threads=lambda value: None, cuda=types.SimpleNamespace(is_available=lambda: False))
    module('soundfile', write=lambda *args, **kwargs: None)
    module('faiss', omp_set_num_threads=lambda value: None, read_index=read_index)
    sys.path.insert(0, str(WORKER.parent))
    sys.argv = [str(WORKER), '--serve']
    runpy.run_path(str(WORKER), run_name='__main__')


if __name__ == '__main__':
    if '--pitch-worker-stub' in sys.argv:
        serve_stub()
    else:
        unittest.main()

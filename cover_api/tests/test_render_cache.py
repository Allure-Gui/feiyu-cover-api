import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from cover_api import render_cache


class CacheIdentityTests(unittest.TestCase):
    def test_pipeline_imports_both_cache_keys(self):
        from cover_api import pipeline
        self.assertIs(pipeline.dry_cache_key, render_cache.dry_cache_key)
        self.assertIs(pipeline.final_cache_key, render_cache.final_cache_key)

    def setUp(self):
        self.settings = {"pitch": 0, "index_rate": 0.6, "f0_method": "rmvpe"}
        self.source_a = "source-identity-a"
        self.source_b = "source-identity-b"
        self.sep_settings = {"model_sha256": "separator-model-a", "overlap": 2, "purify": True}

    def dry_key(self, index_digest, source_identity=None, model_digest="model", separation_identity="separation-a"):
        return render_cache.dry_cache_key(
            source_identity or self.source_a, separation_identity, "audio", "vocals",
            model_digest, index_digest, "spin-v2", self.settings,
        )

    def test_same_source_reuses_separation_across_voice_models_only(self):
        sep_a = render_cache.separation_cache_key(self.source_a, "audio", self.sep_settings)
        sep_b = render_cache.separation_cache_key(self.source_a, "audio", self.sep_settings)
        dry_a = self.dry_key("index-content", model_digest="model-a")
        dry_b = self.dry_key("index-content", model_digest="model-b")
        self.assertEqual(sep_a, sep_b)
        self.assertNotEqual(dry_a, dry_b)

    def test_different_selected_source_never_shares_any_render_cache(self):
        sep_a = render_cache.separation_cache_key(self.source_a, "same-audio", self.sep_settings)
        sep_b = render_cache.separation_cache_key(self.source_b, "same-audio", self.sep_settings)
        dry_a = self.dry_key("index-content", source_identity=self.source_a)
        dry_b = self.dry_key("index-content", source_identity=self.source_b)
        final_a = render_cache.final_cache_key(dry_a, "instrumental", {"mix": "same"})
        final_b = render_cache.final_cache_key(dry_b, "instrumental", {"mix": "same"})
        self.assertNotEqual(sep_a, sep_b)
        self.assertNotEqual(dry_a, dry_b)
        self.assertNotEqual(final_a, final_b)

    def test_separation_output_parameters_and_asset_replacement_invalidate_downstream_caches(self):
        original = render_cache.separation_cache_key(self.source_a, "audio", self.sep_settings)
        changed = render_cache.separation_cache_key(
            self.source_a, "audio", {**self.sep_settings, "overlap": 4}
        )
        replaced = render_cache.separation_cache_key(
            self.source_a, "audio", {**self.sep_settings, "model_sha256": "separator-model-b"}
        )
        baseline_dry = self.dry_key("index-content", separation_identity=original)
        self.assertNotEqual(original, changed)
        self.assertNotEqual(original, replaced)
        self.assertNotEqual(baseline_dry, self.dry_key("index-content", separation_identity=changed))
        self.assertNotEqual(baseline_dry, self.dry_key("index-content", separation_identity=replaced))

    def test_index_choice_and_in_place_replacement_invalidate_dry_cache(self):
        with TemporaryDirectory() as tmp:
            index_a = Path(tmp) / "voice.index"
            index_b = Path(tmp) / "other.index"
            index_a.write_bytes(b"index-a")
            index_b.write_bytes(b"index-b")
            index_a_path_digest = render_cache.file_digest(index_a)
            index_b_digest = render_cache.file_digest(index_b)
            selected_index = self.dry_key(index_a_path_digest)
            other_index = self.dry_key(index_b_digest)
            self.assertNotEqual(selected_index, other_index)

            index_a.write_bytes(b"index-a-replaced-in-place")
            replaced_digest = render_cache.file_digest(index_a)
            self.assertNotEqual(index_a_path_digest, replaced_digest)
            self.assertNotEqual(selected_index, self.dry_key(replaced_digest))

    def test_no_index_or_rvc_setting_change_invalidates_dry_cache(self):
        indexed = self.dry_key("index-content")
        without_index = self.dry_key("no-index")
        self.assertNotEqual(indexed, without_index)
        self.settings["pitch"] = 3
        self.assertNotEqual(indexed, self.dry_key("index-content"))

    def test_mix_change_keeps_dry_key_but_changes_final_key(self):
        dry = self.dry_key("index-content")
        mix_a = {"eq_on": True, "presence_db": 2.0}
        mix_b = {"eq_on": False, "presence_db": 2.0}
        dry_again = self.dry_key("index-content")
        self.assertEqual(dry, dry_again)
        self.assertNotEqual(
            render_cache.final_cache_key(dry, "instrumental", mix_a),
            render_cache.final_cache_key(dry_again, "instrumental", mix_b),
        )

    def test_atomic_audio_and_pitch_metadata_roundtrip(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.mp3"
            source.write_bytes(b"audio-data")
            entry = root / "cache" / "render.zip"
            meta = {"effective_pitch": 5, "inst_pitch": 5}
            render_cache.store_render(entry, source, meta)
            target = root / "restored.mp3"
            self.assertEqual(render_cache.restore_render(entry, target), meta)
            self.assertEqual(target.read_bytes(), source.read_bytes())

    def test_final_bundle_roundtrips_master_and_misses_if_master_is_missing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.mp3"
            master = root / "source.wav"
            source.write_bytes(b"export-data")
            master.write_bytes(b"lossless-master")
            entry = root / "final.zip"
            target = root / "restored.mp3"
            target_master = root / "restored.wav"
            meta = {"effective_pitch": 0}
            render_cache.store_render(entry, source, meta)
            self.assertIsNone(render_cache.restore_render(entry, target, extra_audio={"master": target_master}))
            self.assertFalse(target.exists())
            render_cache.store_render(entry, source, meta, extra_audio={"master": master})
            self.assertEqual(render_cache.restore_render(entry, target, extra_audio={"master": target_master}), meta)
            self.assertEqual(target.read_bytes(), source.read_bytes())
            self.assertEqual(target_master.read_bytes(), master.read_bytes())

    def test_invalid_partial_cache_is_a_miss(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            entry = Path(tmp) / "partial.zip"
            entry.write_bytes(b"partial")
            self.assertIsNone(render_cache.restore_render(entry, Path(tmp) / "out"))


class PipelineCacheTests(unittest.TestCase):
    def test_selected_source_and_voice_overrides_on_the_render_path(self):
        from cover_api import pipeline
        from cover_api.jobs import Job, JobManager

        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            audio = root / "same-audio.wav"
            separator = root / "separator.ckpt"
            karaoke = root / "karaoke.ckpt"
            model_a = root / "model-a.pth"
            model_b = root / "model-b.pth"
            index_a = root / "voice.index"
            for path in (audio, separator, karaoke, model_a, model_b, index_a):
                path.write_bytes(path.name.encode())
            cfg = {
                "data_dir": str(root / "jobs"),
                "limits": {"max_queue": 5, "max_song_seconds": 200},
                "separate": {"model_dir": str(root), "model": separator.name,
                             "purify_vocals": True, "karaoke_model": karaoke.name},
                "rvc": {"model": str(model_a), "index": str(index_a), "pitch": 0,
                        "index_rate": 0.5, "protect": 0.3, "volume_envelope": 1.0,
                        "f0_method": "rmvpe", "formant_qfrency": 1.0, "formant_timbre": 1.0},
                "mix": {"voice_clip": False},
            }
            manager = JobManager(cfg, pipeline.run)
            separate_complete = True
            purify_complete = True

            def resolve(spec, cfg, workdir):
                track = spec["selected_track"]
                return audio, {"origin": "qq", "title": track["title"],
                               "cache_source_identity": track["provider_id"]}

            def separate(cfg, audio, workdir, log_path, mgr, job_id):
                vocals = workdir / "separated.wav"
                inst = workdir / "instrumental.wav"
                vocals.write_bytes(b"same vocals")
                inst.write_bytes(b"same instrumental")
                return vocals, inst, separate_complete

            def purify(cfg, vocals, inst, workdir, log_path, mgr, job_id):
                return vocals, inst, {}, purify_complete

            def infer(cfg, request, **kwargs):
                Path(request["output"]).write_bytes(b"synthetic dry voice")
                return {"effective_pitch": request["pitch"]}

            def mix(cfg, dry, inst, output, log_path, **kwargs):
                output.write_bytes(b"synthetic cover")

            stack.enter_context(patch.object(pipeline.sources, "resolve", side_effect=resolve))
            stack.enter_context(patch.object(pipeline.rvc_worker.POOL, "infer", side_effect=infer))
            for name, replacement in (
                ("_separate_audio", separate), ("_purify_vocals", purify), ("_mix", mix),
                ("_normalize_input", lambda *args, **kwargs: audio),
                ("_probe_duration", lambda *args, **kwargs: 120.0),
                ("_detect_model_embedder", lambda *args: "contentvec"),
                ("_mean_volume", lambda *args: -10.0), ("_vocal_activity", lambda *args, **kwargs: None),
                ("detect_chorus_start", lambda *args, **kwargs: 0.0), ("_run", lambda *args, **kwargs: None),
            ):
                stack.enter_context(patch.object(pipeline, name, side_effect=replacement))

            def run(job_id, provider_id="qq:a", voice=None):
                job = Job(job_id, {"song": "同名歌", "voice": voice or {},
                                   "selected_track": {"title": "同名歌", "provider_id": provider_id}})
                pipeline.run(job, manager)
                return job.meta

            initial = run("initial")
            same = run("same")
            changed_model = run("changed-model", voice={"model": str(model_b), "index": str(index_a)})
            changed_mix = run("changed-mix", voice={"vocal_eq": False})
            changed_pitch = run("changed-pitch", voice={"pitch_mode": "manual", "pitch": 3})
            different = run("different-source", "qq:b")
            self.assertEqual(initial["cache_stage"], "miss")
            self.assertEqual(same["cache_stage"], "final")
            for job in (changed_model, changed_pitch):
                self.assertTrue(job["separation_cache_hit"])
                self.assertEqual(job["cache_stage"], "miss")
                self.assertNotEqual(job["rvc_cache_id"], initial["rvc_cache_id"])
            self.assertEqual(changed_mix["cache_stage"], "dry")
            self.assertEqual(changed_mix["rvc_cache_id"], initial["rvc_cache_id"])
            self.assertNotEqual(changed_mix["final_cache_id"], initial["final_cache_id"])
            self.assertFalse(different["separation_cache_hit"])
            self.assertEqual(different["cache_stage"], "miss")

            index_a.write_bytes(b"replacement index")
            changed_index = run("changed-index")
            self.assertTrue(changed_index["separation_cache_hit"])
            self.assertEqual(changed_index["cache_stage"], "miss")
            self.assertNotEqual(changed_index["rvc_cache_id"], initial["rvc_cache_id"])

            for attempt in ("separator-fallback", "purification-fallback"):
                separate_complete = attempt != "separator-fallback"
                purify_complete = attempt != "purification-fallback"
                fallback = run(attempt, attempt)
                self.assertFalse(fallback["separation_cacheable"])
                self.assertFalse(fallback["separation_cache_hit"])
                self.assertEqual(fallback["cache_stage"], "miss")
                separate_complete = purify_complete = True
                retry = run(f"{attempt}-retry", attempt)
                self.assertFalse(retry["separation_cache_hit"])
                self.assertEqual(retry["cache_stage"], "miss")
                self.assertEqual(run(f"{attempt}-cached", attempt)["cache_stage"], "final")


if __name__ == "__main__":
    unittest.main()

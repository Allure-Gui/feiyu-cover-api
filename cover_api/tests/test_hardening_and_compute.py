"""Regression tests for compute profiles, GPU mutual exclusion, atomic sep cache, cleanup leases, dedup_key and QQ preview ordering."""
from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from cover_api import app as app_mod
from cover_api import cleanup, config, pipeline, sources
from cover_api.jobs import JobManager


class ComputeProfileTests(unittest.TestCase):
    def test_recommend_profile_by_vram(self):
        self.assertEqual(config.recommend_compute_profile(None), "eco")
        self.assertEqual(config.recommend_compute_profile(8192), "eco")
        self.assertEqual(config.recommend_compute_profile(12288), "balanced")
        self.assertEqual(config.recommend_compute_profile(16384), "balanced")
        self.assertEqual(config.recommend_compute_profile(24576), "turbo")
        self.assertEqual(config.recommend_compute_profile(32768), "turbo")

    def test_resolve_compute_settings_unlocks_high_vram_cards(self):
        base = {"separate": {"batch_size": 2, "cpu_threads": 4, "nice": 10}, "rvc": {"idle_unload_seconds": 180}, "mix": {"ffmpeg_threads": 4}}
        eco = config.resolve_compute_settings({**base, "compute_profile": "eco"})
        bal = config.resolve_compute_settings({**base, "compute_profile": "balanced"})
        turbo = config.resolve_compute_settings({**base, "compute_profile": "turbo"})
        self.assertTrue(eco["unload_rvc_before_sep"])
        self.assertEqual(eco["separate_batch_size"], 2)
        self.assertFalse(bal["unload_rvc_before_sep"])
        self.assertEqual(bal["separate_batch_size"], 4)
        self.assertFalse(turbo["unload_rvc_before_sep"])
        self.assertEqual(turbo["separate_batch_size"], 8)
        self.assertEqual(turbo["nice"], 0)
        self.assertEqual(turbo["idle_unload_seconds"], 600)


class AtomicSeparationAndCleanupLeaseTests(unittest.TestCase):
    def test_second_copy_failure_never_publishes_partial_separation_cache(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            v_src = root / "v.wav"
            i_src = root / "i.wav"
            v_src.write_bytes(b"vocals-data")
            i_src.write_bytes(b"inst-data")
            sep_dir = root / "cache" / "sep" / "abc123"

            real_copy = shutil.copyfile
            calls = {"n": 0}

            def fail_second(src, dst, *args, **kwargs):
                calls["n"] += 1
                if calls["n"] == 2:
                    Path(dst).write_bytes(b"half")
                    raise OSError("simulated disk interruption")
                return real_copy(src, dst, *args, **kwargs)

            with patch.object(pipeline.shutil, "copyfile", side_effect=fail_second):
                with self.assertRaises(OSError):
                    pipeline._publish_sep_cache(sep_dir, v_src, i_src)

            self.assertFalse(pipeline._sep_cache_ready(sep_dir))
            self.assertFalse((sep_dir / "vocals.wav").exists())
            self.assertFalse((sep_dir / "no_vocals.wav").exists())
            self.assertEqual(list(sep_dir.glob("*.tmp")), [])

            dst_v, dst_i = pipeline._publish_sep_cache(sep_dir, v_src, i_src)
            self.assertTrue(pipeline._sep_cache_ready(sep_dir))
            self.assertEqual(dst_v.read_bytes(), b"vocals-data")
            self.assertEqual(dst_i.read_bytes(), b"inst-data")

    def test_cleanup_and_force_wipe_respect_active_cache_leases(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            active_sep = root / "cache" / "sep" / "leased-sep-key"
            stale_sep = root / "cache" / "sep" / "stale-sep-key"
            active_sep.mkdir(parents=True)
            stale_sep.mkdir(parents=True)
            (active_sep / "vocals.wav").write_bytes(b"active-v")
            (stale_sep / "vocals.wav").write_bytes(b"stale-v")
            (root / "cache" / "rvc").mkdir(parents=True)
            (root / "cache" / "rvc" / "leased-dry-key.zip").write_bytes(b"dry-zip")
            (root / "cache" / "rvc" / "stale-dry-key.zip").write_bytes(b"stale-zip")

            leases = {"leased-sep-key", "leased-dry-key"}
            cleanup.clean_all(root, skip_cache_tokens=leases)
            self.assertTrue((active_sep / "vocals.wav").is_file())
            self.assertTrue((root / "cache" / "rvc" / "leased-dry-key.zip").is_file())
            self.assertFalse((stale_sep / "vocals.wav").exists())
            self.assertFalse((root / "cache" / "rvc" / "stale-dry-key.zip").exists())


class ApiConcurrencyDedupAndComputeTests(unittest.TestCase):
    def test_dedup_key_returns_existing_job_and_rejects_mismatched_payload(self):
        with TemporaryDirectory() as tmp:
            cfg = {
                "data_dir": str(Path(tmp) / "jobs"),
                "limits": {"max_queue": 5, "max_song_seconds": 300},
            }
            mgr = JobManager(cfg, lambda job, m: None)
            first = mgr.submit({"song": "大鱼", "dedup_key": "req-001"})
            again = mgr.submit({"song": "大鱼", "dedup_key": "req-001"})
            self.assertEqual(first.id, again.id)
            with self.assertRaises(ValueError):
                mgr.submit({"song": "雨爱", "dedup_key": "req-001"})

    def test_gpu_guard_blocks_studio_while_cover_queued_and_compute_endpoint_persists(self):
        with TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            test_cfg = json.loads(json.dumps(config.DEFAULTS))
            test_cfg["data_dir"] = str(Path(tmp) / "jobs")
            test_cfg["_config_path"] = str(cfg_path)
            cfg_path.write_text(json.dumps(test_cfg), encoding="utf-8")
            mgr = JobManager(test_cfg, lambda job, m: None)

            with (
                patch.object(app_mod, "CFG", test_cfg),
                patch.object(app_mod, "manager", mgr),
                patch.object(app_mod, "_read_gpu_info", return_value={"name": "RTX 5090", "vram_used_mb": 512, "vram_total_mb": 32768, "util_pct": 0}),
            ):
                client = TestClient(app_mod.app)
                # 1. 显卡算力档位推荐与切换持久化
                r_get = client.get("/system/compute")
                self.assertEqual(r_get.status_code, 200)
                self.assertEqual(r_get.json()["recommended_profile"], "turbo")
                r_set = client.post("/system/compute", json={"profile": "turbo"})
                self.assertEqual(r_set.status_code, 200)
                self.assertEqual(r_set.json()["profile"], "turbo")
                saved = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["compute_profile"], "turbo")

                # 2. 有排队翻唱任务时，禁止启动干声工坊分离或训练
                r_cov = client.post("/cover", json={"song": "大鱼", "dedup_key": "k1"})
                self.assertEqual(r_cov.status_code, 202)
                r_cov_dup = client.post("/cover", json={"song": "大鱼", "dedup_key": "k1"})
                self.assertEqual(r_cov_dup.status_code, 202)
                self.assertEqual(r_cov.json()["id"], r_cov_dup.json()["id"])
                r_cov_conflict = client.post("/cover", json={"song": "雨爱", "dedup_key": "k1"})
                self.assertEqual(r_cov_conflict.status_code, 409)

                r_sep = client.post("/studio/separate", json={"dataset": "my-voice", "source": "大鱼"})
                self.assertEqual(r_sep.status_code, 409)
                r_train = client.post("/studio/train", json={"model_name": "m1", "dataset": "my-voice"})
                self.assertEqual(r_train.status_code, 409)


class SourcePreviewPlayableOrderTests(unittest.TestCase):
    def test_unplayable_qq_vip_tracks_sink_below_playable_netease(self):
        fake_tracks = [
            {"id": "qq:vip1", "songmid": "vip1", "title": "大鱼", "artist": "周深", "origin": "qq", "duration": 313},
            {"id": "gd:netease:1", "gd_id": "1", "gd_source": "netease", "title": "大鱼", "artist": "周深", "origin": "netease", "duration": 0},
            {"id": "qq:free1", "songmid": "free1", "title": "大鱼", "artist": "赵乃吉", "origin": "qq", "duration": 313},
        ]
        cfg = {"source": {"qq_cookie": "uin=123; qm_keyst=abc"}}
        with (
            patch.object(sources, "search", return_value=fake_tracks),
            patch.object(sources, "_qq_batch_playable", return_value={"free1"}),
        ):
            items = sources.search_preview(cfg, "大鱼", limit=8)
        self.assertEqual([x["id"] for x in items], ["gd:netease:1", "qq:free1", "qq:vip1"])
        self.assertTrue(items[0]["playable"])
        self.assertTrue(items[1]["playable"])
        self.assertFalse(items[2]["playable"])
        self.assertIn("绿钻", items[2]["playable_hint"])


class LeadRescueDispatchTests(unittest.TestCase):
    def test_run_lead_rescue_falls_back_to_sep_python_cli_when_numpy_absent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            v = root / "v.wav"
            l = root / "l.wav"
            v.write_bytes(b"fake")
            l.write_bytes(b"fake")
            fake_proc = type("P", (), {"returncode": 0, "stdout": '{"rescued_seconds": 3.5, "span_count": 1, "reason": "rescued"}\n', "stderr": ""})()
            with patch.object(pipeline.subprocess, "run", return_value=fake_proc) as run_mock:
                # 强制走子进程分支（即便环境碰巧装了 numpy）
                with patch.dict("sys.modules", {"numpy": None}):
                    res = pipeline._run_lead_rescue("/fake/sep/python", v, l, None, nice_val=0)
            self.assertEqual(res["rescued_seconds"], 3.5)
            self.assertEqual(res["reason"], "rescued")
            cmd = run_mock.call_args.args[0]
            self.assertEqual(cmd[0], "/fake/sep/python")
            self.assertTrue(cmd[1].endswith("lead_rescue.py"))


class CodexAuditRegressionTests(unittest.TestCase):
    def test_sep_cache_rejects_unmarked_files_and_keeps_old_rev_on_publish_failure(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sep_dir = root / "sep_entry"
            sep_dir.mkdir()
            # Unmarked legacy / truncated files MUST NOT be treated as ready
            (sep_dir / "vocals.wav").write_bytes(b"half-vocals")
            (sep_dir / "no_vocals.wav").write_bytes(b"half-inst")
            self.assertFalse(pipeline._sep_cache_ready(sep_dir))

            v1 = root / "v1.wav"
            i1 = root / "i1.wav"
            v1.write_bytes(b"v1-data")
            i1.write_bytes(b"i1-data")
            pv1, pi1 = pipeline._publish_sep_cache(sep_dir, v1, i1)
            self.assertTrue(pipeline._sep_cache_ready(sep_dir))
            self.assertEqual(pipeline._resolve_sep_cache(sep_dir), (pv1.resolve(), pi1.resolve()))

            # Inject failure during second publish (overwrite existing cache): old complete pair stays intact
            v2 = root / "v2.wav"
            i2 = root / "i2.wav"
            v2.write_bytes(b"v2-data-new")
            i2.write_bytes(b"i2-data-new")
            with patch("cover_api.pipeline.os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    pipeline._publish_sep_cache(sep_dir, v2, i2)
            resolved = pipeline._resolve_sep_cache(sep_dir)
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved[0].read_bytes(), b"v1-data")
            self.assertEqual(resolved[1].read_bytes(), b"i1-data")

    def test_cleanup_live_lease_lock_prevents_deleting_newly_registered_lease(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {"data_dir": str(root), "limits": {"max_queue": 4}}
            mgr = JobManager(cfg, lambda j, m: None)
            protected = root / "cache" / "rvc" / "tok_late.zip"
            unprotected = root / "cache" / "rvc" / "tok_old.zip"
            protected.parent.mkdir(parents=True, exist_ok=True)
            protected.write_bytes(b"late-leased")
            unprotected.write_bytes(b"old-unleased")

            # Static snapshot taken BEFORE lease is acquired is empty,
            # but live active_tokens_getter sees the lease acquired before unlink!
            mgr.acquire_cache_lease("job-live", "tok_late")
            res = cleanup.clean_all(
                root,
                skip_cache_tokens=set(),
                cache_lock=mgr.cache_lock,
                active_tokens_getter=mgr.active_cache_tokens,
            )
            self.assertTrue(protected.is_file())
            self.assertFalse(unprotected.is_file())
            self.assertEqual(res["removed_files"], 1)

    def test_studio_cancel_waits_for_subprocess_exit_before_releasing_busy(self):
        import sys
        import time
        from cover_api.studio import StudioManager

        with TemporaryDirectory() as tmp:
            mgr = StudioManager({"data_dir": str(Path(tmp) / "jobs")})
            started = __import__("threading").Event()

            def runner():
                started.set()
                mgr._run_subprocess([sys.executable, "-c", "import time; time.sleep(30)"])
                with mgr._lock:
                    if mgr._worker_thread is __import__("threading").current_thread():
                        mgr._worker_thread = None

            with mgr._lock:
                mgr._task["status"] = "running"
                t = __import__("threading").Thread(target=runner, daemon=True)
                mgr._worker_thread = t
                t.start()
            started.wait(timeout=2.0)
            # Wait briefly until subprocess is spawned inside lock
            deadline = time.time() + 2.0
            while mgr._proc is None and time.time() < deadline:
                time.sleep(0.02)
            ok, _ = mgr.cancel()
            self.assertTrue(ok)
            self.assertFalse(mgr.is_busy())
            self.assertIsNone(mgr._proc)

    def test_external_gpu_slot_blocks_concurrent_cover_without_holding_gpu_lock(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {
                "data_dir": str(root / "jobs"),
                "limits": {"max_queue": 4, "max_song_seconds": 300},
                "compute_profile": "eco",
                "separate": {"batch_size": 2, "cpu_threads": 4, "nice": 10},
                "rvc": {"cpu_threads": 4, "nice": 10, "idle_unload_seconds": 180},
                "mix": {"ffmpeg_threads": 4},
            }
            mgr = JobManager(cfg, lambda j, m: None)
            self.assertTrue(mgr.try_acquire_external_gpu())
            self.assertTrue(mgr.has_pending_or_active())
            # gpu_lock is NOT held, so concurrent routes fail fast with 409 instead of blocking
            self.assertTrue(mgr.gpu_lock.acquire(blocking=False))
            mgr.gpu_lock.release()
            mgr.release_external_gpu()
            self.assertFalse(mgr.has_pending_or_active())

    def test_cover_rejected_while_external_gpu_slot_active_and_clean_blocked_when_cancelling(self):
        from fastapi.testclient import TestClient
        from cover_api import app as api_app
        from cover_api.studio import StudioManager

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {
                "api_key": "",
                "data_dir": str(root / "jobs"),
                "limits": {"max_queue": 4, "max_song_seconds": 300},
                "compute_profile": "eco",
                "separate": {"batch_size": 2, "cpu_threads": 4, "nice": 10},
                "rvc": {"cpu_threads": 4, "nice": 10, "idle_unload_seconds": 180},
                "mix": {"ffmpeg_threads": 4},
            }
            mgr = JobManager(cfg, lambda j, m: None)
            studio = StudioManager(cfg)
            ds = studio.datasets_root / "ds1"
            ds.mkdir(parents=True, exist_ok=True)
            (ds / "a.wav").write_bytes(b"RIFF" + b"\x00" * 60)

            with (
                patch.object(api_app, "CFG", cfg),
                patch.object(api_app, "manager", mgr),
                patch.object(api_app, "STUDIO", studio),
            ):
                client = TestClient(api_app.app)
                # 1. External GPU slot (/tools/cut-target) active -> /cover MUST return 409
                self.assertTrue(mgr.try_acquire_external_gpu())
                try:
                    r_cov = client.post("/cover", json={"song": "大鱼"})
                    self.assertEqual(r_cov.status_code, 409)
                finally:
                    mgr.release_external_gpu()

                # 2. Studio task in cancelling state -> /studio/clean MUST return 409 without resetting cancel event
                with studio._lock:
                    studio._task["id"] = "old-task"
                    studio._task["status"] = "cancelling"
                    studio._cancel_event.set()
                r_clean = client.post("/studio/clean", json={"dataset": "ds1"})
                self.assertEqual(r_clean.status_code, 409)
                self.assertTrue(studio._cancel_event.is_set())

    def test_studio_keeps_busy_when_subprocess_refuses_to_exit(self):
        from cover_api.studio import StudioManager

        class StubbornProc:
            pid = 999999
            stdout = []

            def poll(self):
                return None

            def wait(self, timeout=None):
                return 0

        with TemporaryDirectory() as tmp:
            studio = StudioManager({"data_dir": str(Path(tmp) / "jobs")})
            stubborn = StubbornProc()
            with (
                patch("cover_api.studio.subprocess.Popen", return_value=stubborn),
                patch("cover_api.studio._spawn_in_win_job", return_value=(stubborn, None)),
                patch.object(studio, "_terminate_proc_tree", return_value=False),
            ):
                studio._run_subprocess(["fake-cmd"])
            # Process never confirmed exited -> handle retained & is_busy() stays True
            self.assertIs(studio._proc, stubborn)
            self.assertTrue(studio.is_busy())

    def test_concurrent_atomic_audio_run_coalesces_encoding_without_overwrite_race(self):
        import concurrent.futures
        import subprocess
        from cover_api import app as api_app

        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "voice_part_0.mp3"
            calls = {"count": 0}
            guard = __import__("threading").Lock()

            def fake_run(cmd, **kwargs):
                with guard:
                    calls["count"] += 1
                Path(cmd[-1]).write_bytes(b"encoded-mp3-bytes")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with patch.object(api_app.subprocess, "run", side_effect=fake_run):
                with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
                    futs = [pool.submit(api_app._atomic_audio_run, ["ffmpeg", "-i", "in.wav", str(dest)]) for _ in range(20)]
                    results = [f.result() for f in futs]
            self.assertTrue(all(r.returncode == 0 for r in results))
            self.assertEqual(calls["count"], 1)
            self.assertEqual(dest.read_bytes(), b"encoded-mp3-bytes")

    def test_publish_sep_cache_keeps_old_rev_when_concurrent_leases_exist(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sep_dir = root / "sep_shared"
            v1, i1 = root / "v1.wav", root / "i1.wav"
            v2, i2 = root / "v2.wav", root / "i2.wav"
            for p, data in ((v1, b"v1"), (i1, b"i1"), (v2, b"v2"), (i2, b"i2")):
                p.write_bytes(data)
            pv1, _ = pipeline._publish_sep_cache(sep_dir, v1, i1, allow_prune_old=True)
            pv2, _ = pipeline._publish_sep_cache(sep_dir, v2, i2, allow_prune_old=False)
            # Old rev stays readable for concurrent lease holders
            self.assertTrue(pv1.is_file())
            self.assertTrue(pv2.is_file())

    def test_voice_info_ignores_sub_2s_trailing_frame_fragment(self):
        from fastapi.testclient import TestClient
        from cover_api import app as api_app

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {"api_key": "", "data_dir": str(root / "jobs"), "limits": {"max_queue": 4}, "mix": {"ffmpeg": "ffmpeg"}}
            mgr = JobManager(cfg, lambda j, m: None)
            audio = root / "cover.mp3"
            audio.write_bytes(b"fake")
            fake_job = type("J", (), {"id": "j1", "status": "done", "audio": str(audio)})()
            with (
                patch.object(api_app, "CFG", cfg),
                patch.object(api_app, "manager", mgr),
                patch.object(mgr, "get", return_value=fake_job),
                patch.object(mgr, "audio_path", return_value=audio),
                patch.object(api_app.subprocess, "run", return_value=type("P", (), {"stderr": ""})()),
            ):
                client = TestClient(api_app.app)
                with patch.object(api_app.pipeline, "parse_duration_text", return_value=60.06):
                    r1 = client.get("/jobs/j1/voice-info?seconds=60")
                with patch.object(api_app.pipeline, "parse_duration_text", return_value=122.5):
                    r2 = client.get("/jobs/j1/voice-info?seconds=60")
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.json()["parts"], 1)
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["parts"], 3)

    def test_studio_cancel_kills_posix_process_group_descendant_before_releasing_busy(self):
        import os
        import subprocess
        import sys
        import time
        from cover_api import studio

        if os.name == "nt":
            self.skipTest("POSIX process group descendant test")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pid_file = root / "grandchild.pid"
            cfg = {"data_dir": str(root / "jobs"), "rvc": {"models_dir": str(root / "models")}, "mix": {"ffprobe": "ffprobe"}}
            mgr = studio.StudioManager(cfg)
            # 根子进程启动一个忽略 SIGTERM 的后代进程后立刻自己退出，模拟孤儿训练子进程残留
            script = (
                "import signal, subprocess, sys, time, pathlib;"
                "child = subprocess.Popen([sys.executable, '-c', "
                "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)']);"
                f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid));"
                "time.sleep(30)"
            )
            proc = subprocess.Popen([sys.executable, "-c", script], start_new_session=True)
            deadline = time.monotonic() + 5.0
            while not pid_file.is_file() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(pid_file.is_file(), "grandchild pid not recorded")
            grandchild_pid = int(pid_file.read_text().strip())
            pgid = os.getpgid(proc.pid)
            with mgr._lock:
                mgr._proc = proc
                mgr._pgid = pgid
                mgr._task.update(id="t-pg", status="running", stage="train")
            ok, _ = mgr.cancel()
            self.assertTrue(ok)
            self.assertFalse(mgr.is_busy())
            self.assertFalse(mgr._pgroup_alive(pgid))
            # 确认忽略 SIGTERM 的后代进程也已被 SIGKILL 彻底清除
            with self.assertRaises(ProcessLookupError):
                os.kill(grandchild_pid, 0)

    def test_windows_studio_job_object_tracks_and_kills_descendant_after_launcher_exits(self):
        import ctypes
        import os
        import subprocess
        import sys
        import threading
        import time
        from cover_api import studio

        if os.name != "nt":
            self.skipTest("Windows native Job Object descendant test")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pid_file = root / "win_grandchild.pid"
            cfg = {"data_dir": str(root / "jobs"), "rvc": {"models_dir": str(root / "models")}, "mix": {"ffprobe": "ffprobe"}}
            mgr = studio.StudioManager(cfg)
            # 走真实的 _spawn_in_win_job / _run_subprocess（先 CREATE_SUSPENDED 绑定 Job Object 再 Resume）：
            # 启动器第一行立即派生脱离 stdout 的长期存活后代子进程后立刻退出
            launcher_code = (
                "import subprocess, sys, pathlib;"
                "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], "
                "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL);"
                f"pathlib.Path({str(pid_file)!r}).write_text(str(c.pid));"
                "print('SPAWNED', flush=True);"
            )

            # 模拟工坊异步线程：挂在 _run_subprocess 上运行；当启动器自行退出后，
            # 通过一个短暂屏障让测试先观测启动器已退出而孙进程仍在 Job Object 中，再调用 cancel()
            lines: list[str] = []
            # 使用独立线程测试真实 _spawn_in_win_job + _run_subprocess 路径
            proc, job_obj = studio._spawn_in_win_job(
                [sys.executable, "-c", launcher_code],
                cwd=str(root),
                env=os.environ.copy(),
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
            try:
                for ln in proc.stdout:
                    lines.append(ln.strip())
                proc.wait(timeout=5.0)
            finally:
                proc.stdout.close()
            self.assertIn("SPAWNED", lines)
            self.assertTrue(pid_file.is_file(), "grandchild pid not recorded")
            grandchild_pid = int(pid_file.read_text().strip())

            with mgr._lock:
                mgr._proc = proc  # type: ignore[assignment]
                mgr._win_job = job_obj
                mgr._task.update(id="t-win", status="running", stage="train")

            # 启动器已退出，但第一行立即派生的后代进程已在执行前被纳管，工坊必须保持忙碌
            self.assertIsNotNone(proc.poll())
            self.assertGreaterEqual(job_obj.active_processes(), 1)
            self.assertTrue(mgr.is_busy())

            ok, _ = mgr.cancel()
            self.assertTrue(ok)
            self.assertFalse(mgr.is_busy())
            self.assertEqual(job_obj.active_processes(), 0)

            # 确认孙进程已彻底终止
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            SYNCHRONIZE = 0x00100000
            h = k32.OpenProcess(SYNCHRONIZE, False, grandchild_pid)
            if h:
                try:
                    wait_res = k32.WaitForSingleObject(h, 500)
                    self.assertEqual(wait_res, 0)  # WAIT_OBJECT_0 = 已退出
                finally:
                    k32.CloseHandle(h)

            # 同步验证直接调用 mgr._run_subprocess() 全链路退出后也会顺带清掉残留后代
            mgr._cancelled = False
            pid_file2 = root / "win_grandchild2.pid"
            launcher_code2 = (
                "import subprocess, sys, pathlib;"
                "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], "
                "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL);"
                f"pathlib.Path({str(pid_file2)!r}).write_text(str(c.pid));"
                "print('SPAWNED2', flush=True);"
            )
            rc = mgr._run_subprocess([sys.executable, "-c", launcher_code2], cwd=str(root))
            self.assertEqual(rc, 0)
            self.assertFalse(mgr.is_busy())
            self.assertTrue(pid_file2.is_file())
            gc2 = int(pid_file2.read_text().strip())
            h2 = k32.OpenProcess(SYNCHRONIZE, False, gc2)
            if h2:
                try:
                    self.assertEqual(k32.WaitForSingleObject(h2, 500), 0)
                finally:
                    k32.CloseHandle(h2)

    def test_windows_win_job_process_wait_poll_and_cancel_handle_lifecycle(self):
        import os
        import sys
        import threading
        import time
        from cover_api import studio

        if os.name != "nt":
            self.skipTest("Windows native _WinJobProcess handle concurrency test")
        import _winapi

        # 1) 确定性双线程交错：工作线程 wait() 与取消线程 poll() 同时在真实 WaitForSingleObject 返回后竞争收尾
        for first_finisher in ("poll", "wait"):
            with self.subTest(first_finisher=first_finisher), TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = {"data_dir": str(root / "jobs"), "rvc": {"models_dir": str(root / "models")}, "mix": {"ffprobe": "ffprobe"}}
                mgr = studio.StudioManager(cfg)

                ready_ev = threading.Event()
                # 让工作线程先在 stdout 收到 READY 后进入 proc.wait()；同时控制取消线程在子进程退出瞬间进入 poll()
                both_waited = threading.Barrier(2, timeout=8.0)
                second_go = threading.Event()
                target_handle_box: list[int] = []
                closed_handles: list[int] = []
                get_exit_calls: list[int] = []
                bad_calls: list[str] = []
                orig_wait = _winapi.WaitForSingleObject
                orig_get_exit = _winapi.GetExitCodeProcess
                orig_close = _winapi.CloseHandle

                def _wrapped_wait(h, ms):
                    res = orig_wait(h, ms)
                    if target_handle_box and h == target_handle_box[0] and res == _winapi.WAIT_OBJECT_0:
                        role = "wait" if ms == _winapi.INFINITE else "poll"
                        try:
                            both_waited.wait()
                        except threading.BrokenBarrierError:
                            pass
                        if role != first_finisher:
                            second_go.wait(timeout=5.0)
                    return res

                def _wrapped_get_exit(h):
                    if not isinstance(h, int) or h in closed_handles:
                        bad_calls.append(f"get_exit({h!r})")
                    if target_handle_box and h == target_handle_box[0]:
                        get_exit_calls.append(h)
                    return orig_get_exit(h)

                def _wrapped_close(h):
                    if target_handle_box and h == target_handle_box[0]:
                        closed_handles.append(h)
                    return orig_close(h)

                orig_finalize = studio._WinJobProcess._finalize_and_release

                def _wrapped_finalize(proc_self, *, exited: bool):
                    res = orig_finalize(proc_self, exited=exited)
                    if target_handle_box and exited:
                        second_go.set()
                    return res

                worker_res: dict[str, object] = {}
                cancel_res: dict[str, object] = {}
                child_code = "import sys, time; print('READY', flush=True); time.sleep(0.25)"

                def _worker():
                    try:
                        with mgr._lock:
                            mgr._task.update(id=f"race-{first_finisher}", status="running", stage="train")
                        worker_res["rc"] = mgr._run_subprocess(
                            [sys.executable, "-c", child_code],
                            cwd=str(root),
                            on_line=lambda ln: ready_ev.set() if ln == "READY" else None,
                        )
                    except Exception as exc:  # noqa: BLE001
                        worker_res["err"] = exc

                def _canceller():
                    try:
                        self.assertTrue(ready_ev.wait(timeout=5.0))
                        # 等待子进程真正退出，使取消线程首次 poll() 立即命中 WAIT_OBJECT_0 并与 wait() 在屏障处正面相撞
                        proc_ref = mgr._proc
                        self.assertIsNotNone(proc_ref)
                        assert proc_ref is not None
                        target_handle_box.append(int(proc_ref._handle))
                        orig_wait(target_handle_box[0], 5000)
                        cancel_res["ret"] = mgr.cancel()
                    except Exception as exc:  # noqa: BLE001
                        cancel_res["err"] = exc

                with (
                    patch.object(_winapi, "WaitForSingleObject", side_effect=_wrapped_wait),
                    patch.object(_winapi, "GetExitCodeProcess", side_effect=_wrapped_get_exit),
                    patch.object(_winapi, "CloseHandle", side_effect=_wrapped_close),
                    patch.object(studio._WinJobProcess, "_finalize_and_release", _wrapped_finalize),
                ):
                    t_worker = threading.Thread(target=_worker, daemon=True)
                    with mgr._lock:
                        mgr._worker_thread = t_worker
                    t_cancel = threading.Thread(target=_canceller, daemon=True)
                    t_worker.start()
                    t_cancel.start()
                    t_worker.join(timeout=10.0)
                    t_cancel.join(timeout=10.0)

                self.assertNotIn("err", worker_res, f"worker raised: {worker_res.get('err')!r}")
                self.assertNotIn("err", cancel_res, f"cancel raised: {cancel_res.get('err')!r}")
                self.assertEqual(bad_calls, [], f"invalid handle usage: {bad_calls}")
                self.assertEqual(worker_res.get("rc"), 0)
                self.assertEqual(len(get_exit_calls), 1, f"expected single exit-code query, got {get_exit_calls}")
                self.assertEqual(len(closed_handles), 1, f"expected single CloseHandle, got {closed_handles}")
                self.assertFalse(mgr.is_busy())
                self.assertEqual(mgr.status()["task"]["status"], "cancelled")

        # 2) 运行中阻塞 wait() 时发起 cancel()：验证能向运行中子进程发出终止请求并正常收尾
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {"data_dir": str(root / "jobs"), "rvc": {"models_dir": str(root / "models")}, "mix": {"ffprobe": "ffprobe"}}
            mgr = studio.StudioManager(cfg)
            ready_ev = threading.Event()
            worker_res2: dict[str, object] = {}
            proc_box: list[object] = []
            terminate_calls: list[str] = []

            orig_job_terminate = studio._WinJobObject.terminate

            def _tracked_job_terminate(job_self, timeout: float = 4.0) -> bool:
                terminate_calls.append("job.terminate")
                return orig_job_terminate(job_self, timeout=timeout)

            # 子进程打印 READY 后立刻关闭 stdout/stderr 并长睡，迫使工作线程确定阻塞在 proc.wait() 内部
            long_code = (
                "import os, sys, time;"
                "print('READY', flush=True);"
                "sys.stdout.flush(); os.close(1); os.close(2);"
                "time.sleep(30)"
            )

            def _worker_long():
                try:
                    with mgr._lock:
                        mgr._task.update(id="cancel-live", status="running", stage="train")
                    worker_res2["rc"] = mgr._run_subprocess(
                        [sys.executable, "-c", long_code],
                        cwd=str(root),
                        on_line=lambda ln: ready_ev.set() if ln == "READY" else None,
                    )
                except Exception as exc:  # noqa: BLE001
                    worker_res2["err"] = exc

            with patch.object(studio._WinJobObject, "terminate", _tracked_job_terminate):
                t_live = threading.Thread(target=_worker_long, daemon=True)
                with mgr._lock:
                    mgr._worker_thread = t_live
                t_live.start()
                try:
                    self.assertTrue(ready_ev.wait(timeout=5.0))
                    # 等工作线程进入 proc.wait() 并持有句柄引用
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        with mgr._lock:
                            p = mgr._proc
                        if p is not None:
                            proc_box[:] = [p]
                            if getattr(p, "_active_uses", 0) >= 1:
                                break
                        time.sleep(0.02)
                    self.assertTrue(proc_box, "subprocess handle not registered")
                    self.assertGreaterEqual(getattr(proc_box[0], "_active_uses", 0), 1)

                    ok, _ = mgr.cancel()
                finally:
                    if t_live.is_alive():
                        mgr.cancel()
                        t_live.join(timeout=8.0)

            self.assertTrue(ok)
            self.assertTrue(terminate_calls, "cancel() did not issue termination request to live process tree")
            self.assertNotIn("err", worker_res2, f"live worker raised: {worker_res2.get('err')!r}")
            self.assertNotEqual(worker_res2.get("rc"), 0)
            self.assertFalse(mgr.is_busy())
            self.assertEqual(mgr.status()["task"]["status"], "cancelled")
            self.assertIsNone(getattr(proc_box[0], "_handle", "still-open"))
            self.assertEqual(getattr(proc_box[0], "_active_uses", -1), 0)

    def test_rvc_worker_pool_utf8_pipe_roundtrip_with_chinese_paths(self):
        import sys
        from cover_api import rvc_worker as rw

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_worker = root / "fake_worker.py"
            fake_worker.write_text(
                "import json, sys\n"
                "if hasattr(sys.stdin, 'reconfigure'): sys.stdin.reconfigure(encoding='utf-8')\n"
                "if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')\n"
                "sys.stdout.write(json.dumps({'ready': True, 'device': 'cpu'}, ensure_ascii=False) + '\\n')\n"
                "sys.stdout.flush()\n"
                "for line in sys.stdin:\n"
                "    msg = json.loads(line)\n"
                "    if msg.get('cmd') == 'quit':\n"
                "        sys.stdout.write(json.dumps({'ok': True}) + '\\n')\n"
                "        sys.stdout.flush()\n"
                "        break\n"
                "    sys.stdout.write(json.dumps({'ok': True, 'echo_input': msg.get('input'), 'note': '中文响应成功'}, ensure_ascii=False) + '\\n')\n"
                "    sys.stdout.flush()\n",
                encoding="utf-8",
            )
            pool = rw.RvcWorkerPool()
            zh_in = str(root / "大鱼_周深_完整版.wav")
            zh_model = root / "肥鱼模型.pth"
            zh_model.write_bytes(b"pth")
            try:
                with patch.object(rw, "__file__", str(fake_worker)):
                    resp = pool.infer(
                        {"python": sys.executable, "cwd": str(root), "cpu_threads": 1, "nice": 0, "idle_unload_seconds": 60},
                        {"input": zh_in, "output": str(root / "输出.wav"), "model": str(zh_model)},
                        timeout=15,
                    )
                self.assertTrue(resp["ok"], resp)
                self.assertEqual(resp["echo_input"], zh_in)
                self.assertEqual(resp["note"], "中文响应成功")
            finally:
                pool.shutdown()

    def test_cli_fallback_loads_verified_private_snapshot_and_cleans_up(self):
        import hashlib
        from cover_api.jobs import Job

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_file = root / "voice.pth"
            index_file = root / "voice.index"
            model_bytes = b"verified-model-bytes-v1"
            index_bytes = b"verified-index-bytes-v1"
            model_file.write_bytes(model_bytes)
            index_file.write_bytes(index_bytes)
            in_wav = root / "in.wav"
            in_wav.write_bytes(b"RIFF0000WAVEfmt ")

            cfg = {
                "data_dir": str(root / "jobs"),
                "limits": {"max_song_seconds": 420, "max_queue": 4},
                "rvc": {
                    "python": "python",
                    "cwd": str(root),
                    "model": str(model_file),
                    "index": str(index_file),
                    "use_worker": False,
                    "pitch": 0,
                    "auto_pitch": False,
                    "index_rate": 0.5,
                    "protect": 0.36,
                    "volume_envelope": 0.15,
                    "f0_method": "rmvpe",
                    "formant_shifting": False,
                    "formant_qfrency": 1.0,
                    "formant_timbre": 1.0,
                    "f0_autotune": False,
                    "f0_autotune_strength": 0.5,
                    "command": '"{python}" infer --model "{model}" --index "{index}" --out "{output}"',
                    "timeout": 60,
                },
                "separate": {"python": "python", "model": "m.ckpt", "model_dir": str(root), "purify_vocals": False},
                "mix": {"ffmpeg": "ffmpeg", "ffprobe": "ffprobe", "out_format": "mp3", "follow_pitch": False},
                "source": {},
            }
            mgr = JobManager(cfg, lambda j, m: None)
            job = Job("abcdef123456", {"song": "测试", "audio_path": str(in_wav)})
            job_dir = mgr._job_dir(job.id)
            job_dir.mkdir(parents=True, exist_ok=True)
            mgr._jobs[job.id] = job

            captured: dict[str, str] = {}

            def fake_run(cmd, **kwargs):
                if isinstance(cmd, str) and "infer --model" in cmd:
                    import shlex
                    parts = shlex.split(cmd)
                    m_arg = parts[parts.index("--model") + 1]
                    i_arg = parts[parts.index("--index") + 1]
                    o_arg = parts[parts.index("--out") + 1]
                    captured["model_arg"] = m_arg
                    captured["index_arg"] = i_arg
                    captured["model_sha"] = hashlib.sha256(Path(m_arg).read_bytes()).hexdigest()
                    captured["index_sha"] = hashlib.sha256(Path(i_arg).read_bytes()).hexdigest()
                    # 模拟推理过程中原路径被改写，快照不受影响
                    model_file.write_bytes(b"mutated-during-cli")
                    Path(o_arg).write_bytes(b"rvc-wav-data")
                    return ""
                return ""

            def fake_norm(src, dst, *a, **kw):
                dst.write_bytes(b"norm-wav")
                return dst

            def fake_sep(c, audio, jdir, *a, **kw):
                v = jdir / "v.wav"
                i = jdir / "i.wav"
                v.write_bytes(b"voc")
                i.write_bytes(b"ins")
                return v, i, True

            def fake_mix(c, voc, ins, out, *a, **kw):
                out.write_bytes(b"final-mp3")

            with (
                patch.object(pipeline, "_normalize_input", side_effect=fake_norm),
                patch.object(pipeline, "_probe_duration", return_value=120.0),
                patch.object(pipeline, "_separate_audio", side_effect=fake_sep),
                patch.object(pipeline, "_mean_volume", return_value=-18.0),
                patch.object(pipeline, "_vocal_activity", return_value=(0.8, 10.0)),
                patch.object(pipeline, "_detect_model_embedder", return_value="contentvec"),
                patch.object(pipeline, "_detect_model_use_f0", return_value=True),
                patch.object(pipeline, "_run", side_effect=fake_run),
                patch.object(pipeline, "_mix", side_effect=fake_mix),
                patch.object(pipeline, "detect_chorus_start", return_value=10.0),
            ):
                pipeline.run(job, mgr)

            self.assertTrue(captured.get("model_arg"))
            self.assertNotEqual(Path(captured["model_arg"]).resolve(), model_file.resolve())
            self.assertNotEqual(Path(captured["index_arg"]).resolve(), index_file.resolve())
            self.assertEqual(captured["model_sha"], hashlib.sha256(model_bytes).hexdigest())
            self.assertEqual(captured["index_sha"], hashlib.sha256(index_bytes).hexdigest())
            # 推理结束后临时快照目录应已自动清除
            self.assertFalse(list(job_dir.glob(".cli_snap_*")))


if __name__ == "__main__":
    unittest.main()

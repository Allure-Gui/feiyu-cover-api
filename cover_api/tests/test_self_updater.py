"""后端事务级自更新引擎（cover_api.updater）、维护态冻结与独立脚本回滚回归测试。"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from cover_api import updater


def _make_fake_api_dir(root: Path, version: str = "0.3.1", req_text: str = "fastapi>=0.110\n") -> None:
    (root / "cover_api").mkdir(parents=True, exist_ok=True)
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    (root / "assets").mkdir(parents=True, exist_ok=True)
    (root / "runtime" / "models").mkdir(parents=True, exist_ok=True)
    (root / "cover_api" / "__init__.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    (root / "cover_api" / "app.py").write_text("# old app\n", encoding="utf-8")
    (root / "cover_api" / "legacy_removed.py").write_text("# to be removed\n", encoding="utf-8")
    (root / "scripts" / "oneclick_setup.py").write_text("# old setup\n", encoding="utf-8")
    (root / "assets" / "old.txt").write_text("old-asset\n", encoding="utf-8")
    (root / "requirements.txt").write_text(req_text, encoding="utf-8")
    # 关键用户资产：更新后必须逐字节保持不变
    (root / "config.json").write_text('{"port": 19655, "secret": "keep-me"}\n', encoding="utf-8")
    (root / "cover_api" / "config.json").write_text('{"api_key": "keep-inner"}\n', encoding="utf-8")
    (root / "qq-cookie.txt").write_text("uin=keep\n", encoding="utf-8")
    (root / "pinned_library.json").write_text('{"items": ["song-a"]}\n', encoding="utf-8")
    (root / "runtime" / "models" / "voice.pth").write_bytes(b"precious-model-weights")


def _make_release_zip(zip_path: Path, files: dict[str, str | bytes], prefix: str = "feiyu-cover-api-0.3.2/") -> None:
    with zipfile.ZipFile(zip_path, "w") as zf:
        for rel, data in files.items():
            zf.writestr(prefix + rel, data)


class SelfUpdaterTests(TestCase):
    def test_semver_comparison(self):
        self.assertTrue(updater.is_version_older("0.3.1", "0.3.2"))
        self.assertTrue(updater.is_version_older("v0.2.9", "v0.3.0"))
        self.assertFalse(updater.is_version_older("0.3.2", "0.3.2"))
        self.assertFalse(updater.is_version_older("0.4.0", "0.3.2"))

    def test_whitelist_update_preserves_user_assets_and_skips_unchanged_pip(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            api_root = tmp_path / "api"
            _make_fake_api_dir(api_root, version="0.3.1", req_text="fastapi>=0.110\n")

            zip_path = tmp_path / "v0.3.2.zip"
            _make_release_zip(zip_path, {
                "cover_api/__init__.py": '__version__ = "0.3.2"\n',
                "cover_api/app.py": "# new app v0.3.2\n",
                "cover_api/new_mod.py": "VALUE = 42\n",
                "scripts/oneclick_setup.py": "# new setup v0.3.2\n",
                "requirements.txt": "fastapi>=0.110\n",
                # 即使归档里误含受保护文件名，也绝不可覆盖用户文件
                "config.json": '{"port": 9999}\n',
                "cover_api/config.json": '{"api_key": "evil"}\n',
                "runtime/models/voice.pth": b"overwritten",
            })

            with patch.object(updater, "sync_service_requirements") as mock_pip:
                res = updater.perform_update(api_root, target_tag="v0.3.2", zip_path=zip_path)

            self.assertTrue(res["ok"])
            self.assertEqual(res["old_version"], "0.3.1")
            self.assertEqual(res["new_version"], "0.3.2")
            self.assertFalse(res["requirements_changed"])
            self.assertFalse(res["pip_ran"])
            mock_pip.assert_not_called()

            self.assertEqual(updater.detect_local_version(api_root), "0.3.2")
            self.assertTrue((api_root / "cover_api" / "new_mod.py").is_file())
            self.assertFalse((api_root / "cover_api" / "legacy_removed.py").exists())
            self.assertIn("keep-me", (api_root / "config.json").read_text(encoding="utf-8"))
            self.assertIn("keep-inner", (api_root / "cover_api" / "config.json").read_text(encoding="utf-8"))
            self.assertEqual((api_root / "qq-cookie.txt").read_text(encoding="utf-8"), "uin=keep\n")
            self.assertIn("song-a", (api_root / "pinned_library.json").read_text(encoding="utf-8"))
            self.assertEqual((api_root / "runtime" / "models" / "voice.pth").read_bytes(), b"precious-model-weights")

    def test_rollback_cleans_all_added_files_including_assets_and_restores_requirements(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            api_root = tmp_path / "api"
            _make_fake_api_dir(api_root, version="0.3.1", req_text="fastapi>=0.110\n")

            zip_path = tmp_path / "v0.3.3.zip"
            _make_release_zip(zip_path, {
                "cover_api/__init__.py": '__version__ = "0.3.3"\n',
                "cover_api/app.py": "# broken app\n",
                "cover_api/extra_new.py": "# should vanish after rollback\n",
                "assets/new-release-note.txt": "new asset must be removed on rollback\n",
                "requirements.txt": "fastapi>=0.110\nhttpx>=0.28\n",
            }, prefix="feiyu-cover-api-0.3.3/")

            with (
                patch.object(updater, "sync_service_requirements", side_effect=RuntimeError("pip network down")),
                patch.object(updater, "restore_service_requirements") as mock_restore_req,
            ):
                with self.assertRaises(RuntimeError):
                    updater.perform_update(api_root, target_tag="v0.3.3", zip_path=zip_path)

            mock_restore_req.assert_called_once()
            self.assertEqual(updater.detect_local_version(api_root), "0.3.1")
            self.assertTrue((api_root / "cover_api" / "legacy_removed.py").is_file())
            self.assertTrue((api_root / "assets" / "old.txt").is_file())
            self.assertFalse((api_root / "cover_api" / "extra_new.py").exists())
            self.assertFalse((api_root / "assets" / "new-release-note.txt").exists())
            self.assertIn("keep-me", (api_root / "config.json").read_text(encoding="utf-8"))

    def test_target_tag_binding_empty_version_downgrade_and_sha256_policy(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            api_root = tmp_path / "api"
            _make_fake_api_dir(api_root, version="0.3.2")

            # 1) 目标标签 v0.3.2 但包内是 0.3.1 -> 拒绝
            mismatch_zip = tmp_path / "mismatch.zip"
            _make_release_zip(mismatch_zip, {
                "cover_api/__init__.py": '__version__ = "0.3.1"\n',
                "cover_api/app.py": "# 0.3.1\n",
                "requirements.txt": "fastapi>=0.110\n",
            })
            with self.assertRaises(RuntimeError) as ctx1:
                updater.perform_update(api_root, target_tag="v0.3.2", zip_path=mismatch_zip, skip_pip=True)
            self.assertIn("不一致", str(ctx1.exception))
            self.assertEqual(updater.detect_local_version(api_root), "0.3.2")

            # 2) 默认禁止降级（0.3.2 -> 0.3.1），除非显式 allow_downgrade=True
            with self.assertRaises(RuntimeError) as ctx2:
                updater.perform_update(api_root, target_tag="v0.3.1", zip_path=mismatch_zip, skip_pip=True)
            self.assertIn("降级", str(ctx2.exception))

            # 3) 空版本号归档拒绝
            empty_ver_zip = tmp_path / "empty_ver.zip"
            _make_release_zip(empty_ver_zip, {
                "cover_api/__init__.py": "# no version\n",
                "cover_api/app.py": "# app\n",
            })
            with self.assertRaises(RuntimeError):
                updater.perform_update(api_root, target_tag="v0.3.3", zip_path=empty_ver_zip, skip_pip=True)

            # 4) 可信摘要校验与镜像策略：无摘要不启用第三方镜像，有摘要才允许镜像并严格校验
            self.assertEqual(
                updater._candidate_zip_urls("v0.3.3", use_mirror=True, has_trusted_sha256=False),
                [f"https://github.com/{updater.REPO_SLUG}/archive/refs/tags/v0.3.3.zip"],
            )
            self.assertEqual(
                len(updater._candidate_zip_urls("v0.3.3", use_mirror=True, has_trusted_sha256=True)),
                2,
            )
            good_zip = tmp_path / "v0.3.3.zip"
            _make_release_zip(good_zip, {
                "cover_api/__init__.py": '__version__ = "0.3.3"\n',
                "cover_api/app.py": "# 0.3.3\n",
                "requirements.txt": "fastapi>=0.110\n",
            }, prefix="feiyu-cover-api-0.3.3/")
            with self.assertRaises(RuntimeError) as ctx3:
                updater.perform_update(
                    api_root,
                    target_tag="v0.3.3",
                    zip_path=good_zip,
                    expected_sha256="0" * 64,
                    skip_pip=True,
                )
            self.assertIn("校验和不一致", str(ctx3.exception))
            real_sha = hashlib.sha256(good_zip.read_bytes()).hexdigest()
            ok_res = updater.perform_update(
                api_root,
                target_tag="v0.3.3",
                zip_path=good_zip,
                expected_sha256=real_sha,
                skip_pip=True,
            )
            self.assertTrue(ok_res["ok"])
            self.assertEqual(ok_res["archive_sha256"], real_sha)

    def test_directory_update_lock_blocks_concurrent_entry(self):
        with TemporaryDirectory() as tmp:
            api_root = Path(tmp) / "api"
            _make_fake_api_dir(api_root, version="0.3.1")
            with updater.directory_update_lock(api_root):
                with self.assertRaises(RuntimeError) as ctx:
                    with updater.directory_update_lock(api_root):
                        pass
                self.assertIn("已有更新锁", str(ctx.exception))

    def test_zipslip_archive_is_rejected(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bad_zip = tmp_path / "evil.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../escape.py", "evil")
            with self.assertRaises(RuntimeError):
                updater.extract_validated_source(bad_zip, tmp_path / "stage")

    def test_dirty_git_repo_blocks_auto_update_unless_forced(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            api_root = tmp_path / "api"
            _make_fake_api_dir(api_root, version="0.3.1")
            zip_path = tmp_path / "v0.3.2.zip"
            _make_release_zip(zip_path, {
                "cover_api/__init__.py": '__version__ = "0.3.2"\n',
                "cover_api/app.py": "# v0.3.2\n",
                "requirements.txt": "fastapi>=0.110\n",
            })
            with patch.object(updater, "check_git_dirty", return_value=(True, "M cover_api/app.py")):
                with self.assertRaises(RuntimeError) as ctx:
                    updater.perform_update(api_root, target_tag="v0.3.2", zip_path=zip_path, force=False)
                self.assertIn("未提交改动", str(ctx.exception))
                self.assertEqual(updater.detect_local_version(api_root), "0.3.1")

                res = updater.perform_update(api_root, target_tag="v0.3.2", zip_path=zip_path, force=True, skip_pip=True)
                self.assertTrue(res["ok"])
                self.assertEqual(updater.detect_local_version(api_root), "0.3.2")

    def test_maintenance_mode_checks_beyond_30_jobs_and_blocks_new_submissions(self):
        from fastapi.testclient import TestClient
        from cover_api import app as app_mod
        from cover_api.jobs import Job

        client = TestClient(app_mod.app)
        old_jobs = dict(app_mod.manager._jobs)
        old_active = app_mod.manager._active
        try:
            app_mod.manager.leave_maintenance()
            with app_mod.manager._lock:
                app_mod.manager._jobs.clear()
                # 第 1 个最早任务仍在运行，后面塞 35 个更新的已完成任务（超过 limit=30 窗口）
                early = Job("earlyrun0001", {"song": "old"})
                early.status = "running"
                early.created = 100.0
                app_mod.manager._jobs[early.id] = early
                for i in range(35):
                    j = Job(f"donejob{i:05d}", {"song": f"s{i}"})
                    j.status = "done"
                    j.created = 200.0 + i
                    app_mod.manager._jobs[j.id] = j

            # 进入维护态必须检查全量任务，即便早期活跃任务落在前 30 条之外也必须拒绝 409
            r_busy = client.post("/system/maintenance", json={"enabled": True, "reason": "upgrade"})
            self.assertEqual(r_busy.status_code, 409)

            with app_mod.manager._lock:
                app_mod.manager._jobs["earlyrun0001"].status = "done"

            # 全部空闲后进入维护态成功，支持同 token 幂等续租与租约自动过期
            r_ok = client.post("/system/maintenance", json={"enabled": True, "reason": "upgrade", "token": "tok-1", "ttl_seconds": 30.0})
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(r_ok.json()["token"], "tok-1")
            self.assertTrue(client.get("/health").json()["maintenance"])
            # 不同 token 拒绝抢锁/解锁，同 token 幂等续租通过
            self.assertEqual(client.post("/system/maintenance", json={"enabled": True, "token": "tok-other"}).status_code, 409)
            self.assertEqual(client.post("/system/maintenance", json={"enabled": False, "token": "tok-other"}).status_code, 409)
            self.assertEqual(client.post("/system/maintenance", json={"enabled": True, "token": "tok-1", "ttl_seconds": 30.0}).status_code, 200)

            # 维护态期间所有翻唱和工坊写入口一律 503
            r_cov = client.post("/cover", json={"song": "晴天"})
            self.assertEqual(r_cov.status_code, 503)
            r_sep = client.post("/studio/separate", json={"dataset": "demo", "source": "晴天"})
            self.assertEqual(r_sep.status_code, 503)
            r_clean = client.post("/studio/clean", json={"dataset": "demo"})
            self.assertEqual(r_clean.status_code, 503)

            # 模拟租约到期后自动解冻，绝不永久锁死队列
            with app_mod.manager._lock:
                app_mod.manager._maintenance_until = 1.0
            self.assertFalse(client.get("/health").json()["maintenance"])
        finally:
            app_mod.manager.leave_maintenance()
            with app_mod.manager._lock:
                app_mod.manager._jobs.clear()
                app_mod.manager._jobs.update(old_jobs)
                app_mod.manager._active = old_active

    def test_oneclick_script_update_rolls_back_and_returns_nonzero_when_startup_fails(self):
        import importlib.util

        script_path = Path(__file__).resolve().parents[2] / "scripts" / "oneclick_setup.py"
        spec = importlib.util.spec_from_file_location("test_oneclick_setup_mod", script_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with TemporaryDirectory() as tmp:
            api_root = Path(tmp) / "api"
            _make_fake_api_dir(api_root, version="0.3.1")
            # 在 config.json 中配置非默认端口 19777，验证脚本优先解析实际部署端口
            (api_root / "cover_api" / "config.json").unlink(missing_ok=True)
            (api_root / "config.json").write_text(json.dumps({"port": 19777}), encoding="utf-8")
            fake_svc_py = api_root / "runtime" / "service-venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            fake_svc_py.parent.mkdir(parents=True, exist_ok=True)
            fake_svc_py.write_text("# fake py\n", encoding="utf-8")

            zip_path = Path(tmp) / "v0.3.2.zip"
            _make_release_zip(zip_path, {
                "cover_api/__init__.py": '__version__ = "0.3.2"\n',
                "cover_api/app.py": "# new broken app\n",
                "assets/added_in_new.txt": "must-vanish\n",
                "requirements.txt": "fastapi>=0.110\n",
            })

            observed_ports: list[int] = []
            orig_perform = updater.perform_update

            def _fake_port_open(port: int) -> bool:
                observed_ports.append(port)
                return False

            def _fake_perform(root_arg: Path, **kw):
                return orig_perform(root_arg, target_tag="v0.3.2", zip_path=zip_path, skip_pip=True, acquire_lock=False)

            with (
                patch.object(mod, "ROOT", api_root),
                patch.object(mod, "RUNTIME", api_root / "runtime"),
                patch.object(mod, "SERVICE_VENV", api_root / "runtime" / "service-venv"),
                patch.object(mod, "SEP_VENV", api_root / "runtime" / "sep-venv"),
                patch.object(mod, "RVC_VENV", api_root / "runtime" / "rvc-venv"),
                patch.object(mod, "port_open", side_effect=_fake_port_open),
                patch.object(mod, "_start_and_verify_updated_api", return_value=(False, None, "新版服务进程异常退出（退出码 1）")),
                patch.object(updater, "perform_update", side_effect=_fake_perform),
                patch.object(sys, "argv", ["oneclick_setup.py", "--update", "--target-version", "v0.3.2"]),
            ):
                rc = mod.main()

            self.assertEqual(rc, 1)
            self.assertIn(19777, observed_ports)
            # 启动失败后脚本已自动回滚代码且清除新增非 .py 资源
            self.assertEqual(updater.detect_local_version(api_root), "0.3.1")
            self.assertFalse((api_root / "assets" / "added_in_new.txt").exists())
            self.assertTrue((api_root / "assets" / "old.txt").is_file())

    def test_restore_requirements_checks_exit_code_and_missing_venv_blocks_default_update(self):
        import importlib.util
        from types import SimpleNamespace

        with TemporaryDirectory() as tmp:
            api_root = Path(tmp) / "api"
            _make_fake_api_dir(api_root, version="0.3.1")
            bdir = updater.create_backup(api_root, "0.3.1")
            (bdir / "pip_freeze_before.txt").write_text("fastapi==0.110.0\n", encoding="utf-8")
            fake_py = api_root / "runtime" / "service-venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            fake_py.parent.mkdir(parents=True, exist_ok=True)
            fake_py.write_text("# py", encoding="utf-8")

            # pip install 恢复失败返回退出码 1 -> 必须返回 False，绝不误报恢复成功
            calls = [
                SimpleNamespace(returncode=0, stdout="fastapi==0.115.0\n", stderr=""),  # freeze
                SimpleNamespace(returncode=1, stdout="", stderr="wheel error"),          # install --no-deps 失败
            ]
            with patch.object(updater.subprocess, "run", side_effect=calls):
                self.assertFalse(updater.restore_service_requirements(api_root, bdir, service_python=fake_py))

        # 独立脚本无 service-venv/.venv 且未传 --install-only 时直接报错非 0 且不改写文件
        script_path = Path(__file__).resolve().parents[2] / "scripts" / "oneclick_setup.py"
        spec = importlib.util.spec_from_file_location("test_oneclick_no_venv", script_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with TemporaryDirectory() as tmp:
            api_root = Path(tmp) / "api"
            _make_fake_api_dir(api_root, version="0.3.1")
            with (
                patch.object(mod, "ROOT", api_root),
                patch.object(mod, "RUNTIME", api_root / "runtime"),
                patch.object(mod, "SERVICE_VENV", api_root / "runtime" / "service-venv"),
                patch.object(mod, "SEP_VENV", api_root / "runtime" / "sep-venv"),
                patch.object(mod, "RVC_VENV", api_root / "runtime" / "rvc-venv"),
                patch.object(updater, "perform_update") as mock_upd,
                patch.object(sys, "argv", ["oneclick_setup.py", "--update", "--target-version", "v0.3.2"]),
            ):
                rc = mod.main()
            self.assertEqual(rc, 1)
            mock_upd.assert_not_called()

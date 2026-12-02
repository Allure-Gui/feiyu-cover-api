from __future__ import annotations

import json
import os
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from cover_api import app as api_app
from cover_api import cleanup, library, pipeline, sources
from cover_api.jobs import Job, JobManager


class AutoBiliMixAndNeteaseVipPreviewTests(unittest.TestCase):
    def test_netease_vip_fee_marks_unplayable_and_backfills_duration_while_bili_mix_rises_top(self):
        gd_tracks = [
            {
                "id": "gd:netease:413812448",
                "gd_id": "413812448",
                "gd_source": "netease",
                "netease_id": "413812448",
                "title": "大鱼",
                "artist": "周深",
                "album": "大鱼",
                "duration": 0,
                "origin": "netease",
            },
            {
                "id": "gd:netease:999000111",
                "gd_id": "999000111",
                "gd_source": "netease",
                "netease_id": "999000111",
                "title": "大鱼 (数字专辑版)",
                "artist": "周深",
                "album": "深藏",
                "duration": 0,
                "origin": "netease",
            },
            {
                "id": "gd:netease:3361256119",
                "gd_id": "3361256119",
                "gd_source": "netease",
                "netease_id": "3361256119",
                "title": "大鱼 (短版)",
                "artist": "周深",
                "album": "大鱼",
                "duration": 0,
                "origin": "netease",
            },
        ]
        qq_tracks = [
            {
                "id": "qq:003aAYrm3GE0Ac",
                "songmid": "003aAYrm3GE0Ac",
                "title": "大鱼",
                "artist": "周深",
                "album": "大鱼",
                "duration": 313,
                "origin": "qq",
            }
        ]
        bili_raw = [
            # 应过滤：短片段 (<70s)
            {"id": "BV1short12345", "bvid": "BV1short12345", "title": "大鱼 周深 片段", "artist": "up1", "duration": 45, "origin": "bilibili"},
            # 应过滤：教程噪音
            {"id": "BV1teach12345", "bvid": "BV1teach12345", "title": "大鱼 钢琴教学 简谱", "artist": "up2", "duration": 260, "origin": "bilibili"},
            # 应保留：高质量完整版
            {"id": "BV1full012345", "bvid": "BV1full012345", "title": "【Hi-Res无损】周深《大鱼》MV 完整版", "artist": "音乐馆", "duration": 313, "origin": "bilibili"},
        ]
        netease_direct = [
            {"id": "netease:413812448", "netease_id": "413812448", "title": "大鱼", "artist": "周深", "duration": 313, "netease_fee": 1, "origin": "netease"},
            {"id": "netease:999000111", "netease_id": "999000111", "title": "大鱼 (数字专辑版)", "artist": "周深", "duration": 317, "netease_fee": 4, "origin": "netease"},
            {"id": "netease:3361256119", "netease_id": "3361256119", "title": "大鱼 (短版)", "artist": "周深", "duration": 59, "netease_fee": 0, "origin": "netease"},
        ]
        cfg = {"source": {"bili_enabled": True, "bili_preview_mix": True, "qq_cookie": "uin=1; qm_keyst=k"}, "limits": {"max_song_seconds": 420}}

        with (
            patch.object(sources, "_search_qq", return_value=qq_tracks),
            patch.object(sources, "_search_gd", return_value=gd_tracks),
            patch.object(sources, "_search_txqq", return_value=[]),
            patch.object(sources, "_search_bilibili", return_value=bili_raw),
            patch.object(sources, "_qq_batch_playable", return_value=set()),
            patch.object(sources, "_search_netease_direct", return_value=netease_direct),
        ):
            items = sources.search_preview(cfg, "大鱼", limit=8, source_hint="auto")

        self.assertGreaterEqual(len(items), 4)
        # B 站完整版应排在首位（唯一可直取完整版），短片段和教程均被过滤
        self.assertEqual(items[0]["id"], "BV1full012345")
        self.assertTrue(items[0]["playable"])
        self.assertEqual(items[0]["playable_hint"], "完整版")
        self.assertNotIn("BV1short12345", [x["id"] for x in items])
        self.assertNotIn("BV1teach12345", [x["id"] for x in items])

        by_id = {x["id"]: x for x in items}
        self.assertFalse(by_id["gd:netease:413812448"]["playable"])
        self.assertEqual(by_id["gd:netease:413812448"]["duration"], 313)
        self.assertIn("60s试听", by_id["gd:netease:413812448"]["playable_hint"])
        self.assertFalse(by_id["gd:netease:999000111"]["playable"])
        self.assertEqual(by_id["gd:netease:999000111"]["duration"], 317)
        self.assertIn("数字专辑", by_id["gd:netease:999000111"]["playable_hint"])
        self.assertFalse(by_id["gd:netease:3361256119"]["playable"])
        self.assertEqual(by_id["gd:netease:3361256119"]["duration"], 59)
        self.assertIn("短片段", by_id["gd:netease:3361256119"]["playable_hint"])
        self.assertFalse(by_id["qq:003aAYrm3GE0Ac"]["playable"])

    def test_free_netease_stays_playable(self):
        gd_tracks = [
            {
                "id": "gd:netease:12345678",
                "gd_id": "12345678",
                "gd_source": "netease",
                "netease_id": "12345678",
                "title": "小星星",
                "artist": "独立歌手",
                "duration": 0,
                "origin": "netease",
            }
        ]
        netease_direct = [
            {"id": "netease:12345678", "netease_id": "12345678", "title": "小星星", "artist": "独立歌手", "duration": 210, "netease_fee": 0, "origin": "netease"},
        ]
        cfg = {"source": {"bili_enabled": False}}
        with (
            patch.object(sources, "_search_qq", return_value=[]),
            patch.object(sources, "_search_gd", return_value=gd_tracks),
            patch.object(sources, "_search_txqq", return_value=[]),
            patch.object(sources, "_search_netease_direct", return_value=netease_direct),
        ):
            items = sources.search_preview(cfg, "小星星", limit=8)
        self.assertEqual(len(items), 1)
        self.assertTrue(items[0]["playable"])
        self.assertEqual(items[0]["duration"], 210)
        self.assertEqual(items[0]["playable_hint"], "")

    def test_netease_embedded_st_pl_flags_mark_unplayable_without_online_lookup_and_lookup_failure_degrades(self):
        # 1) 候选自身已携带 duration + fee=0 + st=-1 / pl=0 时，无需补查即可直接标灰
        embedded_tracks = [
            {
                "id": "netease:11111111",
                "netease_id": "11111111",
                "title": "无版权歌",
                "artist": "歌手A",
                "duration": 200,
                "netease_fee": 0,
                "netease_st": -1,
                "netease_pl": 0,
                "origin": "netease",
            },
            {
                "id": "netease:22222222",
                "netease_id": "22222222",
                "title": "不可直取歌",
                "artist": "歌手B",
                "duration": 210,
                "netease_fee": 0,
                "netease_st": 0,
                "netease_pl": 0,
                "origin": "netease",
            },
        ]
        cfg = {"source": {"bili_enabled": False}}
        with (
            patch.object(sources, "search", return_value=embedded_tracks),
            patch.object(sources, "_search_netease_direct") as direct_mock,
        ):
            items = sources.search_preview(cfg, "测试", limit=8)
        direct_mock.assert_not_called()
        by_id = {x["id"]: x for x in items}
        self.assertFalse(by_id["netease:11111111"]["playable"])
        self.assertIn("版权", by_id["netease:11111111"]["playable_hint"])
        self.assertFalse(by_id["netease:22222222"]["playable"])
        self.assertIn("不可直取", by_id["netease:22222222"]["playable_hint"])

        # 2) 在线补查返回空列表（失败/未命中）时静默降级不误杀
        unknown_tracks = [
            {
                "id": "gd:netease:33333333",
                "gd_id": "33333333",
                "gd_source": "netease",
                "netease_id": "33333333",
                "title": "冷门曲目",
                "artist": "独立人",
                "duration": 0,
                "origin": "netease",
            }
        ]
        with (
            patch.object(sources, "search", return_value=unknown_tracks),
            patch.object(sources, "_search_netease_direct", return_value=[]),
        ):
            res = sources.search_preview(cfg, "冷门曲目", limit=8)
        self.assertEqual(len(res), 1)
        self.assertTrue(res[0]["playable"])


class PinnedLibraryAndCleanupTests(unittest.TestCase):
    def _create_ready_sep(self, root: Path, key: str, payload: bytes = b"wavdata") -> Path:
        sep_dir = root / "cache" / "sep" / key
        v = root / f"{key[:8]}_v.wav"
        i = root / f"{key[:8]}_i.wav"
        v.write_bytes(payload)
        i.write_bytes(payload)
        pipeline._publish_sep_cache(sep_dir, v, i)
        v.unlink(missing_ok=True)
        i.unlink(missing_ok=True)
        return sep_dir

    def test_pinned_sep_cache_survives_age_size_and_force_clean(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            keep_key = "a" * 64
            drop_key = "b" * 64
            keep_dir = self._create_ready_sep(root, keep_key, payload=b"K" * 1024 * 64)
            drop_dir = self._create_ready_sep(root, drop_key, payload=b"D" * 1024 * 64)

            # 模拟全部缓存已过期 30 天
            old_ts = time.time() - 30 * 86400
            for p in (root / "cache").rglob("*"):
                if p.is_file():
                    os.utime(p, (old_ts, old_ts))

            # 支持用 12 位前缀固定
            entry = library.pin(
                root, keep_key[:12],
                title="大鱼", artist="周深", origin="bilibili", origin_label="B站",
                duration=313, job_id="job000000001",
            )
            self.assertEqual(entry["sep_key"], keep_key)
            self.assertTrue(library.is_pinned(root, sep_key=keep_key))
            self.assertTrue(library.is_pinned(root, job_id="job000000001"))

            # 1) 按天数与容量清理：保留常唱曲库，清掉未固定条目
            res = cleanup.clean(root, {"enabled": True, "max_age_days": 7, "max_size_mb": 1, "keep_jobs": 10})
            self.assertGreaterEqual(res["pinned_preserved"], 1)
            self.assertTrue(pipeline._sep_cache_ready(keep_dir))
            self.assertFalse(pipeline._sep_cache_ready(drop_dir))

            # 2) 强制清空缓存：仍默认保留常唱曲库
            res_force = cleanup.clean_all(root)
            self.assertEqual(res_force["pinned_preserved"], 1)
            self.assertTrue(pipeline._sep_cache_ready(keep_dir))

            # 3) 取消固定后，再次强制清空即可回收
            removed, matched = library.unpin(root, "job000000001")
            self.assertTrue(removed)
            self.assertEqual(matched, keep_key)
            cleanup.clean_all(root)
            self.assertFalse(pipeline._sep_cache_ready(keep_dir))

    def test_library_http_endpoints_and_jobs_pin_flags(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sep_key = "c" * 64
            self._create_ready_sep(root, sep_key, payload=b"X" * 4096)

            cfg = {
                "api_key": "",
                "data_dir": str(root),
                "limits": {"max_queue": 4, "max_song_seconds": 420},
                "cleanup": {"enabled": True, "max_age_days": 14, "max_size_mb": 4096, "keep_jobs": 30},
            }
            mgr = JobManager(cfg, lambda j, m: None)
            job = Job("112233445566", {"song": "大鱼"})
            job.status = "done"
            job.meta = {
                "title": "大鱼",
                "artist": "周深",
                "origin": "bilibili",
                "origin_label": "B站",
                "duration": 313,
                "separation_cache_key": sep_key,
                "separation_cache_id": sep_key[:12],
            }
            mgr._jobs[job.id] = job

            with patch.object(api_app, "CFG", cfg), patch.object(api_app, "manager", mgr):
                client = TestClient(api_app.app)
                r0 = client.get("/jobs")
                self.assertEqual(r0.status_code, 200)
                j0 = r0.json()["jobs"][0]
                self.assertFalse(j0["pinned"])
                self.assertTrue(j0["can_pin"])

                r_pin = client.post("/library/pin", json={"job_id": job.id})
                self.assertEqual(r_pin.status_code, 200)
                self.assertTrue(r_pin.json()["ok"])
                self.assertEqual(r_pin.json()["item"]["sep_key"], sep_key)

                r_list = client.get("/library/pinned")
                self.assertEqual(r_list.status_code, 200)
                self.assertEqual(r_list.json()["count"], 1)

                r_stats = client.get("/cache/stats")
                self.assertEqual(r_stats.status_code, 200)
                self.assertEqual(r_stats.json()["pinned_count"], 1)

                r1 = client.get("/jobs")
                self.assertTrue(r1.json()["jobs"][0]["pinned"])

                r_del = client.delete(f"/library/pin/{job.id}")
                self.assertEqual(r_del.status_code, 200)
                self.assertTrue(r_del.json()["removed"])
                self.assertEqual(client.get("/library/pinned").json()["count"], 0)

                # 不完整的分离缓存目录：/jobs 必须返回 can_pin=False，与 /library/pin 409 严格一致
                broken_key = "d" * 64
                (root / "cache" / "sep" / broken_key).mkdir(parents=True, exist_ok=True)
                bad_job = Job("665544332211", {"song": "残缺"})
                bad_job.status = "done"
                bad_job.meta = {"title": "残缺", "separation_cache_key": broken_key, "separation_cache_id": broken_key[:12]}
                mgr._jobs[bad_job.id] = bad_job
                jobs_by_id = {x["id"]: x for x in client.get("/jobs").json()["jobs"]}
                self.assertFalse(jobs_by_id[bad_job.id]["can_pin"])
                self.assertEqual(client.post("/library/pin", json={"job_id": bad_job.id}).status_code, 409)


if __name__ == "__main__":
    unittest.main()

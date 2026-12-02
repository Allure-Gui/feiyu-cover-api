import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from cover_api import sources


class SourceCacheIdentityTests(unittest.TestCase):
    def test_provider_identity_not_display_title_or_temporary_url(self):
        track_a = {"title": "同名歌", "songmid": "track-a"}
        track_b = {"title": "同名歌", "songmid": "track-b"}
        identity_a = sources._cache_source_identity(track_a, "qq", "https://cdn/a?token=one")
        identity_a_again = sources._cache_source_identity(track_a, "qq", "https://cdn/a?token=two")
        identity_b = sources._cache_source_identity(track_b, "qq", "https://cdn/b?token=one")
        self.assertEqual(identity_a, identity_a_again)
        self.assertNotEqual(identity_a, identity_b)
        self.assertNotEqual(
            sources._cache_source_identity(
                {"title": "同名歌", "origin": "kugou", "provider_id": "stable-track-a"},
                "kugou", "https://cdn/a?token=rotating",
            ),
            sources._cache_source_identity(
                {"title": "同名歌", "origin": "kugou", "provider_id": "stable-track-b"},
                "kugou", "https://cdn/a?token=rotating",
            ),
        )

    def test_explicit_provider_id_wins_over_merged_native_ids(self):
        identity_a = sources._cache_source_identity(
            {"origin": "qq", "provider_id": "selected-provider-id", "songmid": "merged-a"},
            "qq", "https://cdn/shared.mp3?token=a",
        )
        identity_b = sources._cache_source_identity(
            {"origin": "qq", "provider_id": "selected-provider-id", "songmid": "merged-b"},
            "qq", "https://cdn/shared.mp3?token=b",
        )
        identity_other = sources._cache_source_identity(
            {"origin": "qq", "provider_id": "other-provider-id", "songmid": "merged-a"},
            "qq", "https://cdn/shared.mp3?token=a",
        )
        self.assertEqual(identity_a, identity_b)
        self.assertNotEqual(identity_a, identity_other)

    def test_exact_candidate_with_merged_bvid_stays_on_selected_qq_source(self):
        track = {
            "origin": "qq", "songmid": "selected-qq-id", "bvid": "BV1234567890",
            "url": "https://other-provider/audio.mp3",
        }
        with TemporaryDirectory() as tmp:
            downloaded = Path(tmp) / "qq.mp3"
            downloaded.write_bytes(b"audio")
            with patch.object(sources, "_qq_audio_url", return_value="https://qq/selected.mp3"), \
                    patch.object(sources, "download", return_value=downloaded) as download, \
                    patch.object(sources, "_probe_audio_duration", return_value=120), \
                    patch.object(sources, "_bili_audio_urls") as bili_urls:
                path, info = sources._try_download_candidate(
                    track, {"source": {}}, Path(tmp), exact=True,
                )
        self.assertEqual(path, downloaded)
        self.assertEqual(info["origin"], "qq")
        download.assert_called_once()
        self.assertEqual(download.call_args.args[0], "https://qq/selected.mp3")
        bili_urls.assert_not_called()

    def test_exact_bilibili_candidate_keeps_bilibili_audio_route(self):
        track = {"origin": "bilibili", "bvid": "BV1234567890"}
        with TemporaryDirectory() as tmp:
            downloaded = Path(tmp) / "bilibili.m4a"
            downloaded.write_bytes(b"x" * 400_000)
            with patch.object(sources, "_bili_audio_urls", return_value=["https://bili/audio.m4a"]) as bili_urls, \
                    patch.object(sources, "download", return_value=downloaded) as download, \
                    patch.object(sources, "best_url") as best_url:
                path, info = sources._try_download_candidate(
                    track, {"source": {}}, Path(tmp), exact=True,
                )
        self.assertEqual(path, downloaded)
        self.assertEqual(info["origin"], "bilibili")
        bili_urls.assert_called_once_with({"source": {}}, "BV1234567890")
        download.assert_called_once_with("https://bili/audio.m4a", Path(tmp) / "input", {"source": {}})
        best_url.assert_not_called()

    def test_exact_candidate_uses_its_selected_provider_not_merged_ids(self):
        track = {
            "origin": "qq", "songmid": "selected-qq-id", "gd_id": "merged-other-id",
            "gd_source": "netease", "url": "https://other-provider/audio.mp3",
        }
        with patch.object(sources, "_qq_audio_url", return_value="https://qq/selected.mp3") as qq_url, \
                patch.object(sources, "_gd_url_by_id") as gd_url:
            self.assertEqual(
                sources.best_url({"source": {}}, track, exact=True),
                ("https://qq/selected.mp3", "qq", False),
            )
        qq_url.assert_called_once_with({"source": {}}, "selected-qq-id")
        gd_url.assert_not_called()

    def test_exact_txqq_candidate_ignores_merged_foreign_ids(self):
        track = {
            "origin": "netease", "provider_id": "txqq:netease:chosen-id",
            "txqq_type": "netease", "netease_id": "chosen-id", "gd_id": "merged-other-id",
            "gd_source": "netease", "url": "https://txqq/chosen.mp3",
        }
        with patch.object(sources, "_gd_url_by_id") as gd_url:
            self.assertEqual(
                sources.best_url({"source": {}}, track, exact=True),
                ("https://txqq/chosen.mp3", "netease", False),
            )
        gd_url.assert_not_called()

    def test_preview_keeps_same_title_and_artist_versions_separate(self):
        common = {"title": "雨爱", "artist": "杨丞琳"}
        qq = {**common, "origin": "qq", "id": "qq:release", "songmid": "release"}
        live = {**common, "origin": "qq", "id": "qq:live", "songmid": "live", "album": "现场"}
        gd = {**common, "origin": "netease", "id": "gd:netease:23", "gd_id": "23", "gd_source": "netease"}
        txqq = {**common, "origin": "kugou", "id": "txqq:kugou:25", "url": "https://txqq/25.mp3"}
        cfg = {"source": {"bili_enabled": False}}
        with patch.object(sources, "_search_qq", return_value=[qq, live, qq]), \
                patch.object(sources, "_search_gd", return_value=[gd]), \
                patch.object(sources, "_search_txqq", return_value=[txqq]):
            selected = sources.search_preview(cfg, "雨爱 杨丞琳")
            automatic = sources.search(cfg, "雨爱 杨丞琳")
        tracks = {track["provider_id"]: track for track in selected}
        self.assertEqual(set(tracks), {"qq:release", "qq:live", "gd:netease:23", "txqq:kugou:25"})
        self.assertEqual(len(selected), len(tracks))
        self.assertEqual(tracks["qq:live"]["album"], "现场")
        self.assertEqual(tracks["qq:release"]["gd_id"], "")
        self.assertEqual(tracks["qq:release"]["url"], "")
        self.assertEqual(tracks["gd:netease:23"]["songmid"], "")
        self.assertEqual(len(automatic), 1)

    def test_legacy_qq_does_not_use_an_unverified_url_after_native_lookup_fails(self):
        track = {"origin": "qq", "id": "0", "songmid": "selected", "url": "https://other/version.mp3"}
        with patch.object(sources, "_qq_audio_url", return_value="") as qq_url:
            self.assertEqual(sources.best_url({}, track, exact=True), ("", "", False))
        qq_url.assert_called_once_with({}, "selected")

    def test_same_netease_id_can_use_meting_without_switching_recording(self):
        track = {"origin": "netease", "provider_id": "gd:netease:chosen", "netease_id": "other"}
        with patch.object(sources, "_gd_url_by_id", return_value="") as gd_url, \
                patch.object(sources, "_meting_audio_url", return_value="same-recording") as meting:
            self.assertEqual(sources.best_url({}, track, exact=True), ("same-recording", "meting", False))
        gd_url.assert_called_once_with({}, "netease", "chosen")
        meting.assert_called_once_with("chosen")

    def test_qq_full_recording_uses_the_same_version_id_as_preview(self):
        track = {"origin": "qq", "provider_id": "qq:chosen", "songmid": "merged-other"}
        cfg = {"source": {"qq_exact_recording": True}}
        with TemporaryDirectory() as tmp, \
                patch.object(sources, "_qq_cookie", return_value="cookie"), \
                patch.object(sources.qq_recording, "lookup", return_value=({}, [])) as lookup, \
                patch.object(sources, "_qq_audio_url", return_value="preview") as preview_url:
            with self.assertRaisesRegex(sources.SourceError, "无可用完整版"):
                sources.resolve({"selected_track": track}, cfg, Path(tmp))
            self.assertEqual(sources.best_url(cfg, track, exact=True), ("preview", "qq", False))
        self.assertEqual(lookup.call_args.args[-1], "chosen")
        preview_url.assert_called_once_with(cfg, "chosen")

    def test_selected_candidate_failure_does_not_fall_back_to_title_search(self):
        selected = {"title": "同名歌", "origin": "netease", "netease_id": "selected-id"}
        with TemporaryDirectory() as tmp, \
                patch.object(sources, "_try_download_candidate", return_value=None) as download, \
                patch.object(sources, "search") as search:
            with self.assertRaisesRegex(sources.SourceError, "所选音源"):
                sources.resolve({"song": "同名歌", "selected_track": selected},
                                {"source": {"qq_exact_recording": False}}, Path(tmp))
        download.assert_called_once()
        self.assertTrue(download.call_args.kwargs.get("exact"))
        search.assert_not_called()


if __name__ == "__main__":
    unittest.main()

"""Offline WebUI upload regressions. Exercise plugin methods without loading the MaiBot SDK."""
import ast
import asyncio
import base64
import json
import re
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / 'maibot-plugin-feiyu-cover'


def plugin_type():
    tree = ast.parse((PLUGIN / 'plugin.py').read_text(encoding='utf-8-sig'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FeiyuCoverPlugin')
    names = {'_expire_source_later', '_drop_source_upload', '_forward_source', 'jingge_source_upload', 'jingge_preview'}
    cls.body = [n for n in cls.body if getattr(n, 'name', '') in names]
    cls.bases = []
    for fn in cls.body:
        fn.decorator_list = []
    tree.body = [cls]
    env = dict(globals())
    exec(compile(tree, 'plugin.py', 'exec'), env)
    return env[cls.name]


@unittest.skipUnless((PLUGIN / 'plugin.py').is_file(), 'requires sibling plugin repository')
class UploadBridge(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.plugin = plugin_type()()
        self.plugin._source_uploads = {}
        self.rpc = self.plugin.jingge_source_upload

    def tearDown(self):
        for token in list(self.plugin._source_uploads):
            self.plugin._drop_source_upload(token)

    async def test_slow_post_streams_bytes_and_finish_is_idempotent(self):
        gate = asyncio.Event()
        raw = bytes(range(256)) * 961
        result_id = 'a' * 32

        async def post(path, *, content, headers, timeout, follow_redirects):
            self.assertEqual(path, '/sources/uploads')
            self.assertFalse(follow_redirects)
            self.assertEqual(headers, {'X-Audio-Extension': 'wav', 'Content-Type': 'application/octet-stream', 'Content-Length': str(len(raw))})
            self.assertEqual(b''.join([part async for part in content]), raw)
            await gate.wait()
            return SimpleNamespace(is_success=True, json=lambda: {'upload_id': result_id})

        client = SimpleNamespace(post=AsyncMock(side_effect=post))
        self.plugin._client = lambda: client
        token = (await self.rpc('start', name='recording.WAV', size=len(raw)))['token']
        length = 240 * 1024
        for index, pos in enumerate(range(0, len(raw), length)):
            chunk = base64.b64encode(raw[pos:pos + length]).decode()
            self.assertTrue((await self.rpc('chunk', token, index=index, data=chunk))['ok'])
        self.assertEqual((await self.rpc('finish', token))['status'], 'uploading')
        self.assertEqual((await self.rpc('finish', token))['status'], 'uploading')
        gate.set()
        await self.plugin._source_uploads[token]['task']
        self.assertEqual((await self.rpc('status', token))['upload_id'], result_id)
        self.assertFalse(self.plugin._source_uploads[token]['chunks'])
        client.post.assert_awaited_once()

    async def test_bad_chunks_and_cancellation_release_state(self):
        self.assertFalse((await self.rpc('start', name='file.wav', size=33554433))['ok'])
        self.assertFalse((await self.rpc('start', name='file.exe', size=1))['ok'])
        for op, kwargs in [('chunk', dict(index=1, data='YQ==')), ('chunk', dict(index=0, data='!!!!')), ('finish', {}), ('cancel', {})]:
            token = (await self.rpc('start', name='one.mp3', size=1))['token']
            result = await self.rpc(op, token, **kwargs)
            self.assertEqual(result['ok'], op == 'cancel')
            self.assertFalse((await self.rpc('status', token))['ok'])

    async def test_negotiated_chunks_failure_and_expiry(self):
        started = await self.rpc('start', name='audio.opus', size=24577)
        length = started['chunk_size']
        self.assertEqual(length, 24576)
        token = started['token']
        for index, block in enumerate([bytes(length), b'z']):
            self.assertTrue((await self.rpc('chunk', token, index=index, data=base64.b64encode(block).decode()))['ok'])
        post = AsyncMock(return_value=SimpleNamespace(is_success=False, status_code=422))
        self.plugin._client = lambda: SimpleNamespace(post=post)
        self.assertEqual((await self.rpc('finish', token))['status'], 'failed')
        self.assertEqual(self.plugin._source_uploads[token]['chunks'], [])
        loop = asyncio.get_running_loop()
        # Fire the actual expiry callback on the next loop iteration.
        with unittest.mock.patch.object(loop, 'call_later', lambda delay, callback, *args: loop.call_soon(callback, *args)):
            token = (await self.rpc('start', name='abandoned.wav', size=1))['token']
            await asyncio.sleep(0)
        self.assertNotIn(token, self.plugin._source_uploads)

    async def test_preview_upload_ignores_stale_search_selection(self):
        plugin = self.plugin
        plugin._parse_payload = json.loads
        plugin._health_ok = AsyncMock(return_value=True)
        plugin._load_voice = dict
        plugin._save_voice = lambda voice, persist: voice
        plugin._voice_body = dict
        post = AsyncMock(return_value=SimpleNamespace(raise_for_status=lambda: None, json=lambda: {'id': 'job'}))
        plugin._client = lambda: SimpleNamespace(post=post)
        upload_id = '1' * 32
        result = await plugin.jingge_preview(json.dumps({'upload_id': upload_id, 'bvid': 'BV', 'song': 'stale', 'selected_track': {'title': 'stale'}, 'source_hint': 'qq'}))
        self.assertEqual(result['job_id'], 'job')
        self.assertEqual(post.await_args.kwargs['json'], {'upload_id': upload_id, 'voice': {}, 'requester': 'playground', 'preview_seconds': 0})


if __name__ == '__main__':
    unittest.main()

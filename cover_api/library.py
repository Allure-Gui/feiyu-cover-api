"""常唱曲库（永久分离缓存索引）：把高频或本地曲目的纯净人声/伴奏分离缓存锁定免清理。

存储位置：<data_dir>/pinned_library.json（位于 cache/ 之外，不被缓存扫描或容量清理触及）。
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("cover.library")

_LOCK = threading.RLock()
_HEX_RE = re.compile(r"^[0-9a-f]{12,64}$")
LIBRARY_FILENAME = "pinned_library.json"


def _store_path(root: Path) -> Path:
    return Path(root).expanduser() / LIBRARY_FILENAME


def _dir_size(path: Path) -> int:
    if not path.is_dir():
        return 0
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def _sep_ready(sep_dir: Path) -> bool:
    """检查分离缓存目录是否具备完整可用产物（对齐 pipeline ready.json v2 规范）。"""
    if not sep_dir.is_dir():
        return False
    marker = sep_dir / "ready.json"
    if not marker.is_file():
        return False
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != 2:
            return False
        v_rel = str(data.get("vocals") or "")
        i_rel = str(data.get("no_vocals") or "")
        v_bytes = int(data.get("vocals_bytes") or 0)
        i_bytes = int(data.get("inst_bytes") or 0)
        if not v_rel or not i_rel or v_bytes <= 0 or i_bytes <= 0:
            return False
        base = sep_dir.resolve()
        v_path = (sep_dir / v_rel).resolve()
        i_path = (sep_dir / i_rel).resolve()
        if base not in v_path.parents or base not in i_path.parents:
            return False
        return (
            v_path.is_file()
            and i_path.is_file()
            and v_path.stat().st_size == v_bytes
            and i_path.stat().st_size == i_bytes
        )
    except (OSError, ValueError, TypeError):
        return False


def _load_unlocked(root: Path) -> dict[str, dict[str, Any]]:
    path = _store_path(root)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = raw.get("items") if isinstance(raw, dict) else None
        if not isinstance(items, dict):
            return {}
        out: dict[str, dict[str, Any]] = {}
        for k, v in items.items():
            key = str(k or "").strip().lower()
            if _HEX_RE.fullmatch(key) and isinstance(v, dict):
                row = dict(v)
                row["sep_key"] = key
                out[key] = row
        return out
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("读取常唱曲库索引失败，按空表降级: %s", exc)
        return {}


def _save_unlocked(root: Path, items: dict[str, dict[str, Any]]) -> None:
    path = _store_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    payload = {"version": 1, "items": items}
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()


def resolve_sep_key(root: Path, key_or_prefix: str, *, _dir_names: list[str] | None = None) -> str:
    """将完整 sep_key 或 12 位前缀解析为 cache/sep/ 下真实存在的完整目录名。"""
    token = str(key_or_prefix or "").strip().lower()
    if not _HEX_RE.fullmatch(token):
        return ""
    sep_root = Path(root).expanduser() / "cache" / "sep"
    if _dir_names is None:
        if not sep_root.is_dir():
            return ""
        exact = sep_root / token
        if exact.is_dir():
            return token
        matches = [
            p.name for p in sep_root.iterdir()
            if p.is_dir() and p.name.lower().startswith(token) and _HEX_RE.fullmatch(p.name.lower())
        ]
    else:
        if token in _dir_names:
            return token
        matches = [name for name in _dir_names if name.startswith(token)]
    if len(matches) == 1:
        return matches[0].lower()
    return ""


def is_sep_pinnable(root: Path, key_or_prefix: str, *, _dir_names: list[str] | None = None) -> bool:
    """判断指定分离缓存键是否满足 pin() 的完整就绪条件（与 /library/pin 严格一致）。"""
    resolved = resolve_sep_key(root, key_or_prefix, _dir_names=_dir_names)
    if not resolved:
        return False
    return _sep_ready(Path(root).expanduser() / "cache" / "sep" / resolved)


def pinned_tokens(root: Path) -> set[str]:
    """返回所有已固定常唱曲目的完整 sep_key 集合（供 cleanup 豁免保护）。"""
    with _LOCK:
        return set(_load_unlocked(root).keys())


def is_pinned(root: Path, sep_key: str = "", job_id: str = "") -> bool:
    key = str(sep_key or "").strip().lower()
    jid = str(job_id or "").strip()
    with _LOCK:
        items = _load_unlocked(root)
        if key:
            if key in items:
                return True
            if _HEX_RE.fullmatch(key) and any(k.startswith(key) for k in items):
                return True
        if jid:
            return any(str(v.get("job_id") or "") == jid for v in items.values())
        return False


def pin(
    root: Path,
    sep_key: str,
    *,
    title: str = "",
    artist: str = "",
    origin: str = "",
    origin_label: str = "",
    duration: float | int = 0,
    job_id: str = "",
) -> dict[str, Any]:
    """把指定分离缓存固定到常唱曲库；要求对应分离缓存目录存在且完整。"""
    resolved = resolve_sep_key(root, sep_key)
    if not resolved:
        raise ValueError("该曲目的分离缓存已不存在或无效，重新整曲翻唱一次后即可固定到常唱曲库")
    sep_dir = Path(root).expanduser() / "cache" / "sep" / resolved
    if not _sep_ready(sep_dir):
        raise ValueError("该曲目的分离缓存不完整，暂无法固定到常唱曲库")
    entry = {
        "sep_key": resolved,
        "sep_id": resolved[:12],
        "title": str(title or "").strip() or "未命名歌曲",
        "artist": str(artist or "").strip(),
        "origin": str(origin or "").strip(),
        "origin_label": str(origin_label or origin or "").strip(),
        "duration": round(float(duration or 0), 1),
        "job_id": str(job_id or "").strip(),
        "pinned_at": round(time.time(), 1),
    }
    with _LOCK:
        items = _load_unlocked(root)
        items[resolved] = entry
        _save_unlocked(root, items)
    return {**entry, "sep_exists": True, "size_mb": round(_dir_size(sep_dir) / 1024 / 1024, 1)}


def unpin(root: Path, target: str) -> tuple[bool, str]:
    """按完整 sep_key、12 位前缀或 job_id 取消常唱曲库锁定。"""
    tok = str(target or "").strip()
    if not tok:
        return False, ""
    tok_low = tok.lower()
    with _LOCK:
        items = _load_unlocked(root)
        matched_key = ""
        if tok_low in items:
            matched_key = tok_low
        else:
            for k, v in items.items():
                if str(v.get("job_id") or "") == tok:
                    matched_key = k
                    break
            if not matched_key and _HEX_RE.fullmatch(tok_low):
                prefix_hits = [k for k in items if k.startswith(tok_low)]
                if len(prefix_hits) == 1:
                    matched_key = prefix_hits[0]
        if not matched_key:
            return False, ""
        items.pop(matched_key, None)
        _save_unlocked(root, items)
        return True, matched_key


def list_pinned(root: Path) -> list[dict[str, Any]]:
    sep_root = Path(root).expanduser() / "cache" / "sep"
    with _LOCK:
        items = list(_load_unlocked(root).values())
    rows: list[dict[str, Any]] = []
    for item in items:
        sep_dir = sep_root / item["sep_key"]
        exists = _sep_ready(sep_dir)
        rows.append({
            **item,
            "sep_id": item["sep_key"][:12],
            "sep_exists": exists,
            "size_mb": round(_dir_size(sep_dir) / 1024 / 1024, 1) if exists else 0.0,
        })
    rows.sort(key=lambda x: float(x.get("pinned_at") or 0), reverse=True)
    return rows


def summary(root: Path) -> dict[str, Any]:
    rows = list_pinned(root)
    active = [r for r in rows if r["sep_exists"]]
    return {
        "count": len(active),
        "total_records": len(rows),
        "total_mb": round(sum(float(r.get("size_mb") or 0) for r in active), 1),
        "keys": {r["sep_key"] for r in rows},
        "job_ids": {str(r.get("job_id") or "") for r in rows if r.get("job_id")},
    }

"""Karaoke 误拆主唱救回工具（纯 NumPy + soundfile，无 GPU 占用）。

借鉴 dsh-singinglab `rescue_lead` 的短时电平对比思想并做事务化与时间轴加固：
1. 各轨严格保留各自原始采样长度与时间轴（对比仅在共同前缀区间进行，绝不截短任一轨道）。
2. 双轨事务切换：优先写入独立输出路径（lead_out_path / back_out_path），两轨全部写入校验后
   才由调用方统一切换；若原地修改，则先暂存两份临时文件并备份第一轨，第二轨失败时回滚第一轨，
   杜绝「新主唱 + 旧和声」半写分裂。
3. 50 ms 线性淡入淡出（重叠区取最大值防咔嗒声）、自动声道对齐、采样率校验与静音保护。
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any


def _match_channels(src: Any, target_ndim: int, target_channels: int, np: Any) -> Any:
    """将源音频对齐到目标声道数，避免单双声道混写报错。"""
    if target_ndim == 1:
        if src.ndim == 2:
            return np.mean(src, axis=1, dtype=np.float32)
        return src
    if src.ndim == 1:
        return np.repeat(src[:, None], target_channels, axis=1)
    if src.shape[1] == target_channels:
        return src
    if src.shape[1] == 1:
        return np.repeat(src, target_channels, axis=1)
    mono = np.mean(src, axis=1, keepdims=True, dtype=np.float32)
    return np.repeat(mono, target_channels, axis=1)


def _write_pair_transactional(
    lead_dst: Path,
    lead_data: Any,
    lead_subtype: str | None,
    back_dst: Path | None,
    back_data: Any | None,
    back_subtype: str | None,
    sr: int,
    sf: Any,
) -> None:
    """事务化双轨落盘：先写齐全部临时文件，再提交；若第二轨提交失败，回滚第一轨。"""
    token = uuid.uuid4().hex
    tmp_lead = lead_dst.with_name(f".{lead_dst.stem}.{token}.tmp{lead_dst.suffix}")
    tmp_back = (
        back_dst.with_name(f".{back_dst.stem}.{token}.tmp{back_dst.suffix}")
        if (back_dst is not None and back_data is not None)
        else None
    )
    backup_lead: Path | None = None
    lead_committed = False
    preserve_backup = False
    try:
        sf.write(str(tmp_lead), lead_data, sr, format="WAV", subtype=lead_subtype or "PCM_16")
        if tmp_lead.stat().st_size <= 44:
            raise OSError("救回主唱输出文件无效")
        if tmp_back is not None and back_dst is not None and back_data is not None:
            sf.write(str(tmp_back), back_data, sr, format="WAV", subtype=back_subtype or "PCM_16")
            if tmp_back.stat().st_size <= 44:
                raise OSError("救回和声输出文件无效")

        # 若为原地覆写且存在第二轨，提前备份原主唱以便第二轨替换失败时完整回滚
        if tmp_back is not None and lead_dst.is_file():
            backup_lead = lead_dst.with_name(f".{lead_dst.stem}.{token}.bak{lead_dst.suffix}")
            shutil.copyfile(lead_dst, backup_lead)

        os.replace(tmp_lead, lead_dst)
        lead_committed = True
        if tmp_back is not None and back_dst is not None:
            os.replace(tmp_back, back_dst)
    except Exception:
        if lead_committed:
            if backup_lead is not None and backup_lead.is_file():
                try:
                    os.replace(backup_lead, lead_dst)
                except OSError:
                    # 回滚本身失败时保留备份文件供人工/上层恢复，绝不在 finally 删毁
                    preserve_backup = True
            else:
                # 非原地输出模式：清理已落盘的第一轨新文件，确保不留半套产物
                with contextlib.suppress(OSError):
                    lead_dst.unlink(missing_ok=True)
        raise
    finally:
        for p in (tmp_lead, tmp_back):
            if p is not None:
                with contextlib.suppress(OSError):
                    p.unlink(missing_ok=True)
        if backup_lead is not None and not preserve_backup:
            with contextlib.suppress(OSError):
                backup_lead.unlink(missing_ok=True)


def rescue_lead(
    vocals_path: str | os.PathLike[str],
    lead_path: str | os.PathLike[str],
    back_path: str | os.PathLike[str] | None = None,
    *,
    lead_out_path: str | os.PathLike[str] | None = None,
    back_out_path: str | os.PathLike[str] | None = None,
    drop_db: float = -10.0,
    active_margin_db: float = 30.0,
    floor_db: float = -55.0,
    min_span_frames: int = 10,
    bridge_gap_frames: int = 5,
    ramp_seconds: float = 0.05,
) -> dict[str, Any]:
    """检测并救回被 Karaoke 模型误拆进和声轨的主唱段落。

    - 传入 `lead_out_path` / `back_out_path` 时输出到新文件，不修改原始 `lead_path` / `back_path`；
      未触发救回时不会写入新文件（返回 `modified=False`），调用方直接沿用原轨。
    - 各轨道严格保留自身完整采样长度与时间轴，绝不因另一轨略短而截短尾部。
    """
    import numpy as np
    import soundfile as sf

    v_path = Path(vocals_path)
    l_path = Path(lead_path)
    b_path = Path(back_path) if back_path else None
    l_out = Path(lead_out_path) if lead_out_path else l_path
    b_out = Path(back_out_path) if back_out_path else b_path

    def _noop(reason: str) -> dict[str, Any]:
        return {
            "rescued_seconds": 0.0,
            "rescued_ratio": 0.0,
            "span_count": 0,
            "spans": [],
            "modified": False,
            "reason": reason,
        }

    if not v_path.is_file() or not l_path.is_file():
        return _noop("missing_input")

    lead_info = sf.info(str(l_path))
    voc, sr_v = sf.read(str(v_path), dtype="float32")
    ld, sr_l = sf.read(str(l_path), dtype="float32")
    if sr_v != sr_l or sr_l <= 0:
        return _noop("sample_rate_mismatch")
    sr = int(sr_l)

    bk = None
    back_info = None
    if b_path is not None and b_path.is_file():
        back_info = sf.info(str(b_path))
        bk_raw, sr_b = sf.read(str(b_path), dtype="float32")
        if sr_b != sr:
            return _noop("back_sample_rate_mismatch")
        bk = bk_raw

    # 仅在 vocals 与 lead 共同前缀上进行帧级对比，绝不因 back 较短截断 lead 尾部
    n_cmp = min(len(voc), len(ld))
    hop = max(1, sr // 10)  # 100 ms 帧
    n_frames = n_cmp // hop
    if n_frames < min_span_frames:
        return _noop("too_short")

    def _frame_db(arr: Any) -> Any:
        trimmed = arr[: n_frames * hop]
        if trimmed.ndim == 2:
            framed = trimmed.reshape(n_frames, hop, trimmed.shape[1])
            rms = np.sqrt(np.mean(np.square(framed, dtype=np.float64), axis=(1, 2)))
        else:
            framed = trimmed.reshape(n_frames, hop)
            rms = np.sqrt(np.mean(np.square(framed, dtype=np.float64), axis=1))
        return 20.0 * np.log10(rms + 1e-9)

    v_db = _frame_db(voc)
    l_db = _frame_db(ld)
    v_ref = float(np.percentile(v_db, 95))
    if not np.isfinite(v_ref) or v_ref < floor_db:
        return _noop("silent_vocals")

    active_thresh = max(v_ref - active_margin_db, floor_db)
    lost = (v_db > active_thresh) & ((l_db - v_db) < drop_db)

    spans: list[tuple[int, int]] = []
    i = 0
    total_frames = len(lost)
    while i < total_frames:
        if not lost[i]:
            i += 1
            continue
        j = i
        while j + 1 < total_frames and bool(np.any(lost[j + 1 : min(total_frames, j + 1 + bridge_gap_frames)])):
            j += 1
        while j > i and not lost[j]:
            j -= 1
        if (j + 1 - i) >= min_span_frames:
            spans.append((i, j + 1))
        i = j + 1

    if not spans:
        return _noop("no_lost_spans")

    gate = np.zeros(n_cmp, dtype=np.float32)
    ramp = max(1, int(round(sr * ramp_seconds)))
    for a, b in spans:
        s = a * hop
        e = min(b * hop, n_cmp)
        gate[s:e] = 1.0
        r_start = max(0, s - ramp)
        if s > r_start:
            fade_in = np.linspace(0.0, 1.0, s - r_start, dtype=np.float32)
            gate[r_start:s] = np.maximum(gate[r_start:s], fade_in)
        r_end = min(n_cmp, e + ramp)
        if r_end > e:
            fade_out = np.linspace(1.0, 0.0, r_end - e, dtype=np.float32)
            gate[e:r_end] = np.maximum(gate[e:r_end], fade_out)

    # 保留 lead 完整原始长度，仅修改对比区间 [0, n_cmp)
    voc_aligned = _match_channels(voc[:n_cmp], ld.ndim, ld.shape[1] if ld.ndim == 2 else 1, np)
    gate_l = gate[:, None] if ld.ndim == 2 else gate
    rescued_lead = ld.copy()
    rescued_lead[:n_cmp] = np.clip(ld[:n_cmp] * (1.0 - gate_l) + voc_aligned * gate_l, -1.0, 1.0).astype(np.float32)

    muted_back = None
    if bk is not None and b_out is not None:
        # 保留 back 完整原始长度，仅静音与救回重叠的前缀区间
        muted_back = bk.copy()
        n_bk = min(n_cmp, len(bk))
        if n_bk > 0:
            gate_b = gate[:n_bk, None] if bk.ndim == 2 else gate[:n_bk]
            muted_back[:n_bk] = (bk[:n_bk] * (1.0 - gate_b)).astype(np.float32)

    _write_pair_transactional(
        l_out,
        rescued_lead,
        getattr(lead_info, "subtype", None),
        b_out if muted_back is not None else None,
        muted_back,
        getattr(back_info, "subtype", None) if back_info is not None else None,
        sr,
        sf,
    )

    rescued_sec = round(float(np.sum(gate)) / sr, 2)
    total_sec = max(float(len(ld)) / sr, 1e-6)
    return {
        "rescued_seconds": rescued_sec,
        "rescued_ratio": round(rescued_sec / total_sec, 4),
        "span_count": len(spans),
        "spans": [[round(a * hop / sr, 1), round(min(b * hop, n_cmp) / sr, 1)] for a, b in spans],
        "modified": True,
        "lead_frames": int(len(rescued_lead)),
        "back_frames": int(len(muted_back)) if muted_back is not None else None,
        "reason": "rescued",
    }


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Rescue lead vocal frames misclassified into harmony stem.")
    parser.add_argument("--vocals", required=True)
    parser.add_argument("--lead", required=True)
    parser.add_argument("--back", default="")
    parser.add_argument("--lead-out", default="")
    parser.add_argument("--back-out", default="")
    args = parser.parse_args()
    result = rescue_lead(
        args.vocals,
        args.lead,
        args.back or None,
        lead_out_path=args.lead_out or None,
        back_out_path=args.back_out or None,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(_cli())

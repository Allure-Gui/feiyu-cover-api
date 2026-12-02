"""Worker request parsing and local F0 diagnostics. NumPy only, no RVC imports."""
from __future__ import annotations

import numpy as np

F0_MIN_HZ = 55.0
SMART_PITCH_EDGE_PCT = 5.0
SMART_PITCH_NEAR_MARGIN = 0.01
SMART_PITCH_KEYS = tuple(range(-12, 13))
OCTAVE_PITCH_KEYS = (-12, 0, 12)


def hz_to_midi(hz: np.ndarray | float) -> np.ndarray | float:
    return 69.0 + 12.0 * np.log2(np.asarray(hz, dtype=np.float64) / 440.0)


def midi_to_hz(midi: float) -> float:
    return float(440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0)))


def _minimal_inst_shift_abs(key: int) -> int:
    """伴奏实际需要移调的最小半音绝对值（±12 为 0，不损耗伴奏）。"""
    return abs(((int(key) + 6) % 12) - 6)


def validate_pitch_cost_curve(
    cost_curve: dict | None,
    *,
    expected_checkpoint_sha256: str | None = None,
) -> dict | None:
    """严格校验实测半音代价表（可选绑定模型权重 SHA-256）。无效时抛 ValueError。"""
    if cost_curve is None:
        return None
    if not isinstance(cost_curve, dict):
        raise ValueError("pitch_cost_curve must be a JSON object")
    version = cost_curve.get("version")
    if version is not None and version != "pitch-cost-curve-v1":
        raise ValueError(f"unsupported pitch_cost_curve version: {version}")
    bound_sha = cost_curve.get("checkpoint_sha256")
    if bound_sha is not None:
        if not isinstance(bound_sha, str) or len(bound_sha) != 64:
            raise ValueError("pitch_cost_curve checkpoint_sha256 must be a 64-char hex digest")
        if expected_checkpoint_sha256 and bound_sha.lower() != expected_checkpoint_sha256.lower():
            raise ValueError("pitch_cost_curve checkpoint SHA-256 mismatch")
    midi_from = cost_curve.get("midi_from")
    costs = cost_curve.get("costs")
    if type(midi_from) is not int or not (0 <= midi_from <= 115):
        raise ValueError("pitch_cost_curve midi_from must be an integer in [0, 115]")
    if not isinstance(costs, (list, tuple)) or len(costs) < 12 or midi_from + len(costs) > 128:
        raise ValueError("pitch_cost_curve costs must be a list of length >= 12 within MIDI range")
    cleaned: list[float] = []
    for value in costs:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("pitch_cost_curve costs must contain only finite numbers")
        try:
            fval = float(value)
        except OverflowError as exc:
            raise ValueError("pitch_cost_curve cost value overflow") from exc
        if not np.isfinite(fval) or fval < 0.0 or fval > 2.0:
            raise ValueError("pitch_cost_curve cost values must be finite and in [0.0, 2.0]")
        cleaned.append(fval)
    out: dict = {"midi_from": midi_from, "costs": cleaned}
    if version is not None:
        out["version"] = version
    if bound_sha is not None:
        out["checkpoint_sha256"] = bound_sha.lower()
    return out


def _validate_cost_curve(cost_curve: dict | None) -> tuple[int, np.ndarray] | None:
    if cost_curve is None:
        return None
    validated = validate_pitch_cost_curve(cost_curve)
    assert validated is not None
    return int(validated["midi_from"]), np.asarray(validated["costs"], dtype=np.float64)


def select_smart_pitch(
    valid_f0: np.ndarray,
    prof: dict[str, float],
    *,
    cost_curve: dict | None = None,
    keys: tuple[int, ...] = SMART_PITCH_KEYS,
    edge_pct: float = SMART_PITCH_EDGE_PCT,
    near_margin: float = SMART_PITCH_NEAR_MARGIN,
) -> tuple[int, float, float, dict]:
    """基于代价函数的全候选半音网格搜索自动选调（纯 NumPy，<2ms）。

    核心思想（借鉴 dsh-singinglab 并升级为多音色自适应版）：
    1. 去极值（默认去头尾各 5%）：偶发破音/滑音极值不左右整曲定调。
    2. 按当前音色模型自身 `f0_profile`（或实测 HNR 代价表 `cost_curve`）动态派生逐帧越界代价：
       - 低于模型 p10（低频外推沙嗓区）平滑惩罚；
       - 高于模型舒适高音上限（min(p95, p99 - 1.8st)）更陡峭惩罚，冲破 p99 进入悬崖惩罚。
    3. 结合伴奏移调损耗（原调 0 无损、±12 整八度伴奏无损、非八度移调加轻微伴奏变薄代价）。
    4. 与最优代价差 <= near_margin (0.01) 的候选中，优先选伴奏移调最小、再选离原调最近者。
    """
    valid = voiced_f0(valid_f0)
    if valid.size < 25:
        return 0, 0.0, 0.0, {
            "algorithm": "cost_grid_v2",
            "reason": "insufficient_voiced_frames",
            "voiced_frames": int(valid.size),
            "best_key": 0,
        }

    song_med = float(np.median(valid))
    song_p95 = float(np.percentile(valid, 95))
    notes = np.asarray(hz_to_midi(valid), dtype=np.float64)

    lo_q, hi_q = np.percentile(notes, [edge_pct, 100.0 - edge_pct])
    body = notes[(notes >= lo_q) & (notes <= hi_q)]
    if body.size < 10:
        body = notes

    m_p10 = float(hz_to_midi(max(float(prof["p10"]), F0_MIN_HZ)))
    m_med = float(hz_to_midi(max(float(prof["median"]), F0_MIN_HZ)))
    m_p95 = float(hz_to_midi(max(float(prof["p95"]), F0_MIN_HZ)))
    m_p99 = float(hz_to_midi(max(float(prof["p99"]), F0_MIN_HZ)))

    # 防护单频或极窄校准档（例如合成单测全 350Hz）导致甜区坍缩为 0 宽
    raw_span = max(0.0, m_p95 - m_p10)
    if raw_span < 4.0:
        sweet_lo = m_med - 4.0
        sweet_hi = m_med + 4.0
        cliff_hi = max(m_p99, sweet_hi + 2.0)
    else:
        sweet_lo = m_p10 - 0.5
        sweet_hi = min(m_p95, m_p99 - 1.8)
        if sweet_hi < sweet_lo + 2.0:
            sweet_hi = max(m_p95, sweet_lo + 2.0)
        cliff_hi = max(m_p99, sweet_hi + 1.0)
    half_span = max(4.0, 0.5 * (sweet_hi - sweet_lo))

    parsed_curve = _validate_cost_curve(cost_curve)
    cost_source = "measured_cost_curve" if parsed_curve is not None else "model_f0_profile"

    def _vocal_cost(shifted_notes: np.ndarray) -> float:
        d_low = np.maximum(0.0, sweet_lo - shifted_notes)
        d_hi = np.maximum(0.0, shifted_notes - sweet_hi)
        d_cliff = np.maximum(0.0, shifted_notes - cliff_hi)
        if parsed_curve is not None:
            midi_from, table = parsed_curve
            midi_hi = float(midi_from + len(table) - 1)
            idx = np.clip(np.rint(shifted_notes).astype(np.int64) - midi_from, 0, len(table) - 1)
            base_pen = table[idx]
            # 表外越界帧绝不免费复用边界低代价：叠加越界半音外推惩罚 + 模型高频破音崖保护
            over_lo = np.maximum(0.0, float(midi_from) - shifted_notes)
            over_hi = np.maximum(0.0, shifted_notes - midi_hi)
            oob_pen = (
                0.06 * over_lo + 0.015 * (over_lo ** 2)
                + 0.08 * over_hi + 0.025 * (over_hi ** 2)
                + 0.14 * (d_cliff ** 2)
            )
            frame_pen = base_pen + oob_pen
            tail_n = max(1, int(np.ceil(frame_pen.size * 0.10)))
            tail_pen = float(np.mean(np.partition(frame_pen, frame_pen.size - tail_n)[-tail_n:]))
            return float(np.mean(frame_pen) + 0.35 * tail_pen)
        center_bias = 0.004 * np.minimum(4.0, ((shifted_notes - m_med) / half_span) ** 2)
        c_low = 0.045 * d_low + 0.012 * (d_low ** 2)
        c_hi = 0.065 * d_hi + 0.025 * (d_hi ** 2) + 0.14 * (d_cliff ** 2)
        frame_pen = center_bias + c_low + c_hi
        # 副歌最高 10% 乐句护栏：避免局部严重破音被全曲平缓主歌均值稀释
        tail_n = max(1, int(np.ceil(frame_pen.size * 0.10)))
        tail_pen = float(np.mean(np.partition(frame_pen, frame_pen.size - tail_n)[-tail_n:]))
        return float(np.mean(frame_pen) + 0.35 * tail_pen)

    def _shift_penalty(key: int) -> float:
        if key == 0:
            return 0.0
        inst_abs = _minimal_inst_shift_abs(key)
        if inst_abs == 0:
            # ±12 整八度：伴奏 0 移调损耗，仅加极小偏置确保原调足够好时不无谓升八度
            return 0.004
        # 非八度移调：伴奏需做移调处理，要求带来可感知的声乐收益才动伴奏
        return 0.012 + 0.002 * inst_abs

    scored: list[dict] = []
    for k in keys:
        v_cost = _vocal_cost(body + float(k))
        s_pen = _shift_penalty(k)
        total = v_cost + s_pen
        scored.append({
            "key": int(k),
            "total": total,
            "vocal": v_cost,
            "shift_penalty": s_pen,
            "inst_shift": _minimal_inst_shift_abs(k),
        })

    best_total = min(item["total"] for item in scored)
    eligible = [item for item in scored if item["total"] <= best_total + near_margin]
    chosen = min(eligible, key=lambda item: (item["inst_shift"], abs(item["key"]), item["total"]))
    best_key = int(chosen["key"])

    orig_entry = next((item for item in scored if item["key"] == 0), chosen)
    top5 = [
        {
            "key": item["key"],
            "total": round(item["total"], 4),
            "vocal": round(item["vocal"], 4),
            "inst_shift": item["inst_shift"],
        }
        for item in sorted(scored, key=lambda it: (it["total"], it["inst_shift"], abs(it["key"])))[:5]
    ]
    details = {
        "algorithm": "cost_grid_v2",
        "cost_source": cost_source,
        "edge_pct": edge_pct,
        "near_margin": near_margin,
        "best_key": best_key,
        "best_cost": round(chosen["total"], 4),
        "original_cost": round(orig_entry["total"], 4),
        "sweet_range_hz": [round(midi_to_hz(sweet_lo), 1), round(midi_to_hz(sweet_hi), 1)],
        "top_candidates": top5,
    }
    return best_key, round(song_med, 1), round(song_p95, 1), details


def resolve_pitch_request(msg: dict) -> tuple[str, int, str, str]:
    """Return resolved mode, semitones before auto selection, mode source and guard."""
    if "pitch_mode" not in msg:
        pitch = int(msg.get("pitch", 0))
        mode = "auto" if bool(msg.get("auto_pitch", True)) else "original"
        if pitch:
            mode = "manual"
        source = "legacy"
    else:
        mode = msg["pitch_mode"]
        if mode not in ("auto", "original", "manual"):
            raise ValueError("pitch_mode must be auto, original or manual")
        pitch = 0
        if mode == "manual":
            pitch = msg.get("pitch")
            if type(pitch) is not int:
                raise ValueError("pitch_mode=manual requires an integer pitch in semitones")
        source = "explicit"

    repair = msg.get("octave_repair", "legacy")
    if repair not in ("legacy", "off", "conservative"):
        raise ValueError("octave_repair must be legacy, off or conservative")
    return mode, pitch, source, repair


def voiced_f0(f0: np.ndarray) -> np.ndarray:
    track = np.asarray(f0).reshape(-1)
    return track[np.isfinite(track) & (track > F0_MIN_HZ)]


def summarize_f0(f0: np.ndarray) -> dict:
    valid = voiced_f0(f0)
    p10, median, p95, p99 = (
        [round(float(value), 1) for value in np.percentile(valid, [10, 50, 95, 99])]
        if valid.size else (None, None, None, None)
    )
    return {
        "frames": int(np.size(f0)), "voiced_frames": int(valid.size),
        "p10_hz": p10, "median_hz": median, "p95_hz": p95, "p99_hz": p99,
    }


def _has_lower_octave_harmonics(
    audio: np.ndarray, start: int, stop: int, low_hz: float, sample_rate: int, hop: int,
) -> bool:
    # Use only the candidate's audio. Adjacent notes could otherwise lend
    # their harmonics to a real, short octave jump.
    left = start * hop - hop // 2 + hop // 8
    right = stop * hop - hop // 2 - hop // 8
    if left < 0 or right > audio.size or (right - left) * low_hz / sample_rate < 5:
        return False
    band = np.asarray(audio[left:right], dtype=np.float64)
    if not np.all(np.isfinite(band)):
        return False
    window = np.hanning(band.size)
    band = band - np.average(band, weights=window)
    rms = np.sqrt(np.average(band ** 2, weights=window))
    if rms < 1e-4 or 4 * low_hz >= sample_rate / 2:
        return False
    phase = 2 * np.pi * low_hz * np.arange(band.size) / sample_rate
    amps = 2 * np.abs(np.exp(-1j * np.outer(np.arange(1, 5), phase)) @ (band * window)) / window.sum()
    # Require energy at the two odd partials that a genuine upper note
    # lacks, an even partial, and a predominantly periodic signal.
    return bool(min(amps[:3]) > 0.12 * max(amps) and np.linalg.norm(amps) >= rms)


def _octave_candidates(
    f0: np.ndarray, audio: np.ndarray, sample_rate: int, hop: int,
    frame_slice: slice, frame_breaks: tuple[int, ...],
) -> dict[str, int]:
    counts = {"continuity_candidates": 0, "audio_supported_candidates": 0,
              "audio_supported_frames": 0}
    track = np.asarray(f0, dtype=np.float64)[frame_slice]
    offset = frame_slice.start or 0
    st = np.full(len(track), np.nan)
    voiced = np.isfinite(track) & (track > F0_MIN_HZ)
    st[voiced] = 12 * np.log2(track[voiced])
    jumps = np.diff(st)
    edges = np.flatnonzero(np.abs(np.abs(jumps) - 12) <= 1.25) + 1

    # Up to 40 ms at a 10 ms hop, with three stable voiced anchors on each side.
    # Both directions are reported. An upper-octave harmonic fit alone cannot
    # rule out a quiet lower fundamental, so low readings stay continuity-only.
    for start, stop in zip(edges[:-1], edges[1:]):
        if not (start >= 3 and stop + 3 <= len(st) and stop - start <= 4):
            continue
        if any(start + offset - 3 < edge < stop + offset + 3 for edge in frame_breaks):
            continue
        anchor = np.concatenate((st[start - 3:start], st[stop:stop + 3]))
        island = st[start:stop]
        if not (np.ptp(anchor) <= 1.0 and np.ptp(island) <= 1.0):
            continue
        center = float(np.median(anchor))
        displacement = float(np.median(island)) - center
        if abs(abs(displacement) - 12) > 1.0:
            continue
        counts["continuity_candidates"] += 1
        if displacement > 0 and _has_lower_octave_harmonics(
            audio, start + offset, stop + offset, 2 ** (center / 12), sample_rate, hop,
        ):
            counts["audio_supported_candidates"] += 1
            counts["audio_supported_frames"] += int(stop - start)
    return counts


def process_f0(
    f0: np.ndarray, audio: np.ndarray, mode: str, *, sample_rate: int = 16000, hop: int = 160,
    frame_slice: slice = slice(None), frame_breaks: tuple[int, ...] = (), legacy_passes: int = 1,
) -> tuple[np.ndarray, dict]:
    """Apply the legacy guard, bypass, or diagnose without changing the contour."""
    if mode == "legacy":
        cleaned = f0
        folded = 0
        for _ in range(legacy_passes):
            cleaned, pass_folded = _fold_octave_and_despike(cleaned)
            folded += pass_folded
        before = np.asarray(f0, dtype=cleaned.dtype)
        changed = np.count_nonzero(~((cleaned == before) | (np.isnan(cleaned) & np.isnan(before))))
        return cleaned, {
            "status": "legacy", "changed_frames": int(changed), "folded_frames": folded,
            "passes": legacy_passes,
        }
    if mode == "off":
        return f0, {"status": "bypassed", "changed_frames": 0}
    if mode != "conservative":
        raise ValueError("unknown F0 guard mode")
    return f0, {
        "status": "diagnostic_only", "changed_frames": 0,
        **_octave_candidates(f0, np.asarray(audio), sample_rate, hop, frame_slice, frame_breaks),
    }


def _fold_octave_and_despike(f0_arr: np.ndarray) -> tuple[np.ndarray, int]:
    """倍频误识别自动折回 + 孤立尖峰抑制（保留正常颤音与滑音，消除 >650Hz 谐波飙飞与撕裂毛刺）。"""
    out_arr = np.array(f0_arr, dtype=np.float32, copy=True)
    n = len(out_arr)
    if n < 5:
        return out_arr, 0

    # 1. 倍频误识别自动折回：先用正常人声带（55~620Hz）估计主唱中位基频，
    #    将明显冲破正常人声上限的倍频/谐波尖峰（> max(650, min(720, med*2.15))）整八度折半，
    #    保持音名完全不变的同时拉回声码器舒适音区。
    normal_v = out_arr[(out_arr > 55.0) & (out_arr < 620.0)]
    folded = 0
    if len(normal_v) >= 20:
        med_hz = float(np.median(normal_v))
        ceil_hz = max(650.0, min(720.0, med_hz * 2.15))
        hi_idx = np.where(out_arr > ceil_hz)[0]
        for idx in hi_idx:
            v = float(out_arr[idx])
            while v > ceil_hz and v * 0.5 >= 110.0:
                v *= 0.5
            out_arr[idx] = v
            folded += 1

    # 2. 孤立 1~2 帧 >60Hz 跳音毛刺平滑
    for idx in range(1, n - 1):
        v = out_arr[idx]
        if v <= 55.0:
            continue
        l_v, r_v = out_arr[idx - 1], out_arr[idx + 1]
        if l_v > 55.0 and r_v > 55.0:
            nb_mid = 0.5 * (l_v + r_v)
            if abs(v - nb_mid) > 60.0 and abs(l_v - r_v) < 35.0:
                out_arr[idx] = nb_mid
    return out_arr, folded

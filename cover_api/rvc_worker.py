"""按需常驻 RVC 推理 Worker + 空闲自动卸载池。

设计目标（针对 RTX 4060 Ti 8GB + 桌面低负载）：
1. 平时完全不启动：API 刚启动或空闲超过 idle_unload_seconds（默认 180s）后，
   子进程彻底退出，显存占用 0 MB、CPU 0%、RAM 0 MB。
2. 连续调参/连续点歌时复用热模型：省去每次冷启动 Python/PyTorch/ContentVec/RMVPE/FAISS
   的 6~10 秒开销。
3. 显存隔离硬边界：Demucs 运行前强制 unload() 退出 RVC 子进程，
   保证 8GB 显存下 Demucs 与 RVC 绝不同时驻留 GPU。
4. 桌面友好：子进程使用 nice(10) 降低 CPU 调度优先级，限制 OMP/FAISS 线程数，
   防止渲染期间拖慢桌面或麦麦宿主。
5. 智能前后静音裁剪 + 无效共振峰跳过 + 自动男声升八度（严格 ±12 半音，不破坏和弦）。

本模块既可被 cover_api（service venv）import 作为进程池管理，
也可直接由 RVC venv 以 `python rvc_worker.py` 启动作为 JSON-lines 推理子进程。
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("cover.rvc_worker")


def _file_identity(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return str(path.resolve()), stat.st_size, stat.st_mtime_ns


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# 服务端进程池管理（运行在 service venv，不 import torch/faiss）
# ============================================================================
class RvcWorkerPool:
    """单子进程懒加载 RVC 推理池，支持空闲自动退出与强制卸载。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[str] | None = None
        self._python: str = ""
        self._cwd: str = ""
        self._last_used: float = 0.0
        self._loaded_model: str = ""
        self._loaded_model_identity: str | None = None
        self._idle_timeout: float = 180.0
        self._busy: bool = False
        self._stop_watchdog = threading.Event()
        self._watchdog: threading.Thread | None = None

    def _ensure_watchdog(self) -> None:
        if self._watchdog is not None and self._watchdog.is_alive():
            return
        self._stop_watchdog.clear()
        self._watchdog = threading.Thread(
            target=self._watchdog_loop, name="rvc-idle-watchdog", daemon=True
        )
        self._watchdog.start()

    def _watchdog_loop(self) -> None:
        while not self._stop_watchdog.wait(15.0):
            with self._lock:
                if self._proc is None or self._busy:
                    continue
                if self._proc.poll() is not None:
                    self._reset_locked()
                    continue
                if self._idle_timeout > 0 and (time.time() - self._last_used) >= self._idle_timeout:
                    logger.info(
                        "RVC worker 空闲超过 %.0fs，自动退出释放显存", self._idle_timeout
                    )
                    self._kill_locked(graceful=True)

    def _reset_locked(self) -> None:
        self._proc = None
        self._loaded_model = ""
        self._loaded_model_identity = None
        self._last_used = 0.0

    def _kill_locked(self, *, graceful: bool = True) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            if graceful and proc.poll() is None and proc.stdin:
                try:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=5.0)
                except Exception:  # noqa: BLE001
                    pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        except Exception as exc:  # noqa: BLE001
            logger.debug("关闭 RVC worker 异常: %s", exc)
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream:
                    with contextlib.suppress(Exception):
                        stream.close()
            self._reset_locked()

    def _start_locked(self, rvc_cfg: dict[str, Any]) -> subprocess.Popen[str]:
        py = str(rvc_cfg.get("python") or "").strip()
        cwd = str(rvc_cfg.get("cwd") or "").strip()
        if not py:
            raise RuntimeError("未配置 rvc.python")
        if self._proc is not None and self._proc.poll() is None:
            if self._python == py and self._cwd == cwd:
                return self._proc
            self._kill_locked(graceful=True)

        worker_script = str(Path(__file__).resolve())
        threads = str(max(1, min(int(rvc_cfg.get("cpu_threads", 4)), os.cpu_count() or 4)))
        nice_val = int(rvc_cfg.get("nice", 10))
        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("PYTHONUTF8", "1")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        env.setdefault("OMP_NUM_THREADS", threads)
        env.setdefault("MKL_NUM_THREADS", threads)
        env.setdefault("OPENBLAS_NUM_THREADS", threads)
        env.setdefault("TORCH_NUM_THREADS", threads)
        env["FEIYU_RVC_THREADS"] = threads
        env["FEIYU_RVC_NICE"] = str(nice_val)
        for k, v in (rvc_cfg.get("extra_env") or {}).items():
            env[str(k)] = str(v)

        logger.info("按需拉起 RVC worker（threads=%s, nice=%s）", threads, nice_val)
        proc = subprocess.Popen(
            [py, "-u", worker_script, "--serve"],
            cwd=cwd or None,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._proc = proc
        self._python = py
        self._cwd = cwd
        self._last_used = time.time()
        self._idle_timeout = float(rvc_cfg.get("idle_unload_seconds", 180))
        self._ensure_watchdog()

        # 等待握手（最多 30s）
        ready = self._read_line_with_timeout(proc, 30.0)
        if not ready or not ready.get("ready"):
            err = self._drain_stderr(proc)
            self._kill_locked(graceful=False)
            raise RuntimeError(f"RVC worker 启动失败: {err or ready}")
        logger.info("RVC worker 就绪（PID=%s, device=%s）", proc.pid, ready.get("device"))
        return proc

    @staticmethod
    def _drain_stderr(proc: subprocess.Popen[str]) -> str:
        if not proc.stderr:
            return ""
        try:
            import select
            chunks: list[str] = []
            while select.select([proc.stderr], [], [], 0.05)[0]:
                line = proc.stderr.readline()
                if not line:
                    break
                chunks.append(line)
                if len(chunks) >= 40:
                    break
            return "".join(chunks)[-1000:]
        except Exception:  # noqa: BLE001
            return ""

    @staticmethod
    def _read_line_with_timeout(proc: subprocess.Popen[str], timeout: float) -> dict[str, Any] | None:
        result: list[str] = []

        def _reader() -> None:
            if proc.stdout:
                line = proc.stdout.readline()
                result.append(line)

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        t.join(timeout=timeout)
        if t.is_alive():
            return None
        if not result or not result[0]:
            return None
        try:
            return json.loads(result[0])
        except ValueError:
            return {"ok": False, "error": f"非 JSON 输出: {result[0][:200]}"}

    def infer(
        self,
        rvc_cfg: dict[str, Any],
        req: dict[str, Any],
        *,
        timeout: int = 1800,
        log_path: Path | None = None,
    ) -> dict[str, Any]:
        """在常驻 worker 内执行一次 RVC 换声。"""
        requested_model = Path(str(req.get("model") or ""))
        requested_identity = req.get("asset_identity") or str(_file_identity(requested_model))
        with self._lock:
            self._idle_timeout = float(rvc_cfg.get("idle_unload_seconds", 180))
            proc = self._start_locked(rvc_cfg)
            if self._loaded_model_identity is not None and self._loaded_model_identity != requested_identity:
                self._kill_locked(graceful=True)
                proc = self._start_locked(rvc_cfg)
            self._busy = True

        started = time.time()
        try:
            payload = {"cmd": "infer", **req}
            assert proc.stdin is not None
            proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            proc.stdin.flush()

            resp = self._read_line_with_timeout(proc, float(timeout))
            stderr_tail = self._drain_stderr(proc)
            if log_path is not None:
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(f"\n[rvc-worker] infer model={Path(req['model']).name} "
                             f"pitch={req.get('pitch')} auto_pitch={req.get('auto_pitch')} "
                             f"f0={req.get('f0_method')} formant={req.get('formant_shifting')}\n")
                    if stderr_tail:
                        fh.write(stderr_tail)
                        if not stderr_tail.endswith("\n"):
                            fh.write("\n")

            if resp is None:
                with self._lock:
                    self._kill_locked(graceful=False)
                raise TimeoutError(f"RVC worker 超时（>{timeout}s）或被取消")

            if not resp.get("ok"):
                err = str(resp.get("error") or "未知推理错误")
                # 若发生 CUDA OOM，直接重启 worker 彻底清理损坏的 CUDA 上下文
                if "out of memory" in err.lower() or "cuda" in err.lower():
                    with self._lock:
                        self._kill_locked(graceful=False)
                raise RuntimeError(err)

            with self._lock:
                self._last_used = time.time()
                self._loaded_model = str(req.get("model") or "")
                self._loaded_model_identity = requested_identity
            logger.info(
                "RVC worker 完成，耗时 %.1fs（effective_pitch=%s, trimmed=%.1fs）",
                time.time() - started,
                resp.get("effective_pitch"),
                float(resp.get("trimmed_seconds") or 0.0),
            )
            return resp
        except Exception:
            with self._lock:
                if self._proc is not None and self._proc.poll() is not None:
                    self._reset_locked()
            raise
        finally:
            with self._lock:
                self._busy = False
                if self._proc is not None and self._proc.poll() is None:
                    self._last_used = time.time()

    def unload(self, *, force: bool = False) -> bool:
        """卸载 RVC worker 以彻底释放显存和内存。返回之前是否在运行。"""
        with self._lock:
            was_alive = self._proc is not None and self._proc.poll() is None
            if not was_alive:
                self._reset_locked()
                return False
            if self._busy and not force:
                return False
            self._kill_locked(graceful=not force)
            logger.info("已卸载 RVC worker，显存已释放")
            return True

    def cancel_active(self) -> bool:
        """强制中止正在推理的 RVC worker（用于取消任务）。"""
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._busy:
                logger.info("取消任务：强制终止 RVC worker (PID=%s)", self._proc.pid)
                self._kill_locked(graceful=False)
                return True
            return False

    def status(self) -> dict[str, Any]:
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            idle_s = round(max(0.0, time.time() - self._last_used), 1) if (alive and self._last_used and not self._busy) else 0.0
            return {
                "alive": alive,
                "busy": self._busy,
                "pid": self._proc.pid if alive and self._proc else None,
                "loaded_model": Path(self._loaded_model).name if (alive and self._loaded_model) else "",
                "idle_seconds": idle_s if alive else None,
                "idle_unload_seconds": int(self._idle_timeout),
            }

    def shutdown(self) -> None:
        self._stop_watchdog.set()
        self.unload(force=True)


# 全局单例池（pipeline 与 app 共享）
POOL = RvcWorkerPool()


# ============================================================================
# 子进程推理服务端（运行在 Applio RVC venv 中）
# ============================================================================
def _serve_main() -> None:
    """运行在 RVC venv 内的常驻推理循环。"""
    # 1. 强制固定协议管道与诊断日志为 UTF-8（兼容中文 Windows cp936 默认代码页）
    if hasattr(sys.stdin, "reconfigure"):
        with contextlib.suppress(Exception):
            sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        with contextlib.suppress(Exception):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    # 把标准 stdout 隔离出来专用于 JSON-lines IPC；Applio 的 print 全部重定向到 stderr
    ipc_fd = os.dup(1)
    ipc_out = os.fdopen(ipc_fd, "w", buffering=1, encoding="utf-8", errors="replace")
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def send(obj: dict[str, Any]) -> None:
        ipc_out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        ipc_out.flush()

    # 2. 降低 CPU 调度优先级并限制线程数，保护桌面流畅度
    try:
        nice_val = int(os.environ.get("FEIYU_RVC_NICE", "10"))
        if nice_val > 0 and hasattr(os, "nice"):
            os.nice(nice_val)
    except OSError:
        pass

    threads = int(os.environ.get("FEIYU_RVC_THREADS", "4"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import gc
    import shutil
    import tempfile
    import traceback
    import uuid
    import numpy as np
    import soundfile as sf
    import torch

    with contextlib.suppress(Exception):
        torch.set_num_threads(threads)
    with contextlib.suppress(Exception):
        import faiss
        faiss.omp_set_num_threads(threads)

    now_dir = os.getcwd()
    if now_dir not in sys.path:
        sys.path.insert(0, now_dir)

    from rvc.infer.infer import VoiceConverter
    from rvc.lib.utils import load_audio_infer

    if __package__:
        from .rvc_pitch import (
            OCTAVE_PITCH_KEYS,
            SMART_PITCH_KEYS,
            process_f0,
            resolve_pitch_request,
            select_smart_pitch,
            summarize_f0,
            validate_pitch_cost_curve,
            voiced_f0,
        )
        from .rvc_pitch_calibration import validate_pitch_calibration
    else:
        from rvc_pitch import (
            OCTAVE_PITCH_KEYS,
            SMART_PITCH_KEYS,
            process_f0,
            resolve_pitch_request,
            select_smart_pitch,
            summarize_f0,
            validate_pitch_cost_curve,
            voiced_f0,
        )
        from rvc_pitch_calibration import validate_pitch_calibration

    vc = VoiceConverter()
    # worker 私有不可变快照目录：单句柄流式校验 SHA-256 并落盘后再交给加载器，彻底根治算哈希与加载之间的 TOCTOU
    snapshot_root = Path(tempfile.mkdtemp(prefix="feiyu-rvc-snap-"))
    # 缓存 FAISS index，键严格绑定实际加载快照的 SHA-256
    index_cache: dict[tuple[str, str], tuple[Any, Any]] = {}

    def _snapshot_verified_file(path: str, expected_digest: str, label: str) -> tuple[Path, str]:
        src = Path(path)
        if not src.is_file():
            raise RuntimeError(f"{label}已缺失（与缓存摘要不一致），已中止本次推理")
        snap = snapshot_root / f"{uuid.uuid4().hex}_{src.name}"
        h = hashlib.sha256()
        try:
            with src.open("rb") as fin, snap.open("wb") as fout:
                while True:
                    chunk = fin.read(1024 * 1024)
                    if not chunk:
                        break
                    h.update(chunk)
                    fout.write(chunk)
            actual = h.hexdigest()
            if expected_digest and actual != expected_digest.lower():
                raise RuntimeError(f"{label}在推理读取前已发生变更（SHA-256 不匹配），已中止本次推理")
            return snap, actual
        except Exception:
            with contextlib.suppress(OSError):
                snap.unlink(missing_ok=True)
            raise

    def _get_cached_index(path: str, expected_digest: str):
        has_expected = bool(expected_digest and expected_digest != "no-index")
        if not path:
            if has_expected:
                raise RuntimeError("索引文件已缺失（与缓存摘要不一致），已中止本次推理")
            return None, None, None
        src = Path(path)
        if not src.is_file():
            if has_expected:
                raise RuntimeError("索引文件已缺失（与缓存摘要不一致），已中止本次推理")
            return None, None, None
        resolved = str(src.resolve())
        snap, actual_digest = _snapshot_verified_file(
            path, expected_digest if has_expected else "", "索引文件",
        )
        key = (resolved, actual_digest)
        if key in index_cache:
            idx, big_npy = index_cache[key]
            return idx, big_npy, snap
        try:
            import faiss
            idx = faiss.read_index(str(snap))
            big_npy = idx.reconstruct_n(0, idx.ntotal)
            # 只缓存 1 个索引，防止切换多模型后 RAM 膨胀
            index_cache.clear()
            index_cache[key] = (idx, big_npy)
            return idx, big_npy, snap
        except Exception:
            with contextlib.suppress(OSError):
                snap.unlink(missing_ok=True)
            raise

    def _trim_leading_trailing_silence(
        audio: np.ndarray, sr: int = 16000, thresh_db: float = -50.0, pad_sec: float = 0.35
    ) -> tuple[np.ndarray, int, int]:
        """裁剪首尾纯静音，返回 (裁剪后音频, 开头裁掉采样数, 结尾裁掉采样数)。"""
        n = len(audio)
        if n < sr * 6:
            return audio, 0, 0
        thresh = 10.0 ** (thresh_db / 20.0)
        # 按 50ms 窗取峰值，速度极快
        hop = sr // 20
        n_frames = n // hop
        if n_frames <= 0:
            return audio, 0, 0
        peaks = np.max(np.abs(audio[: n_frames * hop].reshape(n_frames, hop)), axis=1)
        active = np.where(peaks > thresh)[0]
        if len(active) == 0:
            return audio, 0, 0
        pad_samples = int(pad_sec * sr)
        start = max(0, int(active[0] * hop) - pad_samples)
        end = min(n, int((active[-1] + 1) * hop) + pad_samples)
        # 只有至少能省下 4 秒静音时才裁剪，避免无谓切片
        if (start + (n - end)) < sr * 4:
            return audio, 0, 0
        return audio[start:end].copy(), start, n - end

    f0_profile_cache: dict[str, tuple[dict[str, float], str]] = {}
    DEFAULT_FEMALE_PROFILE = {"p10": 205.0, "median": 290.0, "p95": 480.0, "p99": 540.0}

    def _load_model_f0_profile(mpath: str) -> tuple[dict[str, float], str]:
        """自动读取当前音色模型的训练 F0 舒适音域档案（带磁盘与内存缓存）。"""
        model_dir = Path(mpath).resolve().parent
        key = str(model_dir)
        if key in f0_profile_cache:
            return f0_profile_cache[key]

        cache_file = model_dir / "f0_profile.json"
        if cache_file.is_file():
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                if all(k in data for k in ("p10", "median", "p95", "p99")):
                    prof = {k: float(data[k]) for k in ("p10", "median", "p95", "p99")}
                    if np.all(np.isfinite(list(prof.values()))) and min(prof.values()) > 0:
                        f0_profile_cache[key] = (prof, "legacy_sidecar")
                        return f0_profile_cache[key]
            except Exception:
                pass

        for sub in ("f0_voiced", "f0", "2a_f0"):
            f0_dir = model_dir / sub
            if not f0_dir.is_dir():
                continue
            vals = []
            for fp in f0_dir.glob("*.npy"):
                try:
                    arr = np.load(fp)
                    v = voiced_f0(arr)
                    if len(v):
                        vals.append(v)
                except Exception:
                    continue
            if vals:
                allv = np.concatenate(vals)
                if len(allv) >= 50:
                    prof = {
                        "p10": round(float(np.percentile(allv, 10)), 1),
                        "median": round(float(np.median(allv)), 1),
                        "p95": round(float(np.percentile(allv, 95)), 1),
                        "p99": round(float(np.percentile(allv, 99)), 1),
                    }
                    f0_profile_cache[key] = (prof, "legacy_training_f0")
                    with contextlib.suppress(OSError):
                        cache_file.write_text(json.dumps(prof, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(f"[smart-pitch] 扫描到音色 {model_dir.name} 舒适音域档案: {prof}")
                    return f0_profile_cache[key]

        f0_profile_cache[key] = (dict(DEFAULT_FEMALE_PROFILE), "default_female")
        return f0_profile_cache[key]

    def _rmvpe():
        if "rmvpe" not in vc.vc.f0_models:
            from rvc.lib.predictors.f0 import RMVPE
            vc.vc.f0_models["rmvpe"] = RMVPE(
                device=vc.vc.device,
                sample_rate=vc.vc.sample_rate,
                hop_size=vc.vc.window,
            )
        return vc.vc.f0_models["rmvpe"]

    def _sample_auto_f0(
        audio_16k: np.ndarray, repair_mode: str, legacy_request: bool,
    ) -> tuple[np.ndarray, dict | None]:
        if vc.vc is None:
            return np.empty(0), None

        # 在全曲早/中/后三段均匀采样（总计最多 90 秒），确保既采到主歌也采到副歌最高音
        sr, hop = vc.vc.sample_rate, vc.vc.window
        n = len(audio_16k)
        frame_breaks = ()
        if n > sr * 90:
            win = sr * 30
            s1 = audio_16k[0:win]
            mid = n // 2
            s2 = audio_16k[max(0, mid - win // 2) : min(n, mid + win // 2)]
            s3 = audio_16k[max(0, n - win) : n]
            sample = np.concatenate([s1, s2, s3])
            frame_breaks = (len(s1) // hop, (len(s1) + len(s2)) // hop)
        else:
            sample = audio_16k

        sample = sample.astype(np.float32)
        q999 = float(np.quantile(np.abs(sample), 0.999)) if len(sample) else 0.0
        if q999 > 0:
            sample = sample / q999
        predictor = _rmvpe()
        f0 = predictor.get_f0(sample, filter_radius=0.03)
        # 固定单遍预处理，确保冷启动与热 worker 对同一输入（含旧式请求）产出严格一致的选调结果
        return process_f0(
            f0, sample, repair_mode, sample_rate=sr, hop=hop,
            frame_breaks=frame_breaks, legacy_passes=1,
        )

    cost_curve_cache: dict[tuple[str, str, str], dict] = {}

    def _load_model_cost_curve(
        mpath: str,
        model_sha: str,
        *,
        explicit_curve: Any = None,
        expected_curve_sha: str = "",
    ) -> dict | None:
        """按内容摘要实时加载并校验半音代价曲线（新旧文件替换冷暖严格一致）。"""
        if explicit_curve is not None:
            return validate_pitch_cost_curve(explicit_curve, expected_checkpoint_sha256=model_sha)
        curve_file = Path(mpath).resolve().parent / "pitch_cost_curve.json"
        if not curve_file.is_file():
            if expected_curve_sha:
                raise RuntimeError("pitch_cost_curve.json 在读取前已缺失（摘要不匹配）")
            return None
        actual_sha = _file_sha256(curve_file)
        if expected_curve_sha and actual_sha != expected_curve_sha:
            raise RuntimeError("pitch_cost_curve.json 在读取前已变更（SHA-256 不匹配）")
        cache_key = (str(curve_file), actual_sha, model_sha)
        if cache_key in cost_curve_cache:
            return cost_curve_cache[cache_key]
        data = json.loads(curve_file.read_text(encoding="utf-8"))
        validated = validate_pitch_cost_curve(data, expected_checkpoint_sha256=model_sha)
        assert validated is not None
        cost_curve_cache.clear()
        cost_curve_cache[cache_key] = validated
        return validated

    def _detect_smart_pitch(
        valid: np.ndarray,
        prof: dict[str, float],
        *,
        cost_curve: dict | None = None,
        allow_semitone: bool = False,
    ) -> tuple[int, float, float, dict]:
        """音色感知智能变调：默认纯八度 (-12/0/+12) 保持原曲伴奏原调，显式开启才允许非八度半音。"""
        keys = SMART_PITCH_KEYS if allow_semitone else OCTAVE_PITCH_KEYS
        return select_smart_pitch(valid, prof, cost_curve=cost_curve, keys=keys)

    send({"ready": True, "device": vc.config.device, "gpu": vc.config.gpu_name or ""})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            send({"ok": False, "error": "非法 JSON 命令"})
            continue

        cmd = msg.get("cmd")
        if cmd == "ping":
            send({"ok": True, "device": vc.config.device})
            continue
        if cmd == "quit":
            with contextlib.suppress(OSError):
                shutil.rmtree(snapshot_root, ignore_errors=True)
            send({"ok": True})
            break
        if cmd == "unload":
            index_cache.clear()
            vc.net_g = None
            vc.hubert_model = None
            vc.vc = None
            vc.loaded_model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            send({"ok": True})
            continue
        if cmd != "infer":
            send({"ok": False, "error": f"未知命令: {cmd}"})
            continue

        try:
            t0 = time.time()
            input_path = str(msg["input"])
            output_path = str(msg["output"])
            model_path = str(msg["model"])
            index_path = str(msg.get("index") or "")
            index_digest = str(msg.get("index_digest") or "")
            pitch_mode, effective_pitch, pitch_mode_source, repair_mode = resolve_pitch_request(msg)
            calibrated_profile = None
            if "pitch_calibration" in msg:
                if pitch_mode != "auto":
                    raise ValueError("pitch_calibration requires auto pitch mode")
                calibrated_profile = validate_pitch_calibration(model_path, msg["pitch_calibration"])
            legacy_request = (pitch_mode_source == "legacy" and "octave_repair" not in msg
                              and calibrated_profile is None)
            index_rate = float(msg.get("index_rate", 0.28))
            protect = float(msg.get("protect", 0.45))
            volume_envelope = float(msg.get("volume_envelope", 0.25))
            f0_method = str(msg.get("f0_method") or "rmvpe")
            formant_shifting = bool(msg.get("formant_shifting", False))
            formant_qfrency = float(msg.get("formant_qfrency", 1.0))
            formant_timbre = float(msg.get("formant_timbre", 1.0))
            embedder_model = str(msg.get("embedder_model") or "auto").strip()
            f0_autotune = bool(msg.get("f0_autotune", False))
            f0_autotune_strength = float(msg.get("f0_autotune_strength", 0.5))
            trim_silence = bool(msg.get("trim_silence", True))
            # Preserve acceptance/validation of the legacy field. Selection uses the model profile.
            if pitch_mode_source == "legacy":
                float(msg.get("auto_pitch_threshold_hz", 165.0))

            # 仅当 formant_timbre != 1.0 时 StftPitchShift 才真正偏移共振峰；
            # timbre=1.0 时仅改 quefrency 不会偏移共振峰，反而白白引入相位毛刺与 4 倍耗时。
            effective_formant = formant_shifting and abs(formant_timbre - 1.0) >= 0.01

            # 单句柄流式校验模型权重并加载不可变快照，彻底消除算哈希与加载之间的同路径换档 TOCTOU
            expected_model_sha = str(msg.get("checkpoint_sha256") or "").strip().lower()
            model_snap, model_sha = _snapshot_verified_file(model_path, expected_model_sha, "模型权重")
            try:
                model_identity = (str(Path(model_path).resolve()), model_sha)
                if getattr(vc, "_feiyu_model_identity", None) != model_identity:
                    vc.get_vc(str(model_snap), 0)
                    vc._feiyu_model_identity = model_identity
            finally:
                with contextlib.suppress(OSError):
                    model_snap.unlink(missing_ok=True)
            cpt_embedder = str((vc.cpt or {}).get("embedder_model") or "").strip()
            if cpt_embedder:
                resolved_embedder = cpt_embedder
            elif embedder_model and embedder_model.lower() != "auto":
                resolved_embedder = embedder_model
            else:
                resolved_embedder = "contentvec"
            if not vc.hubert_model or resolved_embedder != vc.last_embedder_model:
                print(f"[rvc-worker] 加载特征编码器: {resolved_embedder} (model={os.path.basename(model_path)})")
                vc.load_hubert(resolved_embedder, None)
                vc.last_embedder_model = resolved_embedder

            # 2. 先加载纯音频（不做 formant），裁剪首尾静音后再做 formant，大幅节省 CPU 时间
            audio = load_audio_infer(input_path, 16000, formant_shifting=False)
            audio_max = float(np.abs(audio).max()) / 0.95 if len(audio) else 0.0
            if audio_max > 1.0:
                audio = audio / audio_max

            lead_16k = 0
            tail_16k = 0
            if trim_silence:
                audio, lead_16k, tail_16k = _trim_leading_trailing_silence(audio, 16000)

            # 3. 音色感知智能变调（代价函数全候选网格搜索；非 F0 模型不支持音高引导）
            detected_f0_hz = 0.0
            detected_f0_p95_hz = 0.0
            model_f0_profile: dict[str, float] = {}
            profile_source = "not_used"
            pitch_selection: dict[str, Any] | None = None
            f0_summary = {"auto_selection": None, "inference": None}
            repair = {"mode": repair_mode, "auto_selection": None, "inference": None}
            if not vc.use_f0:
                if pitch_mode == "manual" and effective_pitch != 0:
                    raise ValueError("当前模型未启用音高引导（use_f0=False），不支持非零手动变调")
                effective_pitch = 0
                if pitch_mode == "auto":
                    pitch_selection = {
                        "algorithm": "cost_grid_v2",
                        "reason": "pitch_guidance_disabled",
                        "best_key": 0,
                    }
            elif pitch_mode == "auto":
                explicit_f0_prof = msg.get("model_f0_profile")
                if calibrated_profile is not None:
                    model_f0_profile, profile_source = calibrated_profile, "checkpoint_calibration"
                elif (
                    isinstance(explicit_f0_prof, dict)
                    and all(k in explicit_f0_prof for k in ("p10", "median", "p95", "p99"))
                ):
                    model_f0_profile = {k: float(explicit_f0_prof[k]) for k in ("p10", "median", "p95", "p99")}
                    profile_source = "request_f0_profile"
                elif msg.get("f0_profile_disabled"):
                    model_f0_profile, profile_source = dict(DEFAULT_FEMALE_PROFILE), "default_female"
                else:
                    model_f0_profile, profile_source = _load_model_f0_profile(model_path)
                cost_curve = None if msg.get("pitch_cost_curve_disabled") else _load_model_cost_curve(
                    model_path,
                    model_sha,
                    explicit_curve=msg.get("pitch_cost_curve"),
                    expected_curve_sha=str(msg.get("pitch_cost_curve_sha256") or ""),
                )
                selection_f0, repair["auto_selection"] = _sample_auto_f0(audio, repair_mode, legacy_request)
                f0_summary["auto_selection"] = summarize_f0(selection_f0)
                allow_semitone = bool(msg.get("auto_pitch_allow_semitone", False))
                delta, detected_f0_hz, detected_f0_p95_hz, pitch_selection = _detect_smart_pitch(
                    voiced_f0(selection_f0),
                    model_f0_profile,
                    cost_curve=cost_curve,
                    allow_semitone=allow_semitone,
                )
                effective_pitch = delta
                if delta:
                    shifted_p95 = round(detected_f0_p95_hz * (2.0 ** (delta / 12.0)), 1)
                    print(
                        f"[smart-pitch] 原唱({detected_f0_hz}/{detected_f0_p95_hz}Hz) → "
                        f"模型({model_f0_profile.get('median')}/{model_f0_profile.get('p95')}Hz) "
                        f"网格选调 {delta:+d} 半音（cost={pitch_selection.get('best_cost')} vs 原调={pitch_selection.get('original_cost')}，移调后高音 p95≈{shifted_p95}Hz）"
                    )
                else:
                    print(
                        f"[smart-pitch] 原唱({detected_f0_hz}/{detected_f0_p95_hz}Hz) 已契合模型舒适音域，保持原调 0"
                        f"（cost={pitch_selection.get('best_cost')}）"
                    )

            # 4. 只在裁剪后的有效人声段执行共振峰偏移（省 20~35% StftPitchShift CPU 时间）
            if effective_formant:
                from stftpitchshift import StftPitchShift
                shifter = StftPitchShift(1024, 32, 16000)
                audio = np.asarray(
                    shifter.shiftpitch(
                        audio,
                        factors=1,
                        quefrency=formant_qfrency * 1e-3,
                        distortion=formant_timbre,
                    ),
                    dtype=np.float32,
                ).flatten()

            # 4.5 捕获推理 F0，RMVPE 八度护栏只在本请求内生效。
            engine = vc.vc
            hop, pad = engine.window, engine.t_pad
            # Applio uses centered frames on reflected audio. Exclude both pads.
            real_frames = slice((pad + hop - 1) // hop, (pad + len(audio) + hop - 1) // hop)
            if not vc.use_f0:
                repair["inference"] = {"status": "pitch_guidance_disabled"}
            elif f0_method != "rmvpe":
                repair["inference"] = {"status": "unsupported_predictor"}

            @contextlib.contextmanager
            def capture_inference_f0():
                if not vc.use_f0:
                    yield
                    return
                original = engine.get_f0

                def capture(x, *args, **kwargs):
                    coarse, fine = original(x, *args, **kwargs)
                    f0_summary["inference"] = summarize_f0(fine[:len(x) // hop][real_frames])
                    return coarse, fine

                with contextlib.ExitStack() as restore:
                    if f0_method == "rmvpe":
                        predictor = _rmvpe()
                        original_rmvpe = predictor.get_f0

                        def guard(padded_audio, filter_radius=0.03):
                            f0 = original_rmvpe(padded_audio, filter_radius=filter_radius)
                            try:
                                f0, repair["inference"] = process_f0(
                                    f0, padded_audio, repair_mode, sample_rate=engine.sample_rate,
                                    hop=hop, frame_slice=real_frames,
                                )
                            except Exception:
                                repair["inference"] = {"status": "guard_failed", "changed_frames": 0}
                            folded = repair["inference"].get("folded_frames", 0)
                            if folded:
                                print(f"[f0-guard] 已自动折回 {folded} 帧倍频误识别异常高音")
                            return f0

                        predictor.get_f0 = guard
                        restore.callback(setattr, predictor, "get_f0", original_rmvpe)
                    engine.get_f0 = capture
                    restore.callback(setattr, engine, "get_f0", original)
                    yield

            # 5. 执行推理（单句柄不可变快照校验并复用缓存 FAISS index）
            file_index = index_path.strip().strip('"')
            has_expected_idx = bool(index_digest and index_digest != "no-index")
            if index_digest == "no-index" or (not file_index and not has_expected_idx):
                file_index = ""
                index_rate = 0.0
            elif not file_index or not os.path.isfile(file_index):
                if has_expected_idx:
                    raise RuntimeError("索引文件已缺失（与缓存摘要不一致），已中止本次推理")
                file_index = ""
                index_rate = 0.0
            orig_read = None
            idx_snap: Path | None = None
            effective_index_path = file_index
            if file_index and index_rate > 0:
                import faiss as _faiss_mod
                orig_read = _faiss_mod.read_index
                cached_idx, _, idx_snap = _get_cached_index(file_index, index_digest)
                if cached_idx is not None and idx_snap is not None:
                    # 推理期间把不可变快照路径传给 Applio，避免原索引被删导致静默关闭检索
                    effective_index_path = str(idx_snap)
                    _faiss_mod.read_index = lambda p, _c=cached_idx, _fp=effective_index_path: (
                        _c if p == _fp else orig_read(p)
                    )
            try:
                with capture_inference_f0():
                    audio_opt = engine.pipeline(
                        model=vc.hubert_model,
                        net_g=vc.net_g,
                        sid=0,
                        audio=audio,
                        pitch=effective_pitch,
                        f0_method=f0_method,
                        file_index=effective_index_path,
                        index_rate=index_rate,
                        pitch_guidance=vc.use_f0,
                        volume_envelope=volume_envelope,
                        version=vc.version,
                        protect=protect,
                        f0_autotune=f0_autotune,
                        f0_autotune_strength=f0_autotune_strength,
                        proposed_pitch=False,
                        proposed_pitch_threshold=155.0,
                    )
            finally:
                if orig_read is not None:
                    _faiss_mod.read_index = orig_read
                if idx_snap is not None:
                    with contextlib.suppress(OSError):
                        idx_snap.unlink(missing_ok=True)

            # 6. 按采样率比例补回首尾精确静音，保证与伴奏严格毫秒级对齐
            if lead_16k > 0 or tail_16k > 0:
                ratio = vc.tgt_sr / 16000.0
                lead_tgt = int(round(lead_16k * ratio))
                tail_tgt = int(round(tail_16k * ratio))
                parts = []
                if lead_tgt > 0:
                    parts.append(np.zeros(lead_tgt, dtype=audio_opt.dtype))
                parts.append(audio_opt)
                if tail_tgt > 0:
                    parts.append(np.zeros(tail_tgt, dtype=audio_opt.dtype))
                audio_opt = np.concatenate(parts)

            sf.write(output_path, audio_opt, vc.tgt_sr, format="WAV")
            del audio, audio_opt
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            send({
                "ok": True,
                "output": output_path,
                "elapsed": round(time.time() - t0, 2),
                "effective_pitch": effective_pitch,
                "use_f0": bool(vc.use_f0),
                "pitch_mode": pitch_mode,
                "pitch_mode_source": pitch_mode_source,
                "f0_summary": f0_summary,
                "model_f0_profile_source": profile_source,
                "octave_repair": repair,
                "detected_f0_hz": detected_f0_hz,
                "detected_f0_p95_hz": detected_f0_p95_hz,
                "model_f0_profile": model_f0_profile,
                "pitch_selection": pitch_selection,
                "trimmed_seconds": round((lead_16k + tail_16k) / 16000.0, 1),
                "tgt_sr": vc.tgt_sr,
                "embedder_model": resolved_embedder,
            })
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            gc.collect()
            if torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
            send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    if "--serve" in sys.argv:
        _serve_main()

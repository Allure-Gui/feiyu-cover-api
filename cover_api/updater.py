"""麦弦翻唱 API · 事务级零损增量自更新引擎（纯标准库，Windows / WSL2 / Linux 通用）。

核心保证：
1. 跨进程目录级文件锁（runtime/.update.lock），防止插件、独立脚本与重试并发写盘；
2. 严格白名单替换代码与脚本，绝对不动 runtime/、config.json、Cookie、模型权重、音频缓存与常唱曲库；
3. 版本强绑定（包内 __version__ 须非空且与目标标签严格一致）、默认禁止降级、防 ZipSlip 路径校验；
4. 可信摘要校验：有预期 SHA-256（或官方 Release 校验和）时强制比对，无摘要时仅直连官方 GitHub 源，不切未验签第三方镜像；
5. 全量变更清单（manifest.json）精确回滚：记录所有白名单目录的新增、覆盖与删除文件，回滚范围与覆盖范围严格一致；
6. 依赖变更前保存 pip freeze 快照，更新或启动失败时同步恢复旧依赖集合。
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterator

REPO_SLUG = "Allure-Gui/feiyu-cover-api"
GITHUB_LATEST_RELEASE_API = f"https://api.github.com/repos/{REPO_SLUG}/releases/latest"
GITHUB_TAG_RELEASE_API = f"https://api.github.com/repos/{REPO_SLUG}/releases/tags/{{tag}}"
PYPI_MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"

ALLOWED_TOP_DIRS = frozenset({"cover_api", "scripts", "tests", "assets"})
ALLOWED_TOP_FILES = frozenset({
    "requirements.txt",
    "config.example.json",
    "README.md",
    "CHANGELOG.md",
    "TRAINING_GUIDE.md",
    "LICENSE",
    "install.sh",
    "一键安装与启动.bat",
    "停止服务.bat",
    "一键更新.bat",
})
PRESERVED_REL_PATHS = frozenset({
    "config.json",
    "cover_api/config.json",
    "qq-cookie.txt",
    "cover_api/qq-cookie.txt",
    ".github-token.txt",
    "pinned_library.json",
})
PRESERVED_TOP_DIRS = frozenset({
    "runtime",
    ".venv",
    "venv",
    ".git",
    "data",
    "jobs",
    "cache",
    "models",
    "logs",
})

_VER_RE = re.compile(r'__version__\s*=\s*["\']([^"\']+)["\']')
_NUM_RE = re.compile(r"\d+")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def parse_semver(ver: str) -> tuple[int, ...]:
    """将 'v0.3.2' / '0.3.2-beta' 解析为可比较的整数元组。"""
    raw = (ver or "").strip().lstrip("vV")
    nums = [int(x) for x in _NUM_RE.findall(raw)[:4]]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)


def is_valid_semver(ver: str) -> bool:
    raw = (ver or "").strip().lstrip("vV")
    return bool(re.match(r"^\d+\.\d+(?:\.\d+)?(?:[.\-+][0-9A-Za-z._-]+)?$", raw))


def is_version_older(current: str, target: str) -> bool:
    if not current or not target:
        return False
    return parse_semver(current) < parse_semver(target)


def normalize_tag(ver_or_tag: str) -> str:
    clean = (ver_or_tag or "").strip()
    if not clean or clean == "main":
        return clean
    return clean if clean.startswith(("v", "V")) else f"v{clean}"


def detect_local_version(root: Path) -> str:
    init_file = root / "cover_api" / "__init__.py"
    if not init_file.is_file():
        return ""
    try:
        m = _VER_RE.search(init_file.read_text(encoding="utf-8", errors="ignore"))
        return m.group(1).strip() if m else ""
    except OSError:
        return ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_archive_sha256(zip_path: Path, expected_sha256: str) -> str:
    """校验归档文件 SHA-256；返回实际摘要，不匹配或格式非法立即抛异常。"""
    actual = sha256_file(zip_path)
    exp = (expected_sha256 or "").strip().lower()
    if exp:
        if not _SHA256_RE.fullmatch(exp):
            raise RuntimeError(f"预期的 SHA-256 摘要格式非法：{expected_sha256!r}")
        if actual != exp:
            raise RuntimeError(f"更新包校验和不一致（预期 {exp[:12]}…，实际 {actual[:12]}…），已拒绝安装")
    return actual


def validate_package_version(
    pkg_version: str,
    *,
    target_tag: str = "",
    old_version: str = "",
    allow_downgrade: bool = False,
) -> str:
    """在备份与写盘前强制校验包内版本与目标标签绑定及防降级规则。"""
    ver = (pkg_version or "").strip()
    if not ver or not is_valid_semver(ver):
        raise RuntimeError(f"更新包内缺少合法版本号（__version__={pkg_version!r}），已拒绝安装")

    tag = (target_tag or "").strip()
    if tag and tag.lower() != "main":
        if not is_valid_semver(tag):
            raise RuntimeError(f"目标标签格式无效：{target_tag!r}")
        if parse_semver(ver) != parse_semver(tag):
            raise RuntimeError(f"更新包版本（v{ver}）与请求目标标签（{tag}）不一致，已拒绝安装")

    if not allow_downgrade and old_version and is_valid_semver(old_version):
        if parse_semver(ver) < parse_semver(old_version):
            raise RuntimeError(f"检测到版本降级（当前 v{old_version} -> 目标 v{ver}），默认已拦截；如需降级请显式允许")

    return ver


def _requirements_fingerprint(path: Path) -> str:
    """对 requirements.txt 做换行符与注释规范化后再算 SHA-256，避免 Windows CRLF/LF 误触发 pip。"""
    if not path.is_file():
        return ""
    lines = [
        ln.strip()
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _is_preserved(rel_posix: str) -> bool:
    norm = rel_posix.strip("/")
    if not norm:
        return True
    parts = norm.split("/")
    if parts[0] in PRESERVED_TOP_DIRS:
        return True
    if "__pycache__" in parts or norm.endswith((".pyc", ".pyo")):
        return True
    return norm in PRESERVED_REL_PATHS


def _is_allowed_rel(rel_posix: str) -> bool:
    norm = rel_posix.strip("/")
    if not norm or _is_preserved(norm):
        return False
    parts = norm.split("/")
    if len(parts) == 1:
        return parts[0] in ALLOWED_TOP_FILES
    return parts[0] in ALLOWED_TOP_DIRS


@contextlib.contextmanager
def directory_update_lock(root: Path, *, ttl_seconds: float = 600.0) -> Iterator[Path]:
    """跨 Windows 与 WSL 9P 共同生效的原子目录互斥锁（不自动抢占活跃锁，仅所有者可释放）。"""
    import uuid

    parent = root / "runtime"
    parent.mkdir(parents=True, exist_ok=True)
    lock_dir = parent / ".update.lock.d"
    owner_token = uuid.uuid4().hex
    try:
        os.mkdir(lock_dir)
    except FileExistsError as exc:
        raise RuntimeError(
            f"当前后端目录已有更新锁（{lock_dir}）；请等待现有更新完成，若确认无更新进程在运行可手动删除该锁目录后重试"
        ) from exc
    meta_file = lock_dir / "owner.json"
    try:
        meta = {
            "token": owner_token,
            "pid": os.getpid(),
            "side": "windows" if os.name == "nt" else "posix",
            "ts": time.time(),
            "ttl_seconds": float(ttl_seconds),
        }
        with contextlib.suppress(OSError):
            meta_file.write_text(json.dumps(meta), encoding="utf-8")
        yield lock_dir
    finally:
        # 仅当锁目录仍归属当前 owner_token 时才释放，杜绝误删其他更新会话的锁
        can_release = False
        try:
            if meta_file.is_file():
                can_release = json.loads(meta_file.read_text(encoding="utf-8")).get("token") == owner_token
            elif lock_dir.is_dir():
                can_release = True
        except Exception:  # noqa: BLE001
            can_release = False
        if can_release:
            shutil.rmtree(lock_dir, ignore_errors=True)


def check_git_dirty(root: Path) -> tuple[bool, str]:
    if not (root / ".git").exists():
        return False, ""
    git = shutil.which("git")
    if not git:
        return False, ""
    try:
        res = subprocess.run(
            [git, "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=6,
            check=False,
        )
        if res.returncode != 0:
            return False, ""
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if lines:
            preview = ", ".join(lines[:4])
            if len(lines) > 4:
                preview += f" 等共 {len(lines)} 项"
            return True, preview
    except Exception:  # noqa: BLE001
        return False, ""
    return False, ""


def _parse_sha256_from_release(data: dict[str, Any], tag: str) -> str:
    """从官方 GitHub Release 正文或校验和资产中提取可信 SHA-256（若发布页附带）。"""
    body = str(data.get("body") or "")
    m = re.search(r"(?:source[_\-\s]*zip|archive|sha256)\s*[:=]\s*`?([0-9a-fA-F]{64})`?", body, re.I)
    if m:
        return m.group(1).lower()
    assets = data.get("assets") or []
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        name = str(asset.get("name") or "").lower()
        dl = str(asset.get("browser_download_url") or "")
        if dl and name in ("sha256sums.txt", "sha256sums", f"{tag.lower()}.sha256"):
            try:
                req = urllib.request.Request(dl, headers={"User-Agent": "MaiChord-Updater"})
                with urllib.request.urlopen(req, timeout=6.0) as resp:
                    txt = resp.read().decode("utf-8", errors="ignore")
                for line in txt.splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 2 and _SHA256_RE.fullmatch(parts[0]):
                        if parts[1].lower().endswith(".zip"):
                            return parts[0].lower()
            except Exception:  # noqa: BLE001
                pass
    return ""


def fetch_release_metadata(tag: str = "", timeout: float = 8.0) -> dict[str, str]:
    """直连官方 GitHub API 查询 Release 元信息与可选可信 SHA-256。"""
    clean_tag = normalize_tag(tag) if tag else ""
    url = GITHUB_TAG_RELEASE_API.format(tag=clean_tag) if (clean_tag and clean_tag != "main") else GITHUB_LATEST_RELEASE_API
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "MaiChord-Updater",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    resolved_tag = str(data.get("tag_name") or clean_tag).strip()
    if not resolved_tag:
        raise RuntimeError("远端 Release 缺少 tag_name")
    return {
        "tag": resolved_tag,
        "version": resolved_tag.lstrip("vV"),
        "name": str(data.get("name") or resolved_tag),
        "html_url": str(data.get("html_url") or f"https://github.com/{REPO_SLUG}/releases/tag/{resolved_tag}"),
        "sha256": _parse_sha256_from_release(data, resolved_tag),
    }


def fetch_latest_release(timeout: float = 8.0) -> dict[str, str]:
    return fetch_release_metadata("", timeout=timeout)


def _candidate_zip_urls(tag: str, *, use_mirror: bool = True, has_trusted_sha256: bool = False) -> list[str]:
    """生成下载候选地址：无预期 SHA-256 校验时仅允许直连官方 GitHub，禁止未验签第三方镜像。"""
    clean = (tag or "main").strip()
    if clean == "main":
        base = f"https://github.com/{REPO_SLUG}/archive/refs/heads/main.zip"
    else:
        t = normalize_tag(clean)
        base = f"https://github.com/{REPO_SLUG}/archive/refs/tags/{t}.zip"
    urls = [base]
    if use_mirror and has_trusted_sha256:
        urls.append(f"https://gh-proxy.com/{base}")
    return urls


def download_release_zip(
    tag: str,
    dest_zip: Path,
    *,
    use_mirror: bool = True,
    expected_sha256: str = "",
    timeout: float = 45.0,
) -> str:
    """下载目标版本源码 ZIP 并校验压缩包完整性与可信摘要，返回命中的 URL。"""
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    exp = (expected_sha256 or "").strip().lower()
    if exp and not _SHA256_RE.fullmatch(exp):
        raise RuntimeError(f"预期的 SHA-256 摘要格式非法：{expected_sha256!r}")
    urls = _candidate_zip_urls(tag, use_mirror=use_mirror, has_trusted_sha256=bool(exp))
    last_err: Exception | None = None
    for url in urls:
        tmp = dest_zip.with_suffix(".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MaiChord-Updater"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out, length=65536)
            if not zipfile.is_zipfile(tmp):
                raise RuntimeError("下载的文件不是有效的 ZIP 归档")
            if exp:
                verify_archive_sha256(tmp, exp)
            os.replace(tmp, dest_zip)
            return url
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f"下载后端更新包（{tag}）失败：{last_err}")


def extract_validated_source(zip_path: Path, stage_dir: Path) -> Path:
    """防 ZipSlip 安全解压源码包并校验核心入口文件存在，返回源码根目录。"""
    stage_dir.mkdir(parents=True, exist_ok=True)
    resolved_stage = stage_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if not names:
            raise RuntimeError("更新包为空")
        for info in zf.infolist():
            raw_name = info.filename.replace("\\", "/")
            if raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name):
                raise RuntimeError(f"更新包包含非法绝对路径：{info.filename}")
            parts = [p for p in raw_name.split("/") if p]
            if any(p == ".." for p in parts):
                raise RuntimeError(f"更新包包含越界路径：{info.filename}")
            # 拒绝归档内的符号链接条目
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise RuntimeError(f"更新包包含不支持的符号链接条目：{info.filename}")
            target = (resolved_stage / Path(*parts)).resolve()
            try:
                target.relative_to(resolved_stage)
            except ValueError as exc:
                raise RuntimeError(f"更新包路径越界：{info.filename}") from exc
            if info.is_dir() or raw_name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

    entries = [p for p in resolved_stage.iterdir() if p.is_dir()]
    if (resolved_stage / "cover_api" / "app.py").is_file():
        src_root = resolved_stage
    elif len(entries) == 1 and (entries[0] / "cover_api" / "app.py").is_file():
        src_root = entries[0]
    else:
        raise RuntimeError("更新包结构异常：未找到 cover_api/app.py")
    if not (src_root / "cover_api" / "__init__.py").is_file():
        raise RuntimeError("更新包结构异常：未找到 cover_api/__init__.py")
    return src_root


def _collect_allowed_files(root: Path) -> set[str]:
    rels: set[str] = set()
    for fname in ALLOWED_TOP_FILES:
        if (root / fname).is_file() and _is_allowed_rel(fname):
            rels.add(fname)
    for dname in ALLOWED_TOP_DIRS:
        sdir = root / dname
        if not sdir.is_dir():
            continue
        for p in sdir.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if _is_allowed_rel(rel):
                rels.add(rel)
    return rels


def create_backup(root: Path, old_version: str = "") -> Path:
    """备份白名单范围内的全部现有托管文件到 runtime/.backup_<ver>_<ts>/（绝对不动用户数据与 venv）。"""
    safe_ver = re.sub(r"[^0-9A-Za-z._-]", "_", old_version or "unknown")
    ts = time.strftime("%Y%m%d_%H%M%S")
    backup_dir = root / "runtime" / f".backup_{safe_ver}_{ts}"
    suffix = 0
    while backup_dir.exists():
        suffix += 1
        backup_dir = root / "runtime" / f".backup_{safe_ver}_{ts}_{suffix}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    files_root = backup_dir / "files"
    files_root.mkdir(parents=True, exist_ok=True)
    backed: list[str] = []
    for rel in sorted(_collect_allowed_files(root)):
        src = root / rel
        dst = files_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        backed.append(rel)

    manifest = {
        "old_version": old_version,
        "backed_up": backed,
        "added": [],
        "overwritten": [],
        "removed": [],
        "pip_freeze_saved": False,
    }
    (backup_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return backup_dir


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.upd.{os.getpid()}.tmp"
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()


def _prune_empty_parents(path: Path, stop_root: Path) -> None:
    cur = path.parent
    stop = stop_root.resolve()
    while cur.resolve() != stop:
        try:
            cur.rmdir()
        except OSError:
            break
        cur = cur.parent


def restore_backup(root: Path, backup_dir: Path) -> int:
    """按 manifest.json 精确逆操作回滚：删除全部本次新增文件，还原全部覆盖与删除的旧文件。"""
    if not backup_dir.is_dir():
        raise RuntimeError(f"备份目录不存在：{backup_dir}")
    manifest_path = backup_dir / "manifest.json"
    files_root = backup_dir / "files" if (backup_dir / "files").is_dir() else backup_dir
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        with contextlib.suppress(Exception):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1) 删除全部本次新增文件（涵盖 assets/、tests/、scripts/、cover_api/ 与顶层白名单文件）
    added_list = list(manifest.get("added") or [])
    backed_set = set(manifest.get("backed_up") or [])
    for rel in added_list:
        if _is_allowed_rel(rel):
            target = root / rel
            if target.is_file():
                with contextlib.suppress(OSError):
                    target.unlink()
                    _prune_empty_parents(target, root)

    # 兜底：若存在未记录在 backed_up 的残留允许文件，也一并清理使目录精确回到更新前状态
    if backed_set:
        for rel in sorted(_collect_allowed_files(root)):
            if rel not in backed_set:
                target = root / rel
                with contextlib.suppress(OSError):
                    target.unlink()
                    _prune_empty_parents(target, root)

    # 2) 还原全部旧文件
    restored = 0
    for p in files_root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(files_root).as_posix()
        if rel == "manifest.json" or not _is_allowed_rel(rel):
            continue
        _atomic_copy(p, root / rel)
        restored += 1
    return restored


def apply_whitelist_update(
    src_root: Path,
    dest_root: Path,
    *,
    backup_dir: Path | None = None,
) -> dict[str, Any]:
    """按严格白名单将 src_root 同步到 dest_root，并把完整新增/覆盖/删除清单写入 backup_dir/manifest.json。"""
    old_req_hash = _requirements_fingerprint(dest_root / "requirements.txt")
    existing_before = _collect_allowed_files(dest_root)
    src_rels = _collect_allowed_files(src_root)

    added: list[str] = []
    overwritten: list[str] = []
    for rel in sorted(src_rels):
        if rel in existing_before:
            overwritten.append(rel)
        else:
            added.append(rel)
        _atomic_copy(src_root / rel, dest_root / rel)

    # 清理全部白名单目录下旧版已移除的托管文件（严格排除 PRESERVED 路径）
    removed: list[str] = []
    for rel in sorted(existing_before - src_rels):
        if _is_allowed_rel(rel):
            target = dest_root / rel
            if target.is_file():
                with contextlib.suppress(OSError):
                    target.unlink()
                    _prune_empty_parents(target, dest_root)
                    removed.append(rel)

    if backup_dir is not None and backup_dir.is_dir():
        manifest_path = backup_dir / "manifest.json"
        manifest: dict[str, Any] = {}
        if manifest_path.is_file():
            with contextlib.suppress(Exception):
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["added"] = added
        manifest["overwritten"] = overwritten
        manifest["removed"] = removed
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    new_req_hash = _requirements_fingerprint(dest_root / "requirements.txt")
    return {
        "updated_files": len(added) + len(overwritten),
        "added_files": added,
        "overwritten_files": overwritten,
        "removed_files": len(removed),
        "removed_list": removed,
        "requirements_changed": bool(new_req_hash and new_req_hash != old_req_hash),
        "new_version": detect_local_version(dest_root),
    }


def _find_service_python(root: Path) -> Path | None:
    cands = [
        root / "runtime" / "service-venv" / "Scripts" / "python.exe",
        root / "runtime" / "service-venv" / "bin" / "python",
        root / ".venv" / "Scripts" / "python.exe",
        root / ".venv" / "bin" / "python",
    ]
    for p in cands:
        if p.is_file():
            return p
    return None


def _parse_freeze_packages(text: str) -> dict[str, str]:
    pkgs: dict[str, str] = {}
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or "==" not in s:
            continue
        name, ver = s.split("==", 1)
        pkgs[name.strip().lower()] = f"{name.strip()}=={ver.strip()}"
    return pkgs


def capture_pip_freeze(py: Path, backup_dir: Path) -> Path | None:
    res = subprocess.run([str(py), "-m", "pip", "freeze"], capture_output=True, text=True, timeout=60, check=False)
    if res.returncode != 0:
        return None
    freeze_file = backup_dir / "pip_freeze_before.txt"
    freeze_file.write_text(res.stdout, encoding="utf-8")
    manifest_path = backup_dir / "manifest.json"
    if manifest_path.is_file():
        with contextlib.suppress(Exception):
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            m["pip_freeze_saved"] = True
            manifest_path.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    return freeze_file


def restore_service_requirements(
    root: Path,
    backup_dir: Path,
    *,
    use_mirror: bool = True,
    service_python: Path | None = None,
) -> bool:
    """根据更新前保存的 pip_freeze_before.txt 恢复 service-venv 依赖并严格校验退出码与结果。"""
    freeze_file = backup_dir / "pip_freeze_before.txt"
    if not freeze_file.is_file():
        return False
    py = service_python or _find_service_python(root)
    if py is None or not py.is_file():
        return False
    before_pkgs = _parse_freeze_packages(freeze_file.read_text(encoding="utf-8", errors="ignore"))
    cur_res = subprocess.run([str(py), "-m", "pip", "freeze"], capture_output=True, text=True, timeout=60, check=False)
    if cur_res.returncode != 0:
        return False
    after_pkgs = _parse_freeze_packages(cur_res.stdout)

    extra_names = sorted(set(after_pkgs) - set(before_pkgs))
    changed_specs = [spec for name, spec in before_pkgs.items() if after_pkgs.get(name) != spec]

    if changed_specs:
        argv = [str(py), "-m", "pip", "install", "--no-deps", *changed_specs]
        if use_mirror:
            argv.extend(["-i", PYPI_MIRROR])
        r_inst = subprocess.run(argv, cwd=str(root), capture_output=True, text=True, timeout=300, check=False)
        if r_inst.returncode != 0:
            return False
    if extra_names:
        r_un = subprocess.run(
            [str(py), "-m", "pip", "uninstall", "-y", *extra_names],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if r_un.returncode != 0:
            return False

    verify = subprocess.run([str(py), "-m", "pip", "freeze"], capture_output=True, text=True, timeout=60, check=False)
    if verify.returncode != 0:
        return False
    final_pkgs = _parse_freeze_packages(verify.stdout)
    return all(final_pkgs.get(name) == spec for name, spec in before_pkgs.items()) and not (
        set(final_pkgs) - set(before_pkgs)
    )


def sync_service_requirements(
    root: Path,
    *,
    use_mirror: bool = True,
    service_python: Path | None = None,
    backup_dir: Path | None = None,
) -> bool:
    """对现有 API service-venv 增量安装 requirements.txt（安装前必须成功保存 freeze 快照）。"""
    req_file = root / "requirements.txt"
    if not req_file.is_file():
        return False
    py = service_python or _find_service_python(root)
    if py is None or not py.is_file():
        return False
    if backup_dir is not None and backup_dir.is_dir():
        if capture_pip_freeze(py, backup_dir) is None:
            raise RuntimeError("保存当前虚拟环境依赖快照（pip freeze）失败，为保证可回滚已中止依赖变更")
    argv = [str(py), "-m", "pip", "install", "-r", str(req_file)]
    if use_mirror:
        argv.extend(["-i", PYPI_MIRROR])
    res = subprocess.run(argv, cwd=str(root), capture_output=True, text=True, timeout=300, check=False)
    if res.returncode != 0:
        err_tail = (res.stderr or res.stdout or "").strip()[-300:]
        raise RuntimeError(f"增量更新 API 依赖失败（退出码 {res.returncode}）：{err_tail}")
    return True


def perform_update(
    root: Path,
    *,
    target_tag: str = "",
    use_mirror: bool = True,
    force: bool = False,
    allow_downgrade: bool = False,
    expected_sha256: str = "",
    skip_pip: bool = False,
    zip_path: Path | None = None,
    service_python: Path | None = None,
    acquire_lock: bool = True,
) -> dict[str, Any]:
    """执行一次完整的事务级零损增量更新（含目录锁、版本绑定、摘要校验、全量清单备份与失败回滚）。"""
    root = root.resolve()
    if not (root / "cover_api" / "app.py").is_file():
        raise RuntimeError(f"目录 {root} 不是有效的 feiyu-cover-api 根目录")

    lock_cm = directory_update_lock(root) if acquire_lock else contextlib.nullcontext()
    with lock_cm:
        if not force:
            dirty, detail = check_git_dirty(root)
            if dirty:
                raise RuntimeError(
                    f"检测到本地 Git 仓库有未提交改动（{detail}），已停止自动覆盖以防丢失修改；"
                    "请先提交/暂存或手动更新"
                )

        old_version = detect_local_version(root)
        release_info: dict[str, str] = {}
        sha_to_verify = (expected_sha256 or "").strip().lower()
        if zip_path is None:
            if not target_tag:
                release_info = fetch_latest_release()
                target_tag = release_info["tag"]
                sha_to_verify = sha_to_verify or release_info.get("sha256", "")
            elif not sha_to_verify and target_tag.lower() != "main":
                with contextlib.suppress(Exception):
                    release_info = fetch_release_metadata(target_tag)
                    sha_to_verify = release_info.get("sha256", "")

        backup_dir: Path | None = None
        with tempfile.TemporaryDirectory(prefix="feiyu-api-upd-") as tmp:
            tmp_dir = Path(tmp)
            archive = zip_path
            downloaded_from = ""
            if archive is None:
                archive = tmp_dir / "release.zip"
                downloaded_from = download_release_zip(
                    target_tag,
                    archive,
                    use_mirror=use_mirror,
                    expected_sha256=sha_to_verify,
                )
            elif sha_to_verify:
                verify_archive_sha256(archive, sha_to_verify)

            actual_sha256 = sha256_file(archive)
            src_root = extract_validated_source(archive, tmp_dir / "src")
            pkg_version = validate_package_version(
                detect_local_version(src_root),
                target_tag=target_tag,
                old_version=old_version,
                allow_downgrade=allow_downgrade,
            )

            backup_dir = create_backup(root, old_version)
            pip_ran = False
            try:
                summary = apply_whitelist_update(src_root, root, backup_dir=backup_dir)
                if summary["requirements_changed"] and not skip_pip:
                    pip_ran = sync_service_requirements(
                        root,
                        use_mirror=use_mirror,
                        service_python=service_python,
                        backup_dir=backup_dir,
                    )
            except Exception:
                if backup_dir and backup_dir.is_dir():
                    with contextlib.suppress(Exception):
                        restore_backup(root, backup_dir)
                    with contextlib.suppress(Exception):
                        restore_service_requirements(
                            root,
                            backup_dir,
                            use_mirror=use_mirror,
                            service_python=service_python,
                        )
                raise

        return {
            "ok": True,
            "old_version": old_version,
            "new_version": summary["new_version"] or pkg_version,
            "target_tag": target_tag or f"v{pkg_version}",
            "archive_sha256": actual_sha256,
            "downloaded_from": downloaded_from,
            "backup_dir": str(backup_dir) if backup_dir else "",
            "updated_files": summary["updated_files"],
            "removed_files": summary["removed_files"],
            "requirements_changed": summary["requirements_changed"],
            "pip_ran": pip_ran,
            "release_url": release_info.get("html_url", ""),
        }

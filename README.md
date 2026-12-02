<div align="center">
  <img src="assets/banner-api.webp" width="820" alt="麦弦翻唱 API">

  <br>
  <img src="assets/icon.png" width="76" alt="麦弦图标">
  <h1>麦弦翻唱 API (MaiChord Cover API)</h1>
  <p>面向 MaiBot 麦弦插件的本地 AI 翻唱与音色训练 HTTP 服务，集成多平台音源检索、Mel-Band RoFormer 人声分离、RVC 按需推理与母带混音。</p>

  <p>
    <img src="https://img.shields.io/badge/Version-v0.3.2-3B7DD8?style=for-the-badge&labelColor=24344D" alt="Version v0.3.2">
    <img src="https://img.shields.io/badge/Separator-Mel--Band%20RoFormer-E87A64?style=for-the-badge&labelColor=24344D" alt="RoFormer">
    <img src="https://img.shields.io/badge/RVC-spin--v2%20%2B%20RefineGAN-4FA374?style=for-the-badge&labelColor=24344D" alt="RefineGAN">
    <img src="https://img.shields.io/badge/VRAM-8GB%20%E5%8F%8B%E5%A5%BD%20%C2%B7%20%E7%A9%BA%E9%97%B20MB-E8B44C?style=for-the-badge&labelColor=24344D" alt="8GB VRAM">
  </p>

  <p>
    <a href="TRAINING_GUIDE.md">部署与音色训练指南</a>
    &nbsp;·&nbsp;
    <a href="#更新方式">更新方式</a>
    &nbsp;·&nbsp;
    <a href="https://github.com/Allure-Gui/feiyu-cover-plugin">配套 MaiBot 插件「麦弦」</a>
    &nbsp;·&nbsp;
    <a href="CHANGELOG.md">更新日志</a>
  </p>
</div>

<p align="center">
  <img src="assets/wave-divider.svg" width="100%" alt="divider">
</p>

<div align="center">
  <img src="assets/pipeline-sketch.svg" width="880" alt="音频处理流程">
</div>

<br>

> [!NOTE]
> 本仓库为独立运行的翻唱与训练后端服务，可配合 [feiyu-cover-plugin](https://github.com/Allure-Gui/feiyu-cover-plugin)（麦弦插件）使用，也可直接通过 HTTP 接口调用。服务启动后，可在浏览器访问 `http://127.0.0.1:19655/studio` 上传音频提取干声，或访问 `http://127.0.0.1:19655/models/import-page` 拖拽导入现成的 RVC 模型。

<p align="center">
  <img src="assets/wave-divider.svg" width="100%" alt="divider">
</p>

## 核心特性

| 模块 | 说明 |
|---|---|
| **跨平台一键部署** | 支持 Windows 原生、Windows WSL2 与 Linux。运行 `一键安装与启动.bat`（或 `bash install.sh`）即可自动完成显卡检测、便携版 FFmpeg 获取、三套隔离环境创建、Applio 源码与 RoFormer 权重下载及默认配置生成，支持断点续装。 |
| **Mel-Band RoFormer 分离与提纯** | 默认使用 `vocals_mel_band_roformer.ckpt`（SDR 12.6 dB），本地存在去和声或去混响权重时自动启用二段提纯；8GB 桌面护航档整曲含三段提纯约 90–155 秒、60 秒快速试听约 20–35 秒，高显存卡切换「均衡加速 / 满血算力」档位可提速至 30–60 秒；遇到 OOM 自动降级重试，并兼容 Demucs。 |
| **多平台音源与常唱曲库** | 自动搜歌并发混入 B 站音乐区完整版，并自动识别 VIP、无版权与短片段条目以便优选完整原曲；支持将已完成任务的分离缓存一键设为「常唱曲库」常驻保护，在自动或手动清理缓存时自动豁免。 |
| **三级缓存与显卡算力档位** | 内置分离 / RVC 干声 / 成品三级原子缓存，同配置命中秒级出声；支持通过 `/system/compute` 在 `eco`（8GB 桌面护航）、`balanced`（12–16GB 均衡加速）、`turbo`（24GB+ 满血算力，分离期间保持 RVC 常驻零冷启）之间一键切换。 |
| **按需 RVC 推理与外部模型导入** | 空闲待机显存占用为 **0 MB**，任务到达时按需加载并在闲置 180 秒后自动释放；自动识别 `.pth` 编码器（`spin-v2` / `contentvec`），兼容无 `.index` 模型；支持导入外部 RVC WebUI / Applio 推理模型（`.pth` / `.zip` / 目录）。 |
| **纯八度自适应变调与混音** | 默认采用纯八度（`-12 / 0 / +12`）自适应变调以保留原伴奏原味（也可按需开启半音跟调），内置 RMVPE 倍频折回与高音保护；采用 ITU EBU R128 门控 LUFS 配平、双级压缩与轻度侧链让位，支持多种混音风格及 `for_qq=1` QQ 语音防抽吸专调。 |
| **干声工坊（`/studio`）** | 提供浏览器拖拽上传页、后台干声提取、素材声纹体检、无损静音清洗与 Applio 四步训练（轮数上限 800）；分离与训练前自动释放 RVC 显存并确保整棵子进程树干净退出。 |

<p align="center">
  <img src="assets/wave-divider.svg" width="100%" alt="divider">
</p>

## 快速部署

支持 **Windows 原生环境**、**Windows WSL2** 与 **Linux**。API `v0.3.2` 配套麦弦插件 `v0.2.3`（兼容 `v0.2.2+`）。

### 方式一：Windows 一键安装与启动（推荐）

先安装 **Python 3.10–3.12**（安装时勾选 `Add Python to PATH`），首次部署保持联网。

1. 前往 [Releases](https://github.com/Allure-Gui/feiyu-cover-api/releases) 下载最新版本源码包（或 `git clone` 本仓库），解压至**纯英文路径**（例如 `D:\feiyu-cover-api`）。
2. 双击根目录下的 **`一键安装与启动.bat`**（支持断点续装，默认使用清华 PyPI 镜像），脚本将自动完成以下 5 步并拉起服务：
   - 检测 NVIDIA GPU 环境（无独显自动回退 CPU 模式），缺失 FFmpeg 时自动下载便携版至 `runtime/ffmpeg`；
   - 在 `runtime/` 下创建相互隔离的三套虚拟环境：`service-venv`（API 主服务）、`sep-venv`（人声分离）与 `rvc-venv`（Applio RVC 推理与训练）；
   - 预下载 Mel-Band RoFormer 权重（约 870 MB）并拉取 Applio 源码（无 Git 时自动改走源码包）；
   - 基于 `config.example.json` 生成开箱即用的 `config.json`（若已存在则自动保留不覆盖）；
   - 启动本地 API 服务。
3. 控制台输出 `http://127.0.0.1:19655` 即表示服务就绪：
   - 在 MaiBot 麦弦插件设置页中将「API 文件夹路径」填写为该目录（包含 `.bat`、`scripts/`、`cover_api/` 与 `config.example.json` 的目录）并开启「自动拉起本地服务」，即可由插件托管启停；
   - 浏览器访问 `http://127.0.0.1:19655/studio` 可上传音频提取干声，访问 `http://127.0.0.1:19655/models/import-page` 可拖拽导入外部模型；
   - 后续升级可直接双击根目录 **`一键更新.bat`**（或在麦弦插件页面点击「一键更新后端」），将自动保留全部虚拟环境、模型、配置与常唱曲库；
   - 如需手动停止服务，可运行根目录下的 `停止服务.bat`。

<details>
<summary>维护者如何检查 Windows 源码包</summary>

GitHub 按 API 标签对应的提交生成源码 ZIP。安装器从解压目录直接运行 `cover_api.app:app`。发布前在候选提交中用 `git ls-tree -r --name-only HEAD -- cover_api scripts` 核对新增模块，再用 `git archive --format=zip --prefix=feiyu-cover-api/ -o ../feiyu-cover-api-check.zip HEAD` 导出候选包。在新目录解压运行 `一键安装与启动.bat --check` 可核对 Python 和启动器。安装后请求 `GET /health` 核对服务版本 `0.3.2`。归档须包含新增模块（如 `cover_api/library.py`、`cover_api/updater.py`、`cover_api/rvc_pitch.py`、`cover_api/lead_rescue.py`、`cover_api/render_cache.py`、`cover_api/source_uploads.py`、`cover_api/qq_recording.py` 与 `cover_api/tuning_audio.py`），并排除 `runtime/`、个人 `config.json`、Cookie、音频缓存及模型权重。

</details>

### 方式二：Linux / WSL2 一键安装与启动

先确保系统已安装基础工具：
```bash
sudo apt update && sudo apt install -y python3 python3-venv python3-pip git ffmpeg
```
然后克隆并运行一键脚本（与 Windows 一键包执行相同的 5 步隔离安装流程）：
```bash
git clone https://github.com/Allure-Gui/feiyu-cover-api.git
cd feiyu-cover-api
bash install.sh
```
> 常用参数：`bash install.sh --update`（无损增量更新代码与依赖）、`--check`（仅检查环境）、`--install-only`（仅安装不启动）、`--start-only`（跳过安装直接启动）、`--no-mirror`（不使用国内镜像源）。

### 方式三：手动部署（与一键包目录结构对齐）

<details>
<summary><b>展开手动安装步骤与冒烟测试</b></summary>

<br>

手动部署与一键包同样采用「**API 服务 + 人声分离 + RVC (Applio)**」三套隔离环境，避免依赖冲突（详细训练环境说明请参阅 [TRAINING_GUIDE.md](TRAINING_GUIDE.md)）：

1. **准备基础依赖**：安装 Python 3.10–3.12 与 `ffmpeg` / `ffprobe` 并确保可在终端调用。
2. **安装 API 主服务环境**：
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```
3. **准备人声分离环境与 RVC 环境**：
   - **人声分离环境**：创建独立虚拟环境，按显卡环境安装 `torch`、`torchaudio` 及 `audio-separator>=0.48.0 onnxruntime soundfile numpy`，并预下载主分离权重 `vocals_mel_band_roformer.ckpt`；
   - **RVC 环境**：克隆 [Applio](https://github.com/IAHispano/Applio)，创建独立虚拟环境并安装 PyTorch 与 Applio `requirements.txt`。
4. **配置并启动服务**：
   ```bash
   cp config.example.json config.json
   ```
   编辑 `config.json`，按实际路径填写 `rvc.python`、`rvc.cwd`、`rvc.models_dir`、`separate.python`、`separate.model_dir` 及 `mix.ffmpeg` / `mix.ffprobe`（Windows 可直接填完整 `.exe` 路径），随后启动服务：
   ```bash
   .venv/bin/python -m uvicorn cover_api.app:app --host 0.0.0.0 --port 19655
   ```
5. **运行无 GPU 冒烟测试（20 项接口校验）**：
   ```bash
   PYTHONPATH=. .venv/bin/python cover_api/test_smoke.py
   ```
   确认 `GET http://127.0.0.1:19655/health` 返回 `version: "0.3.2"` 即可接入麦弦插件。

</details>

<p align="center">
  <img src="assets/wave-divider.svg" width="100%" alt="divider">
</p>

## 更新方式

后端支持**白名单无损增量更新**：只同步源码文件并在 `requirements.txt` 变化时增量更新主服务依赖，**绝不覆盖** `runtime/`（全部三套虚拟环境、FFmpeg、Applio 与分离权重）、`config.json`、`qq-cookie.txt`、外部 RVC 模型、三级音频缓存及常唱曲库（`pinned_library.json`）。

> [!TIP]
> **失败自动回滚**：使用一键更新时，系统会自动将旧版源码与依赖快照备份至 `runtime/.update_backups/`；若新版启动或 `/health` 版本校验未通过，将自动回滚至更新前版本。

### 方式一：在麦弦插件页面一键更新（推荐，本机托管）

适合已在 MaiBot 麦弦插件（`v0.2.3+`）设置页填写了本机「API 文件夹路径」的用户（同样支持直接升级 `v0.3.1` 及更早版本后端）：

1. 当检测到后端版本落后或接口版本冲突时，插件设置页与 WebUI 顶栏（或冲突引导弹窗）会自动提示更新。
2. 点击 **「一键更新后端」**，插件将自动完成：进入维护模式 → 下载并校验新版源码 → 备份旧版 → 增量同步依赖 → 重启服务并校验 `/health` 版本号。

### 方式二：Windows 一键脚本更新

1. 若后端正在运行，先双击根目录 **`停止服务.bat`**（或关闭后端控制台窗口）释放端口。
2. 双击根目录 **`一键更新.bat`**，等待同步完成后脚本会自动拉起新版服务并验证就绪状态。

> 从 **`v0.3.1` 及更早版本** 升级时，如果目录中尚无 `一键更新.bat`，可直接通过**方式一（麦弦插件内一键更新）**完成升级；或从 [Releases](https://github.com/Allure-Gui/feiyu-cover-api/releases) 下载新版源码 ZIP 解压覆盖源码文件（注意保留原有的 `config.json` 与 `runtime/`），后续即可直接双击 `一键更新.bat`。

### 方式三：Linux / WSL2 一键脚本更新

先停止正在运行的 `uvicorn` 进程，然后在后端目录执行：

```bash
bash install.sh --update
```

<details>
<summary><b>展开一键更新常用命令行参数（Windows / Linux / WSL2 通用）</b></summary>

<br>

- `--install-only`：仅更新源码与依赖，不立即启动服务；
- `--target-version v0.3.2`：更新到指定 Release 标签（留空则自动拉取最新 Release）；
- `--no-mirror`：不使用国内清华 PyPI 与 GitHub 镜像源，改为直连；
- `--port <端口>`：指定更新后健康检查端口（默认自动读取 `config.json` 中的监听端口，缺省 `19655`）；
- `--force`：当目录为 `git clone` 仓库且存在未提交改动时强制继续更新。

示例（仅更新代码与依赖、暂不启动）：
```bash
bash install.sh --update --install-only
```

</details>

### 方式四：Git 手动部署 / 远程独立服务器更新

如果你采用 `git clone` 手动部署，或后端运行在**远程服务器**（麦弦插件无法直接操作远程主机目录），请登录对应主机后按以下步骤更新：

```bash
# 1. 停止当前正在运行的 uvicorn 服务进程

# 2. 拉取最新代码并增量同步主服务依赖
git pull --ff-only
.venv/bin/pip install -r requirements.txt
# 若使用一键脚本创建的三套环境，则改为：
# runtime/service-venv/bin/pip install -r requirements.txt

# 3. 重新启动服务并校验版本号
.venv/bin/python -m uvicorn cover_api.app:app --host 0.0.0.0 --port 19655
# 另开终端确认：curl http://127.0.0.1:19655/health
```

<p align="center">
  <img src="assets/wave-divider.svg" width="100%" alt="divider">
</p>

## 配置与 HTTP 接口参考

<details>
<summary><b>config.json 核心配置段（完整样例见 config.example.json）</b></summary>

<br>

- **`rvc`（换声引擎）**：`python` / `cwd`（Applio 路径）、`model` / `index`（默认权重与索引）、`models_dir`（模型扫描目录）、`index_rate`（RefineGAN 建议 `0.50~0.65`，HiFi-GAN 建议 `0.25~0.35`）、`protect=0.45`、`volume_envelope=0.25`、`use_worker=true`、`idle_unload_seconds=180`、`auto_pitch=true`、`auto_pitch_allow_semitone=false`（默认纯八度自适应，保原伴奏原味）、`trim_silence=true`。
- **`separate`（人声分离）**：`python`、`model="vocals_mel_band_roformer.ckpt"`、`model_dir`、`overlap=2`、`batch_size=2`（OOM 时自动降为 `1`）、`rescue_lead=false`。
- **`mix`（混音与语音条）**：`follow_pitch=false`、`vocal_target_db=-12.0`、`inst_target_db=-15.5`、`inst_vocal_pocket_db=-1.5`、`vocal_reverb_mix=0.06`、`voice_sample_rate=44100`、`voice_channels=2`、`voice_bitrate="192k"`。
- **`source` / `cleanup`（音源与缓存策略）**：`order=["bilibili","gd","txqq","qq"]`、`bili_enabled=true`、`bili_preview_mix=true`、`bili_fallback=true`、`meting_enabled=true`；缓存清理默认 `max_age_days=14`、`max_size_mb=4096`（常唱曲库自动豁免）。

</details>

<details>
<summary><b>HTTP 接口列表与请求示例</b></summary>

<br>

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/health` | 健康检查与版本信息 |
| `GET` | `/capabilities` | 环境配置自检 |
| `GET` | `/models` | 列出所有可用模型（兼容无 `.index` 与外部导入模型） |
| `POST` | `/models/import` | 从本机路径导入 `.pth` / `.zip` / 目录（自动配对 `.index`） |
| `POST` | `/models/upload` | 接收浏览器二进制上传的模型文件 |
| `GET` | `/models/import-page` | 外部模型浏览器拖拽上传页 |
| `GET` | `/sources/search` | 多平台并发搜歌 |
| `POST` | `/sources/uploads` | 上传用于翻唱的本地音源 |
| `POST` | `/cover` | 提交翻唱任务 |
| `GET` | `/jobs` / `/jobs/{id}` | 查询任务列表与单任务进度 |
| `POST` | `/jobs/{id}/cancel` | 中止排队或运行中的任务 |
| `GET` | `/jobs/{id}/audio` | 下载完整成品音频（320k MP3） |
| `GET` | `/jobs/{id}/voice-info` / `/voice-part/{i}` | 分段语音条接口（`for_qq=1` 启用 QQ 稳态母带） |
| `GET` | `/jobs/{id}/highlight` | 58 秒副歌直出（`vocals_only=1` 输出 15 秒清唱，`for_qq=1` 启用 QQ 专调） |
| `GET` | `/studio` | 干声工坊浏览器拖拽上传页 |
| `GET` | `/studio/status` | 查询干声工坊状态、日志与素材库 |
| `POST` | `/studio/inspect` | 干声素材声纹体检 |
| `POST` | `/studio/clean` | 无损静音清洗（输出至 `<名称>-clean`，保留原文件） |
| `POST` | `/studio/upload` | 接收浏览器上传的音频文件 |
| `POST` | `/studio/separate` | 提交后台 RoFormer 干声提取任务 |
| `POST` | `/studio/train` | 提交后台 RVC 四步训练任务（`epochs` 支持 20~800） |
| `POST` | `/studio/cancel` | 中止当前工坊任务 |
| `GET` | `/system/status` / `POST /system/unload` | 查询 GPU 显存与 RVC 状态 / 主动释放显存 |
| `GET` / `POST` | `/system/compute` | 查询或切换显卡算力档位（`eco` / `balanced` / `turbo`） |
| `POST` | `/system/maintenance` | 一键更新前申请/释放带租约维护模式（阻止新任务提交） |
| `GET` | `/cache/stats` / `POST /cache/clean` / `config` | 缓存统计、清理与阈值配置 |
| `GET` / `POST` / `DELETE` | `/library/pinned` / `/library/pin` | 常唱曲库查询、常驻锁定（免清理）与取消常驻 |

```bash
# 提交 60 秒极速试听任务示例
curl -X POST http://127.0.0.1:19655/cover \
  -H "Content-Type: application/json" \
  -d '{"song":"起风了","preview_seconds":60,"voice":{"auto_pitch":true,"index_rate":0.55}}'
```

</details>

<details>
<summary><b>第三方组件与版权声明</b></summary>

<br>

本仓库**不包含任何受版权保护的音频素材或模型权重**，仅用于编排以下开源项目与公开接口：
[FastAPI](https://github.com/fastapi/fastapi) · [Uvicorn](https://github.com/encode/uvicorn) · [httpx](https://github.com/encode/httpx) · [Pydantic](https://github.com/pydantic/pydantic) · [Applio](https://github.com/IAHispano/Applio) · [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) · [Demucs](https://github.com/facebookresearch/demucs) · [FFmpeg](https://ffmpeg.org/)。请使用者自行确保训练素材与翻唱作品符合适用法律法规及版权规定。

项目横幅与图标基于 MaiBot 官方角色形象绘制，仅用于本非商业开源项目展示。

</details>

<p align="center">
  <img src="assets/wave-divider.svg" width="100%" alt="divider">
  <sub>MIT License — 详见 <a href="LICENSE">LICENSE</a></sub>
</p>

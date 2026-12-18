# steno · 视频/音频速记工具

基于 [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) 模型的速记工具，支持视频提取音频并转录为文字。

![Steno 网页界面](docs/screenshot-webui.png)

## 环境要求

- Python 3.11+
- FFmpeg（需添加到系统 PATH）
- yt-dlp（URL 下载用，`pip install yt-dlp`）
- 可选 NVIDIA GPU（推荐 4GB+ 显存），无 CUDA 时自动使用 CPU

## 安装依赖

Windows CMD 下首次安装如下。首次加载自动下载约 933 MB 模型到 Hugging Face 缓存。已有环境可直接运行 `.venv\Scripts\python.exe webui.py`。

```bash
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

已有全局 PyTorch 等依赖时，可在首次创建环境时用 `python -m venv --system-site-packages .venv` 复用它们，再按上面的步骤激活并安装清单。项目使用 Transformers 5.27.1 的分段接口，旧版 Transformers 用户建议将新版留在项目环境。

使用 NVIDIA GPU 时，可先按 [PyTorch 安装指引](https://pytorch.org/get-started/locally/) 安装匹配驱动的 CUDA 版 torch，再安装清单。运行 `python -c "import torch; print(torch.cuda.is_available())"` 应显示 `True`。本机验证环境为 Python 3.13.2、torch 2.12.1+cu130。

从旧版迁移时，无需安装 FunASR、ModelScope 或单独下载 SenseVoice 源码。运行冒烟测试前用 `python -m pip install -r requirements-dev.txt` 安装包含 httpx 的测试依赖。

## 使用方法

### 网页界面（推荐）

```bash
python webui.py            # 启动后自动打开浏览器，默认 http://127.0.0.1:8321
python webui.py --port 9000 --no-browser
python webui.py --no-preload   # 不在后台预加载模型（默认后台预加载）
```

- 拖放 / 选择本地媒体文件，或粘贴视频链接（YouTube、B站等，支持仅下载音轨与浏览器 cookies）
- 实时展示 下载 → 加载模型 → 提取音频 → 转录 各阶段进度，可中途取消
- 转录结果在线查看、复制、下载；历史记录浏览、搜索、删除
- 侧栏展示 GPU / 模型 / FFmpeg / yt-dlp 状态；退出服务按钮可一键关闭后台

### 容错与重试

- **转录失败自动降级**：自动分段遇到 CUDA 显存不足会缩小批量，从失败位置继续。单段仍放不下或手动分块显存不足时，WebUI 会回落 CPU；其他失败会依次尝试「同参数重试 → 切换到原话模式 → 手动分块减半 → 回落 CPU」，每次降级都在界面上说明原因
- **重试按钮**：失败/取消的任务显示「重试」，已完成的任务显示「重新转录」
- **不重复下载**：重新转录直接复用 `videos/` 里已下载/已上传的媒体文件，跳过下载阶段；同一 URL 重复提交时，若文件已存在也直接跳过下载
- 历史记录卡片上的「重新转录」同样复用已有媒体

### 命令行

```bash
# 基本用法（本地文件）
python transcribe_video.py <输入文件路径>

# 直接传视频网站 URL，自动下载后转录（支持 YouTube、B站等数千个站点）
python transcribe_video.py <视频URL>

# URL 仅下载音轨（转录只需音频，下载更快、占盘更小）
python transcribe_video.py <视频URL> --audio-only

# 需登录的站点（会员内容等）从浏览器读取 cookies
python transcribe_video.py <视频URL> --cookies-from-browser chrome

# 指定输出文件
python transcribe_video.py <输入文件路径或URL> -o <输出文件路径>
```

URL 下载的视频保存在 `videos/` 目录（文件名格式 `标题 [视频ID].mp4`），重复运行同一 URL 不会重复下载，转录结果保存为同名 `_out.txt`。

## 支持的格式

**视频：** mp4, avi, mkv, mov, wmv, flv, webm, m4v

**音频：** wav, mp3, flac, ogg, aac, m4a, wma

## 使用示例

```bash
python transcribe_video.py "videos/meeting.mp4"
python transcribe_video.py "audio.wav" -o "result.txt"
```

## 输出

- 转录结果保存为 `<原文件名>_out.txt`

## 技术说明

- **启动速度：** torch / transformers / soundfile 等重型依赖均为惰性导入（用到的函数内部再 import），`python transcribe_video.py --help` 与 WebUI 启动均在 1 秒内完成；模型与 torch 的加载放到后台线程，不阻塞界面
- **URL 下载：** 基于 [yt-dlp](https://github.com/yt-dlp/yt-dlp) 的 Python API，默认选最优画质并与音轨合并为 mp4；`--audio-only` 仅拉取音轨
- 默认使用 Nano 自动分段，在每段第 30 至 35 秒间寻找低音量切点，模型加载后，CUDA 可用显存（含可复用缓存）达到 1900 MiB 时每批最多 8 段，否则每批最多 4 段。仅手动指定 `--chunk` 秒数时使用 `--overlap`。
- 默认中文整理模式。网页取消勾选「整理模式（减少口头语和重复）」或命令行添加 `--verbatim` 可保留原话。
- **冒烟测试：** `python smoke_test.py` 验证降级链、重试接口、媒体复用与任务数上限（不需要 pytest）

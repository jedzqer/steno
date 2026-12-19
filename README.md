# steno · 视频/音频速记工具

使用 Qwen3-ASR-1.7B GGUF 在本机转录视频和音频，支持模型语言自动检测、30 种语言选择及低能量边界分块。上下文提示与专有名词仅在当前 GGUF 后端声明支持时生效。

![Steno 网页界面](docs/screenshot-webui.png)

## 环境要求

- Python 3.11+
- FFmpeg（需添加到系统 PATH）
- yt-dlp（URL 下载用，`pip install yt-dlp`）
- Windows 默认安装 Vulkan 和 CPU 后端，自动模式优先使用独显

## 安装依赖

Windows 下使用全局 Python 环境安装依赖。

```bash
python -m pip install -r requirements.txt
```

从 [模型仓库](https://huggingface.co/handy-computer/Qwen3-ASR-1.7B-gguf/tree/main) 下载 Qwen3-ASR-1.7B-Q6_K.gguf，放入项目根目录下的 models/。也可以单独放一个该仓库的其他量化版本。网页会自动检查文件，首次放入后提交任务即可。更换已加载的权重后请重启服务。

运行冒烟测试前用 `python -m pip install -r requirements-dev.txt` 安装包含 httpx 的测试依赖。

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

- **转录失败自动降级**：显存不足时回落 CPU，其他错误会尝试重试、关闭前文提示、缩短手动分块或切换 CPU。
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

- **URL 下载：** 基于 [yt-dlp](https://github.com/yt-dlp/yt-dlp) 的 Python API，默认选最优画质并与音轨合并为 mp4；`--audio-only` 仅拉取音轨
- 默认在第 50 至 60 秒间寻找低音量切点，相邻片段重叠 1 秒。可用 --chunk 指定分块秒数、--overlap 调整重叠时间。
- 语言默认使用自动检测，也可在网页或 CLI 选择 Qwen3-ASR 支持的语言。网页在转录进度中展示模型返回的识别语言。
- 默认传入上一段末尾最多 300 个字符。网页可取消勾选「关联上一段文本」，命令行对应 --no-context。主题背景、前文和专有名词分别对应 --prompt 与 --vocabulary，仅在模型能力声明支持时传入，例如 python transcribe_video.py meeting.wav --prompt "研发周会" --vocabulary "张三，GGUF"。
- **冒烟测试：** `python smoke_test.py` 验证降级链、重试接口、媒体复用与任务数上限（不需要 pytest）

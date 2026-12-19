import argparse
import contextlib
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_MODEL = "Qwen3-ASR-1.7B-Q6_K.gguf"
LANGUAGES = ("auto", "zh", "yue", "en", "ar", "de", "fr", "es", "pt",
             "id", "it", "ko", "ru", "th", "vi", "ja", "tr", "hi",
             "ms", "nl", "sv", "da", "fi", "pl", "cs", "fil", "fa",
             "el", "ro", "hu", "mk")
QWEN_LANGUAGES = {
    "zh": "Chinese", "yue": "Cantonese", "en": "English",
    "ar": "Arabic", "de": "German", "fr": "French",
    "es": "Spanish", "pt": "Portuguese", "id": "Indonesian",
    "it": "Italian", "ko": "Korean", "ru": "Russian",
    "th": "Thai", "vi": "Vietnamese", "ja": "Japanese",
    "tr": "Turkish", "hi": "Hindi", "ms": "Malay",
    "nl": "Dutch", "sv": "Swedish", "da": "Danish",
    "fi": "Finnish", "pl": "Polish", "cs": "Czech",
    "fil": "Filipino", "fa": "Persian", "el": "Greek",
    "ro": "Romanian", "hu": "Hungarian", "mk": "Macedonian",
}


class TranscriptionCancelled(Exception):
    """转录被用户取消时抛出。"""


def extract_audio_from_video(video_path, output_audio_path, stop_event=None):
    """使用 ffmpeg 从视频中提取音频（16kHz 单声道 pcm_s16le）。

    stop_event: 可选 threading.Event。置位时立即 kill ffmpeg 并抛出
    TranscriptionCancelled，让 WebUI 的“提取音频”阶段可以即时取消。
    """
    cmd = [
        'ffmpeg',
        '-i', video_path,
        '-vn',
        '-acodec', 'pcm_s16le',
        '-ar', '16000',
        '-ac', '1',
        '-y',
        output_audio_path
    ]

    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE,
                                text=True, encoding='utf-8', errors='replace')
    except FileNotFoundError:
        print("错误: 未找到ffmpeg，请确保已安装ffmpeg并添加到PATH环境变量中")
        return False

    # 后台线程持续排空 stderr，避免管道缓冲区写满导致 ffmpeg 卡死
    stderr_chunks = []

    def _drain(stream):
        with contextlib.suppress(Exception):
            stderr_chunks.append(stream.read())

    stderr_pipe = proc.stderr
    drain = None
    if stderr_pipe is not None:      # stderr=PIPE 启动，必定存在；仅为类型收窄
        drain = threading.Thread(target=_drain, args=(stderr_pipe,), daemon=True)
        drain.start()
    try:
        ret = None
        while True:
            ret = proc.poll()
            if ret is not None:
                break
            if stop_event is not None and stop_event.is_set():
                proc.kill()
                proc.wait()
                raise TranscriptionCancelled("音频提取已被用户取消")
            time.sleep(0.1)
        if drain is not None:
            drain.join(timeout=2)
        if ret != 0:
            print(f"ffmpeg错误: {''.join(stderr_chunks)[:2000]}")
            return False
        return True
    finally:
        if proc.poll() is None:      # 防御：任何异常路径都确保子进程被回收
            proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)


SAMPLE_RATE = 16000


def decode_audio_with_ffmpeg(audio_path, sr=SAMPLE_RATE):
    """用 ffmpeg 将音频或视频解码为单声道 float32 PCM。"""
    import numpy as np

    cmd = [
        'ffmpeg', '-nostdin', '-v', 'error',
        '-i', str(audio_path),
        '-vn',
        '-acodec', 'pcm_f32le',
        '-ac', '1',
        '-ar', str(sr),
        '-f', 'f32le', 'pipe:1',
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, check=True)
    except FileNotFoundError as e:
        raise RuntimeError("错误: 未找到ffmpeg，请确保已安装ffmpeg并添加到PATH环境变量中") from e
    except subprocess.CalledProcessError as e:
        stderr = (e.stderr or b'').decode(errors='replace').strip()
        raise RuntimeError(f"ffmpeg 解码音频失败: {stderr}") from e
    data = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if data.size == 0:
        raise RuntimeError(f"ffmpeg 未能从 '{audio_path}' 解出任何音频数据")
    return data, sr


_PUNCT_RE = re.compile(r'[\s\W_]+', re.UNICODE)


def _significant_text(s):
    """去掉空白与标点后的有效字符序列，用于跨分块重叠区比对。"""
    return _PUNCT_RE.sub('', s)


def _merge_overlapped(prev_text, next_text, max_overlap_chars):
    """合并相邻分块的转录文本，剪掉后块头部与前块尾部重复的重叠区内容。

    分块按 stride 滑动时，相邻两块有 overlap_sec 秒的重叠音频，同一段话会被
    转录两次，直接拼接会在边界处出现重复字词。这里将两侧文本做“去空白/标点”
    归一化后，寻找最长的 尾部==头部 重复（至少 2 个有效字符，避免单字巧合），
    再映射回原文定位截断点；找不到匹配就原样拼接——宁可重复，也不误删。
    """
    if max_overlap_chars <= 0 or not prev_text or not next_text:
        return prev_text + next_text
    p, c = _significant_text(prev_text), _significant_text(next_text)
    limit = min(len(p), len(c), max_overlap_chars)
    matched = 0
    for k in range(limit, 1, -1):
        if p.endswith(c[:k]):
            matched = k
            break
    if not matched:
        return prev_text + next_text
    count = 0
    for idx, ch in enumerate(next_text):
        if not _PUNCT_RE.fullmatch(ch):
            count += 1
            if count == matched:
                rest = re.sub(r'^[\s\W_]+', '', next_text[idx + 1:])
                return prev_text + rest
    return prev_text + next_text


def model_path():
    preferred = MODEL_DIR / DEFAULT_MODEL
    if preferred.is_file():
        return preferred
    files = list(MODEL_DIR.glob("Qwen3-ASR-1.7B-*.gguf"))
    if len(files) > 1:
        raise RuntimeError(f"请仅保留一个 Qwen3-ASR 模型，或放入 {DEFAULT_MODEL}")
    if not files:
        raise RuntimeError(f"请将 {DEFAULT_MODEL} 放入 {MODEL_DIR}")
    return files[0]


def resolve_device(device="auto"):
    import transcribe_cpp as engine
    if device in ("auto", "gpu"):
        for backend in ("cuda", "vulkan"):
            if engine.backend_available(backend):
                return backend
        if device == "gpu":
            raise RuntimeError("未检测到可用的 GPU 后端")
        return "cpu"
    return "cuda" if device == "cuda:0" else device


def load_model(device="auto"):
    import transcribe_cpp as engine
    backend = resolve_device(device)
    path = str(model_path())
    for candidate in engine.backends():
        if candidate.kind == backend and candidate.device_type == "gpu":
            return engine.Model(path, device=candidate)
    return engine.Model(path, backend=backend)


def _segments(audio, chunk_sec, overlap_sec):
    """自动模式在最后 10 秒寻找能量最低的 200 ms 窗口。"""
    import numpy as np
    if not 0 <= chunk_sec <= 600 or not 0 <= overlap_sec <= 30:
        raise ValueError("分块范围 0–600 秒，重叠范围 0–30 秒")
    size = (chunk_sec or 60) * SAMPLE_RATE
    overlap = min(overlap_sec * SAMPLE_RATE, size // 2)
    start = 0
    while start < len(audio):
        end = min(start + size, len(audio))
        if not chunk_sec and end < len(audio):
            # Qwen3-ASR handles long inputs internally. Keep external chunks bounded,
            # while moving each boundary to a nearby low-energy 200 ms window.
            window = SAMPLE_RATE // 5
            search_start = max(start + size // 2, end - 10 * SAMPLE_RATE)
            tail = audio[search_start:end]
            tail = tail[:len(tail) // window * window].reshape(-1, window)
            if len(tail):
                quiet = int(np.argmin(np.mean(tail ** 2, axis=1)))
                end = search_start + quiet * window + window // 2
        yield start, end
        if end == len(audio):
            break
        start = end - overlap


def transcribe_audio(audio_path, model, language="zh", clean=True,
                     chunk_sec=0, overlap_sec=1, progress_cb=None, stop_event=None,
                     prompt="", vocabulary="", use_context=True):
    import numpy as np
    import transcribe_cpp as engine

    audio, _ = decode_audio_with_ffmpeg(audio_path)
    segments = list(_segments(audio, chunk_sec, overlap_sec))
    words = [w.strip() for w in re.split(r"[,，、\n]", vocabulary) if w.strip()]
    options = dict(language=None if language == "auto" else language, vocabulary=words or None)
    capabilities = model.capabilities
    model_languages = {name.casefold() for name in capabilities.languages}
    requested_language = QWEN_LANGUAGES.get(language)
    if requested_language and model_languages and requested_language.casefold() not in model_languages:
        raise ValueError(f"当前模型不支持语言 {requested_language}")
    options["vocabulary"] = (words or None) if model.supports("vocabulary") else None
    if model.supports("transcript_style"):
        options["transcript_style"] = "clean" if clean else "verbatim"
    merged = history = ""
    # 为短片段限制 KV 缓存，同时给长片段留足输出空间。
    with model.session(n_ctx=max(4096, chunk_sec * 32 + 2048)) as session:
        done = threading.Event()

        def monitor_cancel():
            while not done.wait(0.1):
                if stop_event.is_set():
                    session.cancel()

        if stop_event is not None:
            watcher = threading.Thread(target=monitor_cancel, daemon=True)
            watcher.start()
        try:
            for i, (start, end) in enumerate(segments, 1):
                if stop_event is not None and stop_event.is_set():
                    raise TranscriptionCancelled()
                clip = audio[start:end]
                if start and np.max(np.abs(audio[max(0, start - 3 * SAMPLE_RATE):start])) < 0.001:
                    history = ""
                context = "\n".join(filter(None, (prompt.strip(), history)))
                text = ""
                detected_language = None
                if np.max(np.abs(clip)) >= 0.0001:
                    prompt_text = context.strip() or None
                    if prompt_text and not model.supports("context_prompt"):
                        prompt_text = None
                    result = session.run(clip, prompt=prompt_text, **options)
                    text = result.text.strip()
                    detected_language = result.language if language == "auto" else None
                if use_context:
                    history = text[-300:]
                if text:
                    merged = _merge_overlapped(merged, text, overlap_sec * 20)
                if progress_cb:
                    progress_cb(i, len(segments), Path(audio_path).name, detected_language)
        except engine.Aborted as exc:
            raise TranscriptionCancelled() from exc
        finally:
            done.set()
            if stop_event is not None:
                watcher.join()
    return merged


VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv', '.webm', '.m4v'}
AUDIO_EXTENSIONS = {'.wav', '.mp3', '.flac', '.ogg', '.aac', '.m4a', '.wma'}
DOWNLOAD_DIR = Path(__file__).resolve().parent / 'videos'


def normalize_source(text):
    """从 B 站的【标题】分享文案中提取链接，保留分 P 等参数和原始本地路径。"""
    value = text.strip()
    match = re.fullmatch(
        r'【.*】\s*(https?://(?:(?:[\w-]+\.)*bilibili\.com|b23\.tv)/\S+)',
        value, re.IGNORECASE | re.DOTALL,
    )
    if match:
        return match.group(1)
    return value if is_url(value) else text


def is_url(text):
    """判断输入是否为视频网站链接。"""
    return text.startswith(('http://', 'https://', 'www.'))


def _existing_media_path(info, ydl, audio_only):
    """在 output_dir 中查找该 URL 已经下载好的媒体文件。

    yt-dlp 的 outtmpl 是 '%(title).150s [%(id)s].%(ext)s'，同一个 URL 每次
    解析出的文件名是确定的，因此“已下载”可以靠文件名直接判定，从而跳过
    重复下载（重新转录时尤其重要）。
    返回 Path 或 None。
    """
    cands = []
    try:
        base = Path(ydl.prepare_filename(info))
    except Exception:
        base = None
    if base is not None:
        cands.append(base)
        # 视频下载会合并为 mp4，prepare_filename 给出的可能是单个流的扩展名
        if not audio_only:
            cands.append(base.with_suffix('.mp4'))
    for c in cands:
        try:
            if not c.exists() or c.stat().st_size == 0:
                continue
            # 存在未完成的 .part，说明上次下载中断，不能当作可用文件
            if c.with_suffix(c.suffix + '.part').exists():
                continue
            return c
        except OSError:
            continue
    return None


def download_video(url, output_dir=DOWNLOAD_DIR, audio_only=False,
                   cookies_from_browser=None, progress_cb=None, skip_existing=True):
    """用 yt-dlp 从视频网站（YouTube、B站等数千个站点）下载视频/音频。

    返回下载后的文件路径（Path）。文件保存到 output_dir（默认项目 videos/ 目录），
    文件名格式: 标题 [视频ID].扩展名。

    audio_only: 仅下载音轨，转录场景下载更快、占盘更小。
    cookies_from_browser: 浏览器名称（chrome/firefox/edge 等），
        用于需要登录的站点（如会员/ age-restricted 内容）。
    progress_cb: 可选回调 progress_cb(status, downloaded, total, speed)，
        status 为 'downloading'/'finished'；供 WebUI 展示进度。回调内抛出的
        异常会原样传播（WebUI 借此用 DownloadCancelled 中断下载）。
    skip_existing: 为 True 时，先解析元数据，若本地已有同名媒体文件则直接
        返回该路径、跳过下载（重新转录不重复走网络）。
    """
    try:
        import yt_dlp
    except ImportError:
        print("错误: 未安装 yt-dlp，请先运行: pip install yt-dlp")
        sys.exit(1)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def progress_hook(d):
        if progress_cb is not None:   # WebUI 接管进度展示，控制台不再打印
            if d['status'] == 'downloading':
                progress_cb('downloading',
                            d.get('downloaded_bytes', 0),
                            d.get('total_bytes') or d.get('total_bytes_estimate'),
                            d.get('speed'))
            elif d['status'] == 'finished':
                progress_cb('finished', None, None, None)
            return
        if d['status'] == 'downloading':
            downloaded = d.get('downloaded_bytes', 0)
            total = d.get('total_bytes') or d.get('total_bytes_estimate')
            speed = d.get('speed')
            speed_str = f" {speed / 1048576:.1f} MB/s" if speed else ""
            if total:
                print(f"\r下载中: {downloaded / 1048576:.1f}/{total / 1048576:.1f} MB"
                      f"（{downloaded / total * 100:.1f}%）{speed_str}   ",
                      end='', flush=True)
            else:
                print(f"\r下载中: {downloaded / 1048576:.1f} MB{speed_str}   ",
                      end='', flush=True)
        elif d['status'] == 'finished':
            print("\n下载完成，正在合并/后处理...")

    ydl_opts = {
        'format': ('bestaudio/best' if audio_only else
                   'bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best'),
        'outtmpl': str(output_dir / '%(title).150s [%(id)s].%(ext)s'),
        'windowsfilenames': True,   # Windows 下使用更保守的文件名清洗规则
        'noplaylist': True,         # 传播放列表链接时只下载单个视频
        'quiet': True,
        'no_warnings': True,
        'noprogress': True,         # 关闭 yt-dlp 自带进度条，用自定义 progress_hook
        'progress_hooks': [progress_hook],
        # Python API 不会继承 yt-dlp CLI 的默认参数：不显式设置时下载重试次数为 0，
        # B 站 PCDN 节点（*.mcdn.bilivideo.cn）一次读超时就会让整个下载直接失败。
        'retries': 10,              # 网络错误重试次数；配合 continuedl（默认开启）断点续传
        'fragment_retries': 10,     # HLS/DASH 分片重试次数
        'file_access_retries': 5,   # 文件被占用/读写错误重试次数
        'extractor_retries': 3,     # 抽取器已知错误重试次数
        'socket_timeout': 20,       # 读超时秒数（显式声明，避免依赖 networking 层隐式默认值）
    }
    if not audio_only:
        ydl_opts['merge_output_format'] = 'mp4'
    if cookies_from_browser:
        ydl_opts['cookiesfrombrowser'] = (cookies_from_browser,)

    print("正在获取视频信息...")
    from yt_dlp.utils import DownloadError

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:  # type: ignore  # 官方 README 即以普通 dict 传参；_Params 为私有 TypedDict，无法静态构造
            if skip_existing:
                try:
                    meta = ydl.extract_info(url, download=False)
                except Exception as e:
                    meta = None
                    print(f"（预检查失败，将直接下载: {e}）")
                if meta:
                    existing = _existing_media_path(meta, ydl, audio_only)
                    if existing is not None:
                        print(f"已存在，跳过下载: {existing}")
                        return existing
            info = ydl.extract_info(url, download=True)
            # requested_downloads[0]['filepath'] 是合并/后处理后的最终文件路径
            filepath = info.get('requested_downloads', [{}])[0].get('filepath')
            if not filepath:
                filepath = ydl.prepare_filename(info)
    except DownloadError as e:
        raise RuntimeError(f"yt-dlp 下载失败: {e}") from e

    print(f"下载完成: {filepath}")
    return Path(filepath)


def main():
    # 重定向/管道输出时 Windows 默认 GBK 编不了 emoji，降级为替换而非崩溃
    # （reconfigure 只在 io.TextIOWrapper 上存在，用 getattr 兼容存根类型）
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, 'reconfigure', None)
        if callable(reconfigure):
            reconfigure(errors='replace')

    parser = argparse.ArgumentParser(description='视频/音频转文字工具，支持直接传入视频网站 URL 自动下载')
    parser.add_argument('input', help='输入视频/音频文件路径，或视频网站 URL（http(s):// 或 www. 开头）')
    parser.add_argument('--audio-only', action='store_true',
                        help='URL 下载时仅下载音轨（转录只需音频，下载更快）')
    parser.add_argument('--cookies-from-browser', default=None, metavar='BROWSER',
                        help='下载时从指定浏览器读取 cookies（chrome/firefox/edge 等，用于需登录的站点）')
    parser.add_argument('-o', '--output', help='输出文本文件路径（可选）')
    parser.add_argument('--device', default='auto', help='推理设备：auto / gpu / vulkan / cuda:0 / cpu')
    parser.add_argument('--language', default='zh', choices=LANGUAGES, help='识别语言，默认普通话')
    parser.add_argument('--verbatim', '--no-itn', action='store_true', help='支持原话模式的模型保留口头语和重复')
    parser.add_argument('--chunk', type=int, default=0, help='0 使用自动分段，正数为手动分块秒数')
    parser.add_argument('--overlap', type=int, default=1, help='分块重叠（秒）')

    parser.add_argument('--prompt', default='', help='主题背景')
    parser.add_argument('--vocabulary', default='', help='专有名词，用逗号分隔')
    parser.add_argument('--no-context', action='store_true', help='关闭跨段前文提示')
    args = parser.parse_args()
    try:
        model_path()
    except RuntimeError as exc:
        parser.error(str(exc))
    args.input = normalize_source(args.input)

    if is_url(args.input):
        try:
            input_path = download_video(
                args.input,
                audio_only=args.audio_only,
                cookies_from_browser=args.cookies_from_browser,
            )
        except RuntimeError as e:
            print(f"\n错误: {e}")
            sys.exit(1)
    else:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"错误: 文件 '{input_path}' 不存在")
            sys.exit(1)

    is_video = input_path.suffix.lower() in VIDEO_EXTENSIONS
    is_audio = input_path.suffix.lower() in AUDIO_EXTENSIONS

    if not is_video and not is_audio:
        print(f"错误: 不支持的文件格式 '{input_path.suffix}'")
        print(f"支持的视频格式: {', '.join(VIDEO_EXTENSIONS)}")
        print(f"支持的音频格式: {', '.join(AUDIO_EXTENSIONS)}")
        sys.exit(1)

    print(f"正在转录音频: {input_path}")
    device = resolve_device(args.device)
    while True:
        try:
            with load_model(device=device) as model:
                print(f"模型已就绪（{model.device.description}）")
                text = transcribe_audio(
                    str(input_path), model, language=args.language,
                    prompt=args.prompt, vocabulary=args.vocabulary,
                    use_context=not args.no_context, clean=not args.verbatim,
                    chunk_sec=args.chunk, overlap_sec=args.overlap,
                )
            break
        except Exception as exc:
            if args.device != "auto" or device == "cpu" or isinstance(exc, ValueError):
                parser.error(str(exc))
            print(f"GPU 转录失败，切换 CPU：{exc}")
            device = "cpu"

    if not text:
        parser.error("转录结果为空")
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.with_name(f"{input_path.stem}_out.txt")

    output_path.write_text(text, encoding="utf-8")
    print(f"\n转录完成！结果已保存到: {output_path}")
    print(f"\n转录内容:\n{text}")

if __name__ == "__main__":
    main()

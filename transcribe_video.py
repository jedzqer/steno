import argparse
import contextlib
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
LANGUAGES = ("auto", "zh", "en", "ja", "ko", "ar", "de", "el", "es", "fr", "it", "nl", "pl", "pt", "vi")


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


SAMPLE_RATE = 16000   # Nano 模型要求的音频采样率


def decode_audio_with_ffmpeg(audio_path, sr=SAMPLE_RATE):
    """用 ffmpeg 将任意音频/视频解码为 sr 采样率、单声道的 float32 PCM 波形。

    libsndfile（soundfile 底层）不支持 AAC/M4A 等 yt-dlp 常见下载格式
    （sf.read 会报 Format not recognised），此类文件必须经 ffmpeg 解码；
    同时统一重采样到模型要求的 16kHz。返回 (numpy.float32 波形, 采样率)。
    """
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

    默认使用 Nano 的低能量切点，按批推理。手动指定秒数时，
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


def _nano_batch_size(device):
    """模型已加载，计入 PyTorch 可复用的空闲缓存。"""
    if device.type != "cuda":
        return 4
    import torch
    free, _ = torch.cuda.mem_get_info(device)
    reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    # RTX 3050 上 8 段峰值预留约 2722 MiB，其中模型已占约 900 MiB。
    return 8 if free + reusable >= 1900 * 1024**2 else 4


def transcribe_audio(audio_path, model, processor, language="zh", clean=True,
                     chunk_sec=0, overlap_sec=1,
                     progress_cb=None, stop_event=None):
    """转录音频文件为文本。

    默认使用 Nano 的低能量切点，按批推理。手动指定秒数时，
    分块按 stride 滑动、相邻块带 overlap_sec 重叠：重叠区语音被转录两次，
    拼接时按“去标点/空白后的最长尾首重复”剪掉后块头部，避免边界处重复字词。

    progress_cb(index, total, name): 自动分段每批完成后回调，手动分块每段开始前回调。
    stop_event(threading.Event): 置位时取消转录。
    """
    import soundfile as sf
    import torch

    # libsndfile 不支持 m4a/aac 等格式（报 Format not recognised），且模型要求 16kHz：
    # soundfile 读不出、或采样率非 16kHz 的音频统一回落到 ffmpeg 解码 + 重采样
    data = sr = None
    try:
        data, sr = sf.read(audio_path, dtype='float32')
        if len(data.shape) > 1:
            data = data.mean(axis=1)
    except RuntimeError:            # soundfile 的 LibsndfileError 等均继承 RuntimeError
        data = sr = None
    if data is None or sr != SAMPLE_RATE:
        data, sr = decode_audio_with_ffmpeg(audio_path)

    def generate(audio):
        inputs = processor.apply_transcription_request(
            audio, language=None if language == "auto" else language,
            transcript_mode="clean" if clean else "verbatim",
        ).to(model.device, dtype=model.dtype)
        return model.generate(**inputs), inputs["audio_chunk_index"]

    if chunk_sec == 0:
        # 复用 Nano 的切点算法，避免整段长录音的频谱和解码缓存同时驻留。
        chunks = processor.feature_extractor._split_audio_chunks_energy(torch.from_numpy(data))
        batch_size = _nano_batch_size(model.device)
        rows = []
        start = 0
        with torch.inference_mode():
            while start < len(chunks):
                if stop_event is not None and stop_event.is_set():
                    raise TranscriptionCancelled()
                batch = [c.numpy() for c in chunks[start:start + batch_size]]
                try:
                    outputs, _ = generate(batch)
                except torch.cuda.OutOfMemoryError:
                    if model.device.type != "cuda" or len(batch) == 1:
                        raise
                    batch_size = len(batch) // 2
                else:
                    rows.extend(outputs.tolist())
                    start += len(batch)
                    if progress_cb:
                        progress_cb(start, len(chunks), Path(audio_path).stem)
                    continue
                # 离开异常处理后再清缓存，避免 traceback 持有失败批次的张量。
                torch.cuda.empty_cache()
                print(f"显存不足，改为每批 {batch_size} 段重试")
        if not rows:
            return ""
        # 所有批次都属于同一条音频，交给官方解码器统一拼接。
        indices = [(0, i) for i in range(len(rows))]
        return processor.decode(rows, skip_special_tokens=True, audio_chunk_index=indices)[0]

    if not 0 <= overlap_sec < chunk_sec:
        raise ValueError("重叠时长必须非负且小于分块时长")
    chunk_len = chunk_sec * sr
    stride = chunk_len - overlap_sec * sr

    segments = []
    for start in range(0, len(data), stride):
        end = min(start + chunk_len, len(data))
        # 不为不足一秒的新音频单独重转重叠区，保留全部尾音。
        if len(data) - end < sr:
            end = len(data)
        segments.append(data[start:end])
        if end == len(data):
            break

    max_overlap_chars = 0 if overlap_sec <= 0 else min(400, overlap_sec * 20 + 10)
    merged = ''
    name = Path(audio_path).stem
    for i, seg in enumerate(segments):
        if stop_event is not None and stop_event.is_set():
            raise TranscriptionCancelled()
        print(f"[{name}] 处理第 {i+1}/{len(segments)} 段...")
        if progress_cb:
            progress_cb(i + 1, len(segments), name)
        with torch.inference_mode():
            outputs, indices = generate(seg)
            text = processor.decode(outputs, skip_special_tokens=True,
                                    audio_chunk_index=indices)[0]
        merged = _merge_overlapped(merged, text, max_overlap_chars)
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


def resolve_device(device="auto"):
    if device == "auto":
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return device


def load_model(model_dir=MODEL_ID, device="auto"):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    device = resolve_device(device)
    # 加载完整的本地快照，避免每次启动都联网探测可选配置。
    if model_dir == MODEL_ID:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        files = ["model.safetensors", "config.json", "generation_config.json",
                 "processor_config.json", "chat_template.jinja", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json",
                 "alignment_tokenizer/tokenizer.json", "alignment_tokenizer/tokenizer_config.json"]
        try:
            cached = Path(snapshot_download(MODEL_ID, local_files_only=True))
        except LocalEntryNotFoundError:
            cached = None
        if cached and all((cached / name).is_file() for name in files):
            model_dir = cached
        else:
            model_dir = snapshot_download(MODEL_ID, allow_patterns=files)
    processor = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir)
    return model.to(device).eval(), processor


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
    parser.add_argument('--device', default='auto', help='推理设备：auto / cuda:0 / cpu')
    parser.add_argument('--language', default='zh', choices=LANGUAGES, help='识别语言，默认普通话')
    parser.add_argument('--verbatim', '--no-itn', action='store_true', help='保留口头语和重复')
    parser.add_argument('--chunk', type=int, default=0, help='0 使用 Nano 自动分段，正数为手动分块秒数')
    parser.add_argument('--overlap', type=int, default=1, help='手动分块重叠（秒）')

    args = parser.parse_args()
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

    # 注意：resolve_device 会触发 torch 的 import（约 10s），所以先给出提示再调用
    print("正在加载模型（首次需要导入 torch 并读取权重，请稍候）...")
    m, processor = load_model(device=args.device)
    print(f"模型已就绪（{resolve_device(args.device)}）")

    temp_audio_path = None
    cleanup_temp = False
    if is_video:
        print(f"正在从视频中提取音频: {input_path}")
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
            temp_audio_path = temp_audio.name

        if not extract_audio_from_video(str(input_path), temp_audio_path):
            sys.exit(1)

        audio_path = temp_audio_path
        cleanup_temp = True
    else:
        audio_path = str(input_path)
        cleanup_temp = False

    try:
        print(f"正在转录音频: {audio_path}")
        text = transcribe_audio(
            audio_path, m, processor,
            language=args.language,
            clean=not args.verbatim,
            chunk_sec=args.chunk,
            overlap_sec=args.overlap,
        )

        if args.output:
            output_path = Path(args.output)
        else:
            output_path = input_path.with_name(f"{input_path.stem}_out.txt")

        output_path.write_text(text, encoding="utf-8")
        print(f"\n转录完成！结果已保存到: {output_path}")
        print(f"\n转录内容:\n{text}")

    finally:
        if cleanup_temp and temp_audio_path and os.path.exists(temp_audio_path):
            os.unlink(temp_audio_path)


if __name__ == "__main__":
    main()

import io
import soundfile as sf
import numpy as np
from pydub import AudioSegment

TARGET_SR = 16000

def wav_bytes_to_segment(wav_bytes: bytes) -> AudioSegment:
    buf = io.BytesIO(wav_bytes)
    data, sr = sf.read(buf, dtype="float32", always_2d=False)
    if sr != TARGET_SR:
        # simple resample via pydub (ffmpeg), or keep SR consistent per backend
        seg = AudioSegment(
            (data * 32767).astype(np.int16).tobytes(),
            frame_rate=sr, sample_width=2, channels=1
        ).set_frame_rate(TARGET_SR)
    else:
        seg = AudioSegment(
            (data * 32767).astype(np.int16).tobytes(),
            frame_rate=sr, sample_width=2, channels=1
        )
    return seg.set_channels(1)

def concat_with_gaps(segments, gap_ms: int) -> bytes:
    out = AudioSegment.silent(duration=0)
    gap = AudioSegment.silent(duration=max(0, int(gap_ms)))
    for i, seg in enumerate(segments):
        out += seg
        if i < len(segments) - 1 and gap_ms > 0:
            out += gap
    buf = io.BytesIO()
    out.export(buf, format="wav")
    return buf.getvalue()

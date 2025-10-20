# app/backends/coqui_backend.py
from pathlib import Path
from typing import Optional
import tempfile, io, soundfile as sf
from TTS.api import TTS

class CoquiBackend:
    def __init__(self, model_id: str = "tts_models/multilingual/multi-dataset/xtts_v2", use_gpu: Optional[bool] = None):
        if use_gpu is None:
            try:
                import torch
                use_gpu = torch.cuda.is_available()
            except Exception:
                use_gpu = False
        try:
            from torch.serialization import add_safe_globals
            from TTS.tts.configs.xtts_config import XttsConfig
            add_safe_globals([XttsConfig])
        except Exception:
            pass

        self.model_id = model_id
        print(self.model_id)
        self.tts = TTS(model_name=model_id, progress_bar=False, gpu=use_gpu)

    def synth_segment(
        self,
        text: str,
        reference_audio: Path,
        language: Optional[str] = "en",
        voice: Optional[str] = None
    ) -> bytes:
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            self.tts.tts_to_file(
                text=text,
                speaker_wav=str(reference_audio),
                language=language or "en",
                file_path=tmp.name,
            )
            data, sr = sf.read(tmp.name, dtype="float32", always_2d=False)
        buf = io.BytesIO()
        sf.write(buf, data, sr, format="WAV")
        return buf.getvalue()

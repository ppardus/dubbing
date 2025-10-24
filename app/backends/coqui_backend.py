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
        self._is_multilingual = ("xtts" in model_id.lower()) or ("multilingual" in model_id.lower())
        self._is_vctk = "vctk" in model_id.lower()

        self.tts = TTS(model_name=model_id, progress_bar=False, gpu=use_gpu)

        # Prepare a safe default speaker for VCTK if available
        self._default_speaker = None
        try:
            if self._is_vctk and hasattr(self.tts, "speakers") and self.tts.speakers:
                # Use the first available speaker, e.g., 'p225'
                self._default_speaker = self.tts.speakers[0]
        except Exception:
            # Not fatal; we will fall back to a well-known ID below
            pass

    def synth_segment(
        self,
        text: str,
        reference_audio: Path,
        language: Optional[str] = "en",
        voice: Optional[str] = None,
    ) -> bytes:
        if not (text and text.strip()):
            raise ValueError("Empty text passed to synth_segment")

        try:
            with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                kwargs = {
                    "text": text,
                    "file_path": tmp.name,
                }

                if self._is_multilingual:
                    # XTTS v2: multilingual + voice cloning
                    kwargs["language"] = (language or "en")
                    kwargs["speaker_wav"] = str(reference_audio)

                elif self._is_vctk:
                    # VCTK VITS: multi-speaker; MUST give a speaker (no cloning)
                    # Prefer user-provided 'voice', else safe default, else common VCTK id.
                    speaker_choice = voice or self._default_speaker or "p225"
                    kwargs["speaker"] = speaker_choice
                    # DO NOT pass language or speaker_wav for VITS.

                # Single-speaker models (Jenny, Tacotron2-DDC): no language/speaker_wav/speaker.

                self.tts.tts_to_file(**kwargs)

                data, sr = sf.read(tmp.name, dtype="float32", always_2d=False)
            buf = io.BytesIO()
            sf.write(buf, data, sr, format="WAV")
            return buf.getvalue()
        except Exception as e:
            print(f"Coqui Synth Error : {e}")
            raise

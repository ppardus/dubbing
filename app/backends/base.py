from pathlib import Path
from typing import Optional

class TTSBackend:
    def synth_segment(self, text: str, reference_audio: Path,
                      language: Optional[str] = None, voice: Optional[str] = None) -> bytes:
        raise NotImplementedError

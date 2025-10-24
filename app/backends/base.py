from pathlib import Path
from typing import Optional

class TTSBackend:
    def synth_segment(self, text: str, reference_audio: Path) -> bytes:
        raise NotImplementedError

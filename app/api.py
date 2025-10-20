# app/api.py
import os
from fastapi import FastAPI, UploadFile, Form, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from pathlib import Path
import tempfile, io

from app.audio_utils import wav_bytes_to_segment, concat_with_gaps
from app.backends.coqui_backend import CoquiBackend
from app.backends.azure_backend import AzureTTSBackend
from app.backends.azure_backend_vc import AzureVoiceConversionBackend

app = FastAPI()

_coqui_backends = {}  # model_id -> CoquiBackend
_azure_tts = None
_azure_vc = None

def get_backend(engine: str, model_id: str | None = None):
    global _coqui_backends, _azure_tts, _azure_vc
    if engine == "coqui":
        model = model_id or "tts_models/multilingual/multi-dataset/xtts_v2"
        if model not in _coqui_backends:
            _coqui_backends[model] = CoquiBackend(model_id=model)
        return _coqui_backends[model]
    if engine == "azure":
        if _azure_tts is None:
            _azure_tts = AzureTTSBackend()
        return _azure_tts
    if engine == "azure_vc":
        if _azure_vc is None:
            _azure_vc = AzureVoiceConversionBackend()
        return _azure_vc
    raise HTTPException(400, "engine must be 'coqui', 'azure', or 'azure_vc'")

@app.post("/v1/synthesize")
async def synthesize(
    reference_audio: UploadFile,
    updated_transcript: str = Form(""),
    engine: str = Form("coqui"),
    gap_ms: int = Form(10),
    language: str | None = Form(None),
    voice: str | None = Form(None),
    model_id: str | None = Form(None),
):
    tmp_path = None
    try:
        raw = await reference_audio.read()
        suffix = Path(reference_audio.filename or "ref.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw)
            tmp.flush()
            tmp_path = Path(tmp.name)

        backend = get_backend(engine, model_id=model_id)

        if engine == "azure_vc":
            locale = language or "en-US"
            target_voice = voice or "en-US-AvaMultilingualNeural"
            wav_bytes = backend.convert(Path(tmp_path), target_voice=target_voice, locale=locale)
            headers = {"X-Segments": "1", "X-Engine": engine, "Content-Disposition": "inline; filename=azure_vc.wav"}
            return StreamingResponse(io.BytesIO(wav_bytes), media_type="audio/wav", headers=headers)

        lines = [s.strip() for s in (updated_transcript or "").split("\n") if s.strip()]
        if not lines:
            raise HTTPException(400, "updated_transcript must contain at least one non-empty line")

        if engine == "azure":
            lang = language or "en-US"
        else:
            lang = (language or "en").split("-")[0]

        segments = []
        for seg_text in lines:
            wav_b = backend.synth_segment(seg_text, tmp_path, language=lang, voice=voice)
            segments.append(wav_bytes_to_segment(wav_b))

        out_bytes = concat_with_gaps(segments, gap_ms=max(0, int(gap_ms or 0)))
        headers = {"X-Segments": str(len(segments)), "X-Engine": engine, "Content-Disposition": "inline; filename=output.wav"}
        return StreamingResponse(io.BytesIO(out_bytes), media_type="audio/wav", headers=headers)

    except HTTPException:
        raise
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        try:
            if tmp_path and tmp_path.exists():
                os.unlink(tmp_path)
        except Exception:
            pass

@app.get("/health")
def health():
    return {"ok": True}

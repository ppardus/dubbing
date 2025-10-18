from fastapi import FastAPI, UploadFile, Form, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from pathlib import Path
import tempfile, io

from app.audio_utils import wav_bytes_to_segment, concat_with_gaps
from app.backends.coqui_backend import CoquiBackend
from app.backends.azure_backend import AzureTTSBackend
from app.backends.azure_backend_vc import AzureVoiceConversionBackend

app = FastAPI()

_coqui = None
_azure_tts = None
_azure_vc = None

def get_backend(engine: str):
    global _coqui, _azure_tts, _azure_vc
    if engine == "coqui":
        if _coqui is None: _coqui = CoquiBackend()
        return _coqui
    if engine == "azure":
        if _azure_tts is None: _azure_tts = AzureTTSBackend()
        return _azure_tts
    if engine == "azure_vc":
        if _azure_vc is None: _azure_vc = AzureVoiceConversionBackend()
        return _azure_vc
    raise HTTPException(400, "engine must be 'coqui', 'azure', or 'azure_vc'")

@app.post("/v1/synthesize")
async def synthesize(
    reference_audio: UploadFile,
    updated_transcript: str = Form(""),
    engine: str = Form("coqui"),          # "coqui" | "azure" | "azure_vc"
    gap_ms: int = Form(10),
    language: str = Form(None),
    voice: str = Form(None),
):
    tmp_path = None
    try:
        # --- persist uploaded audio to a temp file ---
        raw = await reference_audio.read()
        suffix = Path(reference_audio.filename or "ref.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw)
            tmp.flush()
            tmp_path = Path(tmp.name)

        # --- pick backend ---
        backend = get_backend(engine)

        # =========================
        # Azure Voice Conversion
        # =========================
        if engine == "azure_vc":
            # VC converts the *reference audio content* to target voice, preserving timing/intonation.
            # updated_transcript is ignored by VC.
            locale = language or "en-US"
            target_voice = voice or "en-US-AvaMultilingualNeural"
            wav_bytes = backend.convert(Path(tmp_path), target_voice=target_voice, locale=locale)

            headers = {
                "X-Segments": "1",
                "X-Engine": engine,
                "Content-Disposition": "inline; filename=azure_vc.wav",
            }
            return StreamingResponse(io.BytesIO(wav_bytes), media_type="audio/wav", headers=headers)

        # =========================
        # Text → Speech engines
        # (coqui, azure)
        # =========================
        # Build segments from newline-delimited transcript
        lines = [s.strip() for s in (updated_transcript or "").split("\n") if s.strip()]
        if not lines:
            raise HTTPException(status_code=400, detail="updated_transcript must contain at least one non-empty line for text-to-speech engines ('coqui' or 'azure').")

        # language defaults
        if engine == "azure":
            lang = language or "en-US"
        else:  # coqui
            lang = language or "en"

        segments = []
        for seg_text in lines:
            wav_b = backend.synth_segment(seg_text, tmp_path, language=lang, voice=voice)
            segments.append(wav_bytes_to_segment(wav_b))

        out_bytes = concat_with_gaps(segments, gap_ms=max(0, int(gap_ms or 0)))
        headers = {
            "X-Segments": str(len(segments)),
            "X-Engine": engine,
            "Content-Disposition": "inline; filename=output.wav",
        }
        return StreamingResponse(io.BytesIO(out_bytes), media_type="audio/wav", headers=headers)

    except HTTPException:
        # re-raise FastAPI HTTP errors as-is
        raise
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        # best-effort temp cleanup
        try:
            if tmp_path and tmp_path.exists():
                os.unlink(tmp_path)
        except Exception:
            pass

@app.get("/health")
def health():
    return {"ok": True}

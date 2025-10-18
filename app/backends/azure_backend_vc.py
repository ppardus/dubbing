# app/backends/azure_backend_vc.py
# Azure Voice Conversion backend with robust decoding, SAS upload, and detailed logging.

import os
import io
import re
import uuid
import time
import json
import tempfile
import datetime
import logging
from pathlib import Path
from typing import Optional
from xml.sax.saxutils import quoteattr

# Optional: load .env automatically if python-dotenv is present
try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv(), override=False)
except Exception:
    pass

import azure.cognitiveservices.speech as speechsdk
from azure.storage.blob import (
    BlobServiceClient,
    generate_blob_sas,
    BlobSasPermissions,
)

from pydub import AudioSegment
import soundfile as sf
import numpy as np

# ---------------------------
# Logging
# ---------------------------

logger = logging.getLogger(__name__)
if not logger.handlers:
    # Basic configuration (you can configure the root logger from your app entrypoint if you prefer)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

# ---------------------------
# Helpers
# ---------------------------

def _ensure_wav_16k_mono(src_path: Path) -> Path:
    """
    Decode any common input via ffmpeg (pydub), convert to WAV 16k mono PCM16.
    Returns a temp WAV file path that the caller should delete.
    """
    logger.info(f"[VC] Normalizing audio: {src_path}")
    # pydub uses ffmpeg to decode formats like aac/m4a/mp3/wav/etc.
    seg = AudioSegment.from_file(str(src_path))
    seg = seg.set_channels(1).set_frame_rate(16000).set_sample_width(2)  # mono, 16k, 16-bit
    tmp_wav = Path(tempfile.mkstemp(suffix=".wav")[1])
    seg.export(str(tmp_wav), format="wav")  # 16-bit PCM by default

    # (Optional) re-write with soundfile to enforce subtype PCM_16 explicitly
    data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=False)
    out = Path(tempfile.mkstemp(suffix=".wav")[1])
    sf.write(str(out), data, sr, subtype="PCM_16")
    try:
        os.unlink(tmp_wav)
    except Exception:
        pass

    logger.info(f"[VC] Normalized WAV at 16k mono: {out}")
    return out


def _parse_account_from_conn_str(conn: str):
    """
    Extract account name and key from a classic connection string.
    """
    def pick(k):
        m = re.search(rf"{k}=([^;]+)", conn)
        return m.group(1) if m else None

    return pick("AccountName"), pick("AccountKey")


def _upload_with_sas(local_path: Path, container: str, conn: str, content_type: str = "audio/wav") -> str:
    """
    Upload the local file to Azure Blob Storage and return a read-only SAS URL that
    expires in 30 minutes.
    """
    service = BlobServiceClient.from_connection_string(conn)
    account_name, account_key = _parse_account_from_conn_str(conn)
    if not (account_name and account_key):
        raise RuntimeError("Invalid AZURE_STORAGE_CONNECTION_STRING: missing AccountName/AccountKey")

    blob_name = f"vc/{uuid.uuid4().hex}-{local_path.name}"
    blob_client = service.get_blob_client(container=container, blob=blob_name)

    logger.info(f"[VC] Uploading normalized WAV to blob: container={container}, name={blob_name}")
    with open(local_path, "rb") as f:
        blob_client.upload_blob(f, overwrite=True, content_type=content_type)

    sas = generate_blob_sas(
        account_name=account_name,
        container_name=container,
        blob_name=blob_name,
        account_key=account_key,
        permission=BlobSasPermissions(read=True),
        expiry=datetime.datetime.utcnow() + datetime.timedelta(minutes=30),
    )
    url = f"https://{account_name}.blob.core.windows.net/{container}/{blob_name}?{sas}"
    logger.info(f"[VC] SAS URL (30 min): {url}")
    return url


def _build_vc_ssml(voice: str, source_audio_url: str, locale: str = "en-US") -> str:
    """
    Build Voice Conversion SSML. We must escape the URL for XML attribute context.
    quoteattr() returns a properly quoted+escaped string, including surrounding quotes.
    """
    url_attr = quoteattr(source_audio_url)  # handles &, ", <, >
    return (
        f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
        f'xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="{locale}">'
        f'<voice xml:lang="{locale}" name="{voice}">'
        f'<mstts:voiceconversion url={url_attr}/>'
        f'</voice></speak>'
    )


# ---------------------------
# Backend
# ---------------------------

class AzureVoiceConversionBackend:
    """
    Voice Conversion: converts the SOURCE AUDIO to the target voice while preserving
    timing and prosody. It does NOT read new text.
    """

    def __init__(self):
        key = os.getenv("AZURE_SPEECH_KEY") or os.getenv("SPEECH_KEY")
        region = os.getenv("AZURE_SPEECH_REGION") or os.getenv("SPEECH_REGION")
        if not key or not region:
            raise RuntimeError("Azure Speech credentials missing (AZURE_SPEECH_KEY / AZURE_SPEECH_REGION).")

        self.storage_conn = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
        self.container = os.getenv("AZURE_STORAGE_CONTAINER", "vc-temp")
        if not self.storage_conn:
            raise RuntimeError("AZURE_STORAGE_CONNECTION_STRING missing for VC uploads.")

        self.speech_config = speechsdk.SpeechConfig(subscription=key, region=region)
        # Return WAV bytes to memory
        self.speech_config.set_speech_synthesis_output_format(
            speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm
        )

        logger.info("[VC] AzureVoiceConversionBackend initialized.")

    def convert(
        self,
        reference_audio: Path,
        target_voice: str = "en-US-AvaMultilingualNeural",
        locale: str = "en-US",
    ) -> bytes:
        """
        Convert the given reference audio into the target Azure Neural voice, preserving prosody.

        Returns WAV bytes. Raises RuntimeError with detailed info if Azure cancels.
        """
        start_ts = time.time()
        norm_path: Optional[Path] = None
        try:
            logger.info(f"[VC] Starting conversion. target_voice={target_voice}, locale={locale}, ref={reference_audio}")

            # 1) Normalize input to 16k mono PCM16 WAV (handles aac/m4a/mp3/wav via ffmpeg+pydub)
            norm_path = _ensure_wav_16k_mono(reference_audio)

            # 2) Upload normalized WAV to Blob using SAS
            src_url = _upload_with_sas(norm_path, self.container, self.storage_conn)

            # 3) Build SSML with <mstts:voiceconversion url="..."/>
            ssml = _build_vc_ssml(voice=target_voice, source_audio_url=src_url, locale=locale)

            # 4) Call Speech SDK with SSML (audio_config=None → in-memory bytes)
            synthesizer = speechsdk.SpeechSynthesizer(speech_config=self.speech_config, audio_config=None)
            result = synthesizer.speak_ssml_async(ssml).get()

            if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
                # Provide full cancellation details
                details = speechsdk.SpeechSynthesisCancellationDetails(result)
                err_info = {
                    "result_reason": str(result.reason),
                    "cancellation_reason": str(details.reason),
                    "error_details": details.error_details or "",
                }
                logger.error(f"[VC] Azure VC canceled: {json.dumps(err_info, ensure_ascii=False)}")
                raise RuntimeError(
                    f"Azure VC failed: {err_info['result_reason']}; "
                    f"cancellation_reason={err_info['cancellation_reason']}; "
                    f"error_details={err_info['error_details']}"
                )

            wav_bytes = result.audio_data
            dur_ms = int((time.time() - start_ts) * 1000)
            logger.info(f"[VC] Conversion success. bytes={len(wav_bytes)}, elapsed_ms={dur_ms}")
            return wav_bytes

        except Exception as e:
            # Log full stack trace for debugging
            logger.exception(f"[VC] Exception during convert(): {e}")
            raise RuntimeError(f"Azure VC Error: {e}") from e

        finally:
            # Cleanup temp files
            if norm_path and isinstance(norm_path, Path):
                try:
                    os.unlink(norm_path)
                    logger.debug(f"[VC] Deleted temp file: {norm_path}")
                except Exception:
                    pass

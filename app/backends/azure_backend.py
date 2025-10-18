import os, io
from dotenv import load_dotenv, find_dotenv
from pathlib import Path
from typing import Optional
import azure.cognitiveservices.speech as speechsdk

load_dotenv(find_dotenv(), override=False)

class AzureTTSBackend:
    def __init__(self):
        key = os.getenv("AZURE_SPEECH_KEY") or os.getenv("SPEECH_KEY")
        region = os.getenv("AZURE_SPEECH_REGION") or os.getenv("SPEECH_REGION")
        if not key or not region:
            raise RuntimeError("Azure Speech credentials missing.")
        self.speech_config = speechsdk.SpeechConfig(subscription=key, region=region)
        self.speech_config.set_speech_synthesis_output_format(
            speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm
        )

    def synth_segment(
        self,
        text: str,
        reference_audio: Path,                   # kept for parity; not used here
        language: Optional[str] = "en-US",
        voice: Optional[str] = "en-US-JennyNeural",
    ) -> bytes:
        if voice:
            self.speech_config.speech_synthesis_voice_name = voice
        elif language:
            self.speech_config.speech_synthesis_language = language
        synthesizer = speechsdk.SpeechSynthesizer(self.speech_config, audio_config=None)
        result = synthesizer.speak_text_async(text).get()
        if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
            details = getattr(result, "cancellation_details", None)
            raise RuntimeError(f"Azure TTS failed: {result.reason} {details or ''}")
        return result.audio_data

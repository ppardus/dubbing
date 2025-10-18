import os
from dotenv import load_dotenv, find_dotenv
import azure.cognitiveservices.speech as speechsdk

load_dotenv(find_dotenv(), override=False)

os.environ["AZURE_SPEECH_KEY"]      # should be set
os.environ["AZURE_SPEECH_REGION"]   # should be set

cfg = speechsdk.SpeechConfig(subscription=os.getenv("AZURE_SPEECH_KEY"),
                             region=os.getenv("AZURE_SPEECH_REGION"))

# These should NOT error:
cfg.speech_synthesis_voice_name = "en-US-JennyNeural"
cfg.speech_synthesis_language = "en-US"

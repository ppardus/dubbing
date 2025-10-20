# app/ui.py
import os
import io
import tempfile
import gradio as gr
import requests

API_URL = "http://localhost:8000/v1/synthesize"

# Human-readable labels for Coqui models
COQUI_MODELS = {
    "British / Neutral European (XTTS v2)": "tts_models/multilingual/multi-dataset/xtts_v2",
    "US-neutral (Jenny)": "tts_models/en/jenny/jenny",
    "American Female (Tacotron2-DDC)": "tts_models/en/ljspeech/tacotron2-DDC",
    "Smooth Multi-speaker British (VITS)": "tts_models/en/vctk/vits",
}

def go(ref_audio, updated_text, engine, gap_ms, language, voice, coqui_label):
    if not ref_audio:
        return None
    filename = os.path.basename(ref_audio)
    with open(ref_audio, "rb") as f:
        files = {"reference_audio": (filename, f)}
        data = {
            "updated_transcript": updated_text or "",
            "engine": engine,
            "gap_ms": int(gap_ms) if gap_ms else 10,
        }
        if language:
            data["language"] = language
        if voice:
            data["voice"] = voice
        # Map friendly label to internal model id
        if engine == "coqui" and coqui_label:
            model_id = COQUI_MODELS.get(coqui_label, coqui_label)
            data["model_id"] = model_id

        r = requests.post(API_URL, files=files, data=data)
    if r.status_code != 200:
        print("API error:", r.status_code, r.text)
        return None

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.write(r.content)
    tmp.flush()
    tmp.close()
    return tmp.name

with gr.Blocks() as demo:
    gr.Markdown("### 🎙️ Voice Transfer Demo (segments = newline; gap in ms)")
    with gr.Row():
        ref = gr.Audio(label="Reference Audio", type="filepath")
        updated = gr.Textbox(label="Updated Transcript (newline = gap)", lines=8)
    with gr.Row():
        engine = gr.Radio(
            choices=["coqui", "azure", "azure_vc"],
            value="coqui",
            label="Engine"
        )
        gap = gr.Number(value=10, label="Gap (ms)")
        lang = gr.Textbox(value="en", label="Language (coqui='en', azure='en-US')")
        voice = gr.Textbox(value="en-US-JennyNeural", label="Azure Voice (if azure)")
    with gr.Row():
        coqui_label = gr.Dropdown(
            choices=list(COQUI_MODELS.keys()),
            value="British / Neutral European (XTTS v2)",
            label="Coqui Model (used only when engine='coqui')",
            allow_custom_value=True,
        )
    btn = gr.Button("Synthesize")
    out = gr.Audio(label="Output", type="filepath")
    btn.click(go, inputs=[ref, updated, engine, gap, lang, voice, coqui_label], outputs=[out])

demo.queue().launch()

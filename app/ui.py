# app/ui.py
import os
import io
import tempfile
import gradio as gr
import requests

API_URL = "http://localhost:8000/v1/synthesize"

def go(ref_audio, updated_text, engine, gap_ms, language, voice):
    if not ref_audio:
        return None
    # ref_audio is a str path because type="filepath"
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
        r = requests.post(API_URL, files=files, data=data)
    if r.status_code != 200:
        # Optionally, show the server error in the UI
        try:
            return None
        finally:
            print("API error:", r.status_code, r.text)

    # Write response bytes to a temp WAV and return its path
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.write(r.content)
    tmp.flush()
    tmp.close()
    return tmp.name

with gr.Blocks() as demo:
    gr.Markdown("### Voice Transfer Demo (segments = newline; gap in ms)")
    with gr.Row():
        ref = gr.Audio(label="Reference Audio", type="filepath")
        updated = gr.Textbox(label="Updated Transcript (newline = gap)", lines=8)
    with gr.Row():
        # ✅ Default to Azure instead of Coqui
        engine = gr.Radio(choices=["coqui", "azure", "azure_vc"], value="coqui", label="Engine")

        gap = gr.Number(value=10, label="Gap (ms)")
        # ✅ Azure defaults
        lang = gr.Textbox(value="en", label="Language (coqui='en', azure='en-US')")
        voice = gr.Textbox(value="en-US-JennyNeural", label="Azure Voice (if azure)")
    btn = gr.Button("Synthesize")
    out = gr.Audio(label="Output", type="filepath")
    btn.click(go, inputs=[ref, updated, engine, gap, lang, voice], outputs=[out])

demo.queue().launch()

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


def go(ref_audio, updated_text, engine, gap_ms, coqui_label, speaker_id):
    """Send synthesis request to backend and return output WAV path."""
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
        # Map friendly label to internal model id
        if engine == "coqui" and coqui_label:
            model_id = COQUI_MODELS.get(coqui_label, coqui_label)
            data["model_id"] = model_id
        # Add optional speaker id for VITS model
        if speaker_id:
            data["voice"] = speaker_id

        r = requests.post(API_URL, files=files, data=data)
    if r.status_code != 200:
        print("API error:", r.status_code, r.text)
        return None

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.write(r.content)
    tmp.flush()
    tmp.close()
    return tmp.name


README_TEXT = """
## 🎙️ Voice Transfer & Text-to-Speech (TTS) Demo

This app lets you **transfer voice** from a reference audio sample or synthesize new speech using multiple backends.  
It supports **Coqui TTS** and **Azure Speech Services**.

---

### 🧩 How It Works
1. Upload a short **reference audio** (your target voice).
2. Enter an **updated transcript** — each new line becomes a new segment.
3. Choose an **engine**:
   - `coqui` → Open-source multilingual & voice cloning models.
   - `azure` → Azure neural text-to-speech.
   - `azure_vc` → Azure voice conversion.
4. Set **Gap (ms)** between segments.
5. Select a **Coqui Model** if using Coqui.
6. (Optional) For VITS, provide a **speaker ID** like `p225` or leave blank for default.

---

### 🗣️ Coqui Models
| Model | Type | Language | Voice Cloning |
|--------|------|-----------|----------------|
| British / Neutral European (XTTS v2) | Multilingual | 🌍 Multi | ✅ |
| US-neutral (Jenny) | Single-speaker | 🇺🇸 English | ❌ |
| American Female (Tacotron2-DDC) | Single-speaker | 🇺🇸 English | ❌ |
| Smooth Multi-speaker British (VITS) | Multi-speaker | 🇬🇧 English | ❌ (Speaker ID only) |

> XTTS v2 supports multilingual voice cloning with a reference sample.  
> Other Coqui models are mono-lingual/specific: reference audio is not used.
"""

with gr.Blocks(title="Voice Transfer Demo") as demo:
    # README / Instructions
    with gr.Accordion("📘 Project README / Instructions", open=True):
        gr.Markdown(README_TEXT)

    gr.Markdown("### 🎧 Generate Speech (segments = newline; gap in ms)")

    # Inputs
    with gr.Row():
        ref = gr.Audio(label="Reference Audio", type="filepath")
        updated = gr.Textbox(
            label="Updated Transcript (newline = gap)",
            lines=8,
            placeholder="Enter text to synthesize...\nEach new line becomes a new segment."
        )

    with gr.Row():
        engine = gr.Radio(
            choices=["coqui", "azure", "azure_vc"],
            value="coqui",
            label="Engine"
        )
        gap = gr.Number(value=10, label="Gap (ms)")
        coqui_label = gr.Dropdown(
            choices=list(COQUI_MODELS.keys()),
            value="British / Neutral European (XTTS v2)",
            label="Coqui Model (used only when engine='coqui')",
            allow_custom_value=True,
        )

    with gr.Row():
        speaker_id = gr.Textbox(
            label="Coqui Speaker ID (for VITS only, e.g. p225)",
            placeholder="Optional — leave blank for default",
        )

    # Autoplay toggle (off by default)
    autoplay_toggle = gr.Checkbox(value=False, label="Auto-play output")
    out = gr.Audio(label="Output Audio", type="filepath", autoplay=False)
    autoplay_toggle.change(lambda ap: gr.update(autoplay=ap), inputs=autoplay_toggle, outputs=out)

    # Action
    btn = gr.Button("🎤 Synthesize")
    btn.click(go, inputs=[ref, updated, engine, gap, coqui_label, speaker_id], outputs=[out])

demo.queue().launch()

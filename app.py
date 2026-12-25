import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import logging
from html import escape
from pathlib import Path

import spaces
import gradio as gr
from engine import extract, detector, prepare, infer, InputError, MAX_CHARS, MAX_BYTES

EMPTY = """<div class="result"><div class="dial" style="--score:0%"><strong>– –</strong></div>
<h2>Ready to analyze</h2><p>Enter at least 80 words of English prose to see the model score and a passage breakdown.</p></div>"""
START = "Paste text below or upload a document to replace it."
SAMPLE = """I took the long way to the library on Saturday because the road beside the canal was closed. A man in a yellow raincoat was selling old postcards by the station. One showed the exact corner where my grandmother used to live, back when the pharmacy was still a bakery. I bought it for the picture, but on the bus home I noticed a sentence on the back. Someone had written, in tiny blue letters, that the pears would be ready by Thursday. There was no address or stamp. I keep wondering whether the message ever reached anyone."""


def read_file(path, progress=gr.Progress()):
    if not path:
        return "", START, EMPTY
    try:
        text, note = extract(path, progress)
        return text, note, EMPTY
    except InputError as exc:
        return "", str(exc), EMPTY
    except Exception:
        logging.exception("Document extraction failed")
        return "", "Could not read this file. Check the format, password or UTF-8 encoding.", EMPTY


# ZeroGPU uses emulated CUDA at startup and real CUDA inside the decorated call.
COMPONENTS = detector()


@spaces.GPU(duration=30)
def analyze_passages(parts, total, token_count):
    return infer(parts, total, token_count, COMPONENTS)


def analyze(text, progress=gr.Progress()):
    try:
        parts, count, size = prepare(text or "", COMPONENTS[0])
        progress(0.1, desc=f"Analyzing {len(parts)} passage(s) · waiting for GPU execution")
        value, rows, total, tokens = analyze_passages(parts, count, size)
    except InputError as exc:
        return f'<div class="result"><h2>Check your text</h2><p>{escape(str(exc))}</p></div>'
    except Exception:
        logging.exception("Detector failed")
        return '<div class="result"><h2>Detector unavailable</h2><p>Retry shortly. If this continues, check the Space logs for model download or memory errors.</p></div>'
    label = "AI-leaning" if value >= .7 else "Human-leaning" if value <= .3 else "Inconclusive"
    pct = f"{value:.1%}"
    coverage = "All passages" if total == len(rows) else f"Sampled {len(rows)} of {total} passages"
    passages = "".join(
        f'<details><summary>Passage {i} <b>{s:.1%}</b></summary><p>{escape(part)}</p></details>'
        for i, _, s, part in rows
    )
    return f"""<div class="result done">
    <div class="dial" style="--score:{pct}"><strong>{pct}</strong></div>
    <h2>{label}</h2><p>AI model score · {len(text.split()):,} words</p>
    <p>{coverage} · {sum(r[1] for r in rows):,} of {tokens:,} tokens</p></div>
    <div class="passages">{passages}</div>"""


wave = "".join(f'<i style="height:{v}px"></i>' for v in
               [8,16,24,12,32,52,30,18,40,68,44,24,14,26,48,76,94,58,34,20,38,68,36,22,10,16,32,48,26,14,6])
with gr.Blocks(title="Inkline · AI text detector", delete_cache=(900, 3600)) as demo:
    gr.HTML(f"""<header class="hero"><div><small>INKLINE &nbsp; / &nbsp; ENGLISH</small>
    <h1>AI text detector</h1><p>Review writing patterns across a document or a pasted passage.</p></div>
    <div class="wave" aria-hidden="true">{wave}</div></header>""")
    with gr.Row(elem_id="panels"):
        with gr.Column(scale=6, min_width=285, elem_classes=["inkpanel"]):
            gr.HTML('<h2 class="title">Your text</h2>')
            upload = gr.File(label="PDF, image or TXT · 15 MB · up to 12 pages",
                             file_types=[".pdf", ".png", ".jpg", ".jpeg", ".webp", ".txt"],
                             type="filepath", height=158)
            note = gr.Markdown(START, elem_id="note")
            box = gr.Textbox(label="English text", placeholder="Paste your writing here…",
                             lines=8, max_lines=14, max_length=MAX_CHARS, buttons=["copy"])
            with gr.Row(elem_id="actions"):
                run = gr.Button("Analyze text  →", variant="primary", scale=3, min_width=135, elem_id="run")
                sample = gr.Button("Try sample", min_width=122)
                clear = gr.Button("Clear", min_width=70)
        with gr.Column(scale=5, min_width=285, elem_classes=["inkpanel"]):
            gr.HTML('<h2 class="title">Analysis</h2>')
            result = gr.HTML(EMPTY)
            gr.HTML("""<aside><b>How to read the score</b><p>Higher scores indicate stronger AI-like patterns.
            The score is neither the percentage of AI-written words nor proof of authorship.
            Editing, OCR errors and writing style can affect the result.</p></aside>""")
    with gr.Accordion("Model, coverage and privacy", open=False):
        gr.Markdown("""[Desklib v1.01](https://huggingface.co/desklib/ai-text-detector-v1.01) analyzes English prose in balanced passages of up to 510 tokens. Beyond 12 passages, the app samples 12 across the document. It averages scores by token count. The 30% and 70% cutoffs are display heuristics. Passage previews use reconstructed text.

Use plain prose. Avoid code, tables and confidential files. Content is processed on this server. Gradio temporarily caches uploads. Analysis may take longer while waiting for a shared GPU.""")
    upload.upload(read_file, upload, [box, note, result], concurrency_id="worker", concurrency_limit=1)
    upload.clear(lambda: ("", START, EMPTY), None, [box, note, result])
    box.input(lambda: EMPTY, None, result, queue=False, show_progress="hidden")
    run.click(analyze, box, result, concurrency_id="worker", concurrency_limit=1)
    sample.click(lambda: (None, SAMPLE, "Example passage · Try analyzing or editing it.", EMPTY),
                 None, [upload, box, note, result])
    clear.click(lambda: (None, "", START, EMPTY), None, [upload, box, note, result])

if __name__ == "__main__":
    demo.queue(max_size=12).launch(
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate", font=["Arial", "sans-serif"]),
        css=Path(__file__).with_name("style.css").read_text(),
        max_file_size=MAX_BYTES, footer_links=[], ssr_mode=False,
    )

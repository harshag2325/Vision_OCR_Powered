"""English document extraction and Desklib inference."""
import math
import os
import subprocess
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import pypdfium2 as pdf
from PIL import Image, ImageOps

MODEL = "desklib/ai-text-detector-v1.01"
REVISION = "5fdea974cd4287c61674951ec78803aa274e2fb7"
MAX_CHARS = 100_000
MAX_BYTES = 15 * 1024**2


class InputError(ValueError):
    pass


def ocr(image):
    image.thumbnail((2600, 2600))
    gray = ImageOps.grayscale(image)
    buffer = BytesIO()
    ImageOps.autocontrast(gray).save(buffer, format="PNG")
    try:
        result = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", "eng"],
            input=buffer.getvalue(), capture_output=True, check=True, timeout=30,
            env={**os.environ, "OMP_THREAD_LIMIT": "2"},
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise InputError("OCR failed. Try a smaller, sharper scan or paste the text.") from exc
    return result.stdout.decode("utf-8").strip()


def pdf_page(page):
    textpage = page.get_textpage()
    try:
        text = textpage.get_text_bounded().strip().replace("\r\n", "\n")
    finally:
        textpage.close()
    if sum(c.isalnum() for c in text) >= 30:
        return text, False
    longest = max(page.get_size())
    if not math.isfinite(longest) or longest <= 0:
        raise InputError("Invalid PDF page size.")
    bitmap = page.render(scale=min(3, 2400 / longest))
    try:
        scanned = ocr(bitmap.to_pil().copy())
        return (scanned, True) if len(scanned) > len(text) else (text, True)
    finally:
        bitmap.close()


def extract(path, progress):
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise InputError("Choose a file under 15 MB.")
    ext = path.suffix.lower()
    if ext == ".pdf":
        doc = pdf.PdfDocument(str(path))
        pages, scans, empty = [], 0, []
        try:
            if not 1 <= len(doc) <= 12:
                raise InputError("Choose a PDF with 1–12 pages. Split longer files first.")
            for i in range(len(doc)):
                progress(i / len(doc), desc=f"Reading page {i+1} of {len(doc)}")
                page = doc[i]
                try:
                    part, used_ocr = pdf_page(page)
                finally:
                    page.close()
                scans += used_ocr
                if not part:
                    empty.append(str(i + 1))
                pages.append(part)
                if sum(map(len, pages)) > MAX_CHARS:
                    raise InputError("Split the PDF into smaller sections under 100,000 characters.")
        finally:
            doc.close()
        text = "\n\n".join(pages)
        note = f"Pages read · {len(pages)}   /   OCR pages · {scans}"
        if empty:
            note += "   /   No text on pages " + ", ".join(empty)
    elif ext == ".txt":
        text, note = path.read_text(encoding="utf-8-sig"), "Text file imported"
    elif ext in {".png", ".jpg", ".jpeg", ".webp"}:
        progress(0.2, desc="Reading image with OCR")
        with Image.open(path, formats=["PNG", "JPEG", "WEBP"]) as im:
            if im.width * im.height > 25_000_000:
                raise InputError("Reduce the image to 25 megapixels or less.")
            rgba = ImageOps.exif_transpose(im).convert("RGBA")
            white = Image.new("RGB", rgba.size, "white")
            white.paste(rgba, mask=rgba.getchannel("A"))
            text, note = ocr(white), "Image read with English OCR"
    else:
        raise InputError("Choose a PDF, TXT, PNG, JPEG or WebP file.")
    if len(text) > MAX_CHARS:
        raise InputError("Split the document into sections under 100,000 characters.")
    if not text.strip():
        raise InputError("No readable text found. Try a clearer scan or paste English text.")
    return text.strip(), note + " · Review the text before analysis."


@lru_cache(maxsize=1)
def detector():
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from transformers import DebertaV2Config, DebertaV2Model

    def asset(name):
        local = os.getenv("MODEL_DIR")
        return str(Path(local) / name) if local else hf_hub_download(MODEL, name, revision=REVISION)

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    tokenizer = Tokenizer.from_file(asset("tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    config = DebertaV2Config.from_json_file(asset("config.json"))
    weights = load_file(asset("model.safetensors"))
    head = torch.nn.Linear(config.hidden_size, 1)
    head.load_state_dict({k: weights.pop("classifier." + k) for k in ("weight", "bias")})
    backbone = DebertaV2Model(config)
    backbone.load_state_dict({k.removeprefix("model."): v for k, v in weights.items()})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return tokenizer, backbone.eval().to(device), head.eval().to(device), device


def passages(ids):
    # Balance lengths to avoid a tiny final passage. Reserve CLS and SEP.
    count = math.ceil(len(ids) / 510)
    if count == 0:
        raise InputError("No readable tokens.")
    selected = range(count) if count <= 12 else [round(i * (count-1) / 11) for i in range(12)]
    return [(i+1, ids[i*len(ids)//count:(i+1)*len(ids)//count]) for i in selected], count


def prepare(text, tokenizer):
    if len(text) > MAX_CHARS:
        raise InputError("Use up to 100,000 characters at a time.")
    clean = " ".join(text.split())
    if len(clean.split()) < 80:
        raise InputError("Add more English prose to reach 80 words. Short samples are unreliable.")
    ids = tokenizer.encode(clean, add_special_tokens=False).ids
    parts, total = passages(ids)
    return parts, total, len(ids)


def infer(parts, total, token_count, components):
    import torch
    tokenizer, model, head, device = components
    rows = []
    with torch.inference_mode():
        for number, chunk in parts:
            x = torch.tensor([[tokenizer.token_to_id("[CLS]"), *chunk,
                               tokenizer.token_to_id("[SEP]")]], device=device)
            hidden = model(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state
            value = head(hidden.mean(dim=1)).sigmoid().item()
            if not math.isfinite(value):
                raise RuntimeError("Invalid detector output")
            rows.append((number, len(chunk), value, tokenizer.decode(chunk)))
    avg = sum(n*s for _, n, s, _ in rows) / sum(n for _, n, _, _ in rows)
    return avg, rows, total, token_count

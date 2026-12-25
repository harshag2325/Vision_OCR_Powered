---
title: Inkline AI Text Detector
emoji: 🖋️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "6.34.0"
python_version: "3.12.12"
app_file: app.py
models:
  - desklib/ai-text-detector-v1.01
---

# Inkline

Upload a PDF, image or UTF-8 text file, or paste English prose. Review any OCR errors in the editor and choose **Analyze text**. Expand individual passages to inspect the writing behind each score. **Try sample** replaces the current input with an example.

## Deploy on Hugging Face Spaces

1. Back up your existing Space. Select the Gradio SDK and keep ZeroGPU enabled. This build uses torch==2.10.0 and requests GPU time only for model inference.
2. Extract the ZIP locally and upload its contents directly into the repository root. Replace the old app and requirements. Keep the YAML above at the top of README.md. If you have an existing description, append it below the YAML.
3. Commit the files together. Gradio installs Python dependencies from requirements.txt and Debian OCR packages from packages.txt. Wait for the build to finish.
4. Choose **Try sample**, then **Analyze text**. The app downloads at startup about 1.75 GB from the public model repository. Subsequent analyses reuse the loaded model while the process stays alive. No API key is required.

## Interpretation

The [Desklib v1.01 model](https://huggingface.co/desklib/ai-text-detector-v1.01) uses DeBERTa-v3-large, mean pooling and a binary classifier. The weights are pinned to a specific revision in engine.py. Scores reflect model patterns. Human writing may score high and generated writing may score low. Never use a score alone to determine authorship or penalize a writer.

The app requires 80 whitespace-separated words and accepts up to 100,000 characters. It divides text into balanced passages of at most 510 tokens. For more than 12 passages, it selects 12 evenly spaced passages including the first and last. The overall score is a token-weighted average. Scores at or below 30% display as human-leaning and at or above 70% as AI-leaning. The middle band is inconclusive. These are interface choices, not validated thresholds. Passage boundaries can split sentences.

## File handling

The limit is 15 MB, 12 PDF pages or 25 megapixels per image. PDFium reads native PDF text. Pages with fewer than 30 alphanumeric characters also go through English Tesseract OCR. The longer result is retained. Mixed pages containing embedded images alongside selectable text can miss image content. Check reading order, scans and tables manually.

Uploads are processed on the Space server. Gradio checks its temporary cache every 15 minutes for files older than one hour. Clearing the form resets the screen. Avoid uploading sensitive material to a public Space.

## Local Linux setup

Use Python 3.12 on x86-64 Linux. Install tesseract-ocr and tesseract-ocr-eng with your OS package manager. In a fresh virtual environment run the following commands.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python app.py
```

The tests cover extraction and passage selection without downloading model weights. For offline inference, point MODEL_DIR at a local copy of the pinned repository containing config.json, tokenizer.json and model.safetensors.

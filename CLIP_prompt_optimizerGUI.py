"""
CLIP Prompt Optimizer
=====================
Downloads required model files on first run into a 'models/' folder
next to the executable. Subsequent launches use the cached local files.

Dependencies bundled in exe: customtkinter, tkinter, requests
Downloaded on first run: CLIP tokenizer vocab, spaCy en_core_web_sm
"""

import os
import sys
import re
import json
import threading
import urllib.request
import urllib.error
import zipfile
import tarfile
import shutil
import subprocess
import tempfile
from pathlib import Path
from collections import Counter


# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────

def exe_dir() -> Path:
    """Return the directory that contains the exe (or script when developing)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).parent


MODELS_DIR = exe_dir() / "models"
CLIP_DIR   = MODELS_DIR / "clip_tokenizer"
SPACY_DIR  = MODELS_DIR / "en_core_web_sm"


# ─────────────────────────────────────────────
# CLIP tokenizer files (vocab + merges only — no torch)
# From HuggingFace raw file CDN — tiny files, ~500 KB total
# ─────────────────────────────────────────────

CLIP_FILES = {
    "vocab.json":    "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/vocab.json",
    "merges.txt":    "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/merges.txt",
    "tokenizer_config.json": "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/tokenizer_config.json",
    "special_tokens_map.json": "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/special_tokens_map.json",
}

# spaCy en_core_web_sm wheel — ~12 MB
SPACY_MODEL_URL = "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl"
SPACY_MODEL_VERSION = "3.7.1"


# ─────────────────────────────────────────────
# Download helpers
# ─────────────────────────────────────────────

def download_file(url: str, dest: Path, progress_cb=None):
    """Download url → dest, calling progress_cb(bytes_done, total) if given."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        done  = 0
        chunk = 65536
        with open(tmp, "wb") as f:
            while True:
                data = resp.read(chunk)
                if not data:
                    break
                f.write(data)
                done += len(data)
                if progress_cb:
                    progress_cb(done, total)
    tmp.rename(dest)


def extract_whl_model(whl_path: Path, dest_dir: Path, package_prefix: str):
    """
    A .whl is a zip. Extract the package folder that starts with package_prefix
    into dest_dir (which becomes the package root).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(whl_path, "r") as z:
        members = [m for m in z.namelist() if m.startswith(package_prefix)]
        for member in members:
            rel = member[len(package_prefix):]
            if not rel:
                continue
            target = dest_dir / rel
            if member.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def models_ready() -> bool:
    clip_ok  = (CLIP_DIR / "vocab.json").exists() and (CLIP_DIR / "merges.txt").exists()
    spacy_ok = (SPACY_DIR / "meta.json").exists()
    return clip_ok and spacy_ok


# ─────────────────────────────────────────────
# Lazy model holders
# ─────────────────────────────────────────────

_clip_tokenizer = None
_spacy_nlp      = None


def get_clip_tokenizer():
    global _clip_tokenizer
    if _clip_tokenizer is None:
        from transformers import CLIPTokenizer
        _clip_tokenizer = CLIPTokenizer.from_pretrained(str(CLIP_DIR))
    return _clip_tokenizer


def get_spacy():
    global _spacy_nlp
    if _spacy_nlp is None:
        import spacy
        _spacy_nlp = spacy.load(str(SPACY_DIR))
    return _spacy_nlp


# ─────────────────────────────────────────────
# Analysis logic
# ─────────────────────────────────────────────

CLIP_TOKEN_LIMIT = 77

FILLER_PHRASES = [
    "this is", "there is", "there are",
    "image of", "picture of", "photo of",
    "in the image", "in this image",
]


def clean_filler(text: str) -> str:
    t = text.lower()
    for phrase in FILLER_PHRASES:
        t = t.replace(phrase, "")
    return t


def normalize_spacing(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def conservative_optimize(text: str) -> str:
    return normalize_spacing(clean_filler(text))


def aggressive_optimize(text: str) -> str:
    text = clean_filler(text)
    text = text.replace(".", ",")
    text = re.sub(r"\b(with|and|of|in|the|a|an)\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r",+", ",", text)
    return normalize_spacing(text)


def clip_token_count(text: str) -> int:
    return len(get_clip_tokenizer().encode(text))


def token_breakdown(text: str):
    words = text.split()
    result = []
    tok = get_clip_tokenizer()
    for word in words:
        n = len(tok.encode(word, add_special_tokens=False))
        result.append((word, n))
    return result


def run_analysis(text: str) -> str:
    nlp = get_spacy()
    doc = nlp(text)

    nouns      = [chunk.text for chunk in doc.noun_chunks]
    adjectives = [token.text for token in doc if token.pos_ == "ADJ"]
    verbs      = [token.lemma_ for token in doc if token.pos_ == "VERB"]

    orig_tokens = clip_token_count(text)
    breakdown   = token_breakdown(text)
    cons        = conservative_optimize(text)
    aggr        = aggressive_optimize(text)
    cons_tokens = clip_token_count(cons)
    aggr_tokens = clip_token_count(aggr)

    lines = []
    lines.append("===== CLIP ENCODER LIMIT =====")
    over = orig_tokens - CLIP_TOKEN_LIMIT
    if over > 0:
        lines.append(f"  CLIP encoder:  {orig_tokens:>3} / {CLIP_TOKEN_LIMIT} tokens  ⚠ {over} tokens will be truncated")
    else:
        lines.append(f"  CLIP encoder:  {orig_tokens:>3} / {CLIP_TOKEN_LIMIT} tokens  ✓")
    lines.append("")

    lines.append("===== LINGUISTIC ANALYSIS =====")
    lines.append(f"Noun Phrases:\n{nouns}\n")
    lines.append(f"Adjectives:\n{adjectives}\n")
    lines.append(f"Verbs (lemma):\n{verbs}\n")

    lines.append("===== TOKEN ANALYSIS (CLIP) =====")
    lines.append(f"Total Tokens: {orig_tokens} / {CLIP_TOKEN_LIMIT}\n")
    lines.append("Token Cost Per Word:")
    for word, count in breakdown:
        flag = " ⚠" if count > 1 else ""
        lines.append(f"  {word} → {count} token{'s' if count>1 else ''}{flag}")
    lines.append("")

    lines.append("===== CONSERVATIVE OPTIMIZATION =====")
    saved_c = orig_tokens - cons_tokens
    suffix_c = f"  ⚠ still {cons_tokens - CLIP_TOKEN_LIMIT} over limit" if cons_tokens > CLIP_TOKEN_LIMIT else "  ✓"
    lines.append(f"CLIP tokens: {cons_tokens} / {CLIP_TOKEN_LIMIT} (saved {saved_c}){suffix_c}")
    lines.append(cons)
    lines.append("")

    lines.append("===== AGGRESSIVE OPTIMIZATION =====")
    saved_a = orig_tokens - aggr_tokens
    suffix_a = f"  ⚠ still {aggr_tokens - CLIP_TOKEN_LIMIT} over limit" if aggr_tokens > CLIP_TOKEN_LIMIT else "  ✓"
    lines.append(f"CLIP tokens: {aggr_tokens} / {CLIP_TOKEN_LIMIT} (saved {saved_a}){suffix_a}")
    lines.append(aggr)

    return "\n".join(lines)


# ─────────────────────────────────────────────
# GUI
# ─────────────────────────────────────────────

def main():
    import customtkinter as ctk
    from tkinter import messagebox

    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")

    app = ctk.CTk()
    app.title("CLIP Prompt Optimizer")
    app.geometry("1400x900")
    app.minsize(900, 600)

    # ── Download screen ──────────────────────────────────────────
    download_frame = ctk.CTkFrame(app)
    download_frame.place(relx=0, rely=0, relwidth=1, relheight=1)

    ctk.CTkLabel(
        download_frame,
        text="CLIP Prompt Optimizer",
        font=("Arial", 28, "bold"),
    ).pack(pady=(60, 10))

    status_label = ctk.CTkLabel(
        download_frame,
        text="Checking for required model files…",
        font=("Arial", 15),
    )
    status_label.pack(pady=10)

    progress_bar = ctk.CTkProgressBar(download_frame, width=500)
    progress_bar.pack(pady=10)
    progress_bar.set(0)

    detail_label = ctk.CTkLabel(download_frame, text="", font=("Arial", 12), text_color="gray")
    detail_label.pack(pady=5)

    # ── Main screen ──────────────────────────────────────────────
    main_frame = ctk.CTkFrame(app)

    ctk.CTkLabel(
        main_frame,
        text="CLIP Prompt Optimizer",
        font=("Arial", 32, "bold"),
    ).pack(pady=20)

    input_box = ctk.CTkTextbox(main_frame, height=200, font=("Arial", 14))
    input_box.pack(fill="both", expand=False, padx=30, pady=10)
    input_box.insert("end", "Enter your image generation prompt here…")

    output_box = ctk.CTkTextbox(main_frame, font=("Courier", 13))
    output_box.pack(fill="both", expand=True, padx=30, pady=(0, 20))

    def do_analyze():
        text = input_box.get("1.0", "end").strip()
        if not text or text == "Enter your image generation prompt here…":
            return
        analyze_btn.configure(state="disabled", text="Analyzing…")
        output_box.delete("1.0", "end")
        output_box.insert("end", "Running analysis…\n")

        def worker():
            try:
                result = run_analysis(text)
                app.after(0, lambda: _show_result(result))
            except Exception as e:
                app.after(0, lambda: _show_result(f"Error: {e}"))

        threading.Thread(target=worker, daemon=True).start()

    def _show_result(text):
        output_box.delete("1.0", "end")
        output_box.insert("end", text)
        analyze_btn.configure(state="normal", text="Analyze + Optimize")

    analyze_btn = ctk.CTkButton(
        main_frame,
        text="Analyze + Optimize",
        command=do_analyze,
        height=45,
        font=("Arial", 16, "bold"),
    )
    analyze_btn.pack(pady=10)

    # ── Download logic ───────────────────────────────────────────
    def update_status(msg):
        app.after(0, lambda: status_label.configure(text=msg))

    def update_detail(msg):
        app.after(0, lambda: detail_label.configure(text=msg))

    def update_progress(val):          # 0.0–1.0
        app.after(0, lambda: progress_bar.set(val))

    def switch_to_main():
        download_frame.place_forget()
        main_frame.place(relx=0, rely=0, relwidth=1, relheight=1)

    def download_worker():
        try:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)

            # ── CLIP tokenizer files ──────────────────────────────
            if not ((CLIP_DIR / "vocab.json").exists() and (CLIP_DIR / "merges.txt").exists()):
                update_status("Downloading CLIP tokenizer vocab files…")
                CLIP_DIR.mkdir(parents=True, exist_ok=True)
                n = len(CLIP_FILES)
                for i, (fname, url) in enumerate(CLIP_FILES.items()):
                    update_detail(f"Fetching {fname}")
                    update_progress(0.05 + 0.25 * (i / n))
                    dest = CLIP_DIR / fname
                    if not dest.exists():
                        download_file(url, dest)
                update_detail("CLIP tokenizer ready ✓")
            else:
                update_detail("CLIP tokenizer already cached ✓")

            update_progress(0.30)

            # ── spaCy model ───────────────────────────────────────
            if not (SPACY_DIR / "meta.json").exists():
                update_status("Downloading spaCy language model (~12 MB)…")
                whl_path = MODELS_DIR / f"en_core_web_sm-{SPACY_MODEL_VERSION}.whl"

                if not whl_path.exists():
                    def spacy_progress(done, total):
                        if total:
                            frac = 0.30 + 0.55 * (done / total)
                            update_progress(frac)
                            mb = done / 1_048_576
                            update_detail(f"{mb:.1f} MB downloaded…")

                    download_file(SPACY_MODEL_URL, whl_path, spacy_progress)

                update_status("Extracting spaCy model…")
                update_detail("Unpacking…")
                # The package inside the whl is en_core_web_sm/
                extract_whl_model(
                    whl_path,
                    SPACY_DIR,
                    f"en_core_web_sm/en_core_web_sm-{SPACY_MODEL_VERSION}/",
                )
                # Clean up the whl to save space
                whl_path.unlink(missing_ok=True)
                update_detail("spaCy model ready ✓")
            else:
                update_detail("spaCy model already cached ✓")

            update_progress(0.90)

            # ── Warm up imports (pre-load into memory) ────────────
            update_status("Loading models into memory…")
            update_detail("This takes a few seconds on first run…")
            get_clip_tokenizer()   # loads transformers vocab
            get_spacy()            # loads spaCy model
            update_progress(1.0)
            update_status("Ready!")
            update_detail(f"Models stored in: {MODELS_DIR}")

            app.after(800, switch_to_main)

        except Exception as e:
            app.after(0, lambda: _download_error(str(e)))

    def _download_error(msg):
        status_label.configure(text="Download failed", text_color="red")
        detail_label.configure(text=msg, text_color="red")
        retry_btn = ctk.CTkButton(
            download_frame,
            text="Retry",
            command=lambda: [retry_btn.destroy(), start_download()],
        )
        retry_btn.pack(pady=10)

    def start_download():
        update_status("Checking for required model files…")
        update_detail("")
        update_progress(0)
        threading.Thread(target=download_worker, daemon=True).start()

    # Kick off immediately
    start_download()
    app.mainloop()


if __name__ == "__main__":
    main()

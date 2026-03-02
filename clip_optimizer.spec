# clip_optimizer.spec
# Build with:  pyinstaller clip_optimizer.spec
#
# Strategy: exclude heavy ML libraries from the bundle.
# They are downloaded at first run into a 'models/' folder next to the exe.

import sys
import os
from PyInstaller.utils.hooks import collect_data_files

block_cipher = None

# ── Collect only what customtkinter needs ──────────────────────────────────────
ctk_datas = collect_data_files("customtkinter")

# ── Full exclusion list — be very explicit on Windows ─────────────────────────
EXCLUDES = [
    # Giant ML runtimes — most important to exclude
    "torch", "torchvision", "torchaudio",
    "tensorflow", "tensorflow_core", "tensorflow_estimator",
    "jax", "jaxlib",                      # ← jaxlib was being pulled in; explicitly block
    "flax", "optax",
    # transformers model weight classes we don't use
    "transformers.models.bert",
    "transformers.models.gpt2",
    "transformers.models.gpt_neo",
    "transformers.models.t5",
    "transformers.models.roberta",
    "transformers.models.bart",
    "transformers.models.llama",
    "transformers.models.mistral",
    "transformers.modeling_utils",        # avoids pulling torch via model loading
    "transformers.generation",
    # Scientific / data stack
    "scipy", "scipy.signal", "scipy.fft",
    "matplotlib", "matplotlib.backends",
    "pandas", "pandas.core",
    "sklearn", "scikit_learn",
    "cv2", "PIL.ImageQt",
    "sympy", "statsmodels",
    # Notebook / dev tools
    "IPython", "jupyter", "notebook",
    "pytest",
    "pydoc", "doctest",
    # nltk — pulled in transitively via spaCy but not needed; it imports
    # pydoc which PyInstaller strips by default, causing runtime crashes
    "nltk",
    "nltk.collocations",
    "nltk.metrics",
    # NOTE: setuptools and distutils intentionally NOT excluded —
    # pkg_resources (and its jaraco deps) need them at runtime.
    # Other heavy optional deps
    "onnxruntime", "onnx",
    "numba", "llvmlite",
    "cupy", "cudf",
    "triton",
    "accelerate",
    "datasets",
    "evaluate",
    "diffusers",
    "peft",
]

a = Analysis(
    ["CLIP_prompt_optimizerGUI.py"],
    pathex=[],
    binaries=[],
    datas=ctk_datas,
    hiddenimports=[
        # tkinter
        "tkinter",
        "tkinter.ttk",
        "tkinter.messagebox",
        # customtkinter
        "customtkinter",
        # packaging
        "packaging",
        "packaging.version",
        "packaging.specifiers",
        "packaging.requirements",
        # transformers — tokenizer only (no model weights)
        "transformers",
        "transformers.models.clip",
        "transformers.models.clip.tokenization_clip",
        "tokenizers",
        "tokenizers.implementations",
        "regex",
        "filelock",
        "huggingface_hub",
        "huggingface_hub.file_download",
        # HTTP
        "requests",
        "urllib3",
        "certifi",
        "charset_normalizer",
        "idna",
        # spaCy core (no model data — downloaded at runtime)
        "spacy",
        "spacy.lang",
        "spacy.lang.en",
        "spacy.tokens",
        "spacy.tokens.doc",
        "spacy.tokens.span",
        "spacy.tokens.token",
        "spacy.pipeline",
        "spacy.pipeline.tok2vec",
        "spacy.pipeline.tagger",
        "spacy.pipeline.dep_parser",
        "spacy.pipeline.ner",
        "spacy.pipeline.senter",
        "spacy.pipeline.sentencizer",
        "spacy.matcher",
        "spacy.morphology",
        "spacy.vocab",
        "spacy.lexeme",
        "spacy.strings",
        "spacy.attrs",
        "spacy.errors",
        "spacy.tokenizer",
        "spacy.util",
        "spacy.schemas",
        "spacy.cli",
        "spacy.kb",
        "spacy.ml",
        # spaCy deps
        "thinc",
        "thinc.api",
        "thinc.backends",
        "thinc.backends.numpy_ops",
        "thinc.config",
        "thinc.types",
        "cymem",
        "preshed",
        "preshed.maps",
        "murmurhash",
        "blis",
        "srsly",
        "srsly.msgpack_",
        "catalogue",
        "typer",
        "wasabi",
        "weasel",
        "confection",
        "langcodes",
        "annotated_types",
        "pydantic",
        "pydantic.v1",
        # jaraco — required by pkg_resources at runtime
        "jaraco",
        "jaraco.text",
        "jaraco.context",
        "jaraco.functools",
        "jaraco.classes",
        "jaraco.collections",
        # pkg_resources internals (vendored jaraco lives here too)
        "pkg_resources",
        "pkg_resources._vendor",
        "pkg_resources._vendor.jaraco",
        "pkg_resources._vendor.jaraco.text",
        "pkg_resources._vendor.jaraco.context",
        "pkg_resources._vendor.jaraco.functools",
        "pkg_resources.extern",
        # more_itertools — common jaraco transitive dep
        "more_itertools",
        # pydoc — stdlib module needed by nltk (pulled in via spaCy)
        "pydoc",
    ],
    excludes=EXCLUDES,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# ── Remove any jax/torch binaries that snuck through ──────────────────────────
BINARY_BLOCKLIST = ("jax", "jaxlib", "torch", "tensorflow", "onnx", "triton")
a.binaries = [
    (name, path, kind)
    for (name, path, kind) in a.binaries
    if not any(blocked in name.lower() for blocked in BINARY_BLOCKLIST)
]
a.datas = [
    (dest, src, kind)
    for (dest, src, kind) in a.datas
    if not any(blocked in dest.lower() for blocked in BINARY_BLOCKLIST)
]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="CLIP_Prompt_Optimizer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,          # strip=False on Windows — 'strip' tool doesn't exist here
    upx=True,             # UPX is fine; individual file failures are just warnings
    upx_exclude=[
        # Don't UPX these — they commonly cause issues
        "vcruntime*.dll",
        "msvcp*.dll",
        "python*.dll",
        "api-ms-*.dll",
    ],
    runtime_tmpdir=None,
    console=False,        # no terminal window
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    # icon="icon.ico",    # uncomment and add your .ico file
)

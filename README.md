This is a CLIP-based prompt optimizer. It will accurately calculate the number of tokens and propose optimizations to reduce the number of tokens.
It is useful for prompts that are limited to 77 tokens.

If needed, follow the steps below to compile the binary:

1. Install UPX and add it to Path. https://github.com/upx/upx
2. pip install pyinstaller customtkinter transformers tokenizers spacy requests
3. python -m spacy download en_core_web_sm
4. Download the spec and py to the same location
5. pyinstaller clip_optimizer.spec

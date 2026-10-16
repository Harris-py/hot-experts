#!/usr/bin/env bash
# Build the text corpora used for routing profiles and perplexity checks (all from files on your machine).
#   data/llama-docs.txt   (committed) 400 KB of llama.cpp docs: the original profiling + perplexity text
#   data/code.txt         C++ sources of llama.cpp
#   data/prose-man.txt    man pages (bash zsh ssh rsync git curl tar find grep less)
#   data/prose-py.txt     Python stdlib docs
#   data/mixed.txt        250 KB of each of the four: the default profiling corpus
#   data/ppl-text.txt     last 120 KB of llama-docs.txt: perplexity text
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; D="$ROOT/data"; L="$ROOT/llama.cpp"
find "$L/src" "$L/common" -name '*.cpp' | sort | head -40 | xargs cat > "$D/code.txt"
for m in bash zsh ssh rsync git curl tar find grep less; do man "$m" 2>/dev/null | col -bx; done > "$D/prose-man.txt"
python3 -I - > "$D/prose-py.txt" <<'PY'
import pydoc, json, collections, argparse, asyncio, email, http.client, logging, pathlib, re, subprocess, threading, unittest
import xml.etree.ElementTree as et
mods = [json, collections, argparse, asyncio, email, http.client, logging, pathlib, re, subprocess, threading, unittest, et]
print("\n\n".join(pydoc.render_doc(m, renderer=pydoc.plaintext) for m in mods))
PY
{ for f in llama-docs code prose-man prose-py; do head -c 250000 "$D/$f.txt"; done; } > "$D/mixed.txt"
tail -c 120000 "$D/llama-docs.txt" > "$D/ppl-text.txt"
wc -c "$D"/*.txt

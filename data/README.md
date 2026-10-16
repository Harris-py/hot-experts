# Text corpora

- `llama-docs.txt` (committed, 400 KB): concatenated llama.cpp documentation. It is the text behind the first profiles and every perplexity number, so it is kept as is. It is **not** a standard benchmark dataset: perplexities cannot be compared with published ones.
- Everything else (`code.txt`, `prose-man.txt`, `prose-py.txt`, `mixed.txt`, `ppl-text.txt`) is rebuilt on your machine by `scripts/make-corpus.sh` from files you already have, so no third-party text is redistributed.

#!/usr/bin/env bash
# Download GGUF files from Hugging Face: resumes, retries stalls, checks the exact size.
#   scripts/fetch-models.sh scripts/models/lfm2-8b.txt
# List format, one file per line:  <hf repo> <file in repo> <folder under models/ ("." = models/ itself)>
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; D="$ROOT/models"
size() { stat -f %z "$1" 2>/dev/null || stat -c %s "$1" 2>/dev/null || echo 0; }
while read -r repo file dir; do
  [ -z "${repo:-}" ] && continue; case "$repo" in \#*) continue;; esac
  mkdir -p "$D/$dir"; out="$D/$dir/$(basename "$file")"
  want=$(curl -s "https://huggingface.co/api/models/$repo/tree/main?recursive=true" | python3 -c "
import sys,json
for f in json.load(sys.stdin):
    if f['path']=='$file': print(f.get('lfs',{}).get('size', f['size']))")
  [ -z "$want" ] && { echo "NOT FOUND $repo/$file"; continue; }
  echo "== $file ($((want/1000000)) MB) -> $out"
  for _ in $(seq 1 40); do
    [ "$(size "$out")" = "$want" ] && break
    curl -sSL -C - --speed-limit 200000 --speed-time 60 -o "$out" "https://huggingface.co/$repo/resolve/main/$file" || sleep 5
  done
  [ "$(size "$out")" = "$want" ] && echo "OK $file" || echo "FAILED $file ($(size "$out")/$want bytes)"
done < "$1"

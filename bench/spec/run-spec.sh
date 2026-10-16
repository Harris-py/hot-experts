#!/usr/bin/env bash
# usage: run-spec.sh <spec-type> [extra server args...]
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT/llama.cpp"
export GGML_VK_VISIBLE_DEVICES=0 VK_ICD_FILENAMES=$(brew --prefix molten-vk)/etc/vulkan/icd.d/MoltenVK_icd.json
T=$1; shift
./build-vk/bin/llama-server -m ../models/lfm2.5-24b-a2b/LFM2.5-24B-A2B-QAD-Q4_0.gguf -fa off -ngl 99 \
  -ot 'blk\.(10|1[1-9]|[23][0-9])\.ffn_.*_exps=CPU' -ub 256 --poll 0 -t 4 -c 4096 --port 8099 -np 1 \
  --spec-type $T "$@" > /tmp/hot-experts-spec-server.log 2>&1 &
S=$!
for i in $(seq 1 120); do curl -s localhost:8099/health | grep -q ok && break; sleep 2; done
for r in code chat; do
  res=$(curl -s localhost:8099/completion -H 'Content-Type: application/json' -d @$ROOT/bench/spec/req-$r.json | python3 -c "
import sys,json
d=json.load(sys.stdin); t=d.get('timings',{})
dn=t.get('draft_n',0); da=t.get('draft_n_accepted',0)
print(f\"{t.get('predicted_per_second',0):.2f} tok/s, {t.get('predicted_n',0)} tokens, drafted {dn}, accepted {da}\" + (f' ({100*da/dn:.0f}%)' if dn else ''))" 2>&1 | tail -1)
  echo "$T $r [limit $(pmset -g therm | awk '/Speed_Limit/ {print $3}')%]: $res"
done
kill $S; wait $S 2>/dev/null
grep -aiE "error|not supported|unsupported" /tmp/hot-experts-spec-server.log | head -2

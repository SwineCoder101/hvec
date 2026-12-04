#!/usr/bin/env bash
# Realtime feeds: how long a live chat or meeting transcript takes to compress and become
# searchable, for each codec. Streams AMI meeting transcripts (QMSum) and LoCoMo chats through
# `hvec bench stream` with the local bge-small model (no API calls), then summarises.
# Run on a quiet machine. Needs: a built `hvec` (cargo build --release), python3, git, curl.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HERE/../.."
HVEC="${HVEC:-$ROOT/target/release/hvec}"
W="$HERE/work"
R="$HERE/results"
mkdir -p "$W/qmsum" "$W/locomo" "$R"

# Data: QMSum (MIT) for AMI transcripts and their queries; LoCoMo (CC BY-NC 4.0) for chats.
[ -d "$W/qmsum/repo" ] || git clone -q --depth 1 https://github.com/Yale-LILY/QMSum.git "$W/qmsum/repo"
[ -f "$W/locomo/locomo10.json" ] ||
  curl -sSfL -o "$W/locomo/locomo10.json" https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
python3 -I "$HERE/make_feeds.py" "$W/qmsum/repo" "$W/locomo/locomo10.json" "$W/feeds" > "$R/feeds.json"

cat > "$W/config.toml" <<EOF
db_path = "$W/hvec.db"
default_chat = "none"
default_embedder = "bge-small"
metric = "cosine"

[embed.bge-small]
provider = "local"
model = "BGESmallENV15"
EOF
export HVEC_CONFIG="$W/config.toml"

{
  echo "hvec $(git -C "$ROOT" rev-parse --short HEAD)$(git -C "$ROOT" diff --quiet || echo '+dirty')"
  sysctl -n machdep.cpu.brand_string 2>/dev/null || true
  sysctl -n hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu 2>/dev/null | paste -sd' ' - | sed 's/^/performance and efficiency cores: /' || true
  sysctl -n hw.memsize 2>/dev/null | awk '{printf "memory: %.0f GB\n", $1/1e9}' || true
} > "$R/machine.txt"

AMI="$W/feeds/ami.feed.jsonl"; AMIQ="$W/feeds/ami.questions.jsonl"
LOC="$W/feeds/locomo.feed.jsonl"; LOCQ="$W/feeds/locomo.questions.jsonl"
ALL="${CODECS:-f32,int8,binary,binary-hamming,binary-centred,pq48,pq24,mixed48-pca-w,mrl128,mrl128+int8,mrl256}"
TRAINED="binary-centred,pq48,mixed48-pca-w"
SPEEDS="1,100,1000"

stream() { # name, then hvec bench stream arguments
  local name="$1"; shift
  if [ -s "$R/$name.json" ] && [ -z "${FORCE:-}" ]; then echo "== $name (cached)"; return; fi
  echo "== $name"
  "$HVEC" bench stream --speeds "$SPEEDS" --label "rt-$name" --json "$@" > "$R/$name.json.tmp"
  mv "$R/$name.json.tmp" "$R/$name.json"
}

# 1. Every codec, one utterance or message per segment, one segment per write.
stream ami-turn --feed "replay:$AMI" --questions "$AMIQ" --codecs "$ALL" --fit first:500
stream locomo-turn --feed "replay:$LOC" --questions "$LOCQ" --codecs "$ALL" --fit first:500

# 2. Cold start and drift for the trained codecs.
for n in 100 2000; do
  stream "ami-fit-first$n" --feed "replay:$AMI" --questions "$AMIQ" --codecs "$TRAINED" --fit "first:$n"
done
stream ami-fit-warmup --feed "replay:$AMI" --questions "$AMIQ" --codecs "$TRAINED" --fit "warmup:$LOC"
stream locomo-fit-warmup --feed "replay:$LOC" --questions "$LOCQ" --codecs "$TRAINED" --fit "warmup:$AMI"
stream ami-fit-refit --feed "replay:$AMI" --questions "$AMIQ" --codecs "$TRAINED" --fit first:500 --refit-every 10000

# 3. Segmenting: wait for more words, or for a time window.
for seg in words:64 secs:30; do
  stream "ami-${seg/:/}" --feed "replay:$AMI" --questions "$AMIQ" --codecs f32,int8,binary-hamming,pq48 \
    --fit first:500 --segment "$seg"
done

# 4. Micro-batching: embed several segments in one call.
for b in 8 32; do
  stream "ami-batch$b" --feed "replay:$AMI" --questions "$AMIQ" --codecs f32,int8 --batch "$b"
done

# 5. A paced replay, to check the queue model against the wall clock: the first two meetings
#    at 60x real time (about a minute).
head -n "$(grep -c '"stream": "ES2002[ab]"' "$AMI")" "$AMI" > "$W/paced.feed.jsonl"
stream ami-paced60 --feed "replay:$W/paced.feed.jsonl@60" --codecs f32 --speeds 60

python3 -I "$HERE/summarise.py" "$R" | tee "$R/summary.md"
cat "$R/machine.txt"

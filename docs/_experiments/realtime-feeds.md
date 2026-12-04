---
title: "Realtime feeds: how long does a live chat or transcript take to compress?"
date: 2026-12-04 13:20:00 +0000
result: "Time to compress is time to embed: across ten of eleven codecs the fastest feed kept up with varies by under 2%, and an utterance is searchable in under 10 ms (p99) at real time. The real costs were elsewhere: the old store reloaded every code after each write (5× less throughput at 67,000 vectors, now fixed), trained codecs index nothing until fitted (43 minutes of meeting, 6.6 hours of chat), and segmenting adds seconds where codecs add microseconds."
references: [carletta2005ami, zhong2021qmsum, maharana2024locomo, xiao2023bge]
---

*Full write-up, raw results and a one-command reproduction are in the repository:*
[experiments/2026-12-realtime-feeds](https://github.com/SwineCoder101/hvec/tree/main/experiments/2026-12-realtime-feeds).
Follows [zero-copy scan]({{ "/experiments/zero-copy-scan/" | relative_url }}), which timed the read side.

Every earlier experiment compressed a corpus that already existed. A meeting transcript or a chat
arrives one line at a time, and a line is only useful to an agent once it can be found. This
experiment streams a live feed through each codec and measures the delay from a line arriving to
its being searchable, the fastest feed each codec keeps up with, and what retrieval looks like as
the stream grows.

**Hypothesis.**
1. Embedding is nearly all of a write's cost. Encoding takes microseconds, so the codecs differ
   by under 1% in time to compress.
2. The store is the real streaming cost. Each write dropped the cached code buffer, so a search
   right after a write reloaded the whole collection, and that cost grows with the stream.
3. Trained codecs pay for cold start and drift. Stateless codecs do not.
4. Segmenting and micro-batching move the delay more than any codec does.

**Result.** Three confirmed. The first holds within 2% rather than the 1% predicted, and not for
`mixed48-pca-w`.
- **The codec barely changes the time to compress.** Embedding one utterance takes 3.9 ms (p50).
  Encoding takes 0.1–18 µs, and the SQLite write 0.08–0.5 ms. Across ten of the eleven codecs, the
  fastest feed kept up with spans 874–887× real time on AMI and 7,096–7,210× on LoCoMo, within 1.6%.
  The exception is `mixed48-pca-w`: its 60 µs encode (a PCA rotation per vector) makes it 4–7% slower than the fastest codec.
- **The old store path cost 5×.** Reloading the buffer after every write took 47 ms for f32 at
  67,222 vectors. Across the stream that is 1,335 s of reloading against 284 s of embedding, and the
  fastest sustainable feed drops from 878× to 169× real time. Before the fix, compression helped
  only by making the reload smaller (`binary`: 456×). Writes now append to the cached buffer, and
  every codec runs at the embedding's pace.
- **Trained codecs cannot index anything until they are fitted.** Fitting on the first 500
  utterances leaves them unsearchable for 42.6 minutes of meeting. On a chat, 500 messages take
  6.6 hours. Fitting on another corpus before the stream starts removes the wait. Out-of-domain
  fits cost 0.01–0.07 overlap@10. Drift is real on LoCoMo: `pq48` falls from 0.78 to 0.71 and
  `mixed48-pca-w` from 0.77 to 0.59 overlap@10, while the stateless codecs stay flat. A refit every
  10,000 utterances recovers part of the loss on AMI, at 9 s per refit for `pq48`.
- **Segmenting adds seconds, codecs add microseconds.** Embedding one utterance at a time makes
  it searchable in 4.4 ms (p50). Waiting for 64 words or a 30 s window adds 12–17 s (p50) and
  30–63 s (p99), and buys 3.4–4× more throughput. Batching 8 utterances per embed call raises
  throughput from 878× to 1,561× but holds a line for 9.6 s at real time. Batching pays only
  under load: at 1,000× real time it cuts the p99 delay from 41 s to 0.18 s.

## Setup

| | |
|---|---|
| Transcript feed | AMI meeting transcripts [1] as released with QMSum [2] (MIT): all 137 product-design meetings, 67,222 non-empty utterances, 786k words, `{vocalsound}`-style tags removed |
| Transcript questions | QMSum's 847 specific queries; relevant events are the utterances in each query's annotated span; asked once their meeting has ended |
| Chat feed | LoCoMo [3] (CC BY-NC 4.0): 10 long two-person conversations, 5,882 messages, photo captions kept as text |
| Chat questions | 1,535 of LoCoMo's questions; relevant events are the turns in `evidence`; the 446 adversarial (unanswerable) questions and 5 without usable evidence dropped; asked once their conversation has ended |
| Arrival times | Not recorded in either dataset, so synthesised: an utterance takes words ÷ 2.5 s (150 words a minute, at least 0.6 s) and arrives when it ends; a message takes 2 s + words ÷ 0.67 s (40 words a minute typed); 60 s between meetings and sessions. AMI is 77.5 h of feed, LoCoMo 71.6 h |
| Text embedded | `<speaker>: <text>`; each meeting or chat session is its own stream, and no segment spans two |
| Embedding | bge-small-en-v1.5 [4], 384 dims, local ONNX, cosine; no API calls |
| Codecs | `f32`, `int8`, `binary`, `binary-hamming`, `binary-centred`, `pq48`, `pq24`, `mixed48-pca-w`, `mrl128`, `mrl128+int8`, `mrl256` |
| Defaults | segment `turn` (one utterance or message per segment), batch 1, trained codecs fit on the first 500 segments (`--fit first:500`), k = 10, questions at 25/50/75/100% of the stream |
| Machine | Apple M4 Pro, 10 performance + 4 efficiency cores, 24 GiB, release build, nothing else running. The embedder uses about 4.5 cores |
| Code | hvec commit `1294a14`. The run used a working tree identical to it (`results/machine.txt` records its parent `a256f32+dirty`) |
| Command | `./run.sh` → `results/<arm>.json`, [`results/summary.md`](https://github.com/SwineCoder101/hvec/blob/main/experiments/2026-12-realtime-feeds/results/summary.md), `results/feeds.json` |

**How the delay is measured.** `hvec bench stream` runs in two phases. The live phase reads the
feed, segments it and embeds every segment as it closes, timing each embed call. The codec phase
replays those vectors into one fresh collection per codec, in the same batches, and times the
encode, the SQLite write, the buffer update, and any fit, refit or re-encode. Each batch's service
time is its embed time plus its codec time. A single-server queue model then replays the service
times against the arrival times: a batch starts when it has closed and the previous batch is
done. That gives every event's delay at real time and at 100× and 1,000× from one measured pass.
The model was checked against the wall clock by replaying the first two meetings at 60× real
time. Measured and modelled delays agree to 0.3 ms at p50, p95, p99 and max (15.1 / 30.8 / 36.9
/ 45.6 ms measured). "Max×" is feed duration ÷ total service time: the fastest feed the machine
keeps up with, or roughly how many such feeds it could index at once if they shared the work the
way one feed does. The old reload cost was timed every 250 writes (a full `load_codes`), fitted
with a line in the vector count, and added to every write. That models a search after every
write, the worst case for that path.

## Results

### Time to compress, AMI transcripts (one utterance per write)

| codec | bytes | encode µs p50 | write ms p50 | embed share | max× | max× with reload | delay p50 @1× | delay p99 @1× | overlap@10 vs f32 | hit@10 | search ms p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `f32` | 1536 | 0.1 | 0.48 | 89.5% | 878 | 169 | 4.4 ms | 9.9 ms | 1.000 | 0.181 | 14.4 |
| `int8` | 392 | 0.2 | 0.46 | 90.1% | 884 | 309 | 4.3 ms | 9.8 ms | 0.981 | 0.182 | 17.7 |
| `binary` | 48 | 1.5 | 0.45 | 90.3% | 887 | 456 | 4.3 ms | 9.8 ms | 0.523 | 0.146 | 16.5 |
| `binary-hamming` | 48 | 1.4 | 0.45 | 89.1% | 874 | 439 | 4.4 ms | 9.8 ms | 0.407 | 0.168 | 0.67 |
| `binary-centred` | 48 | 1.6 | 0.46 | 89.0% | 874 | 441 | 4.4 ms | 13.5 ms | 0.584 | 0.163 | 19.3 |
| `pq48` | 48 | 18.0 | 0.50 | 89.2% | 876 | 440 | 4.4 ms | 13.5 ms | 0.606 | 0.164 | 13.8 |
| `pq24` | 24 | 15.8 | 0.50 | 89.2% | 876 | 446 | 4.4 ms | 13.5 ms | 0.385 | 0.107 | 13.7 |
| `mixed48-pca-w` | 48 | 60.5 | 0.54 | 86.2% | 846 | 419 | 4.5 ms | 13.8 ms | 0.620 | 0.116 | 26.7 |
| `mrl128` | 512 | 0.1 | 0.46 | 89.9% | 883 | 278 | 4.4 ms | 9.8 ms | 0.537 | 0.137 | 4.5 |
| `mrl128+int8` | 136 | 0.1 | 0.46 | 89.3% | 877 | 400 | 4.4 ms | 9.8 ms | 0.538 | 0.137 | 5.8 |
| `mrl256` | 1024 | 0.1 | 0.46 | 89.9% | 883 | 201 | 4.4 ms | 9.8 ms | 0.752 | 0.163 | 8.9 |

Embedding: 3.86 ms p50, 9.33 ms p99 per utterance, 284 s for the whole feed. The p99 delay of the
trained codecs is higher because their first 500 utterances (0.7% of the feed) wait for the fit.
Their worst delay is 42.3 minutes. Overlap and hit@10 are at the end of the stream, over all 847
questions.

### Time to compress, LoCoMo chats (one message per write)

| codec | encode µs p50 | write ms p50 | embed share | max× | max× with reload | delay p50 @1× | delay p99 @1× | overlap@10 | hit@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `f32` | 0.0 | 0.08 | 98.6% | 7,199 | 5,451 | 6.1 ms | 9.3 ms | 1.000 | 0.614 |
| `int8` | 0.1 | 0.08 | 98.7% | 7,207 | 6,510 | 6.1 ms | 9.3 ms | 0.988 | 0.612 |
| `binary` | 1.3 | 0.08 | 98.7% | 7,208 | 6,819 | 6.1 ms | 9.3 ms | 0.639 | 0.545 |
| `binary-hamming` | 1.3 | 0.08 | 98.7% | 7,207 | 6,813 | 6.1 ms | 9.3 ms | 0.531 | 0.509 |
| `binary-centred` | 1.5 | 0.08 | 98.7% | 7,210 | 6,814 | 6.2 ms | 5.9 h | 0.668 | 0.567 |
| `pq48` | 16.9 | 0.13 | 97.2% | 7,096 | 6,574 | 6.3 ms | 5.9 h | 0.712 | 0.593 |
| `pq24` | 15.3 | 0.12 | 97.9% | 7,147 | 6,656 | 6.3 ms | 5.9 h | 0.556 | 0.518 |
| `mixed48-pca-w` | 59.7 | 0.14 | 91.8% | 6,708 | 6,261 | 6.4 ms | 5.9 h | 0.591 | 0.573 |
| `mrl128` | 0.1 | 0.08 | 98.7% | 7,206 | 6,465 | 6.1 ms | 9.3 ms | 0.568 | 0.557 |
| `mrl128+int8` | 0.0 | 0.08 | 98.7% | 7,207 | 6,735 | 6.1 ms | 9.3 ms | 0.568 | 0.557 |
| `mrl256` | 0.0 | 0.08 | 98.6% | 7,204 | 6,108 | 6.1 ms | 9.3 ms | 0.771 | 0.601 |

A chat is slower to arrive than speech, so the same machine keeps up with a feed 7,200× faster
than real time. With only 5,882 vectors the reload costs less (3.5 ms for f32 at the end), and the
old path loses 24% of throughput instead of 81%. The 5.9 h p99 for the trained codecs is the cold
start: 500 messages are 8.5% of this feed.

### The reload after every write (AMI)

| codec | reload ms / 1k vectors | reload at 67,222 vectors | reload total | embed total | max× append | max× reload |
|---|---:|---:|---:|---:|---:|---:|
| `f32` | 0.60 | 47.1 ms | 1,335 s | 284 s | 878 | 169 |
| `mrl256` | 0.49 | 41.2 ms | 1,075 s | 284 s | 883 | 201 |
| `mrl128` | 0.31 | 19.3 ms | 688 s | 284 s | 883 | 278 |
| `int8` | 0.26 | 19.7 ms | 587 s | 284 s | 884 | 309 |
| `binary` | 0.14 | 10.1 ms | 298 s | 284 s | 887 | 456 |
| `pq24` | 0.13 | 8.9 ms | 307 s | 284 s | 876 | 446 |

The reload cost follows bytes per vector down to about 0.13 ms per 1,000 vectors. Below that
the floor is the ids and source strings, which are copied whatever the codec. Appending removes
the reload entirely. The appended buffer equals a fresh load; a store test checks it.

### Recall as the stream grows

Overlap@10 with exact f32 over the segments stored so far, at 25, 50, 75 and 100% of the stream:

| codec | AMI 25% | AMI 100% | change | LoCoMo 25% | LoCoMo 100% | change |
|---|---:|---:|---:|---:|---:|---:|
| `int8` | 0.980 | 0.981 | +0.001 | 0.989 | 0.988 | −0.001 |
| `binary` | 0.554 | 0.523 | −0.031 | 0.642 | 0.639 | −0.003 |
| `binary-hamming` | 0.440 | 0.407 | −0.033 | 0.537 | 0.531 | −0.006 |
| `mrl256` | 0.767 | 0.752 | −0.015 | 0.767 | 0.771 | +0.004 |
| `binary-centred` | 0.613 | 0.584 | −0.029 | 0.689 | 0.668 | −0.021 |
| `pq48` | 0.652 | 0.606 | −0.046 | 0.780 | 0.712 | −0.068 |
| `pq24` | 0.464 | 0.385 | −0.079 | 0.656 | 0.556 | −0.100 |
| `mixed48-pca-w` | 0.636 | 0.620 | −0.016 | 0.765 | 0.591 | **−0.174** |

On AMI every codec loses a little as the collection grows, because a larger collection packs a
query's neighbours closer together (see [neighbour spacing]({{ "/experiments/neighbour-spacing/" | relative_url }})). The
stateless binary codecs lose 0.03 there too. So only the excess over that is drift, and on AMI
it is small: every meeting is about the same design task. On LoCoMo the stateless codecs stay
flat, while the codecs fitted on the first conversation lose up to 0.17 by the tenth. That is
drift.

### Trained codecs: cold start, warm-up and refits (AMI unless noted)

| fit | codec | fit time | searchable from | overlap@10 at 25% | at end | refits |
|---|---|---:|---:|---:|---:|---|
| first 100 | `binary-centred` | 0.2 ms | 7.1 min | 0.607 | 0.572 | – |
| first 100 | `pq48` | 2 ms | 7.1 min | 0.562 | 0.502 | – |
| first 100 | `mixed48-pca-w` | 1.4 s | 7.1 min | 0.456 | 0.427 | – |
| first 500 | `binary-centred` | 0.2 ms | 42.6 min | 0.613 | 0.584 | – |
| first 500 | `pq48` | 56 ms | 42.6 min | 0.652 | 0.606 | – |
| first 500 | `mixed48-pca-w` | 2.2 s | 42.6 min | 0.636 | 0.620 | – |
| first 2,000 | `binary-centred` | 1 ms | 2.5 h | 0.622 | 0.591 | – |
| first 2,000 | `pq48` | 0.5 s | 2.5 h | 0.675 | 0.615 | – |
| first 2,000 | `mixed48-pca-w` | 1.9 s | 2.5 h | 0.682 | 0.659 | – |
| warm-up on LoCoMo | `binary-centred` | 5 ms | before start | 0.580 | 0.532 | – |
| warm-up on LoCoMo | `pq48` | 2.5 s | before start | 0.593 | 0.564 | – |
| warm-up on LoCoMo | `mixed48-pca-w` | 2.2 s | before start | 0.556 | 0.553 | – |
| first 500, refit every 10k | `binary-centred` | 0.2 ms | 42.6 min | 0.628 | 0.592 | 6 × 0.1 s |
| first 500, refit every 10k | `pq48` | 57 ms | 42.6 min | 0.675 | 0.634 | 6 × 8.9 s |
| first 500, refit every 10k | `mixed48-pca-w` | 2.2 s | 42.6 min | 0.708 | 0.664 | 6 × 5.0 s |
| LoCoMo, first 500 | `pq48` | 47 ms | 6.6 h | 0.780 | 0.712 | – |
| LoCoMo, first 500 | `mixed48-pca-w` | 2.0 s | 6.6 h | 0.765 | 0.591 | – |
| LoCoMo, warm-up on AMI | `binary-centred` | 40 ms | before start | 0.659 | 0.655 | – |
| LoCoMo, warm-up on AMI | `pq48` | 9.3 s | before start | 0.670 | 0.663 | – |
| LoCoMo, warm-up on AMI | `mixed48-pca-w` | 3.2 s | before start | 0.584 | 0.524 | – |

Fits sample at most 20,000 vectors. A refit re-encodes every stored code and rewrites it in one
transaction, and the stream waits for it. For `pq48` that averaged 8.9 s across the six refits
(10,000 to 60,000 codes). Spread over
the 10,000 utterances between refits it is 0.9 ms each, and the p99 delay moved from 13.5 to
14.0 ms.

### Segmenting and batching (AMI)

| segmenting | segments | words / segment | wait to close p50 / p95 | delay p50 / p99 @1× | max× | f32 hit@10 | `int8` overlap@10 | `binary-hamming` overlap@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| turn | 67,222 | 11.7 | 0 / 0 | 4.4 ms / 9.9 ms | 878 | 0.181 | 0.981 | 0.407 |
| words:64 | 9,778 | 80.4 | 12.0 s / 31.2 s | 12.0 s / 63.0 s | 3,006 | 0.195 | 0.978 | 0.374 |
| secs:30 | 7,255 | 108.3 | 17.4 s / 30.0 s | 17.4 s / 30.0 s | 3,513 | 0.196 | 0.977 | 0.377 |

| batch | embed ms per call p50 | embed ms per utterance | delay p50 / p99 @1× | delay p50 / p99 @1,000× | max× |
|---|---:|---:|---:|---:|---:|
| 1 | 3.86 | 4.23 | 4.4 ms / 9.9 ms | 6.1 s / 40.9 s | 878 |
| 8 | 18.35 | 2.59 | 9.6 s / 92.8 s | 33 ms / 181 ms | 1,561 |
| 32 | 67.58 | 3.13 | 52.3 s / 4.8 min | 177 ms / 1.1 s | 1,317 |

The codecs make no difference in these tables (f32 and int8 rows are within 1%; all rows are in
[`results/summary.md`](https://github.com/SwineCoder101/hvec/blob/main/experiments/2026-12-realtime-feeds/results/summary.md)).

## Discussion

**Time to compress is time to embed.** For a live feed, the choice of codec is a question of
bytes and recall, not of speed. The slowest codec (`mixed48-pca-w`) adds 60 µs to a 4 ms embed.
At real time every stateless codec makes an utterance searchable in under 10 ms (p99). The
earlier [zero-copy scan]({{ "/experiments/zero-copy-scan/" | relative_url }}) experiment found the same on the read side:
a smaller code is not a faster scan unless the scan itself changes (`binary-hamming`).

**The store bug was the one place bytes did matter.** Before the fix, a search after a write
reloaded every code, so smaller codes were faster to stream: `binary` kept up with a feed 2.7×
faster than `f32`. That advantage came from a bug, not from compression. With writes appending,
the reload disappears for every codec and the gap with it.

**Trained codecs need a plan for the first hour.** A trained codec cannot encode anything until
it is fitted. Fitting on the stream's first 500 lines means nothing is searchable for the first
40 minutes of a meeting, or 6.6 hours of a chat. Fewer lines shorten the wait but hurt
`pq48` and `mixed48-pca-w` (0.50 and 0.43 overlap at 100 lines). Two options work. Fit on a
similar corpus before the stream starts, for a loss of up to 0.07 overlap@10 measured here. Or
index the first lines with a stateless codec (`int8`) until the fit is ready. The second is not
built. Once running, refits recover drift cheaply, if the stream can wait seconds for one or the
refit runs in the background.

**Where the delay comes from.** At real time, nearly all the delay is segmenting and batching:
seconds of waiting for words to arrive, against milliseconds of work. Under load the order flips,
and a queue builds up unless calls are batched. Both suggest the same design: embed each line as
it closes, and when a queue forms, embed everything waiting in one call. Fixed batch sizes trade
one for the other. Batch 32 was slower per utterance than batch 8 here, which suggests the
embedder pads each batch to its longest input.

**Retrieval quality.** The codec rankings match the earlier experiments: `int8` keeps 0.98–0.99
of f32's top 10, and the 48-byte codecs keep 0.4–0.7. bge-small was not trained for truncation,
so `mrl128` loses half its neighbours. Judged hit@10 on AMI is low for every codec (0.18 for f32).
All 137 meetings discuss designing the same remote control, and QMSum's queries ("what did the
group discuss about the remote's colour?") match many meetings, not only the one they were
written for. The search covers every meeting, as an agent's memory would. LoCoMo's questions
name a person and an event, and f32 finds the evidence turn in the top 10 61% of the time.

**What is wrong with this experiment.**
- **Arrival times are synthesised.** AMI's own word timings would give real speech-to-text
  bursts, which may queue differently at real time.
- **No partial hypotheses in the data.** Neither dataset has the partial lines a speech-to-text
  tool revises as someone speaks. The connector skips them; their cost to a tool that embeds
  partials is not measured.
- **One core pool, one feed.** "Max×" assumes many feeds would share the machine as one feed
  does. Running feeds in parallel would contend for the embedder's threads and memory bandwidth.
- **Unexplained write cost.** The SQLite write took 0.48 ms per utterance at 67k rows and 0.08 ms
  per message at 6k rows. That is 10% of AMI's time to compress, and it was not investigated
  (WAL checkpoints are the first suspect).
- **The reload path is modelled, not replayed.** It assumes a search after every write. With
  fewer searches the old cost was smaller.
- **Payload stages not run.** The proposal also listed compressing the rolling context window
  (`truncate`, `http:`). Truncation is a word split costing microseconds, and no local compressor
  service was running for `http:`, so neither was timed.

**Next.** Index with a stateless codec until a trained codec is fitted, then switch. Adaptive
batching: embed whatever is queued. Use AMI's real word timings. Find the SQLite write cost.

{% include references.html %}

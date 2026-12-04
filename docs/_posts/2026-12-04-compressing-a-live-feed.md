---
title: "Compressing a live feed: the codec is the easy part"
date: 2026-12-04 13:30:00 +0000
references: [carletta2005ami, zhong2021qmsum, maharana2024locomo, xiao2023bge]
---

Every experiment so far compressed a corpus that was already there. An agent's most useful text
often is not: it is the meeting happening now, or the chat it is in. That text arrives one line at
a time, and a line is only useful once it can be found. So the question changes from "how small
can the vectors be?" to "how long after someone says something can an agent find it, and does
compression change that?"

hvec can now read a live feed. A feed is a stream of short, timestamped lines: a chat message, or
a final line from a speech-to-text tool. hvec can replay a recorded one at any speed, or read one
live on standard input. `hvec bench stream` cuts the feed into pieces, embeds each piece as it
closes, and writes it through every codec. It times each step and reports, for every line, the
delay from arriving to being searchable.

## The feeds

Two public datasets stand in for a live transcript and a live chat. Both come with questions
that point at the exact lines holding the answer:

| feed | what it is | lines | questions |
|---|---|---:|---:|
| transcript | all 137 AMI design meetings [1], with QMSum's queries [2] | 67,222 utterances | 847 |
| chat | LoCoMo's ten very long two-person chats [3] | 5,882 messages | 1,535 |

Neither dataset says when each line was said, so arrival times are synthesised: speech at 150
words a minute, typing at 40. That gives about 75 hours of feed each. Everything runs on a laptop
(M4 Pro) with a small local embedding model [4]. Nothing calls an API.

## Time to compress is time to embed

For one utterance of a meeting, here is where the time goes:

| step | time (p50) |
|---|---:|
| embed it | 3.9 ms |
| write it to SQLite | 0.5 ms |
| compress the vector, `int8` | 0.2 µs |
| compress the vector, `pq48` | 18 µs |
| compress the vector, `mixed48-pca-w` (the slowest) | 60 µs |

Compressing the vector costs between a twenty-thousandth and a sixty-fifth of embedding it. On
the transcript, ten of the eleven codecs keep up with a feed 874–887× faster than real time, all
within 2% of each other. At real time an utterance is searchable within 10 ms (p99), whichever
codec you pick. For a live feed the codec is a choice of bytes and recall, not of speed.

## The cost that was hiding: reloading after every write

That speed needed one fix first. hvec keeps each collection's codes in one contiguous buffer for
fast scanning. The [zero-copy experiment]({{ "/experiments/zero-copy-scan/" | relative_url }})
showed that buffer is worth 5× on search. But every write threw the buffer away, so the next
search rebuilt it from the database. A batch of documents pays that once. A feed pays it after
every line, and the rebuild grows with the collection: 47 ms for 67,000 f32 vectors, twelve
times the cost of embedding the line.

| | fastest feed kept up with (f32) |
|---|---:|
| reload after every write (before) | 169× real time |
| append to the buffer (now) | 878× real time |

The bug also made compression look faster than it is. A smaller code is quicker to reload, so
under the old store `binary` kept up with a feed 2.7× faster than `f32`. Writes now append to the
buffer, and that advantage is gone with the reload.

## Trained codecs index nothing until they are trained

Product quantization, centred binary and the PCA-based mixed codec learn from the data before
they can encode anything. A live feed has no data yet. If they train on the first 500 lines of
the stream, those lines are unsearchable until line 500 arrives: 43 minutes into the first
meeting, or 6.6 hours into the first chat. Training on fewer lines shortens the wait but costs
recall: `pq48` drops from 0.61 to 0.50 overlap@10 with 100 lines.

The fix that works is to train before the stream starts, on something similar. Training the
transcript's codecs on the chat data, or the other way round, costs 0.01–0.07 overlap@10 against
training on the stream itself, and nothing waits.

The data also drifts. On the chat feed the codecs trained on the first conversation get worse as
nine others arrive: `pq48` falls from 0.78 to 0.71 overlap@10, and the mixed codec from 0.77 to
0.59. The stateless codecs don't move. Retraining every 10,000 lines recovers part of the loss,
for a pause of about 9 seconds each time with `pq48`.

## Most of the delay is choosing when to embed

At real time, the biggest delay has nothing to do with compute. It comes from how long you wait
before embedding:

| when a piece closes | delay p50 | delay p99 | fastest feed kept up with |
|---|---:|---:|---:|
| every utterance | 4.4 ms | 9.9 ms | 878× |
| every 64 words | 12 s | 63 s | 3,006× |
| every 30 seconds | 17 s | 30 s | 3,513× |

Waiting for longer pieces makes a feed 3.4–4× cheaper to index, and f32 retrieval no worse.
But every line waits seconds before anyone can find it. Batching several lines into one embedding
call trades the same way. At real time, batches of 8 hold a line for 9.6 s. When the machine is
overloaded (a feed 1,000× faster than real time), the same batches cut the p99 delay from
41 seconds to 0.18. Both results point to one design: embed each line as soon as it closes, and when
a queue forms, embed everything waiting in one call.

## What this means

If you are building search over a live conversation:

- **Pick the codec for size and recall.** It costs microseconds on top of a 4 ms embed.
  [`int8`]({{ "/experiments/scifact-int8-binary/" | relative_url }}) keeps 98–99% of the exact
  top 10 at a quarter of the size.
- **Make writes append.** If every write invalidates a search structure, a stream rebuilds it on
  every line.
- **Train trained codecs ahead of time**, on similar data, or fall back to a stateless codec until
  training is done.
- **Most of your delay is segmenting and batching.** Measure that first.

The timing model behind these numbers replays the measured cost of each step against the feed's
arrival times. It matched a real 60× replay to within 0.3 ms at every percentile. Its limits are
in the [full write-up]({{ "/experiments/realtime-feeds/" | relative_url }}): arrival times are
synthesised, one feed stands in for many, and the 0.5 ms SQLite write is unexplained.

{% include references.html %}

"""Summarise the realtime-feeds results as Markdown tables.

Usage: python3 -I summarise.py <results dir>
"""

import json
import os
import sys


def load(d, name):
    p = os.path.join(d, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def fmt(x, nd=2):
    if x is None:
        return "–"
    if isinstance(x, float) and x != x:
        return "–"
    return f"{x:,.{nd}f}"


def lag(row, policy, speed, p):
    s = row["lag_s"][policy].get(speed)
    return s[p] if s else None


def last_ck(row):
    cks = [c for c in row["checkpoints"] if c.get("questions")]
    return cks[-1] if cks else {}


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def human_time(s):
    if s is None:
        return "–"
    if s < 1:
        return f"{s * 1e3:,.1f} ms"
    if s < 120:
        return f"{s:,.1f} s"
    if s < 7200:
        return f"{s / 60:,.1f} min"
    return f"{s / 3600:,.1f} h"


def overview(d, names):
    rows = []
    for n in names:
        r = load(d, n)
        if not r:
            continue
        rows.append([n, f"{r['events']:,}", f"{r['segments']:,}", fmt(r["words_per_segment"], 1),
                     fmt(r["duration_s"] / 3600, 1), f"{r['questions']:,}",
                     fmt(r["embed_ms"]["p50"]), fmt(r["embed_ms"]["p99"]), fmt(r["embed_total_s"], 0)])
    return table(["run", "events", "segments", "words / segment", "feed hours", "questions",
                  "embed ms p50", "embed ms p99", "embed total s"], rows)


def codec_table(r):
    rows = []
    for c in r["codecs"]:
        ck = last_ck(c)
        rows.append([
            f"`{c['codec']}`", c["bytes_per_vector"], fmt(c["encode_us"]["p50"], 1),
            fmt(c["store_ms"]["p50"], 3), f"{100 * c['embed_share']:.1f}%",
            fmt(c["max_speed"]["append"], 0), fmt(c["max_speed"]["reload"], 0),
            human_time(lag(c, "append", "1", "p50")), human_time(lag(c, "append", "1", "p99")),
            human_time(lag(c, "append", "1000", "p99")),
            fmt(ck.get("overlap_at_k"), 3), fmt(ck.get("hit_at_k"), 3), fmt(ck.get("mrr_at_k"), 3),
            fmt(ck.get("search_ms", {}).get("p50") if ck.get("search_ms") else None, 2),
        ])
    return table(["codec", "bytes", "encode µs p50", "store ms p50", "embed share", "max× (append)",
                  "max× (reload)", "delay p50 @1×", "delay p99 @1×", "delay p99 @1000×", "overlap@10 vs f32",
                  "hit@10", "MRR@10", "search ms p50"], rows)


def reload_table(r):
    rows = []
    for c in r["codecs"]:
        s = c["reload"]["samples"]
        n, ms = s[-1] if s else (None, None)
        rows.append([f"`{c['codec']}`", fmt(c["reload"]["ms_per_1k_vectors"], 3), f"{int(n):,}" if n else "–",
                     fmt(ms, 1), fmt(c["reload"]["total_s"], 0), fmt(c["embed_total_s"], 0),
                     fmt(c["max_speed"]["append"], 0), fmt(c["max_speed"]["reload"], 0)])
    return table(["codec", "reload ms / 1k vectors", "vectors at end", "reload ms at end",
                  "reload total s", "embed total s", "max× append", "max× reload"], rows)


def recall_over_stream(r):
    fr = sorted({c["fraction"] for row in r["codecs"] for c in row["checkpoints"]})
    rows = []
    for c in r["codecs"]:
        by = {ck["fraction"]: ck for ck in c["checkpoints"]}
        rows.append([f"`{c['codec']}`"] + [fmt(by.get(f, {}).get("overlap_at_k"), 3) for f in fr]
                    + [fmt(by.get(f, {}).get("hit_at_k"), 3) for f in fr])
    f32 = r["codecs"][0]["checkpoints"]
    rows.append(["(f32 hit@10)"] + ["" for _ in fr] + [fmt(c.get("f32_hit_at_k"), 3) for c in f32])
    head = ["codec"] + [f"overlap {int(f * 100)}%" for f in fr] + [f"hit {int(f * 100)}%" for f in fr]
    return table(head, rows)


def fit_table(d, runs):
    rows = []
    for label, n in runs:
        r = load(d, n)
        if not r:
            continue
        for c in r["codecs"]:
            if not c["trained"]:
                continue
            f = c["fit"] or {}
            ck = last_ck(c)
            first = next((x for x in c["checkpoints"] if x.get("questions")), {})
            refit = c["refits"]
            rows.append([
                label, f"`{c['codec']}`", fmt(f.get("fit_ms"), 0), f.get("held_segments", "–"),
                human_time(f.get("available_at_s")) if f.get("in_stream") else "before start",
                human_time(lag(c, "append", "1", "p99")), fmt(first.get("overlap_at_k"), 3),
                fmt(ck.get("overlap_at_k"), 3), fmt(ck.get("hit_at_k"), 3),
                (f"{len(refit)} × {fmt(sum(x['fit_ms'] + x['reencode_store_ms'] for x in refit) / len(refit) / 1e3, 1)} s"
                 if refit else "–"),
            ])
    return table(["fit", "codec", "fit ms", "segments held", "searchable from", "delay p99 @1×",
                  "overlap@10 at 25%", "overlap@10 at end", "hit@10 at end", "refits (mean cost)"], rows)


def segment_table(d, runs, only):
    rows = []
    for label, n in runs:
        r = load(d, n)
        if not r:
            continue
        for c in r["codecs"]:
            if c["codec"] not in only:
                continue
            ck = last_ck(c)
            rows.append([label, f"`{c['codec']}`", f"{r['segments']:,}", fmt(r["words_per_segment"], 1),
                         human_time(r["segment_wait_s"]["p50"]), human_time(r["segment_wait_s"]["p95"]),
                         human_time(lag(c, "append", "1", "p50")), human_time(lag(c, "append", "1", "p99")),
                         fmt(c["max_speed"]["append"], 0), fmt(ck.get("overlap_at_k"), 3), fmt(ck.get("hit_at_k"), 3)])
    return table(["segmenting", "codec", "segments", "words / segment", "wait to close p50", "wait p95",
                  "delay p50 @1×", "delay p99 @1×", "max× append", "overlap@10", "hit@10"], rows)


def batch_table(d, runs, only):
    rows = []
    for label, n in runs:
        r = load(d, n)
        if not r:
            continue
        for c in r["codecs"]:
            if c["codec"] not in only:
                continue
            per_seg = r["embed_total_s"] / r["segments"] * 1e3
            rows.append([label, f"`{c['codec']}`", fmt(r["embed_ms"]["p50"], 2), fmt(per_seg, 2),
                         human_time(lag(c, "append", "1", "p50")), human_time(lag(c, "append", "1", "p99")),
                         human_time(lag(c, "append", "1000", "p50")), human_time(lag(c, "append", "1000", "p99")),
                         fmt(c["max_speed"]["append"], 0)])
    return table(["batch", "codec", "embed ms / call p50", "embed ms / segment", "delay p50 @1×",
                  "delay p99 @1×", "delay p50 @1000×", "delay p99 @1000×", "max× append"], rows)


def paced(d):
    r = load(d, "ami-paced60")
    if not r or not r.get("paced"):
        return "(not run)"
    p = r["paced"]
    m, s = p["measured_s"], p["simulated_s"]
    return table(["", "p50", "p95", "p99", "max"],
                 [["measured (wall clock)"] + [human_time(m[k]) for k in ("p50", "p95", "p99", "max")],
                  ["queue model"] + [human_time(s[k]) for k in ("p50", "p95", "p99", "max")]]) + \
        f"\n\n{r['events']:,} events replayed at {p['speed']:g}× real time; embed-only delay."


def main():
    d = sys.argv[1]
    out = ["# Realtime feeds: summary", "", "## Feeds", "",
           overview(d, ["ami-turn", "locomo-turn", "ami-words64", "ami-secs30", "ami-batch8", "ami-batch32"])]
    for n, title in [("ami-turn", "AMI transcripts, one utterance per write"),
                     ("locomo-turn", "LoCoMo chats, one message per write")]:
        r = load(d, n)
        if not r:
            continue
        out += ["", f"## {title}", "", codec_table(r), "", "### Reloading the buffer after every write", "",
                reload_table(r), "", "### Recall as the stream grows", "", recall_over_stream(r)]
    out += ["", "## Trained codecs: cold start and drift", "",
            fit_table(d, [("first:100", "ami-fit-first100"), ("first:500", "ami-turn"), ("first:2000", "ami-fit-first2000"),
                          ("warm-up on LoCoMo", "ami-fit-warmup"), ("first:500, refit / 10k", "ami-fit-refit"),
                          ("LoCoMo first:500", "locomo-turn"), ("LoCoMo, warm-up on AMI", "locomo-fit-warmup")])]
    out += ["", "## Segmenting (AMI)", "",
            segment_table(d, [("turn", "ami-turn"), ("words:64", "ami-words64"), ("secs:30", "ami-secs30")],
                          {"f32", "int8", "binary-hamming", "pq48"})]
    out += ["", "## Micro-batching (AMI, turn)", "",
            batch_table(d, [("1", "ami-turn"), ("8", "ami-batch8"), ("32", "ami-batch32")], {"f32", "int8"})]
    out += ["", "## Queue model against a paced replay", "", paced(d), ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()

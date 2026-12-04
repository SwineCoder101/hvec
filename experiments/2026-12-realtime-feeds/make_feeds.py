"""Convert QMSum (AMI meeting transcripts) and LoCoMo (long chats) into hvec feeds.

A feed is JSONL, one event per line, in arrival order:
    {"t": 12.4, "id": "ES2002a:7", "stream": "ES2002a", "speaker": "Marketing", "text": "Marketing: Mm-hmm."}
A question set is JSONL:
    {"id": "...", "text": "...", "t": <feed seconds after which it is asked>, "relevant": [event ids]}

Neither dataset records when each line was said or sent, so arrival times are synthesised:
- transcript: an utterance takes words / 2.5 s (150 words a minute), at least 0.6 s, and
  arrives when it ends, as a speech-to-text final would;
- chat: a message takes 2 s plus words / 0.67 s (40 words a minute typed);
- 60 s between meetings, sessions and conversations.
Every meeting (or chat session) is its own stream, so no segment spans two of them. The text
embedded carries the speaker's name or role, as a transcript or chat log would show it.

Usage: python3 -I make_feeds.py <qmsum repo dir> <locomo10.json> <out dir>
"""

import glob
import json
import os
import re
import sys

GAP_S = 60.0
TAG = re.compile(r"\{[^}]*\}")
SPACE_BEFORE = re.compile(r"\s+([,.?!])")
EVIDENCE = re.compile(r"D\d+:\d+")


def clean(text):
    text = TAG.sub(" ", text)
    text = SPACE_BEFORE.sub(r"\1", text)
    return " ".join(text.split())


def speech_s(words):
    return max(0.6, words / 2.5)


def typing_s(words):
    return 2.0 + words / 0.67


def qmsum(repo, out):
    files = sorted(glob.glob(os.path.join(repo, "data", "Product", "all", "*.json")))
    events, questions = [], []
    t = 0.0
    dropped = 0
    for path in files:
        meeting = os.path.splitext(os.path.basename(path))[0]
        d = json.load(open(path))
        kept = set()
        for i, turn in enumerate(d["meeting_transcripts"]):
            text = clean(turn["content"])
            if not text:
                dropped += 1
                continue
            t += speech_s(len(text.split()))
            eid = f"{meeting}:{i}"
            kept.add(eid)
            speaker = turn["speaker"]
            events.append({"t": round(t, 2), "id": eid, "stream": meeting, "speaker": speaker,
                           "text": f"{speaker}: {text}"})
        end = t
        for j, q in enumerate(d["specific_query_list"]):
            relevant = []
            for start, stop in q["relevant_text_span"]:
                for i in range(int(start), int(stop) + 1):
                    if f"{meeting}:{i}" in kept:
                        relevant.append(f"{meeting}:{i}")
            if relevant:
                questions.append({"id": f"{meeting}:q{j}", "text": q["query"], "t": round(end, 2),
                                  "relevant": relevant})
        t += GAP_S
    write(out, "ami", events, questions)
    return {"meetings": len(files), "events": len(events), "empty_turns_dropped": dropped,
            "questions": len(questions), "words": sum(len(e["text"].split()) for e in events),
            "feed_hours": round(events[-1]["t"] / 3600, 2)}


def locomo(path, out):
    data = json.load(open(path))
    events, questions = [], []
    t = 0.0
    skipped = {"adversarial": 0, "no_evidence": 0}
    for conv in data:
        sid = conv["sample_id"]
        c = conv["conversation"]
        sessions = sorted((int(k.split("_")[1]) for k in c
                           if re.fullmatch(r"session_\d+", k) and isinstance(c[k], list)))
        kept = set()
        for n in sessions:
            for turn in c[f"session_{n}"]:
                text = clean(turn.get("text", ""))
                if turn.get("blip_caption"):
                    text = f"{text} [shares a photo of {clean(turn['blip_caption'])}]".strip()
                if not text:
                    continue
                t += typing_s(len(text.split()))
                eid = f"{sid}:{turn['dia_id']}"
                kept.add(eid)
                events.append({"t": round(t, 2), "id": eid, "stream": f"{sid}:s{n}",
                               "speaker": turn["speaker"], "text": f"{turn['speaker']}: {text}"})
            t += GAP_S
        end = t - GAP_S
        for j, q in enumerate(conv["qa"]):
            if q.get("category") == 5:
                skipped["adversarial"] += 1
                continue
            ev = EVIDENCE.findall(" ".join(map(str, q.get("evidence", []))))
            relevant = sorted({f"{sid}:{e}" for e in ev} & kept)
            if not relevant:
                skipped["no_evidence"] += 1
                continue
            questions.append({"id": f"{sid}:q{j}", "text": q["question"], "t": round(end, 2),
                              "relevant": relevant})
    write(out, "locomo", events, questions)
    return {"conversations": len(data), "events": len(events), "questions": len(questions),
            "skipped": skipped, "words": sum(len(e["text"].split()) for e in events),
            "feed_hours": round(events[-1]["t"] / 3600, 2)}


def write(out, name, events, questions):
    with open(os.path.join(out, f"{name}.feed.jsonl"), "w") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
    with open(os.path.join(out, f"{name}.questions.jsonl"), "w") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")


def main():
    repo, locomo_json, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    stats = {"ami": qmsum(repo, out), "locomo": locomo(locomo_json, out)}
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

//! Streaming ingest: turning a live feed into chunks, and measuring how long
//! each event takes to become searchable.
//!
//! A feed delivers short events (a chat message, a transcribed utterance). A
//! [`Segmenter`] decides when enough has arrived to embed: every event on its
//! own, every N words, or every S seconds. Waiting for a segment to close is
//! the first source of delay; the second is the work of embedding, encoding
//! and storing it, and the queue that builds up when that work is slower than
//! the feed.
//!
//! The work is timed once per segment. [`simulate`] then replays those
//! measured costs against the feed's arrival times as a single-server queue,
//! so the delay at real time, at 10× and at any other rate comes from one
//! measured pass instead of one pass per rate.

use serde::{Deserialize, Serialize};

/// When a segment closes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Segmenting {
    /// Every event is its own segment.
    Turn,
    /// Close once the segment holds at least this many words.
    Words(usize),
    /// Close this many seconds after the segment's first event.
    Secs(f64),
}

/// Why a `--segment` value could not be parsed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SegmentingError {
    #[error("unknown segmenting `{0}`; use turn, words:<n> or secs:<s>")]
    Unknown(String),
}

impl Segmenting {
    /// Parse `turn`, `words:<n>` or `secs:<s>`.
    pub fn parse(spec: &str) -> Result<Self, SegmentingError> {
        let bad = || SegmentingError::Unknown(spec.to_owned());
        let spec = spec.trim();
        if spec == "turn" {
            return Ok(Segmenting::Turn);
        }
        if let Some(n) = spec.strip_prefix("words:") {
            return n
                .parse::<usize>()
                .ok()
                .filter(|n| *n > 0)
                .map(Segmenting::Words)
                .ok_or_else(bad);
        }
        if let Some(s) = spec.strip_prefix("secs:") {
            return s
                .parse::<f64>()
                .ok()
                .filter(|s| s.is_finite() && *s > 0.0)
                .map(Segmenting::Secs)
                .ok_or_else(bad);
        }
        Err(bad())
    }

    #[must_use]
    pub fn name(&self) -> String {
        match self {
            Segmenting::Turn => "turn".to_owned(),
            Segmenting::Words(n) => format!("words:{n}"),
            Segmenting::Secs(s) => format!("secs:{s}"),
        }
    }
}

/// A closed segment: the text to embed and the events it holds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub stream: Option<String>,
    pub text: String,
    pub event_ids: Vec<String>,
    /// Arrival time of each event, in feed seconds.
    pub event_times: Vec<f64>,
    /// When the segment closed and could be embedded, in feed seconds.
    pub close_t: f64,
}

impl Segment {
    fn words(&self) -> usize {
        self.text.split_whitespace().count()
    }
}

/// Groups events into segments as they arrive.
#[derive(Debug)]
pub struct Segmenter {
    mode: Segmenting,
    open: Option<Segment>,
}

impl Segmenter {
    #[must_use]
    pub fn new(mode: Segmenting) -> Self {
        Self { mode, open: None }
    }

    /// Add one final event. Returns the segments it closed, oldest first.
    pub fn push(&mut self, t: f64, id: &str, stream: Option<&str>, text: &str) -> Vec<Segment> {
        let text = text.trim();
        let mut closed = Vec::new();
        if text.is_empty() {
            return closed;
        }
        // A stream ending closes its segment at its last event: the segmenter
        // is told the meeting or conversation is over, not left waiting.
        if let Some(open) = &self.open {
            let other_stream = open.stream.as_deref() != stream;
            let window_over = matches!(self.mode, Segmenting::Secs(s) if t >= open.event_times[0] + s);
            if other_stream || window_over {
                let mut seg = self.open.take().expect("checked above");
                if let (Segmenting::Secs(s), false) = (self.mode, other_stream) {
                    // The window's timer fires at its end, before this event.
                    seg.close_t = seg.event_times[0] + s;
                }
                closed.push(seg);
            }
        }
        let seg = self.open.get_or_insert_with(|| Segment {
            stream: stream.map(str::to_owned),
            text: String::new(),
            event_ids: Vec::new(),
            event_times: Vec::new(),
            close_t: t,
        });
        if !seg.text.is_empty() {
            seg.text.push('\n');
        }
        seg.text.push_str(text);
        seg.event_ids.push(id.to_owned());
        seg.event_times.push(t);
        seg.close_t = t;
        let full = match self.mode {
            Segmenting::Turn => true,
            Segmenting::Words(n) => seg.words() >= n,
            Segmenting::Secs(_) => false,
        };
        if full {
            closed.push(self.open.take().expect("just inserted"));
        }
        closed
    }

    /// Close whatever is open at the end of the feed.
    pub fn finish(&mut self) -> Option<Segment> {
        self.open.take()
    }
}

/// One unit of work in the queue: a batch of segments embedded, encoded and
/// stored together.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Job {
    /// When the batch's last segment closed, in feed seconds.
    pub ready: f64,
    /// Measured wall-clock seconds to process the batch.
    pub service: f64,
}

/// Replay measured costs against arrival times as a single-server queue, with
/// the feed running `speed` times faster than real time. Returns each job's
/// finish time in wall seconds from the start of the feed.
#[must_use]
pub fn simulate(jobs: &[Job], speed: f64) -> Vec<f64> {
    let mut free_at = 0f64;
    jobs.iter()
        .map(|j| {
            free_at = free_at.max(j.ready / speed) + j.service;
            free_at
        })
        .collect()
}

/// Per-event delay, in wall seconds, from arriving to being searchable.
/// `members[j]` lists the arrival times (feed seconds) of the events in job
/// `j`, and `visible_at[j]` the job whose finish makes them searchable: `j`
/// itself, or a later job when the segments wait for a trained codec's fit.
#[must_use]
pub fn event_lags(jobs: &[Job], members: &[Vec<f64>], visible_at: &[usize], speed: f64) -> Vec<f64> {
    let done = simulate(jobs, speed);
    members
        .iter()
        .zip(visible_at)
        .flat_map(|(times, &v)| {
            let finish = done[v];
            times.iter().map(move |&t| finish - t / speed)
        })
        .collect()
}

/// The `p`th percentile (0–100) by nearest rank. `None` for no data.
#[must_use]
pub fn percentile(values: &[f64], p: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let rank = ((p / 100.0) * v.len() as f64).ceil().max(1.0) as usize;
    Some(v[rank.min(v.len()) - 1])
}

/// p50, p95, p99 and max of a sample.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Spread {
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

impl Spread {
    #[must_use]
    pub fn of(values: &[f64]) -> Option<Self> {
        Some(Self {
            p50: percentile(values, 50.0)?,
            p95: percentile(values, 95.0)?,
            p99: percentile(values, 99.0)?,
            max: percentile(values, 100.0)?,
        })
    }
}

/// A question asked of a stream: which events answer it, and from when it
/// can be asked.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamQuestion {
    pub id: String,
    pub text: String,
    /// Feed time after which every relevant event has arrived.
    pub t: f64,
    /// Ids of the events that answer it.
    pub relevant: Vec<String>,
}

/// Load a JSONL question set for a stream.
pub fn load_questions(path: &std::path::Path) -> std::io::Result<Vec<StreamQuestion>> {
    let text = std::fs::read_to_string(path)?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).map_err(std::io::Error::other))
        .collect()
}

/// Rank (1-based) of the first retrieved segment holding a relevant event,
/// within the first `k`.
#[must_use]
pub fn first_relevant_rank(retrieved: &[&[String]], relevant: &[String], k: usize) -> Option<usize> {
    retrieved
        .iter()
        .take(k)
        .position(|ids| ids.iter().any(|id| relevant.contains(id)))
        .map(|i| i + 1)
}

/// Fraction of `exact`'s top `k` that `approx`'s top `k` also holds.
#[must_use]
pub fn overlap_at_k(approx: &[usize], exact: &[usize], k: usize) -> f64 {
    let want: Vec<usize> = exact.iter().take(k).copied().collect();
    if want.is_empty() {
        return 1.0;
    }
    let got = approx.iter().take(k).filter(|i| want.contains(i)).count();
    got as f64 / want.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(seg: &mut Segmenter, events: &[(f64, &str, &str, &str)]) -> Vec<Segment> {
        let mut out = Vec::new();
        for (t, id, stream, text) in events {
            out.extend(seg.push(*t, id, Some(stream), text));
        }
        out.extend(seg.finish());
        out
    }

    #[test]
    fn parses_segmenting() {
        assert_eq!(Segmenting::parse("turn").unwrap(), Segmenting::Turn);
        assert_eq!(Segmenting::parse("words:64").unwrap(), Segmenting::Words(64));
        assert_eq!(Segmenting::parse("secs:30").unwrap(), Segmenting::Secs(30.0));
        assert!(Segmenting::parse("words:0").is_err());
        assert!(Segmenting::parse("lines").is_err());
        assert_eq!(Segmenting::Secs(30.0).name(), "secs:30");
    }

    #[test]
    fn turn_closes_every_event_and_skips_empty_ones() {
        let segs = feed(
            &mut Segmenter::new(Segmenting::Turn),
            &[(1.0, "a", "m", "hello"), (2.0, "b", "m", "  "), (3.0, "c", "m", "bye")],
        );
        assert_eq!(segs.len(), 2);
        assert_eq!(
            (segs[1].close_t, segs[1].event_ids.clone()),
            (3.0, vec!["c".to_owned()])
        );
    }

    #[test]
    fn words_closes_at_the_threshold_and_at_a_stream_boundary() {
        let segs = feed(
            &mut Segmenter::new(Segmenting::Words(4)),
            &[
                (1.0, "a", "m1", "one two"),
                (2.0, "b", "m1", "three four five"),
                (3.0, "c", "m1", "six"),
                (9.0, "d", "m2", "seven"),
            ],
        );
        let ids: Vec<Vec<String>> = segs.iter().map(|s| s.event_ids.clone()).collect();
        assert_eq!(ids, vec![vec!["a", "b"], vec!["c"], vec!["d"]]);
        assert_eq!(segs[0].close_t, 2.0);
        // The m1 tail closes at its own last event, not when m2 starts.
        assert_eq!(segs[1].close_t, 3.0);
        assert_eq!(segs[0].text, "one two\nthree four five");
    }

    #[test]
    fn secs_closes_when_the_window_timer_fires() {
        let segs = feed(
            &mut Segmenter::new(Segmenting::Secs(10.0)),
            &[(0.0, "a", "m", "x"), (4.0, "b", "m", "y"), (25.0, "c", "m", "z")],
        );
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].event_ids, vec!["a", "b"]);
        assert_eq!(segs[0].close_t, 10.0);
        assert_eq!(segs[1].close_t, 25.0);
    }

    #[test]
    fn queue_waits_for_arrivals_and_backs_up_when_slow() {
        let jobs = [
            Job {
                ready: 0.0,
                service: 1.0,
            },
            Job {
                ready: 0.5,
                service: 1.0,
            },
            Job {
                ready: 10.0,
                service: 1.0,
            },
        ];
        assert_eq!(simulate(&jobs, 1.0), vec![1.0, 2.0, 11.0]);
        // At 10× the third job arrives at 1.0 wall seconds and queues behind the second.
        assert_eq!(simulate(&jobs, 10.0), vec![1.0, 2.0, 3.0]);
        let members = [vec![0.0], vec![0.2, 0.5], vec![10.0]];
        let lags = event_lags(&jobs, &members, &[0, 1, 2], 1.0);
        assert_eq!(lags, vec![1.0, 1.8, 1.5, 1.0]);
        // Held until job 1 finishes: the first event waits for the fit.
        assert_eq!(event_lags(&jobs, &members, &[1, 1, 2], 1.0)[0], 2.0);
    }

    #[test]
    fn percentiles_by_nearest_rank() {
        let v: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(percentile(&v, 50.0), Some(50.0));
        assert_eq!(percentile(&v, 99.0), Some(99.0));
        assert_eq!(percentile(&v, 100.0), Some(100.0));
        assert_eq!(percentile(&[], 50.0), None);
    }

    #[test]
    fn retrieval_metrics() {
        let a = vec!["e1".to_owned()];
        let b = vec!["e2".to_owned(), "e3".to_owned()];
        let got: Vec<&[String]> = vec![&a, &b];
        assert_eq!(first_relevant_rank(&got, &["e3".to_owned()], 10), Some(2));
        assert_eq!(first_relevant_rank(&got, &["e3".to_owned()], 1), None);
        assert!((overlap_at_k(&[1, 2, 3], &[3, 4, 1], 3) - 2.0 / 3.0).abs() < 1e-12);
    }
}

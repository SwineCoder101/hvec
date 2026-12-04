//! Feed connectors: sources of live text, such as a chat or a speech-to-text transcript.
//!
//! A feed yields [`FeedEvent`]s one at a time, in arrival order. Two sources:
//!
//! - `replay:<path>[@<speed>]` plays a recorded JSONL feed back. Each event's
//!   `t` (seconds from the start of the feed) sets when it arrives: `@1` is real
//!   time, `@60` sixty times faster, and `@max` (the default) yields every event
//!   at once, for measuring how fast a consumer can go.
//! - `stdin` reads one event per line as it is written, so a live process
//!   (a speech-to-text tool, a chat bridge) can be piped in. A line that is not
//!   JSON is taken as plain text, timed by the wall clock.
//!
//! A line on the wire:
//!
//! ```json
//! {"t": 12.4, "id": "ES2002a:7", "stream": "ES2002a", "speaker": "Marketing", "text": "Mm-hmm."}
//! ```
//!
//! Speech-to-text tools revise a line while it is being spoken. They can send
//! those partial hypotheses with `"final": false`; consumers should index only
//! final events.

use std::path::{Path, PathBuf};
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::time::Instant;

/// One event from a feed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeedEvent {
    /// Seconds from the start of the feed when the event is complete (for
    /// speech, the end of the utterance).
    pub t: f64,
    /// Unique within the feed; question sets refer to events by this id.
    pub id: String,
    /// Which conversation or meeting the event belongs to. A segmenter never
    /// joins events from different streams.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
    pub text: String,
    /// `false` for a partial speech-to-text hypothesis that a later event replaces.
    #[serde(default = "yes", rename = "final")]
    pub is_final: bool,
}

fn yes() -> bool {
    true
}

/// Errors opening or reading a feed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum FeedError {
    #[error("unknown feed `{0}`; use replay:<path>[@<speed>|@max] or stdin")]
    Unknown(String),
    #[error("bad replay speed `{0}`; use a positive number or `max`")]
    BadSpeed(String),
    #[error("could not read feed {path}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{path}:{line}: invalid feed event")]
    Parse {
        path: PathBuf,
        line: usize,
        #[source]
        source: serde_json::Error,
    },
    #[error("{path}:{line}: event time {t} is before the previous event's {previous}")]
    OutOfOrder {
        path: PathBuf,
        line: usize,
        t: f64,
        previous: f64,
    },
}

/// How fast a replay runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Pace {
    /// Every event at once.
    Max,
    /// Real time multiplied by this factor.
    Speed(f64),
}

/// A parsed feed spec.
#[derive(Debug, Clone, PartialEq)]
pub enum FeedSpec {
    Replay { path: PathBuf, pace: Pace },
    Stdin,
}

impl FeedSpec {
    /// Parse `replay:<path>[@<speed>|@max]` or `stdin`.
    pub fn parse(spec: &str) -> Result<Self, FeedError> {
        let spec = spec.trim();
        if spec == "stdin" {
            return Ok(FeedSpec::Stdin);
        }
        let Some(rest) = spec.strip_prefix("replay:") else {
            return Err(FeedError::Unknown(spec.to_owned()));
        };
        let (path, pace) = match rest.rsplit_once('@') {
            Some((path, "max")) => (path, Pace::Max),
            Some((path, speed)) => {
                let s = speed.trim_end_matches('x');
                let s: f64 = s.parse().map_err(|_| FeedError::BadSpeed(speed.to_owned()))?;
                if !(s.is_finite() && s > 0.0) {
                    return Err(FeedError::BadSpeed(speed.to_owned()));
                }
                (path, Pace::Speed(s))
            }
            None => (rest, Pace::Max),
        };
        if path.is_empty() {
            return Err(FeedError::Unknown(spec.to_owned()));
        }
        Ok(FeedSpec::Replay {
            path: PathBuf::from(path),
            pace,
        })
    }

    /// The pace events arrive at; `stdin` is live, which is real time.
    #[must_use]
    pub fn pace(&self) -> Pace {
        match self {
            FeedSpec::Replay { pace, .. } => *pace,
            FeedSpec::Stdin => Pace::Speed(1.0),
        }
    }
}

/// A source of live text.
#[async_trait]
pub trait Feed: Send {
    /// The spec this feed was opened from, for the run record.
    fn name(&self) -> String;
    /// The next event, waiting until it arrives; `None` when the feed ends.
    async fn next(&mut self) -> Result<Option<FeedEvent>, FeedError>;
}

/// Open a feed from its spec.
pub async fn open(spec: &str) -> Result<Box<dyn Feed>, FeedError> {
    let parsed = FeedSpec::parse(spec)?;
    Ok(match parsed {
        FeedSpec::Replay { path, pace } => Box::new(ReplayFeed::open(&path, pace)?),
        FeedSpec::Stdin => Box::new(StdinFeed::new()),
    })
}

/// Read a whole recorded feed. Blank lines and `#` comments are skipped;
/// times must not go backwards.
pub fn load(path: &Path) -> Result<Vec<FeedEvent>, FeedError> {
    let text = std::fs::read_to_string(path).map_err(|source| FeedError::Read {
        path: path.to_path_buf(),
        source,
    })?;
    let mut events: Vec<FeedEvent> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let e: FeedEvent = serde_json::from_str(line).map_err(|source| FeedError::Parse {
            path: path.to_path_buf(),
            line: i + 1,
            source,
        })?;
        if let Some(prev) = events.last()
            && e.t < prev.t
        {
            return Err(FeedError::OutOfOrder {
                path: path.to_path_buf(),
                line: i + 1,
                t: e.t,
                previous: prev.t,
            });
        }
        events.push(e);
    }
    Ok(events)
}

/// Plays a recorded JSONL feed back at a pace.
#[derive(Debug)]
pub struct ReplayFeed {
    name: String,
    events: std::vec::IntoIter<FeedEvent>,
    pace: Pace,
    started: Option<Instant>,
}

impl ReplayFeed {
    pub fn open(path: &Path, pace: Pace) -> Result<Self, FeedError> {
        Ok(Self::from_events(
            format!("replay:{}", path.display()),
            load(path)?,
            pace,
        ))
    }

    #[must_use]
    pub fn from_events(name: String, events: Vec<FeedEvent>, pace: Pace) -> Self {
        Self {
            name,
            events: events.into_iter(),
            pace,
            started: None,
        }
    }
}

#[async_trait]
impl Feed for ReplayFeed {
    fn name(&self) -> String {
        self.name.clone()
    }

    async fn next(&mut self) -> Result<Option<FeedEvent>, FeedError> {
        let Some(e) = self.events.next() else {
            return Ok(None);
        };
        if let Pace::Speed(speed) = self.pace {
            let started = *self.started.get_or_insert_with(Instant::now);
            let due = started + Duration::from_secs_f64((e.t / speed).max(0.0));
            tokio::time::sleep_until(due).await;
        }
        Ok(Some(e))
    }
}

/// Reads events from standard input as they are written.
pub struct StdinFeed {
    lines: tokio::io::Lines<BufReader<tokio::io::Stdin>>,
    started: Instant,
    count: u64,
}

impl StdinFeed {
    #[must_use]
    pub fn new() -> Self {
        Self {
            lines: BufReader::new(tokio::io::stdin()).lines(),
            started: Instant::now(),
            count: 0,
        }
    }
}

impl std::fmt::Debug for StdinFeed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StdinFeed")
            .field("lines_read", &self.count)
            .finish_non_exhaustive()
    }
}

impl Default for StdinFeed {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Feed for StdinFeed {
    fn name(&self) -> String {
        "stdin".to_owned()
    }

    async fn next(&mut self) -> Result<Option<FeedEvent>, FeedError> {
        loop {
            let line = self.lines.next_line().await.map_err(|source| FeedError::Read {
                path: PathBuf::from("<stdin>"),
                source,
            })?;
            let Some(line) = line else { return Ok(None) };
            self.count += 1;
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            return Ok(Some(parse_live_line(
                line,
                self.started.elapsed().as_secs_f64(),
                self.count,
            )));
        }
    }
}

/// A live line: a JSON event, or plain text stamped with the arrival time.
fn parse_live_line(line: &str, now: f64, n: u64) -> FeedEvent {
    if line.starts_with('{')
        && let Ok(e) = serde_json::from_str::<FeedEvent>(line)
    {
        return e;
    }
    FeedEvent {
        t: now,
        id: format!("stdin:{n}"),
        stream: None,
        speaker: None,
        text: line.to_owned(),
        is_final: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_specs() {
        assert_eq!(FeedSpec::parse("stdin").unwrap(), FeedSpec::Stdin);
        assert_eq!(
            FeedSpec::parse("replay:a.jsonl").unwrap(),
            FeedSpec::Replay {
                path: "a.jsonl".into(),
                pace: Pace::Max
            }
        );
        assert_eq!(FeedSpec::parse("replay:a.jsonl@60x").unwrap().pace(), Pace::Speed(60.0));
        assert_eq!(FeedSpec::parse("replay:a.jsonl@2.5").unwrap().pace(), Pace::Speed(2.5));
        assert!(matches!(FeedSpec::parse("replay:a@0"), Err(FeedError::BadSpeed(_))));
        assert!(matches!(FeedSpec::parse("kafka:x"), Err(FeedError::Unknown(_))));
    }

    #[test]
    fn loads_events_and_rejects_time_going_backwards() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f.jsonl");
        std::fs::write(
            &p,
            "# a comment\n{\"t\":0.5,\"id\":\"a\",\"text\":\"hi\"}\n\n{\"t\":1,\"id\":\"b\",\"text\":\"partial\",\"final\":false}\n",
        )
        .unwrap();
        let events = load(&p).unwrap();
        assert_eq!(events.len(), 2);
        assert!(events[0].is_final && !events[1].is_final);

        std::fs::write(
            &p,
            "{\"t\":2,\"id\":\"a\",\"text\":\"x\"}\n{\"t\":1,\"id\":\"b\",\"text\":\"y\"}\n",
        )
        .unwrap();
        assert!(matches!(load(&p), Err(FeedError::OutOfOrder { line: 2, .. })));
    }

    #[test]
    fn plain_text_lines_are_timed_by_arrival() {
        let e = parse_live_line("hello there", 3.0, 7);
        assert_eq!((e.t, e.id.as_str(), e.text.as_str()), (3.0, "stdin:7", "hello there"));
        let e = parse_live_line("{\"t\":1,\"id\":\"x\",\"text\":\"json\"}", 3.0, 8);
        assert_eq!(e.id, "x");
    }

    #[tokio::test(start_paused = true)]
    async fn replay_paces_events_by_their_time() {
        let ev = |t: f64, id: &str| FeedEvent {
            t,
            id: id.into(),
            stream: None,
            speaker: None,
            text: id.into(),
            is_final: true,
        };
        let mut feed = ReplayFeed::from_events("t".into(), vec![ev(0.0, "a"), ev(10.0, "b")], Pace::Speed(10.0));
        let start = Instant::now();
        assert_eq!(feed.next().await.unwrap().unwrap().id, "a");
        assert_eq!(feed.next().await.unwrap().unwrap().id, "b");
        let waited = start.elapsed();
        assert!(
            waited >= Duration::from_millis(1000) && waited < Duration::from_millis(1100),
            "{waited:?}"
        );
        assert!(feed.next().await.unwrap().is_none());
    }
}

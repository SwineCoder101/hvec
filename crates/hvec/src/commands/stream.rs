//! `hvec bench stream`: ingest a live feed once per codec and time how long
//! each event takes to become searchable.
//!
//! Two phases. The live phase reads the feed at its own pace, segments it and
//! embeds each segment as it closes, timing every batch; embedding does not
//! depend on the codec, so it runs once. The codec phase then streams those
//! vectors into one fresh collection per codec, in the same batches, timing
//! the encode, the SQLite write and any fit, refit or re-encode. Each batch's
//! service time is its embed time plus its codec-side time, and
//! [`stream::event_lags`] replays those against the feed's arrival times to
//! give the delay at real time and at faster rates.
//!
//! Questions are asked at checkpoints part-way through the stream, against
//! what has been stored so far: overlap with the exact f32 top k over the same
//! segments, and whether a segment holding a relevant event comes back.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context as _, Result, bail};
use hvec_bench::stream::{self, Job, Segment, Segmenter, Segmenting, Spread, StreamQuestion};
use hvec_connect::Embedder;
use hvec_connect::feed::{self, FeedSpec, Pace};
use hvec_core::{Codec, Metric, codec_by_name, distance};
use hvec_store::{NewChunk, NewCollection, Store};
use serde_json::{Value, json};

use crate::cli::StreamArgs;
use crate::context::Ctx;

/// How a trained codec gets its parameters.
#[derive(Debug, Clone)]
enum Fit {
    /// Hold the first n segments back, fit on them, then stream.
    First(usize),
    /// Fit on another recorded feed before the stream starts.
    Warmup(PathBuf),
}

impl Fit {
    fn parse(spec: &str) -> Result<Self> {
        if let Some(n) = spec.strip_prefix("first:") {
            let n: usize = n.parse().with_context(|| format!("bad --fit `{spec}`"))?;
            if n == 0 {
                bail!("--fit first:<n> needs n > 0");
            }
            return Ok(Fit::First(n));
        }
        if let Some(p) = spec.strip_prefix("warmup:") {
            return Ok(Fit::Warmup(PathBuf::from(p)));
        }
        bail!("unknown --fit `{spec}`; use first:<n> or warmup:<feed.jsonl>")
    }
}

/// A batch of segments embedded together in the live phase.
#[derive(Debug)]
struct LiveJob {
    first: usize,
    len: usize,
    /// When the batch's last segment closed, in feed seconds.
    ready: f64,
    embed_s: f64,
}

/// What the live phase produced.
#[derive(Debug)]
struct Live {
    feed: String,
    pace: Pace,
    segments: Vec<Segment>,
    vectors: Vec<Vec<f32>>,
    jobs: Vec<LiveJob>,
    events: usize,
    partials_skipped: usize,
    duration_s: f64,
    /// Wall-clock arrival to embedded, per event; meaningful only for a paced feed.
    measured_lag_s: Vec<f64>,
}

pub async fn run(config: &Option<PathBuf>, args: StreamArgs) -> Result<()> {
    let ctx = Ctx::load(config.as_deref())?;
    let metric = ctx.metric()?;
    let mode = Segmenting::parse(&args.segment)?;
    let fit = Fit::parse(&args.fit)?;
    if args.checkpoints.iter().any(|f| !(0.0..=1.0).contains(f) || *f == 0.0) {
        bail!("--checkpoints are fractions in (0, 1]");
    }
    let embed_name = ctx.embed_profile_name(args.embedder.as_deref()).to_owned();
    let embedder = hvec_connect::embedder(&ctx.config, &embed_name).await?;
    let dimension = embedder.dimension();
    for name in &args.codecs {
        codec_by_name(name, dimension).with_context(|| format!("codec `{name}`"))?;
    }

    let questions = match &args.questions {
        Some(p) => stream::load_questions(p).with_context(|| format!("reading {}", p.display()))?,
        None => Vec::new(),
    };

    eprintln!(
        "live phase: {} (segment {}, batch {})",
        args.feed,
        mode.name(),
        args.batch.max(1)
    );
    let live = live_phase(&args.feed, mode, args.batch.max(1), embedder.as_ref()).await?;
    if live.segments.is_empty() {
        bail!("the feed produced no segments");
    }
    eprintln!(
        "  {} events -> {} segments in {} batches over {:.0} s of feed; embedding took {:.1} s",
        live.events,
        live.segments.len(),
        live.jobs.len(),
        live.duration_s,
        live.jobs.iter().map(|j| j.embed_s).sum::<f64>()
    );

    let mut qvecs = Vec::with_capacity(questions.len());
    for group in questions.chunks(64) {
        let texts: Vec<String> = group.iter().map(|q| q.text.clone()).collect();
        qvecs.extend(embedder.embed_queries(&texts).await?);
    }

    let mut store = ctx.open_store()?;
    let mut exact_cache: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let mut rows = Vec::new();
    for name in &args.codecs {
        eprintln!("codec phase: {name}");
        let row = codec_phase(
            &mut store,
            &args,
            name,
            &fit,
            mode,
            &live,
            &questions,
            &qvecs,
            embedder.as_ref(),
            &embed_name,
            metric,
            &mut exact_cache,
        )
        .await
        .with_context(|| format!("streaming into {name}"))?;
        rows.push(row);
    }

    let out = json!({
        "feed": live.feed,
        "segment": mode.name(),
        "batch": args.batch.max(1),
        "embedder": { "profile": embed_name, "model": embedder.model_id(), "dimension": dimension },
        "metric": metric.name(),
        "k": args.k,
        "fit": args.fit,
        "refit_every": args.refit_every,
        "events": live.events,
        "partials_skipped": live.partials_skipped,
        "segments": live.segments.len(),
        "jobs": live.jobs.len(),
        "duration_s": live.duration_s,
        "words_per_segment": live.segments.iter().map(|s| s.text.split_whitespace().count()).sum::<usize>() as f64
            / live.segments.len() as f64,
        "questions": questions.len(),
        "embed_ms": Spread::of(&live.jobs.iter().map(|j| j.embed_s * 1e3).collect::<Vec<_>>()),
        "embed_total_s": live.jobs.iter().map(|j| j.embed_s).sum::<f64>(),
        "segment_wait_s": Spread::of(&segment_waits(&live.segments)),
        "paced": paced_check(&live),
        "codecs": rows,
    });
    if args.json {
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        print_tables(&out);
    }
    Ok(())
}

async fn live_phase(spec: &str, mode: Segmenting, batch: usize, embedder: &dyn Embedder) -> Result<Live> {
    let pace = FeedSpec::parse(spec)?.pace();
    let mut source = feed::open(spec).await?;
    let feed_name = source.name();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    // Read the feed on its own task, so events keep arriving (and are
    // stamped on arrival) while a batch is being embedded.
    let reader = tokio::spawn(async move {
        while let Some(e) = source.next().await? {
            if tx.send((e, Instant::now())).is_err() {
                break;
            }
        }
        Ok::<_, feed::FeedError>(())
    });

    let mut live = Live {
        feed: feed_name,
        pace,
        segments: Vec::new(),
        vectors: Vec::new(),
        jobs: Vec::new(),
        events: 0,
        partials_skipped: 0,
        duration_s: 0.0,
        measured_lag_s: Vec::new(),
    };
    let mut segmenter = Segmenter::new(mode);
    let mut arrived: HashMap<String, Instant> = HashMap::new();
    let mut pending: Vec<Segment> = Vec::new();
    while let Some((e, at)) = rx.recv().await {
        if !e.is_final {
            live.partials_skipped += 1;
            continue;
        }
        live.events += 1;
        live.duration_s = live.duration_s.max(e.t);
        arrived.insert(e.id.clone(), at);
        for s in segmenter.push(e.t, &e.id, e.stream.as_deref(), &e.text) {
            pending.push(s);
            if pending.len() >= batch {
                embed_batch(&mut live, &mut pending, &arrived, embedder).await?;
            }
        }
    }
    reader.await.context("feed reader task")??;
    pending.extend(segmenter.finish());
    if !pending.is_empty() {
        embed_batch(&mut live, &mut pending, &arrived, embedder).await?;
    }
    Ok(live)
}

async fn embed_batch(
    live: &mut Live,
    pending: &mut Vec<Segment>,
    arrived: &HashMap<String, Instant>,
    embedder: &dyn Embedder,
) -> Result<()> {
    let texts: Vec<String> = pending.iter().map(|s| s.text.clone()).collect();
    let t = Instant::now();
    let vectors = embedder.embed_documents(&texts).await?;
    let embed_s = t.elapsed().as_secs_f64();
    let done = Instant::now();
    if vectors.len() != pending.len() {
        bail!(
            "embedder returned {} vectors for {} segments",
            vectors.len(),
            pending.len()
        );
    }
    if matches!(live.pace, Pace::Speed(_)) {
        for id in pending.iter().flat_map(|s| &s.event_ids) {
            if let Some(at) = arrived.get(id) {
                live.measured_lag_s.push(done.duration_since(*at).as_secs_f64());
            }
        }
    }
    live.jobs.push(LiveJob {
        first: live.segments.len(),
        len: pending.len(),
        ready: pending.last().map_or(0.0, |s| s.close_t),
        embed_s,
    });
    live.segments.append(pending);
    live.vectors.extend(vectors);
    Ok(())
}

/// Seconds each event waits for its segment to close.
fn segment_waits(segments: &[Segment]) -> Vec<f64> {
    segments
        .iter()
        .flat_map(|s| s.event_times.iter().map(move |&t| s.close_t - t))
        .collect()
}

/// For a paced feed: the measured arrival-to-embedded delay beside the delay
/// the queue model predicts from the same embed times, as a check on the model.
fn paced_check(live: &Live) -> Value {
    let Pace::Speed(speed) = live.pace else {
        return Value::Null;
    };
    let (jobs, members, visible) = embed_only_queue(live);
    let simulated = stream::event_lags(&jobs, &members, &visible, speed);
    json!({
        "speed": speed,
        "measured_s": Spread::of(&live.measured_lag_s),
        "simulated_s": Spread::of(&simulated),
    })
}

type Queue = (Vec<Job>, Vec<Vec<f64>>, Vec<usize>);

fn embed_only_queue(live: &Live) -> Queue {
    let jobs = live
        .jobs
        .iter()
        .map(|j| Job {
            ready: j.ready,
            service: j.embed_s,
        })
        .collect();
    let members = members(live);
    let visible = (0..live.jobs.len()).collect();
    (jobs, members, visible)
}

fn members(live: &Live) -> Vec<Vec<f64>> {
    live.jobs
        .iter()
        .map(|j| {
            live.segments[j.first..j.first + j.len]
                .iter()
                .flat_map(|s| s.event_times.iter().copied())
                .collect()
        })
        .collect()
}

/// Up to `cap` vectors spaced evenly over `all`.
fn even_sample(all: &[Vec<f32>], cap: usize) -> Vec<Vec<f32>> {
    if all.len() <= cap {
        return all.to_vec();
    }
    (0..cap).map(|i| all[i * all.len() / cap].clone()).collect()
}

/// Least-squares line through (n, ms) samples, as (intercept, slope).
fn fit_line(points: &[(f64, f64)]) -> (f64, f64) {
    let n = points.len() as f64;
    if points.len() < 2 {
        return (points.first().map_or(0.0, |p| p.1), 0.0);
    }
    let (sx, sy) = points.iter().fold((0.0, 0.0), |(a, b), p| (a + p.0, b + p.1));
    let (mx, my) = (sx / n, sy / n);
    let (sxy, sxx) = points.iter().fold((0.0, 0.0), |(a, b), p| {
        (a + (p.0 - mx) * (p.1 - my), b + (p.0 - mx).powi(2))
    });
    let slope = if sxx == 0.0 { 0.0 } else { sxy / sxx };
    (my - slope * mx, slope)
}

fn exact_top_k(query: &[f32], vectors: &[Vec<f32>], k: usize, metric: Metric) -> Vec<usize> {
    let mut scored: Vec<(usize, f32)> = vectors
        .iter()
        .enumerate()
        .map(|(i, v)| (i, distance::score(query, v, metric)))
        .collect();
    if metric.higher_is_better() {
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    } else {
        scored.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    }
    scored.into_iter().take(k).map(|(i, _)| i).collect()
}

fn segment_of(source: &str) -> Result<usize> {
    source
        .strip_prefix("seg:")
        .and_then(|n| n.parse().ok())
        .with_context(|| format!("unexpected chunk source `{source}`"))
}

/// Codec-side timings for one write.
#[derive(Debug, Default)]
struct WriteCost {
    encode_us: Vec<f64>,
    store_ms: f64,
}

impl WriteCost {
    fn seconds(&self) -> f64 {
        self.encode_us.iter().sum::<f64>() / 1e6 + self.store_ms / 1e3
    }
}

/// Encode and store `indices`, then fetch the cached buffer so the next
/// search sees them. Text is cloned outside the timed regions.
fn write_segments(
    store: &mut Store,
    col: &str,
    codec: &dyn Codec,
    live: &Live,
    indices: &[usize],
) -> Result<WriteCost> {
    let mut cost = WriteCost::default();
    let mut chunks = Vec::with_capacity(indices.len());
    for &i in indices {
        let text = live.segments[i].text.clone();
        let t = Instant::now();
        let vector = codec.encode(&live.vectors[i])?;
        cost.encode_us.push(t.elapsed().as_secs_f64() * 1e6);
        chunks.push(NewChunk {
            source: format!("seg:{i}"),
            ordinal: 0,
            text,
            vector,
        });
    }
    let t = Instant::now();
    store.insert_chunks(col, &chunks)?;
    store.codes(col)?;
    cost.store_ms = t.elapsed().as_secs_f64() * 1e3;
    Ok(cost)
}

#[allow(clippy::too_many_arguments)]
async fn codec_phase(
    store: &mut Store,
    args: &StreamArgs,
    name: &str,
    fit: &Fit,
    mode: Segmenting,
    live: &Live,
    questions: &[StreamQuestion],
    qvecs: &[Vec<f32>],
    embedder: &dyn Embedder,
    embed_name: &str,
    metric: Metric,
    exact_cache: &mut HashMap<(usize, usize), Vec<usize>>,
) -> Result<Value> {
    let dimension = live.vectors[0].len();
    let mut codec = codec_by_name(name, dimension)?;
    let trained = codec.needs_fit();
    let col = format!("{}-{}", args.label, codec.name());
    if store.get_collection(&col)?.is_some() {
        store.delete_collection(&col)?;
    }
    let create = |store: &mut Store, codec: &dyn Codec| -> Result<()> {
        store.create_collection(&NewCollection {
            name: &col,
            embed_profile: embed_name,
            embed_model: embedder.model_id(),
            dimension,
            codec: codec.name(),
            metric,
            codec_params: &codec.params(),
        })?;
        // Load the (empty) buffer so writes append to it from the start.
        store.codes(&col)?;
        Ok(())
    };

    let mut fit_info = Value::Null;
    let mut created = false;
    match (trained, fit) {
        (false, _) => {
            create(store, codec.as_ref())?;
            created = true;
        }
        (true, Fit::Warmup(path)) => {
            let sample = warmup_vectors(path, mode, embedder).await?;
            let t = Instant::now();
            codec.fit(&even_sample(&sample, args.fit_sample))?;
            let fit_ms = t.elapsed().as_secs_f64() * 1e3;
            create(store, codec.as_ref())?;
            created = true;
            fit_info = json!({ "mode": "warmup", "source": path.display().to_string(),
                               "vectors": sample.len().min(args.fit_sample), "fit_ms": fit_ms,
                               "in_stream": false });
        }
        (true, Fit::First(_)) => {}
    }
    let hold = match (trained, fit) {
        (true, Fit::First(n)) => *n,
        _ => 0,
    };

    // Which checkpoints fall at which job.
    let total = live.segments.len();
    let mut ckpts_at: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
    for (ci, &f) in args.checkpoints.iter().enumerate() {
        let target = ((f * total as f64).ceil() as usize).clamp(1, total);
        let j = live
            .jobs
            .iter()
            .position(|j| j.first + j.len >= target)
            .expect("target is within the stream");
        ckpts_at.entry(j).or_default().push((ci, f));
    }

    let mut service = vec![0f64; live.jobs.len()];
    let mut visible_at = vec![usize::MAX; live.jobs.len()];
    let mut held_jobs: Vec<usize> = Vec::new();
    let mut encode_us: Vec<f64> = Vec::new();
    let mut store_ms: Vec<f64> = Vec::new();
    let mut reloads: Vec<(f64, f64)> = Vec::new();
    let mut refits: Vec<Value> = Vec::new();
    let mut checkpoints: Vec<Value> = Vec::new();
    let mut stored = 0usize;

    for (j, job) in live.jobs.iter().enumerate() {
        let through = job.first + job.len;
        let last = j + 1 == live.jobs.len();
        if created {
            let idx: Vec<usize> = (job.first..through).collect();
            let cost = write_segments(store, &col, codec.as_ref(), live, &idx)?;
            service[j] += cost.seconds();
            encode_us.extend(&cost.encode_us);
            store_ms.push(cost.store_ms);
            visible_at[j] = j;
            stored = through;
        } else {
            held_jobs.push(j);
            if through >= hold || last {
                let t = Instant::now();
                codec.fit(&even_sample(&live.vectors[..through], args.fit_sample))?;
                let fit_s = t.elapsed().as_secs_f64();
                create(store, codec.as_ref())?;
                created = true;
                let idx: Vec<usize> = (0..through).collect();
                let cost = write_segments(store, &col, codec.as_ref(), live, &idx)?;
                service[j] += fit_s + cost.seconds();
                encode_us.extend(&cost.encode_us);
                for &h in &held_jobs {
                    visible_at[h] = j;
                }
                stored = through;
                fit_info = json!({ "mode": "first", "vectors": through.min(args.fit_sample), "held_segments": through,
                                   "fit_ms": fit_s * 1e3, "store_held_ms": cost.store_ms,
                                   "available_at_s": job.ready, "in_stream": true });
            }
        }

        let before = stored.saturating_sub(job.len);
        if trained && created && args.refit_every > 0 && stored / args.refit_every > before / args.refit_every {
            let ids = store.codes(&col)?.ids().to_vec();
            let t = Instant::now();
            codec.fit(&even_sample(&live.vectors[..stored], args.fit_sample))?;
            let fit_s = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let codes = ids
                .iter()
                .zip(&live.vectors[..stored])
                .map(|(&id, v)| Ok((id, codec.encode(v)?.0)))
                .collect::<Result<Vec<_>>>()?;
            store.rewrite_codes(&col, &codec.params(), &codes)?;
            store.codes(&col)?;
            let rewrite_s = t.elapsed().as_secs_f64();
            service[j] += fit_s + rewrite_s;
            refits.push(json!({ "at_segment": stored, "fit_ms": fit_s * 1e3, "reencode_store_ms": rewrite_s * 1e3 }));
        }

        if created && (j % args.reload_every.max(1) == 0 || last) {
            let t = Instant::now();
            let b = store.load_codes(&col)?;
            reloads.push((b.len() as f64, t.elapsed().as_secs_f64() * 1e3));
        }

        if let Some(cks) = ckpts_at.get(&j) {
            for &(ci, f) in cks {
                if !created {
                    checkpoints.push(json!({ "fraction": f, "segments": through, "fitted": false }));
                    continue;
                }
                checkpoints.push(checkpoint(
                    store,
                    &col,
                    codec.as_ref(),
                    live,
                    questions,
                    qvecs,
                    (ci, f, through, job.ready),
                    args.k,
                    metric,
                    exact_cache,
                )?);
            }
        }
    }

    let (intercept, slope) = fit_line(&reloads);
    let reload_ms = |n: f64| (intercept + slope * n).max(0.0);
    let members = members(live);
    let mut cum = 0usize;
    let mut jobs_append = Vec::with_capacity(live.jobs.len());
    let mut jobs_reload = Vec::with_capacity(live.jobs.len());
    for (j, job) in live.jobs.iter().enumerate() {
        cum += job.len;
        let s = job.embed_s + service[j];
        jobs_append.push(Job {
            ready: job.ready,
            service: s,
        });
        // Before writes appended to the buffer, the first search after each
        // write reloaded every code stored so far.
        let n = if visible_at[j] == j { cum as f64 } else { 0.0 };
        jobs_reload.push(Job {
            ready: job.ready,
            service: s + reload_ms(n) / 1e3,
        });
    }
    let lag = |jobs: &[Job]| -> Value {
        args.speeds
            .iter()
            .map(|&sp| {
                let l = stream::event_lags(jobs, &members, &visible_at, sp);
                (format!("{sp}"), json!(Spread::of(&l)))
            })
            .collect::<serde_json::Map<_, _>>()
            .into()
    };
    let sum = |jobs: &[Job]| jobs.iter().map(|j| j.service).sum::<f64>();
    let embed_total: f64 = live.jobs.iter().map(|j| j.embed_s).sum();
    let codec_total: f64 = service.iter().sum();

    if !args.keep {
        store.delete_collection(&col)?;
    }
    let size = codec.encoded_size();
    Ok(json!({
        "codec": codec.name(),
        "trained": trained,
        "bytes_per_vector": size,
        "bytes_total": size * stored,
        "fit": fit_info,
        "refits": refits,
        "encode_us": Spread::of(&encode_us),
        "store_ms": Spread::of(&store_ms),
        "embed_total_s": embed_total,
        "codec_total_s": codec_total,
        "embed_share": embed_total / (embed_total + codec_total),
        "reload": { "samples": reloads, "intercept_ms": intercept, "ms_per_1k_vectors": slope * 1e3,
                    "total_s": live.jobs.iter().enumerate().map(|(j, _)| jobs_reload[j].service - jobs_append[j].service).sum::<f64>() },
        "lag_s": { "append": lag(&jobs_append), "reload": lag(&jobs_reload) },
        "max_speed": { "append": live.duration_s / sum(&jobs_append), "reload": live.duration_s / sum(&jobs_reload) },
        "checkpoints": checkpoints,
    }))
}

async fn warmup_vectors(path: &Path, mode: Segmenting, embedder: &dyn Embedder) -> Result<Vec<Vec<f32>>> {
    let events = feed::load(path)?;
    let mut seg = Segmenter::new(mode);
    let mut texts = Vec::new();
    for e in events.iter().filter(|e| e.is_final) {
        texts.extend(
            seg.push(e.t, &e.id, e.stream.as_deref(), &e.text)
                .into_iter()
                .map(|s| s.text),
        );
    }
    texts.extend(seg.finish().map(|s| s.text));
    let mut out = Vec::with_capacity(texts.len());
    for group in texts.chunks(64) {
        out.extend(embedder.embed_documents(group).await?);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn checkpoint(
    store: &Store,
    col: &str,
    codec: &dyn Codec,
    live: &Live,
    questions: &[StreamQuestion],
    qvecs: &[Vec<f32>],
    (ci, fraction, through, at_t): (usize, f64, usize, f64),
    k: usize,
    metric: Metric,
    exact_cache: &mut HashMap<(usize, usize), Vec<usize>>,
) -> Result<Value> {
    let buf = store.codes(col)?;
    if buf.len() != through {
        bail!("{col} holds {} codes at a checkpoint expecting {through}", buf.len());
    }
    let (mut overlap, mut hits, mut rr, mut exact_hits) = (0f64, 0usize, 0f64, 0usize);
    let mut search_ms = Vec::new();
    let mut asked = 0usize;
    for (qi, q) in questions.iter().enumerate() {
        if q.t > at_t {
            continue;
        }
        asked += 1;
        let t = Instant::now();
        let found = buf.search(&qvecs[qi], k, codec, metric)?;
        search_ms.push(t.elapsed().as_secs_f64() * 1e3);
        let got = found
            .iter()
            .map(|s| segment_of(&buf.sources()[s.index]))
            .collect::<Result<Vec<_>>>()?;
        let exact = exact_cache
            .entry((ci, qi))
            .or_insert_with(|| exact_top_k(&qvecs[qi], &live.vectors[..through], k, metric));
        overlap += stream::overlap_at_k(&got, exact, k);
        let ids = |v: &[usize]| {
            v.iter()
                .map(|&i| live.segments[i].event_ids.as_slice())
                .collect::<Vec<_>>()
        };
        if let Some(r) = stream::first_relevant_rank(&ids(&got), &q.relevant, k) {
            hits += 1;
            rr += 1.0 / r as f64;
        }
        if stream::first_relevant_rank(&ids(exact), &q.relevant, k).is_some() {
            exact_hits += 1;
        }
    }
    if asked == 0 {
        return Ok(json!({ "fraction": fraction, "segments": through, "fitted": true, "questions": 0 }));
    }
    let n = asked as f64;
    Ok(json!({
        "fraction": fraction,
        "segments": through,
        "fitted": true,
        "questions": asked,
        "overlap_at_k": overlap / n,
        "hit_at_k": hits as f64 / n,
        "mrr_at_k": rr / n,
        "f32_hit_at_k": exact_hits as f64 / n,
        "search_ms": Spread::of(&search_ms),
    }))
}

fn print_tables(out: &Value) {
    let f = |v: &Value| v.as_f64().unwrap_or(f64::NAN);
    println!(
        "{}  segment {}  batch {}  {} events -> {} segments, {:.0} s of feed, {:.1} words/segment",
        out["feed"].as_str().unwrap_or(""),
        out["segment"].as_str().unwrap_or(""),
        out["batch"],
        out["events"],
        out["segments"],
        f(&out["duration_s"]),
        f(&out["words_per_segment"]),
    );
    println!(
        "embed per batch: p50 {:.2} ms  p99 {:.2} ms; waiting for a segment to close: p50 {:.1} s",
        f(&out["embed_ms"]["p50"]),
        f(&out["embed_ms"]["p99"]),
        f(&out["segment_wait_s"]["p50"]),
    );
    println!();
    println!(
        "{:<16} {:>6} {:>10} {:>10} {:>7} {:>11} {:>11} {:>10} {:>10} {:>8} {:>7}",
        "codec",
        "bytes",
        "encode µs",
        "store ms",
        "embed%",
        "lag p50 1x",
        "lag p99 1x",
        "max× app",
        "max× rel",
        "overlap",
        "hit@k"
    );
    for row in out["codecs"].as_array().into_iter().flatten() {
        let last = row["checkpoints"]
            .as_array()
            .and_then(|c| c.last())
            .cloned()
            .unwrap_or(Value::Null);
        println!(
            "{:<16} {:>6} {:>10.1} {:>10.3} {:>6.1}% {:>10.2}s {:>10.2}s {:>10.0} {:>10.0} {:>8.3} {:>7.3}",
            row["codec"].as_str().unwrap_or(""),
            row["bytes_per_vector"],
            f(&row["encode_us"]["p50"]),
            f(&row["store_ms"]["p50"]),
            100.0 * f(&row["embed_share"]),
            f(&row["lag_s"]["append"]["1"]["p50"]),
            f(&row["lag_s"]["append"]["1"]["p99"]),
            f(&row["max_speed"]["append"]),
            f(&row["max_speed"]["reload"]),
            f(&last["overlap_at_k"]),
            f(&last["hit_at_k"]),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_spec_parses() {
        assert!(matches!(Fit::parse("first:500").unwrap(), Fit::First(500)));
        assert!(matches!(Fit::parse("warmup:x.jsonl").unwrap(), Fit::Warmup(_)));
        assert!(Fit::parse("first:0").is_err());
        assert!(Fit::parse("later").is_err());
    }

    #[test]
    fn line_fit_recovers_slope() {
        let (a, b) = fit_line(&[(0.0, 1.0), (10.0, 21.0), (20.0, 41.0)]);
        assert!((a - 1.0).abs() < 1e-9 && (b - 2.0).abs() < 1e-9);
        assert_eq!(fit_line(&[(5.0, 3.0)]), (3.0, 0.0));
    }

    #[test]
    fn even_sample_spans_the_input() {
        let all: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32]).collect();
        let s = even_sample(&all, 5);
        assert_eq!(
            s.iter().map(|v| v[0]).collect::<Vec<_>>(),
            vec![0.0, 2.0, 4.0, 6.0, 8.0]
        );
        assert_eq!(even_sample(&all, 50).len(), 10);
    }
}

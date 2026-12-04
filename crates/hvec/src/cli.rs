//! Command-line surface. Kept in one file so `hvec --help` is easy to audit.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(name = "hvec", version, about, long_about = None, args_conflicts_with_subcommands = true)]
#[command(after_help = "Run `hvec` with no subcommand to open the interactive shell.")]
pub struct Cli {
    /// Path to the config file. Defaults to $HVEC_CONFIG or the platform config dir.
    #[arg(long, global = true, env = "HVEC_CONFIG")]
    pub config: Option<PathBuf>,

    /// Increase log verbosity. Repeat for more.
    #[arg(short, long, global = true, action = clap::ArgAction::Count)]
    pub verbose: u8,

    /// Options for the interactive shell, used when no subcommand is given.
    #[command(flatten)]
    pub shell: ShellArgs,

    #[command(subcommand)]
    pub command: Option<Command>,
}

/// Flags for the interactive shell (bare `hvec`) and the `chat` alias.
#[derive(Debug, Clone, Args)]
pub struct ShellArgs {
    /// Session to resume or create. Defaults to a new timestamped session.
    #[arg(short, long)]
    pub session: Option<String>,
    /// Collection to retrieve from. Defaults to the only collection if exactly one exists.
    #[arg(short, long)]
    pub collection: Option<String>,
    /// Chat profile. Defaults to `default_chat` in config.
    #[arg(long)]
    pub chat: Option<String>,
    /// Number of passages to retrieve per turn.
    #[arg(short, long, default_value_t = 5)]
    pub k: usize,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Create, inspect or locate the config file.
    #[command(subcommand)]
    Config(ConfigCommand),
    /// List local embedding models this build can download.
    Embedders,
    /// Manage vector collections.
    #[command(subcommand)]
    Collections(CollectionsCommand),
    /// Inspect saved chat sessions.
    #[command(subcommand)]
    Sessions(SessionsCommand),
    /// Inspect the run log.
    #[command(subcommand)]
    Runs(RunsCommand),
    /// Chunk, embed and store documents in a collection.
    Ingest(IngestArgs),
    /// Benchmarks. `bench recall` needs no chat model; `bench run` does.
    #[command(subcommand)]
    Bench(BenchCommand),
    /// Build and inspect question sets.
    #[command(subcommand)]
    Questions(QuestionsCommand),
    /// Summarise `bench run` results by matrix cell.
    Report(ReportArgs),
    /// Grade recorded answers with a judge model, and compare it with the cheap rules.
    #[command(subcommand)]
    Judge(JudgeCommand),
    /// Ask one question against a collection and record the run.
    Query(QueryArgs),
    /// Open the interactive shell. Same as running `hvec` with no subcommand.
    Chat(ShellArgs),
}

#[derive(Debug, Clone, Copy, Subcommand)]
pub enum ConfigCommand {
    /// Write a commented starter config.
    Init {
        /// Overwrite an existing file.
        #[arg(long)]
        force: bool,
    },
    /// Print the resolved config.
    Show,
    /// Print the config file path.
    Path,
}

#[derive(Debug, Subcommand)]
pub enum CollectionsCommand {
    /// List collections with their embedder, codec and chunk count.
    List,
    /// Delete a collection and all its chunks.
    Delete { name: String },
}

#[derive(Debug, Subcommand)]
pub enum SessionsCommand {
    /// List sessions.
    List,
    /// Print a session's transcript.
    Show { name: String },
    /// Delete a session and its messages.
    Delete { name: String },
}

#[derive(Debug, Subcommand)]
pub enum RunsCommand {
    /// List recent runs, newest first.
    List {
        #[arg(short = 'n', long, default_value_t = 20)]
        limit: usize,
    },
    /// Print one run as JSON. Accepts an id prefix.
    Show { id: String },
}

#[derive(Debug, Subcommand)]
pub enum QuestionsCommand {
    /// Import a BEIR-format dataset directory (corpus.jsonl, queries.jsonl, qrels/) as a question set.
    ImportBeir(ImportBeirArgs),
    /// Validate a question set and print what it contains.
    Check {
        /// JSONL question set.
        path: PathBuf,
    },
}

#[derive(Debug, Args)]
pub struct ImportBeirArgs {
    /// The dataset directory.
    pub dir: PathBuf,
    /// Where to write the JSONL question set.
    #[arg(short, long)]
    pub out: PathBuf,
    /// Which qrels split to take questions from.
    #[arg(long, default_value = "test")]
    pub split: String,
    /// Also write the corpus as one `<id>.txt` per document into this directory, ready for `hvec ingest`.
    #[arg(long)]
    pub corpus_out: Option<PathBuf>,
    /// SciFact only: a `claims_*.jsonl` from the original release, to add supports/refutes gold answers.
    #[arg(long)]
    pub scifact_claims: Option<PathBuf>,
    /// Keep only the first N questions.
    #[arg(long)]
    pub limit: Option<usize>,
}

#[derive(Debug, Subcommand)]
pub enum BenchCommand {
    /// Re-encode an f32 collection with other codecs and measure retrieval against the exact ranking.
    Recall(RecallArgs),
    /// Two-stage retrieval: scan with a small code, re-score the top candidates with a larger one.
    Rescore(RescoreArgs),
    /// Run a question set across collections and chat profiles, scoring every answer.
    Run(BenchRunArgs),
    /// Replay an agent memory script (writes and asks) once per codec, measuring every step.
    Memory(MemoryArgs),
    /// Time the scan itself: storage paths, codecs and thread counts, against memory bandwidth.
    Scan(ScanArgs),
    /// Ingest a live feed (chat or transcript) once per codec, timing how long each event takes to become searchable.
    Stream(StreamArgs),
}

#[derive(Debug, Args)]
pub struct StreamArgs {
    /// Feed to read: `replay:<path>[@<speed>|@max]` or `stdin`.
    #[arg(long)]
    pub feed: String,
    /// JSONL questions for the feed: {"id","text","t","relevant":[event ids]}. Asked at each checkpoint.
    #[arg(long)]
    pub questions: Option<PathBuf>,
    /// Codecs to stream into. Each gets a fresh collection; the embeddings are computed once and shared.
    #[arg(long, value_delimiter = ',', default_value = "f32,int8,binary")]
    pub codecs: Vec<String>,
    /// When a segment closes: `turn`, `words:<n>` or `secs:<s>`.
    #[arg(long, default_value = "turn")]
    pub segment: String,
    /// Segments embedded and stored together (micro-batching).
    #[arg(long, default_value_t = 1)]
    pub batch: usize,
    /// Embedding profile. Defaults to `default_embedder` in config.
    #[arg(short, long)]
    pub embedder: Option<String>,
    /// How trained codecs get parameters: `first:<n>` holds the first n segments back, fits on them, then
    /// streams; `warmup:<feed.jsonl>` fits on another recorded feed before the stream starts.
    #[arg(long, default_value = "first:500")]
    pub fit: String,
    /// Refit trained codecs every n segments and re-encode every stored code (0: never).
    #[arg(long, default_value_t = 0)]
    pub refit_every: usize,
    /// Most vectors a fit or refit uses, spaced evenly over what has arrived.
    #[arg(long, default_value_t = 20_000)]
    pub fit_sample: usize,
    /// Fractions of the stream's segments at which the questions are asked.
    #[arg(long, value_delimiter = ',', default_value = "0.25,0.5,0.75,1")]
    pub checkpoints: Vec<f64>,
    /// Neighbours per question.
    #[arg(short, long, default_value_t = 10)]
    pub k: usize,
    /// Feed speeds (multiples of real time) at which to report the delay.
    #[arg(long, value_delimiter = ',', default_value = "1,10,100")]
    pub speeds: Vec<f64>,
    /// Time a full reload of the code buffer every n writes: the cost a search paid after every write before
    /// writes appended to the cached buffer.
    #[arg(long, default_value_t = 250)]
    pub reload_every: usize,
    /// Prefix for the collections this run creates.
    #[arg(long, default_value = "stream")]
    pub label: String,
    /// Keep the collections afterwards.
    #[arg(long)]
    pub keep: bool,
    /// Print the results as JSON instead of tables.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct ScanArgs {
    /// An f32 collection; it is the ground truth and the source every codec is encoded from.
    #[arg(short, long)]
    pub collection: String,
    /// Codecs to time on the in-memory buffer. Trained codecs are fitted on the collection first.
    #[arg(long, value_delimiter = ',', default_value = "f32,int8,binary,binary-hamming,pq48")]
    pub codecs: Vec<String>,
    /// Thread counts for the buffered scan.
    #[arg(long, value_delimiter = ',', default_value = "1")]
    pub threads: Vec<usize>,
    /// Neighbours per query.
    #[arg(short, long, default_value_t = 10)]
    pub k: usize,
    /// Stored vectors used as queries; each is excluded from its own ranking when recall is counted.
    #[arg(long, default_value_t = 50)]
    pub sample: usize,
    /// Timed passes over the queries; the median pass is reported.
    #[arg(long, default_value_t = 3)]
    pub repeat: usize,
    /// Size of the buffer read to measure memory bandwidth, in MiB.
    #[arg(long, default_value_t = 1024)]
    pub bandwidth_mib: usize,
    /// Skip the slow per-query SQLite paths.
    #[arg(long)]
    pub skip_sqlite: bool,
    /// Print the results as JSON instead of tables.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct MemoryArgs {
    /// JSONL memory script: {"id","write","source"} and {"id","ask","answers":[..],"source"} steps.
    #[arg(short, long)]
    pub script: PathBuf,
    /// Codecs to replay the script with. Each gets a fresh memory collection.
    #[arg(long, value_delimiter = ',', default_value = "f32,int8,binary")]
    pub codecs: Vec<String>,
    /// Embedding profile. Defaults to `default_embedder` in config.
    #[arg(short, long)]
    pub embedder: Option<String>,
    /// Chat profile for the ask steps. Defaults to `default_chat`.
    #[arg(long)]
    pub chat: Option<String>,
    /// Memories to retrieve per ask.
    #[arg(short, long, default_value_t = 5)]
    pub k: usize,
    /// Words per stored chunk.
    #[arg(long, default_value_t = 200)]
    pub chunk_words: usize,
    /// Overlapping words between consecutive chunks.
    #[arg(long, default_value_t = 40)]
    pub overlap_words: usize,
    /// A label stored on every step row.
    #[arg(long)]
    pub label: Option<String>,
    /// Keep the memory collections after the run instead of deleting them.
    #[arg(long)]
    pub keep: bool,
    /// Stop at the first model error instead of recording it and continuing.
    #[arg(long)]
    pub fail_fast: bool,
    /// Do not write step rows to the run log.
    #[arg(long)]
    pub no_record: bool,
    /// Print the per-codec summaries as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct BenchRunArgs {
    /// JSONL question set: {"id","question","answers":[..],"source"?}.
    #[arg(short, long)]
    pub questions: PathBuf,
    /// Collections to run against. Each is one axis value (embedding model × codec).
    #[arg(short, long, value_delimiter = ',', required = true)]
    pub collections: Vec<String>,
    /// Chat profiles to run. Defaults to `default_chat`.
    #[arg(long, value_delimiter = ',')]
    pub chat: Vec<String>,
    /// Passages to retrieve per question.
    #[arg(short, long, default_value_t = 5)]
    pub k: usize,
    /// Payload stage between retrieval and the prompt: none, truncate:<words> or http:<url>.
    #[arg(long, default_value = "none")]
    pub payload: String,
    /// Only the first N questions.
    #[arg(long)]
    pub limit: Option<usize>,
    /// A label stored on every run, for example the experiment name.
    #[arg(long)]
    pub label: Option<String>,
    /// Stop at the first model error instead of recording it and continuing.
    #[arg(long)]
    pub fail_fast: bool,
}

#[derive(Debug, Subcommand)]
pub enum JudgeCommand {
    /// Grade every answer in a batch for correctness against gold and faithfulness to its passages.
    Run(JudgeArgs),
    /// How often the judge agrees with `exact` and `contains` on the judged runs.
    Agreement {
        /// Only runs from this batch id (prefix).
        #[arg(long)]
        batch: Option<String>,
        /// Only this question set (file stem).
        #[arg(long)]
        set: Option<String>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Args)]
pub struct JudgeArgs {
    /// The `bench run` batch id (prefix) to grade.
    #[arg(long)]
    pub batch: String,
    /// Chat profile used as the judge. Defaults to `default_chat`; pick a cheaper model.
    #[arg(long)]
    pub judge: Option<String>,
    /// Only this question set (file stem).
    #[arg(long)]
    pub set: Option<String>,
    /// Grade runs that already have a verdict again.
    #[arg(long)]
    pub rejudge: bool,
    /// Only the first N unjudged runs.
    #[arg(long)]
    pub limit: Option<usize>,
    /// Maximum output tokens for the verdict.
    #[arg(long, default_value_t = 300)]
    pub max_tokens: u32,
    /// Stop at the first judge error instead of skipping it.
    #[arg(long)]
    pub fail_fast: bool,
}

#[derive(Debug, Args)]
pub struct ReportArgs {
    /// Only runs from this batch id (prefix). Defaults to every `bench` run.
    #[arg(long)]
    pub batch: Option<String>,
    /// Only this question set (file stem).
    #[arg(long)]
    pub set: Option<String>,
    /// Print cells as JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct RecallArgs {
    /// An f32 collection to use as ground truth.
    #[arg(short, long)]
    pub collection: String,
    /// Codecs to evaluate. Trained codecs are fitted on the collection first.
    #[arg(long, value_delimiter = ',', default_value = "int8,binary,binary-centred")]
    pub codecs: Vec<String>,
    /// Neighbours per query.
    #[arg(short, long, default_value_t = 10)]
    pub k: usize,
    /// How many stored vectors to use as self-queries (each excludes itself).
    #[arg(long, default_value_t = 100)]
    pub sample: usize,
    /// A text file with one query per line, embedded with the collection's embedder, instead of self-queries.
    #[arg(long, conflicts_with = "questions")]
    pub queries: Option<PathBuf>,
    /// A JSONL question set; questions with `relevant` judgments also yield nDCG@k and document recall@k.
    #[arg(long)]
    pub questions: Option<PathBuf>,
    /// Do not write the results to the run log.
    #[arg(long)]
    pub no_record: bool,
    /// Print the reports as JSON instead of a table.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct RescoreArgs {
    /// An f32 collection to use as ground truth.
    #[arg(short, long)]
    pub collection: String,
    /// First-stage codecs, scanned over every vector. Trained codecs are fitted on the collection first.
    #[arg(long, value_delimiter = ',', default_value = "binary,pq48")]
    pub codecs: Vec<String>,
    /// Second-stage representations, applied to the candidates only.
    #[arg(long, value_delimiter = ',', default_value = "int8,f32")]
    pub rescore: Vec<String>,
    /// Candidate depths to re-score. Values below k are raised to k.
    #[arg(long, value_delimiter = ',', default_value = "10,20,30,50,100,200,500")]
    pub depths: Vec<usize>,
    /// Adaptive policy: re-score every candidate within this many noise units of the
    /// first stage's k-th score. Noise is calibrated on self-queries, never on the test queries.
    #[arg(long, value_delimiter = ',', default_value = "1,2,3")]
    pub margins: Vec<f64>,
    /// Cap on any query's candidate depth.
    #[arg(long, default_value_t = 1000)]
    pub max_depth: usize,
    /// Self-queries used to calibrate the first stage's noise for the adaptive policy.
    #[arg(long, default_value_t = 200)]
    pub calibration_sample: usize,
    /// Write per-query traces (first-stage ranks of the true neighbours, exact and
    /// first-stage bands, margin depths on a 0.25σ grid) as JSON Lines, one line per first
    /// stage, so routing policies can be replayed offline.
    #[arg(long)]
    pub trace: Option<PathBuf>,
    /// Neighbours per query.
    #[arg(short, long, default_value_t = 10)]
    pub k: usize,
    /// How many stored vectors to use as self-queries (each excludes itself).
    #[arg(long, default_value_t = 100)]
    pub sample: usize,
    /// A text file with one query per line, instead of self-queries.
    #[arg(long, conflicts_with = "questions")]
    pub queries: Option<PathBuf>,
    /// A JSONL question set; questions with `relevant` judgments also yield nDCG@k and document recall@k.
    #[arg(long)]
    pub questions: Option<PathBuf>,
    /// Do not write the results to the run log.
    #[arg(long)]
    pub no_record: bool,
    /// Print the results as JSON instead of tables.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct IngestArgs {
    /// Files or directories to ingest. Directories are walked recursively.
    #[arg(required = true)]
    pub paths: Vec<PathBuf>,
    /// Collection to write into. Created if missing.
    #[arg(short, long)]
    pub collection: String,
    /// Embedding profile. Defaults to `default_embedder` in config.
    #[arg(short, long)]
    pub embedder: Option<String>,
    /// Codec used to store vectors: f32, int8, binary, binary-centred, pq<m>, mrl<k> or mrl<k>+<codec>.
    #[arg(long, default_value = "f32")]
    pub codec: String,
    /// Words per chunk.
    #[arg(long, default_value_t = 200)]
    pub chunk_words: usize,
    /// Overlapping words between consecutive chunks.
    #[arg(long, default_value_t = 40)]
    pub overlap_words: usize,
    /// Store each file as one chunk, verbatim (line breaks kept), instead of word windows.
    /// For corpora of one record per file, where the layout is under test.
    #[arg(long, conflicts_with_all = ["chunk_words", "overlap_words"])]
    pub whole_files: bool,
    /// File extensions to include when walking directories.
    #[arg(long, value_delimiter = ',', default_value = "md,txt,markdown,rst")]
    pub ext: Vec<String>,
    /// Embedding batch size.
    #[arg(long, default_value_t = 32)]
    pub batch: usize,
}

#[derive(Debug, Args)]
pub struct QueryArgs {
    /// The question.
    pub question: String,
    /// Collection to retrieve from.
    #[arg(short, long)]
    pub collection: String,
    /// Chat profile. Defaults to `default_chat` in config.
    #[arg(long)]
    pub chat: Option<String>,
    /// Number of passages to retrieve.
    #[arg(short, long, default_value_t = 5)]
    pub k: usize,
    /// Payload stage between retrieval and the prompt: none, truncate:<words> or http:<url>.
    #[arg(long, default_value = "none")]
    pub payload: String,
    /// Print the passages as sent to the model, before the answer.
    #[arg(long)]
    pub show_context: bool,
    /// Do not write this run to the run log.
    #[arg(long)]
    pub no_record: bool,
    /// Print the full run record as JSON instead of a summary.
    #[arg(long)]
    pub json: bool,
}

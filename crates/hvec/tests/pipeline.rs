//! End-to-end tests of the benchmark pipeline through the real binary:
//! ingest -> retrieve -> generate -> run log, against a mock model server.

mod support;

use support::{Env, assert_ok, stderr, stdout};

const REFUNDS: &str = "Refund policy. Customers may request a refund within 30 days of purchase. \
Refunds are issued to the original payment method. The refund window is thirty days.";
const SHIPPING: &str = "Shipping policy. Orders ship within two business days. Standard shipping \
takes three to five business days. Express shipping is available at checkout.";

/// Count data rows of a given kind in `runs list` output, skipping the header.
fn count_runs(listing: &str, kind: &str) -> usize {
    listing
        .lines()
        .skip(1)
        .filter(|l| l.split_whitespace().nth(2) == Some(kind))
        .count()
}

fn ingest_two_docs(env: &Env) {
    let a = env.write_doc("refunds.md", REFUNDS);
    let b = env.write_doc("shipping.md", SHIPPING);
    let out = env.run(&[
        "ingest",
        a.to_str().unwrap(),
        b.to_str().unwrap(),
        "--collection",
        "docs",
    ]);
    assert_ok(&out, "ingest");
    assert!(
        stdout(&out).contains("ingested 2 chunks from 2 files"),
        "{}",
        stdout(&out)
    );
}

#[test]
fn ingest_creates_collection_bound_to_embedder() {
    let env = Env::new();
    ingest_two_docs(&env);
    let out = env.run(&["collections", "list"]);
    assert_ok(&out, "collections list");
    let s = stdout(&out);
    assert!(
        s.contains("docs") && s.contains("128") && s.contains("f32") && s.contains("hash-128"),
        "{s}"
    );
}

#[test]
fn query_retrieves_relevant_chunk_and_records_run() {
    let env = Env::new();
    ingest_two_docs(&env);

    let out = env.run(&[
        "query",
        "what is the refund window?",
        "--collection",
        "docs",
        "-k",
        "1",
        "--json",
    ]);
    assert_ok(&out, "query");
    let row: serde_json::Value = serde_json::from_str(&stdout(&out)).expect("json run row");

    assert_eq!(row["kind"], "query");
    assert_eq!(row["codec"], "f32");
    assert_eq!(row["metric"], "cosine");
    assert_eq!(row["embed_model"], "hash-128");
    assert_eq!(row["chat_profile"], "mock-anthropic");
    assert_eq!(row["chat_model"], "claude-opus-5-5-served");
    assert_eq!(row["metadata"]["prompt_version"], "v1");
    assert_eq!(row["metadata"]["dimension"], 128);
    assert_eq!(row["metadata"]["answer"], "MOCK-ANTHROPIC: 1 msgs");

    let m = &row["metrics"];
    assert_eq!(m["k"], 1);
    assert_eq!(m["input_tokens"], 123);
    assert_eq!(m["output_tokens"], 7);
    let retrieved = m["retrieved"].as_array().expect("retrieved");
    assert_eq!(retrieved.len(), 1);
    assert!(
        retrieved[0]["source"].as_str().unwrap().ends_with("refunds.md"),
        "{retrieved:?}"
    );
    assert!(retrieved[0]["score"].as_f64().unwrap() > 0.0);

    // The run is in the log and retrievable by id prefix.
    let id = row["id"].as_str().unwrap();
    let list = env.run(&["runs", "list"]);
    assert_ok(&list, "runs list");
    assert!(stdout(&list).contains(&id[..8]));
    let show = env.run(&["runs", "show", &id[..8]]);
    assert_ok(&show, "runs show");
    let back: serde_json::Value = serde_json::from_str(&stdout(&show)).unwrap();
    assert_eq!(back["id"], id);
}

#[test]
fn anthropic_wire_format_is_correct() {
    let env = Env::new();
    ingest_two_docs(&env);
    assert_ok(
        &env.run(&["query", "refund?", "--collection", "docs", "-k", "2"]),
        "query",
    );

    let reqs = env.server.anthropic_requests();
    assert_eq!(reqs.len(), 1);
    let r = &reqs[0];
    assert_eq!(r.headers.get("x-api-key").map(String::as_str), Some("test-key-123"));
    assert_eq!(
        r.headers.get("anthropic-version").map(String::as_str),
        Some("2023-06-01")
    );
    assert_eq!(
        r.headers.get("anthropic-beta").map(String::as_str),
        Some("server-side-fallback-2026-07-01")
    );
    assert!(
        !r.headers.contains_key("anthropic-workspace-id"),
        "no ANTHROPIC_WORKSPACE_ID set, so no workspace header"
    );
    assert_eq!(r.body["model"], "claude-opus-5-5");
    assert_eq!(r.body["fallbacks"], "default");
    assert_eq!(r.body["output_config"]["effort"], "medium");
    assert_eq!(r.body["max_tokens"], 4096);
    assert!(
        r.body["system"]
            .as_str()
            .unwrap()
            .starts_with("You answer questions using only")
    );
    let user = r.body["messages"][0]["content"].as_str().unwrap();
    assert!(user.starts_with("Context passages:"), "{user}");
    assert!(
        user.contains("[1]") && user.contains("[2]"),
        "two passages expected: {user}"
    );
    assert!(user.ends_with("Question: refund?"), "{user}");
}

#[test]
fn anthropic_sends_the_workspace_header_when_the_variable_is_set() {
    let env = Env::new();
    ingest_two_docs(&env);
    let out = env
        .hvec()
        .args(["query", "refund?", "--collection", "docs", "-k", "1"])
        .env("ANTHROPIC_WORKSPACE_ID", "wrkspc_01ABC")
        .output()
        .expect("run hvec");
    assert_ok(&out, "query");
    let reqs = env.server.anthropic_requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(
        reqs[0].headers.get("anthropic-workspace-id").map(String::as_str),
        Some("wrkspc_01ABC")
    );
}

#[test]
fn openai_compatible_wire_format_is_correct() {
    let env = Env::new();
    ingest_two_docs(&env);
    let out = env.run(&[
        "query",
        "shipping time?",
        "--collection",
        "docs",
        "--chat",
        "mock-openai",
        "-k",
        "1",
        "--json",
    ]);
    assert_ok(&out, "query openai");
    let row: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(row["chat_model"], "fake-model");
    assert_eq!(row["metrics"]["input_tokens"], 45);
    assert!(
        row["metrics"]["retrieved"][0]["source"]
            .as_str()
            .unwrap()
            .ends_with("shipping.md")
    );

    let reqs = env.server.openai_requests();
    assert_eq!(reqs.len(), 1);
    let roles: Vec<&str> = reqs[0].body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, ["system", "user"]);
    assert!(
        !reqs[0].headers.contains_key("authorization"),
        "no api_key_env configured, so no bearer header"
    );
}

#[test]
fn refusal_is_reported_not_recorded() {
    let env = Env::new();
    ingest_two_docs(&env);
    let out = env.run(&["query", "PLEASE-REFUSE this", "--collection", "docs"]);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("declined"), "{}", stderr(&out));
    let list = env.run(&["runs", "list"]);
    assert!(stdout(&list).contains("no runs yet"), "{}", stdout(&list));
}

#[test]
fn chat_session_persists_and_resumes_with_history() {
    let env = Env::new();
    ingest_two_docs(&env);

    let out = env.run_with_stdin(
        &["-s", "s1", "-c", "docs", "-k", "1"],
        "first question\nsecond question\n/quit\n",
    );
    assert_ok(&out, "chat first run");
    let so = stdout(&out);
    assert!(
        so.contains("MOCK-ANTHROPIC: 1 msgs") && so.contains("MOCK-ANTHROPIC: 3 msgs"),
        "{so}"
    );

    let out = env.run_with_stdin(&["chat", "-s", "s1", "-c", "docs", "-k", "1"], "third\n");
    assert_ok(&out, "chat resume");
    assert!(stderr(&out).contains("s1 (4 messages)"), "{}", stderr(&out));
    assert!(stdout(&out).contains("MOCK-ANTHROPIC: 5 msgs"), "{}", stdout(&out));

    let show = env.run(&["sessions", "show", "s1"]);
    assert_ok(&show, "sessions show");
    assert_eq!(stdout(&show).matches("] user\n").count(), 3);
    assert_eq!(stdout(&show).matches("] assistant\n").count(), 3);

    // Every chat turn is a benchmark run too.
    let list = env.run(&["runs", "list"]);
    assert_eq!(count_runs(&stdout(&list), "chat"), 3, "{}", stdout(&list));
}

#[test]
fn shell_commands_switch_model_and_toggle_retrieval() {
    let env = Env::new();
    ingest_two_docs(&env);
    let script = "/use none\nplain hello\n/use docs\n/model mock-openai\nrefund?\n/status\n/quit\n";
    let out = env.run_with_stdin(&["-s", "s2"], script);
    assert_ok(&out, "shell script");
    let so = stdout(&out);
    let se = stderr(&out);
    assert!(
        so.contains("MOCK-ANTHROPIC: 1 msgs"),
        "plain chat went to default profile: {so}"
    );
    assert!(
        // system prompt + 2 turns of history + the new user turn
        so.contains("MOCK-OPENAI: 4 msgs"),
        "rag turn went to switched profile with history: {so}"
    );
    assert!(se.contains("not recorded"), "plain chat must not be recorded: {se}");
    assert!(se.contains("chat       mock-openai"), "{se}");

    let plain = env.server.anthropic_requests();
    assert_eq!(plain.len(), 1);
    assert!(plain[0].body["system"].as_str().unwrap().contains("concise assistant"));
    assert_eq!(count_runs(&stdout(&env.run(&["runs", "list"])), "chat"), 1);
}

#[test]
fn mixing_embedders_in_a_collection_is_refused() {
    let env = Env::new();
    ingest_two_docs(&env);
    // Add a second hash profile with a different dimension and try to ingest into the same collection.
    let cfg = std::fs::read_to_string(&env.config_path).unwrap()
        + "\n[embed.hash2]\nprovider = \"hash\"\nmodel = \"hash-64\"\ndimension = 64\n";
    std::fs::write(&env.config_path, cfg).unwrap();
    let c = env.write_doc("c.md", "more text here");
    let out = env.run(&[
        "ingest",
        c.to_str().unwrap(),
        "--collection",
        "docs",
        "--embedder",
        "hash2",
    ]);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("refusing to mix"), "{}", stderr(&out));
}

#[test]
fn bench_recall_measures_codecs_against_f32_and_records_runs() {
    let env = Env::new();
    // A few more documents so top-k is meaningful.
    for i in 0..6 {
        env.write_doc(
            &format!("extra{i}.md"),
            &format!("Topic {i}: notes about subject number {i} and its details, item {i}."),
        );
    }
    let dir = env.dir.path().to_str().unwrap().to_owned();
    env.write_doc("refunds.md", REFUNDS);
    env.write_doc("shipping.md", SHIPPING);
    assert_ok(&env.run(&["ingest", &dir, "--collection", "docs"]), "ingest dir");

    let out = env.run(&[
        "bench",
        "recall",
        "--collection",
        "docs",
        "--codecs",
        "int8,binary,binary-centred",
        "-k",
        "3",
        "--sample",
        "4",
        "--json",
    ]);
    assert_ok(&out, "bench recall");
    let reports: Vec<serde_json::Value> = serde_json::from_str(&stdout(&out)).expect("json reports");
    let names: Vec<&str> = reports.iter().map(|r| r["codec"].as_str().unwrap()).collect();
    assert_eq!(names, ["f32", "int8", "binary", "binary-centred"]);
    assert_eq!(reports[0]["recall_at_k"], 1.0);
    assert_eq!(reports[0]["mean_abs_score_error"], 0.0);
    assert_eq!(reports[0]["queries"], 4);
    assert_eq!(reports[0]["vectors"], 8);
    assert!(
        reports[1]["recall_at_k"].as_f64().unwrap() >= 0.5,
        "int8: {}",
        reports[1]
    );
    assert_eq!(reports[1]["bytes_per_vector"], 136);
    assert_eq!(reports[2]["bytes_per_vector"], 16);
    assert_eq!(reports[2]["compression_ratio"], 32.0);
    // The trained codec is fitted on the collection and costs no extra bytes per vector.
    assert_eq!(reports[3]["bytes_per_vector"], 16);
    assert_eq!(reports[3]["compression_ratio"], 32.0);
    assert!(reports[3]["recall_at_k"].as_f64().unwrap() > 0.0);

    let list = env.run(&["runs", "list"]);
    assert_eq!(count_runs(&stdout(&list), "recall"), 4, "{}", stdout(&list));

    // A query file is embedded with the collection's embedder.
    let qf = env.write_doc("queries.txt", "refund window\nshipping time\n");
    let out = env.run(&[
        "bench",
        "recall",
        "--collection",
        "docs",
        "--queries",
        qf.to_str().unwrap(),
        "--no-record",
        "--json",
    ]);
    assert_ok(&out, "bench recall with query file");
    let reports: Vec<serde_json::Value> = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(reports[0]["queries"], 2);
    assert_eq!(
        count_runs(&stdout(&env.run(&["runs", "list"])), "recall"),
        4,
        "--no-record must not add runs"
    );
}

#[test]
fn bench_recall_refuses_non_f32_collection() {
    let env = Env::new();
    let a = env.write_doc("a.md", REFUNDS);
    assert_ok(
        &env.run(&["ingest", a.to_str().unwrap(), "--collection", "d8", "--codec", "int8"]),
        "ingest int8",
    );
    let out = env.run(&["bench", "recall", "--collection", "d8"]);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("needs an f32 collection"), "{}", stderr(&out));
}

#[test]
fn query_against_int8_and_binary_collections_records_the_codec() {
    let env = Env::new();
    let a = env.write_doc("refunds.md", REFUNDS);
    let b = env.write_doc("shipping.md", SHIPPING);
    for codec in ["int8", "binary"] {
        let col = format!("docs-{codec}");
        assert_ok(
            &env.run(&[
                "ingest",
                a.to_str().unwrap(),
                b.to_str().unwrap(),
                "--collection",
                &col,
                "--codec",
                codec,
            ]),
            "ingest",
        );
        let out = env.run(&[
            "query",
            "what is the refund window?",
            "--collection",
            &col,
            "-k",
            "1",
            "--json",
        ]);
        assert_ok(&out, "query");
        let row: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
        assert_eq!(row["codec"], codec);
        assert!(
            row["metrics"]["retrieved"][0]["source"]
                .as_str()
                .unwrap()
                .ends_with("refunds.md"),
            "{codec}: {row}"
        );
    }
    let list = stdout(&env.run(&["collections", "list"]));
    assert!(list.contains("int8") && list.contains("binary"), "{list}");
}

#[test]
fn binary_centred_collection_is_fitted_once_and_reused_on_append() {
    let env = Env::new();
    let a = env.write_doc("refunds.md", REFUNDS);
    let b = env.write_doc("shipping.md", SHIPPING);
    let c = env.write_doc(
        "warranty.md",
        "Warranty: every device is covered against manufacturing defects for two years from purchase.",
    );
    // The first ingest fits the mean on everything it sees.
    let out = env.run(&[
        "ingest",
        a.to_str().unwrap(),
        b.to_str().unwrap(),
        "--collection",
        "centred",
        "--codec",
        "binary-centred",
    ]);
    assert_ok(&out, "ingest fitted");
    assert!(stdout(&out).contains("codec binary-centred"), "{}", stdout(&out));
    assert!(stderr(&out).contains("fitted binary-centred on"), "{}", stderr(&out));
    let list = stdout(&env.run(&["collections", "list"]));
    assert!(list.contains("binary-centred"), "{list}");

    // Appending reuses the stored parameters instead of refitting, so the
    // vectors already stored stay comparable with the new ones.
    let out = env.run(&[
        "ingest",
        c.to_str().unwrap(),
        "--collection",
        "centred",
        "--codec",
        "binary-centred",
    ]);
    assert_ok(&out, "ingest append");
    assert!(!stderr(&out).contains("fitted binary-centred"), "{}", stderr(&out));
    assert!(stdout(&out).contains("3 chunks total"), "{}", stdout(&out));

    for (question, source) in [
        ("what is the refund window?", "refunds.md"),
        ("how long does shipping take?", "shipping.md"),
        ("how long is the warranty?", "warranty.md"),
    ] {
        let out = env.run(&["query", question, "--collection", "centred", "-k", "1", "--json"]);
        assert_ok(&out, "query");
        let row: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
        assert_eq!(row["codec"], "binary-centred");
        assert!(
            row["metrics"]["retrieved"][0]["source"]
                .as_str()
                .unwrap()
                .ends_with(source),
            "{question}: {row}"
        );
    }

    // A different codec into the same collection is refused.
    let out = env.run(&[
        "ingest",
        a.to_str().unwrap(),
        "--collection",
        "centred",
        "--codec",
        "binary",
    ]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("stores binary-centred vectors"),
        "{}",
        stderr(&out)
    );

    // bench recall needs f32 ground truth, so a fitted collection is refused too.
    let out = env.run(&["bench", "recall", "--collection", "centred"]);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("needs an f32 collection"), "{}", stderr(&out));
}

#[test]
fn bench_run_scores_answers_and_report_aggregates_cells() {
    let env = Env::new();
    let a = env.write_doc("refunds.md", REFUNDS);
    let b = env.write_doc("shipping.md", SHIPPING);
    for (col, codec) in [("qa-f32", "f32"), ("qa-bin", "binary")] {
        assert_ok(
            &env.run(&[
                "ingest",
                a.to_str().unwrap(),
                b.to_str().unwrap(),
                "--collection",
                col,
                "--codec",
                codec,
            ]),
            "ingest",
        );
    }
    // The mock answers "<x>" for "say exactly <x>", so q1 is correct, q2 is wrong, q3 has no gold.
    let qs = env.write_doc(
        "refund-qa.jsonl",
        concat!(
            "# refund questions\n",
            "{\"id\":\"q1\",\"question\":\"refund window? say exactly Thirty days.\",\"answers\":[\"30 days\",\"thirty days\"],\"source\":\"refunds.md\"}\n",
            "{\"id\":\"q2\",\"question\":\"shipping time? say exactly next week\",\"answers\":[\"three to five business days\"],\"source\":\"shipping.md\"}\n",
            "{\"id\":\"q3\",\"question\":\"anything? say exactly whatever\"}\n",
        ),
    );
    let out = env.run(&[
        "bench",
        "run",
        "--questions",
        qs.to_str().unwrap(),
        "--collections",
        "qa-f32,qa-bin",
        "--chat",
        "mock-anthropic,mock-openai",
        "-k",
        "1",
        "--label",
        "exp-test",
    ]);
    assert_ok(&out, "bench run");
    let se = stderr(&out);
    assert!(
        se.contains("3 questions × 2 collections × 2 chat profiles = 12 runs"),
        "{se}"
    );
    assert!(se.contains("12 runs recorded"), "{se}");
    let batch = se
        .lines()
        .find_map(|l| l.strip_prefix("batch "))
        .and_then(|l| l.split(':').next())
        .expect("batch id")
        .to_owned();

    // 12 bench rows; the summary printed by `bench run` has 4 cells.
    assert_eq!(
        count_runs(&stdout(&env.run(&["runs", "list", "-n", "50"])), "bench"),
        12
    );
    let cells_text = stdout(&out);
    assert_eq!(
        cells_text
            .lines()
            .skip(1)
            .filter(|l| l.starts_with("refund-qa"))
            .count(),
        4,
        "{cells_text}"
    );

    // Report as JSON: every cell saw 3 questions, 2 with gold; exact 1/2 (q1), contains 1/2,
    // source hit 1/2 (q1 yes, q2 no; q3 unhinted).
    let out = env.run(&["report", "--batch", &batch, "--json"]);
    assert_ok(&out, "report");
    let cells: Vec<serde_json::Value> = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(cells.len(), 4);
    for c in &cells {
        assert_eq!(c["n"], 3, "{c}");
        assert_eq!(c["scored"], 2, "{c}");
        assert_eq!(c["errors"], 0);
        assert_eq!(c["exact"], 0.5, "{c}");
        assert_eq!(c["contains"], 0.5, "{c}");
        assert_eq!(c["key"]["question_set"], "refund-qa");
    }
    let f32_cells: Vec<&serde_json::Value> = cells.iter().filter(|c| c["key"]["codec"] == "f32").collect();
    assert_eq!(f32_cells.len(), 2);
    assert_eq!(
        f32_cells[0]["source_hit"], 1.0,
        "f32 retrieval finds both hinted sources: {}",
        f32_cells[0]
    );
    let models: Vec<&str> = cells.iter().map(|c| c["key"]["chat_model"].as_str().unwrap()).collect();
    assert!(
        models.contains(&"claude-opus-5-5") && models.contains(&"fake-model"),
        "cells group by configured model: {models:?}"
    );
    let opus = cells
        .iter()
        .find(|c| c["key"]["chat_model"] == "claude-opus-5-5")
        .unwrap();
    assert_eq!(
        opus["served_other"], 3,
        "the mock reports a '-served' suffix, so every run counts as rerouted"
    );

    // Filters.
    let out = env.run(&["report", "--batch", "nope"]);
    assert!(stdout(&out).contains("no bench runs match"));
    let out = env.run(&["report", "--set", "refund-qa"]);
    assert_eq!(
        stdout(&out).lines().filter(|l| l.starts_with("refund-qa")).count(),
        4,
        "{}",
        stdout(&out)
    );
    assert!(
        stdout(&out).contains("6 run(s) were served by a different model"),
        "{}",
        stdout(&out)
    );

    // A run row carries the question, gold answers, answer and scores.
    let one = env.run(&["runs", "list", "-n", "1"]);
    let id = stdout(&one)
        .lines()
        .nth(1)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .to_owned();
    let row: serde_json::Value = serde_json::from_str(&stdout(&env.run(&["runs", "show", &id]))).unwrap();
    assert_eq!(row["kind"], "bench");
    assert_eq!(row["metadata"]["label"], "exp-test");
    assert_eq!(row["metadata"]["batch"], batch);
    assert!(row["metrics"]["exact"].is_boolean() && row["metrics"]["contains"].is_boolean());
}

#[test]
fn bench_run_records_model_errors_and_continues() {
    let env = Env::new();
    let a = env.write_doc("refunds.md", REFUNDS);
    assert_ok(
        &env.run(&["ingest", a.to_str().unwrap(), "--collection", "qa"]),
        "ingest",
    );
    let qs = env.write_doc("qs.jsonl", "{\"id\":\"bad\",\"question\":\"PLEASE-REFUSE this\",\"answers\":[\"x\"]}\n{\"id\":\"good\",\"question\":\"say exactly x\",\"answers\":[\"x\"]}\n");
    let out = env.run(&[
        "bench",
        "run",
        "--questions",
        qs.to_str().unwrap(),
        "--collections",
        "qa",
    ]);
    assert_ok(&out, "bench run with a refusal");
    assert!(stderr(&out).contains("1 errors"), "{}", stderr(&out));
    let cells: Vec<serde_json::Value> = serde_json::from_str(&stdout(&env.run(&["report", "--json"]))).unwrap();
    assert_eq!(cells[0]["n"], 2);
    assert_eq!(cells[0]["errors"], 1);
    assert_eq!(cells[0]["exact"], 1.0, "the good run is the only one scored");

    let out = env.run(&[
        "bench",
        "run",
        "--questions",
        qs.to_str().unwrap(),
        "--collections",
        "qa",
        "--fail-fast",
    ]);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("--fail-fast"));
}

#[test]
fn beir_import_feeds_labelled_recall_and_bench_run() {
    let env = Env::new();
    let beir = env.dir.path().join("beir");
    std::fs::create_dir_all(beir.join("qrels")).unwrap();
    std::fs::write(
        beir.join("corpus.jsonl"),
        format!(
            "{}\n{}\n{}\n",
            serde_json::json!({"_id": "100", "title": "Refunds", "text": REFUNDS}),
            serde_json::json!({"_id": "200", "title": "Shipping", "text": SHIPPING}),
            serde_json::json!({"_id": "300", "title": "Other", "text": "Unrelated notes about office plants and watering schedules."}),
        ),
    )
    .unwrap();
    std::fs::write(
        beir.join("queries.jsonl"),
        concat!(
            "{\"_id\":\"q1\",\"text\":\"refund window thirty days\"}\n",
            "{\"_id\":\"q2\",\"text\":\"shipping business days\"}\n",
            "{\"_id\":\"q9\",\"text\":\"never judged\"}\n"
        ),
    )
    .unwrap();
    std::fs::write(
        beir.join("qrels/test.tsv"),
        "query-id\tcorpus-id\tscore\nq1\t100\t1\nq2\t200\t1\nq2\t300\t0\n",
    )
    .unwrap();

    let qs = env.dir.path().join("qs/beir-test.jsonl");
    let corpus = env.dir.path().join("corpus");
    let out = env.run(&[
        "questions",
        "import-beir",
        beir.to_str().unwrap(),
        "--out",
        qs.to_str().unwrap(),
        "--corpus-out",
        corpus.to_str().unwrap(),
    ]);
    assert_ok(&out, "import-beir");
    assert!(stdout(&out).contains("2 questions"), "{}", stdout(&out));
    assert!(
        stdout(&out).contains("2 with relevance judgments, 2 judgments"),
        "{}",
        stdout(&out)
    );
    assert!(corpus.join("100.txt").exists() && corpus.join("300.txt").exists());
    let text = std::fs::read_to_string(&qs).unwrap();
    assert!(text.starts_with("# Imported from BEIR"), "{text}");
    assert!(text.contains("\"relevant\":[\"100\"]"), "{text}");

    let out = env.run(&["questions", "check", qs.to_str().unwrap()]);
    assert_ok(&out, "questions check");
    assert!(stdout(&out).contains("0 with gold answers"), "{}", stdout(&out));

    assert_ok(
        &env.run(&[
            "ingest",
            corpus.to_str().unwrap(),
            "--collection",
            "beir",
            "--ext",
            "txt",
        ]),
        "ingest corpus",
    );

    // Labelled recall: the hash embedder puts the right document first for both queries.
    let out = env.run(&[
        "bench",
        "recall",
        "--collection",
        "beir",
        "--questions",
        qs.to_str().unwrap(),
        "--codecs",
        "int8",
        "-k",
        "1",
        "--json",
    ]);
    assert_ok(&out, "bench recall --questions");
    let reports: Vec<serde_json::Value> = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(reports[0]["codec"], "f32");
    assert_eq!(reports[0]["labelled_queries"], 2);
    assert_eq!(reports[0]["ndcg_at_k"], 1.0);
    assert_eq!(reports[0]["doc_recall_at_k"], 1.0);
    assert!(reports[1]["ndcg_at_k"].as_f64().unwrap() <= 1.0);
    let table = env.run(&[
        "bench",
        "recall",
        "--collection",
        "beir",
        "--questions",
        qs.to_str().unwrap(),
        "--no-record",
    ]);
    assert_ok(&table, "bench recall table");
    assert!(stdout(&table).contains("ndcg@k"), "{}", stdout(&table));

    // A bench run records the judgment metrics per question and the report averages them.
    let out = env.run(&[
        "bench",
        "run",
        "--questions",
        qs.to_str().unwrap(),
        "--collections",
        "beir",
        "-k",
        "1",
    ]);
    assert_ok(&out, "bench run");
    let batch = stderr(&out)
        .lines()
        .find_map(|l| {
            l.strip_prefix("batch ")
                .map(|l| l.split(':').next().unwrap().to_owned())
        })
        .unwrap();
    let out = env.run(&["report", "--batch", &batch, "--json"]);
    assert_ok(&out, "report");
    let cells: Vec<serde_json::Value> = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(cells.len(), 1);
    assert_eq!(cells[0]["source_hit"], 1.0);
    assert_eq!(cells[0]["ndcg"], 1.0);
    assert_eq!(cells[0]["doc_recall"], 1.0);
    let show = env.run(&["runs", "list", "-n", "1"]);
    assert_ok(&show, "runs list");
}

#[test]
fn judge_grades_a_batch_and_reports_agreement() {
    let env = Env::new();
    let a = env.write_doc("refunds.md", REFUNDS);
    let b = env.write_doc("shipping.md", SHIPPING);
    assert_ok(
        &env.run(&[
            "ingest",
            a.to_str().unwrap(),
            b.to_str().unwrap(),
            "--collection",
            "docs",
        ]),
        "ingest",
    );
    // q1: contains right, judge right. q2: contains wrong (answer "next week"), judge says correct
    // (a paraphrase the rule missed). q3: no gold, judged unfaithful. q4: contains right, judge wrong.
    let qs = env.write_doc(
        "qa.jsonl",
        concat!(
            "{\"id\":\"q1\",\"question\":\"refund window? say exactly Thirty days.\",\"answers\":[\"30 days\",\"thirty days\"]}\n",
            "{\"id\":\"q2\",\"question\":\"shipping time? say exactly next week\",\"answers\":[\"three to five business days\"]}\n",
            "{\"id\":\"q3\",\"question\":\"anything MOCK-UNFAITHFUL? say exactly whatever\"}\n",
            "{\"id\":\"q4\",\"question\":\"refund method MOCK-WRONG? say exactly original payment method\",\"answers\":[\"original payment method\"]}\n",
        ),
    );
    let out = env.run(&[
        "bench",
        "run",
        "--questions",
        qs.to_str().unwrap(),
        "--collections",
        "docs",
        "-k",
        "2",
    ]);
    assert_ok(&out, "bench run");
    let batch = stderr(&out)
        .lines()
        .find_map(|l| {
            l.strip_prefix("batch ")
                .map(|l| l.split(':').next().unwrap().to_owned())
        })
        .unwrap();

    let out = env.run(&["judge", "run", "--batch", &batch, "--judge", "mock-openai"]);
    assert_ok(&out, "judge run");
    let se = stderr(&out);
    assert!(se.contains("judging 4 runs"), "{se}");
    assert!(se.contains("4 verdicts recorded"), "{se}");
    assert!(se.contains("(contains said false)"), "{se}");
    let so = stdout(&out);
    assert!(so.contains("3 judged runs with gold answers"), "{so}");
    assert!(so.contains("judge correct but contains wrong: 1"), "{so}");
    assert!(so.contains("contains right but judge wrong: 1"), "{so}");

    // The judge saw the passages, the gold answers and the answer, through the OpenAI route.
    let reqs = env.server.openai_requests();
    assert_eq!(reqs.len(), 4);
    let user = reqs[0].body["messages"][1]["content"].as_str().unwrap();
    assert!(user.contains("Retrieved passages:\n[1]"), "{user}");
    assert!(user.contains("Gold answers: \"30 days\", \"thirty days\""), "{user}");
    assert!(user.contains("System answer: Thirty days."), "{user}");
    assert_eq!(reqs[0].body["max_tokens"], 300);

    // Judge rows carry the bench run id and show up in the report.
    assert_eq!(count_runs(&stdout(&env.run(&["runs", "list", "-n", "50"])), "judge"), 4);
    let out = env.run(&["report", "--batch", &batch, "--json"]);
    assert_ok(&out, "report");
    let cells: Vec<serde_json::Value> = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(cells.len(), 1);
    assert_eq!(cells[0]["n"], 4);
    assert_eq!(cells[0]["scored"], 3);
    assert_eq!(cells[0]["judged"], 4);
    assert!((cells[0]["judge_correct"].as_f64().unwrap() - 2.0 / 3.0).abs() < 1e-9);
    assert_eq!(cells[0]["judge_faithful"], 0.75);
    assert!((cells[0]["contains"].as_f64().unwrap() - 2.0 / 3.0).abs() < 1e-9);
    let table = env.run(&["report", "--batch", &batch]);
    assert!(stdout(&table).contains("judged faithf"), "{}", stdout(&table));

    // Already-judged runs are skipped unless --rejudge.
    let again = env.run(&["judge", "run", "--batch", &batch, "--judge", "mock-openai"]);
    assert!(!again.status.success());
    assert!(stderr(&again).contains("no unjudged bench runs"), "{}", stderr(&again));
    let out = env.run(&[
        "judge",
        "run",
        "--batch",
        &batch,
        "--judge",
        "mock-openai",
        "--rejudge",
        "--limit",
        "1",
    ]);
    assert_ok(&out, "rejudge");
    assert!(stderr(&out).contains("judging 1 runs"), "{}", stderr(&out));

    let out = env.run(&["judge", "agreement", "--batch", &batch, "--json"]);
    assert_ok(&out, "agreement");
    let a: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(a["n"], 3);
    assert_eq!(a["judge_only"], 1);
    assert_eq!(a["contains_only"], 1);
}

#[test]
fn pq_and_truncation_codecs_ingest_query_and_bench() {
    let env = Env::new();
    for i in 0..12 {
        env.write_doc(
            &format!("note{i}.md"),
            &format!("Note {i} about topic number {i}: details, remarks and item {i} for subject {i}."),
        );
    }
    let dir = env.dir.path().to_str().unwrap().to_owned();
    env.write_doc("refunds.md", REFUNDS);
    assert_ok(&env.run(&["ingest", &dir, "--collection", "f32"]), "ingest f32");
    // Trained pq and composed truncation codecs round-trip through a collection.
    // The hash embedder spreads words over 128 buckets, so the query carries several words to
    // survive truncation to a prefix.
    for (col, codec) in [("pq", "pq16"), ("mrl", "mrl64+int8"), ("mrlpq", "mrl96+pq8")] {
        let out = env.run(&["ingest", &dir, "--collection", col, "--codec", codec]);
        assert_ok(&out, codec);
        let out = env.run(&[
            "query",
            "refund window thirty days original payment method?",
            "--collection",
            col,
            "-k",
            "1",
            "--json",
        ]);
        assert_ok(&out, "query");
        let row: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
        assert_eq!(row["codec"], codec);
        assert!(
            row["metrics"]["retrieved"][0]["source"]
                .as_str()
                .unwrap()
                .ends_with("refunds.md"),
            "{codec}: {row}"
        );
    }
    let list = stdout(&env.run(&["collections", "list"]));
    assert!(
        list.contains("pq16") && list.contains("mrl64+int8") && list.contains("mrl96+pq8"),
        "{list}"
    );

    let out = env.run(&[
        "bench",
        "recall",
        "--collection",
        "f32",
        "--codecs",
        "pq16,pq,mrl64,mrl64+binary",
        "-k",
        "3",
        "--sample",
        "5",
        "--json",
        "--no-record",
    ]);
    assert_ok(&out, "bench recall");
    let reports: Vec<serde_json::Value> = serde_json::from_str(&stdout(&out)).unwrap();
    let names: Vec<&str> = reports.iter().map(|r| r["codec"].as_str().unwrap()).collect();
    assert_eq!(names, ["f32", "pq16", "pq16", "mrl64", "mrl64+binary"]);
    assert_eq!(reports[1]["bytes_per_vector"], 16);
    assert_eq!(reports[1]["compression_ratio"], 32.0);
    assert_eq!(reports[3]["bytes_per_vector"], 256);
    assert_eq!(reports[4]["bytes_per_vector"], 8);
    assert!(reports[1]["recall_at_k"].as_f64().unwrap() > 0.0);

    let bad = env.run(&["ingest", &dir, "--collection", "bad", "--codec", "pq7"]);
    assert!(!bad.status.success());
    assert!(stderr(&bad).contains("not a positive multiple"), "{}", stderr(&bad));
}

#[test]
fn embedding_prefixes_apply_to_documents_and_queries() {
    let env = Env::new();
    let mut cfg = std::fs::read_to_string(&env.config_path).unwrap();
    cfg.push_str("\n[embed.prefixed]\nprovider = \"hash\"\nmodel = \"hash-128\"\ndimension = 128\nquery_prefix = \"search_query: \"\ndocument_prefix = \"search_document: \"\n");
    std::fs::write(&env.config_path, cfg).unwrap();
    let a = env.write_doc("refunds.md", REFUNDS);
    assert_ok(
        &env.run(&[
            "ingest",
            a.to_str().unwrap(),
            "--collection",
            "p",
            "--embedder",
            "prefixed",
        ]),
        "ingest prefixed",
    );
    assert_ok(
        &env.run(&["ingest", a.to_str().unwrap(), "--collection", "plain"]),
        "ingest plain",
    );
    // Same model, different stored vectors: the document prefix changed the hash input.
    let out = env.run(&["query", "refund?", "--collection", "p", "-k", "1", "--json"]);
    assert_ok(&out, "query prefixed");
    let p: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    let out = env.run(&["query", "refund?", "--collection", "plain", "-k", "1", "--json"]);
    assert_ok(&out, "query plain");
    let q: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_ne!(
        p["metrics"]["retrieved"][0]["score"],
        q["metrics"]["retrieved"][0]["score"]
    );
}

#[test]
fn payload_stage_shrinks_the_prompt_and_is_recorded() {
    let env = Env::new();
    ingest_two_docs(&env);

    // Truncation keeps the first words of each passage; the model sees the short version.
    let out = env.run(&[
        "query",
        "refund?",
        "--collection",
        "docs",
        "-k",
        "2",
        "--payload",
        "truncate:4",
        "--json",
    ]);
    assert_ok(&out, "query truncate");
    let row: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(row["metadata"]["payload"], "truncate:4");
    let m = &row["metrics"];
    assert_eq!(m["context_words_after"], 8);
    assert!(m["context_words_before"].as_u64().unwrap() > 8, "{m}");
    assert!(m["context_chars_after"].as_u64().unwrap() < m["context_chars_before"].as_u64().unwrap());
    let sent = env.server.anthropic_requests().pop().unwrap();
    let user = sent.body["messages"][0]["content"].as_str().unwrap();
    assert!(
        user.contains("[1] (source: ") && user.contains("Refund policy. Customers may\n"),
        "{user}"
    );
    assert!(!user.contains("original payment method"), "{user}");

    // An external compressor over HTTP; the mock keeps three words and marks the cut.
    let url = format!("http:{}/compress", env.server.base_url);
    let out = env.run(&[
        "query",
        "shipping?",
        "--collection",
        "docs",
        "-k",
        "1",
        "--payload",
        &url,
        "--json",
    ]);
    assert_ok(&out, "query http payload");
    let row: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(row["metadata"]["payload"], url);
    assert_eq!(row["metrics"]["context_words_after"], 4);
    let compress = env
        .server
        .requests()
        .into_iter()
        .find(|r| r.path.ends_with("/compress"))
        .unwrap();
    assert_eq!(compress.body["question"], "shipping?");
    assert_eq!(compress.body["passages"].as_array().unwrap().len(), 1);
    let user = env.server.anthropic_requests().pop().unwrap().body["messages"][0]["content"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(user.contains("Shipping policy. Orders …"), "{user}");

    // A bench run records the stage on every row and the report keys cells by it.
    let qs = env.write_doc(
        "p.jsonl",
        "{\"id\":\"q1\",\"question\":\"refund window? say exactly thirty days\",\"answers\":[\"thirty days\"]}\n",
    );
    for p in ["none", "truncate:5"] {
        assert_ok(
            &env.run(&[
                "bench",
                "run",
                "--questions",
                qs.to_str().unwrap(),
                "--collections",
                "docs",
                "--payload",
                p,
            ]),
            "bench run",
        );
    }
    let out = env.run(&["report", "--json"]);
    assert_ok(&out, "report");
    let cells: Vec<serde_json::Value> = serde_json::from_str(&stdout(&out)).unwrap();
    let payloads: Vec<&str> = cells.iter().map(|c| c["key"]["payload"].as_str().unwrap()).collect();
    assert_eq!(payloads, ["none", "truncate:5"]);
    assert!(stdout(&env.run(&["report"])).contains("truncate:5"));

    let bad = env.run(&["query", "x", "--collection", "docs", "--payload", "zip"]);
    assert!(!bad.status.success());
    assert!(stderr(&bad).contains("unknown payload stage"), "{}", stderr(&bad));
}

#[test]
fn memory_script_replays_per_codec_and_accounts_bytes() {
    let env = Env::new();
    let script = env.write_doc(
        "mem.jsonl",
        concat!(
            "# memory smoke\n",
            "{\"id\":\"w1\",\"write\":\"The deploy to eu-west failed with exit code 137.\",\"source\":\"tool:deploy\"}\n",
            "{\"id\":\"w2\",\"write\":\"The on-call engineer for payments is Priya.\",\"source\":\"tool:search\"}\n",
            "{\"id\":\"q1\",\"ask\":\"deploy exit code? say exactly 137\",\"answers\":[\"137\"],\"source\":\"tool:deploy\"}\n",
            "{\"id\":\"w3\",\"write\":\"The rollback succeeded.\",\"source\":\"tool:deploy\"}\n",
            "{\"id\":\"q2\",\"ask\":\"who is on call for payments? say exactly nobody\",\"answers\":[\"Priya\"],\"source\":\"tool:search\"}\n",
            "{\"id\":\"q3\",\"ask\":\"anything else?\"}\n",
        ),
    );
    let out = env.run(&[
        "bench",
        "memory",
        "--script",
        script.to_str().unwrap(),
        "--codecs",
        "f32,binary,binary-centred",
        "-k",
        "1",
        "--json",
    ]);
    assert_ok(&out, "bench memory");
    let se = stderr(&out);
    assert!(se.contains("6 steps (3 writes, 3 asks) × 3 codecs"), "{se}");
    let summaries: Vec<serde_json::Value> = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(summaries.len(), 3);
    let f32 = &summaries[0];
    assert_eq!(f32["codec"], "f32");
    assert_eq!(f32["writes"], 3);
    assert_eq!(f32["asks"], 3);
    assert_eq!(f32["total_chunks"], 3);
    assert_eq!(f32["total_bytes"], 3 * 128 * 4);
    assert_eq!(f32["scored"], 2);
    assert_eq!(f32["contains"], 0.5, "{f32}");
    assert_eq!(f32["source_hit"], 1.0, "retrieval finds the right memory: {f32}");
    let bin = &summaries[1];
    assert_eq!(bin["total_bytes"], 3 * 16);
    let centred = &summaries[2];
    assert_eq!(centred["codec"], "binary-centred");
    assert_eq!(centred["total_bytes"], 3 * 16);

    // Step rows are in the log, with cumulative bytes rising over the writes; memory
    // collections are deleted at the end.
    let list = env.run(&["runs", "list", "-n", "50"]);
    assert_eq!(count_runs(&stdout(&list), "memory"), 18, "{}", stdout(&list));
    let cols = stdout(&env.run(&["collections", "list"]));
    assert!(!cols.contains("memory-"), "{cols}");
    let out = env.run(&[
        "bench",
        "memory",
        "--script",
        script.to_str().unwrap(),
        "--codecs",
        "int8",
        "--keep",
        "--no-record",
    ]);
    assert_ok(&out, "bench memory --keep");
    assert!(stdout(&out).contains("int8"), "{}", stdout(&out));
    let cols = stdout(&env.run(&["collections", "list"]));
    assert!(cols.contains("memory-") && cols.contains("int8"), "{cols}");
    assert_eq!(
        count_runs(&stdout(&env.run(&["runs", "list", "-n", "50"])), "memory"),
        18
    );
}

#[test]
fn bench_scan_times_paths_and_codecs_and_keeps_f32_exact() {
    let env = Env::new();
    for i in 0..6 {
        env.write_doc(
            &format!("extra{i}.md"),
            &format!("Topic {i}: notes about subject number {i} and its details, item {i}."),
        );
    }
    env.write_doc("refunds.md", REFUNDS);
    env.write_doc("shipping.md", SHIPPING);
    let dir = env.dir.path().to_str().unwrap().to_owned();
    assert_ok(&env.run(&["ingest", &dir, "--collection", "docs"]), "ingest dir");

    let out = env.run(&[
        "bench",
        "scan",
        "--collection",
        "docs",
        "--codecs",
        "f32,binary,binary-hamming",
        "--threads",
        "1,2",
        "-k",
        "3",
        "--sample",
        "4",
        "--repeat",
        "1",
        "--bandwidth-mib",
        "8",
        "--json",
    ]);
    assert_ok(&out, "bench scan");
    let r: serde_json::Value = serde_json::from_str(&stdout(&out)).expect("json report");
    assert_eq!(r["vectors"], 8);
    assert_eq!(r["queries"], 4);
    let paths: Vec<&str> = r["paths"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["path"].as_str().unwrap())
        .collect();
    assert_eq!(paths.len(), 4, "{paths:?}");
    assert_eq!(r["loads"].as_array().unwrap().len(), 2);
    let codecs = r["codecs"].as_array().unwrap();
    assert_eq!(codecs.len(), 6, "three codecs at two thread counts");
    for c in codecs.iter().filter(|c| c["codec"] == "f32") {
        assert_eq!(c["recall_at_k"], 1.0, "{c}");
    }
    assert!(codecs.iter().all(|c| c["ms_per_query"].as_f64().unwrap() >= 0.0));
    assert_eq!(r["bandwidth"].as_array().unwrap().len(), 2);
}

#[test]
fn whole_files_stores_one_chunk_per_file() {
    let env = Env::new();
    // 450 words: three overlapping word windows by default, one chunk with --whole-files.
    let long = (0..150)
        .map(|i| format!("- field{i}: value{i}"))
        .collect::<Vec<_>>()
        .join("\n");
    let path = env.write_doc("record.md", &long);
    let path = path.to_str().unwrap();

    let out = env.run(&["ingest", path, "--collection", "windows"]);
    assert_ok(&out, "ingest windows");
    assert!(
        stdout(&out).contains("ingested 3 chunks from 1 files"),
        "{}",
        stdout(&out)
    );

    let out = env.run(&["ingest", path, "--collection", "whole", "--whole-files"]);
    assert_ok(&out, "ingest whole");
    assert!(
        stdout(&out).contains("ingested 1 chunks from 1 files"),
        "{}",
        stdout(&out)
    );

    let out = env.run(&[
        "ingest",
        path,
        "--collection",
        "both",
        "--whole-files",
        "--chunk-words",
        "50",
    ]);
    assert!(
        !out.status.success(),
        "--whole-files with --chunk-words should be refused"
    );
}

/// A small two-meeting feed: each line is one utterance.
fn stream_feed() -> String {
    let lines = [
        ("m1", "We should ship the blue remote with rubber buttons."),
        ("m1", "The battery lasts about two years on the standard cells."),
        ("m1", "Marketing wants a kinetic charger as an option."),
        ("m1", "Let us cap the price at twelve euros fifty."),
        ("m2", "The refund window is thirty days from purchase."),
        ("m2", "Shipping takes three to five business days."),
        ("m2", "Express shipping is available at checkout."),
        ("m2", "Refunds go back to the original payment method."),
    ];
    let mut out = String::from("# feed\n");
    for (i, (stream, text)) in lines.iter().enumerate() {
        out.push_str(&format!(
            "{{\"t\": {}, \"id\": \"e{i}\", \"stream\": \"{stream}\", \"text\": \"{text}\"}}\n",
            i * 3
        ));
    }
    // A partial hypothesis is never indexed.
    out.push_str("{\"t\": 30, \"id\": \"p\", \"stream\": \"m2\", \"text\": \"refunds go\", \"final\": false}\n");
    out
}

#[test]
fn stream_times_every_codec_and_answers_from_the_stream() {
    let env = Env::new();
    let feed = env.write_doc("feed.jsonl", &stream_feed());
    let questions = env.write_doc(
        "questions.jsonl",
        "{\"id\":\"q1\",\"text\":\"refund window thirty days from purchase\",\"t\":12,\"relevant\":[\"e4\"]}\n\
         {\"id\":\"q2\",\"text\":\"battery lasts two years\",\"t\":3,\"relevant\":[\"e1\"]}\n",
    );
    let spec = format!("replay:{}@max", feed.display());
    let out = env.run(&[
        "bench",
        "stream",
        "--feed",
        &spec,
        "--questions",
        questions.to_str().unwrap(),
        "--codecs",
        "f32,int8,binary-centred",
        "--fit",
        "first:3",
        "--refit-every",
        "4",
        "--checkpoints",
        "0.5,1",
        "--k",
        "2",
        "--reload-every",
        "1",
        "--json",
    ]);
    assert_ok(&out, "bench stream");
    let v: serde_json::Value = serde_json::from_str(&stdout(&out)).expect("json");
    assert_eq!(v["events"], 8);
    assert_eq!(v["partials_skipped"], 1);
    assert_eq!(v["segments"], 8);
    let rows = v["codecs"].as_array().unwrap();
    assert_eq!(rows.len(), 3);

    let f32 = &rows[0];
    let last = f32["checkpoints"].as_array().unwrap().last().unwrap().clone();
    assert_eq!(last["questions"], 2);
    assert_eq!(last["overlap_at_k"], 1.0, "f32 is its own reference: {last}");
    assert_eq!(last["hit_at_k"], 1.0, "both answers are in the stream: {last}");
    assert!(f32["lag_s"]["append"]["1"]["p50"].as_f64().unwrap() >= 0.0);
    assert!(f32["max_speed"]["append"].as_f64().unwrap() > 0.0);

    // The trained codec holds three segments back, fits, then refits at 4 and 8.
    let centred = &rows[2];
    assert_eq!(centred["fit"]["held_segments"], 3);
    assert_eq!(centred["refits"].as_array().unwrap().len(), 2);
    assert_eq!(centred["checkpoints"][1]["segments"], 8);

    // Collections are dropped unless --keep is given.
    let listed = stdout(&env.run(&["collections", "list"]));
    assert!(!listed.contains("stream-f32"), "{listed}");
}

#[test]
fn stream_reads_plain_text_from_stdin() {
    let env = Env::new();
    let out = env.run_with_stdin(
        &[
            "bench",
            "stream",
            "--feed",
            "stdin",
            "--codecs",
            "int8",
            "--segment",
            "words:6",
        ],
        "the first line\nof a live transcript\nthe tail\n",
    );
    assert_ok(&out, "bench stream stdin");
    let s = stdout(&out);
    assert!(s.contains("3 events -> 2 segments"), "{s}");
    assert!(s.contains("int8"), "{s}");
}

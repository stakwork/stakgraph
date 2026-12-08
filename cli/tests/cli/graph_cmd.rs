mod common;

use std::collections::{HashMap, HashSet};
use std::process::Command;

use common::{fixture_path, run_stakgraph, run_stakgraph_in_cwd};
use serde_json::Value;

const LIB: &str = "src/testing/nextjs/lib";

fn graph_json(cwd: &str, args: &[&str]) -> Value {
    let mut full = vec!["--json", "graph"];
    full.extend_from_slice(args);
    let out = run_stakgraph_in_cwd(cwd, &full);
    assert_eq!(out.exit_code, 0, "stderr: {}", out.stderr);
    serde_json::from_str(&out.stdout).expect("graph --json did not print JSON")
}

fn nodes(json: &Value) -> &Vec<Value> {
    json["data"]["nodes"].as_array().expect("no nodes array")
}

fn edges(json: &Value) -> &Vec<Value> {
    json["data"]["edges"].as_array().expect("no edges array")
}

fn node<'a>(json: &'a Value, key: &str) -> &'a Value {
    nodes(json)
        .iter()
        .find(|n| n["key"] == key)
        .unwrap_or_else(|| panic!("no node with key {}", key))
}

#[test]
fn graph_missing_files_fails() {
    let out = run_stakgraph(&["graph"]);
    assert_ne!(out.exit_code, 0);
}

#[test]
fn graph_json_has_every_node_without_its_source() {
    let json = graph_json(&fixture_path(LIB), &["."]);
    assert_eq!(json["ok"], true);
    assert_eq!(json["command"], "graph");

    let nodes = nodes(&json);
    assert!(!nodes.is_empty());
    for n in nodes {
        for field in ["key", "node_type", "name", "file", "hash"] {
            assert!(n[field].is_string(), "{} missing on {}", field, n);
        }
        assert!(
            n["start"].is_u64() && n["end"].is_u64(),
            "no lines on {}",
            n
        );
        assert_eq!(n["hash"].as_str().unwrap().len(), 16);
        assert!(
            n.get("body").is_none() && n.get("code").is_none(),
            "source on {}",
            n
        );
    }

    let file = node(&json, "File:calculator.ts");
    assert_eq!(file["file"], "calculator.ts");

    // A method's key carries its class.
    let add = node(&json, "Function:calculator.ts:Calculator.add");
    assert_eq!(add["name"], "add");
    assert_eq!(add["operand"], "Calculator");

    // A request's key carries its verb.
    let request = node(&json, "Request:api/apiClient.ts:/api/users:POST");
    assert_eq!(request["verb"], "POST");
}

#[test]
fn graph_json_paths_are_relative_to_the_current_directory() {
    let json = graph_json(&fixture_path(LIB), &["."]);
    for n in nodes(&json) {
        let file = n["file"].as_str().unwrap();
        assert!(
            !file.starts_with('/') && !file.contains("testing/nextjs"),
            "not relative: {}",
            file
        );
    }
}

#[test]
fn graph_json_keys_are_unique_and_edges_join_them() {
    let json = graph_json(&fixture_path(LIB), &["."]);
    let keys: HashSet<&str> = nodes(&json)
        .iter()
        .map(|n| n["key"].as_str().unwrap())
        .collect();
    assert_eq!(keys.len(), nodes(&json).len(), "a key is used twice");

    let edges = edges(&json);
    assert!(!edges.is_empty());
    for e in edges {
        assert!(
            keys.contains(e["source"].as_str().unwrap()),
            "source of {}",
            e
        );
        assert!(
            keys.contains(e["target"].as_str().unwrap()),
            "target of {}",
            e
        );
    }
    assert!(
        edges.iter().any(|e| e["edge_type"] == "CALLS"),
        "no CALLS edge"
    );
    assert!(edges.iter().any(|e| {
        e["source"] == "Class:calculator.ts:Calculator"
            && e["edge_type"] == "OPERAND"
            && e["target"] == "Function:calculator.ts:Calculator.add"
    }));
}

#[test]
fn graph_skip_calls_leaves_out_calls_between_functions() {
    let between_functions = |json: &Value| {
        edges(json)
            .iter()
            .filter(|e| {
                e["edge_type"] == "CALLS"
                    && e["source"].as_str().unwrap().starts_with("Function:")
                    && e["target"].as_str().unwrap().starts_with("Function:")
            })
            .count()
    };
    assert!(between_functions(&graph_json(&fixture_path(LIB), &["."])) > 0);

    // What is left is a function calling a request it makes.
    let skipped = graph_json(&fixture_path(LIB), &["--skip-calls", "."]);
    assert!(!edges(&skipped).is_empty());
    assert_eq!(between_functions(&skipped), 0);
}

#[test]
fn graph_keys_and_hashes_survive_lines_added_above() {
    let dir = tempfile::tempdir().expect("tempdir failed");
    let cwd = dir.path().to_string_lossy().to_string();
    let path = dir.path().join("calculator.ts");
    let source = std::fs::read_to_string(fixture_path(&format!("{}/calculator.ts", LIB)))
        .expect("fixture missing");

    std::fs::write(&path, &source).unwrap();
    let before = graph_json(&cwd, &["."]);
    std::fs::write(&path, format!("// moved\n\n\n{}", source)).unwrap();
    let after = graph_json(&cwd, &["."]);

    let functions = |json: &Value| -> HashMap<String, (String, u64)> {
        nodes(json)
            .iter()
            .filter(|n| n["node_type"] == "Function")
            .map(|n| {
                (
                    n["key"].as_str().unwrap().to_string(),
                    (
                        n["hash"].as_str().unwrap().to_string(),
                        n["start"].as_u64().unwrap(),
                    ),
                )
            })
            .collect()
    };
    let (before_fns, after_fns) = (functions(&before), functions(&after));
    assert!(!before_fns.is_empty());
    assert_eq!(before_fns.len(), after_fns.len());
    for (key, (hash, start)) in &before_fns {
        let (after_hash, after_start) = after_fns
            .get(key)
            .unwrap_or_else(|| panic!("{} lost its key", key));
        assert_eq!(hash, after_hash, "{} changed its hash", key);
        assert_eq!(start + 3, *after_start, "{} did not move", key);
    }

    // The file's own text did change.
    assert_ne!(
        node(&before, "File:calculator.ts")["hash"],
        node(&after, "File:calculator.ts")["hash"]
    );
}

#[test]
fn graph_json_says_which_files_were_too_large() {
    let output = Command::new(env!("CARGO_BIN_EXE_stakgraph"))
        .current_dir(fixture_path(LIB))
        .env("MAX_FILE_SIZE", "10")
        .args(["--json", "graph", "calculator.ts"])
        .output()
        .expect("failed to run stakgraph");
    assert!(output.status.success());
    let json: Value = serde_json::from_slice(&output.stdout).expect("not JSON");

    assert_eq!(node(&json, "File:calculator.ts")["skipped"], "too_large");
    assert!(!nodes(&json).iter().any(|n| n["node_type"] == "Function"));
    assert!(json["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w["kind"] == "skipped_files"));
}

#[test]
fn graph_human_output_counts_nodes_and_edges() {
    let out = run_stakgraph_in_cwd(&fixture_path(LIB), &["graph", "."]);
    assert_eq!(out.exit_code, 0, "stderr: {}", out.stderr);
    assert!(out.stdout.contains(" nodes"), "stdout: {}", out.stdout);
    assert!(out.stdout.contains(" edges"), "stdout: {}", out.stdout);
    assert!(out.stdout.contains("Function"), "stdout: {}", out.stdout);
    assert!(out.stdout.contains("CALLS"), "stdout: {}", out.stdout);
}

#[test]
fn graph_names_an_anonymous_handler_without_its_line() {
    let dir = tempfile::tempdir().expect("tempdir failed");
    let cwd = dir.path().to_string_lossy().to_string();
    let path = dir.path().join("server.ts");
    let source = r#"import express from "express";

const app = express();

app.get("/users", (req, res) => {
  res.json([]);
});

app.post("/users", (req, res) => {
  res.json({});
});
"#;

    std::fs::write(&path, source).unwrap();
    let before = graph_json(&cwd, &["."]);
    std::fs::write(&path, format!("// moved\n\n\n{}", source)).unwrap();
    let after = graph_json(&cwd, &["."]);

    let handlers = |json: &Value| -> Vec<(String, String, u64)> {
        let mut found: Vec<(String, String, u64)> = nodes(json)
            .iter()
            .filter(|n| n["node_type"] == "Function")
            .map(|n| {
                (
                    n["key"].as_str().unwrap().to_string(),
                    n["name"].as_str().unwrap().to_string(),
                    n["start"].as_u64().unwrap(),
                )
            })
            .collect();
        found.sort();
        found
    };
    let (was, now) = (handlers(&before), handlers(&after));
    assert_eq!(
        was.iter().map(|h| h.1.as_str()).collect::<Vec<_>>(),
        ["get_users_handler", "post_users_handler"],
        "the parser's `_L<line>` is left off"
    );
    for (old, new) in was.iter().zip(now.iter()) {
        assert_eq!(
            old.0, new.0,
            "a handler keeps its key when lines are added above it"
        );
        assert_eq!(old.2 + 3, new.2);
    }

    // The route still leads to it.
    assert!(edges(&after).iter().any(|e| {
        e["source"] == "Endpoint:server.ts:/users:GET"
            && e["edge_type"] == "HANDLER"
            && e["target"] == "Function:server.ts:get_users_handler"
    }));
}

#[test]
fn graph_parses_es_module_and_commonjs_files() {
    // `.mjs`, `.cjs`, `.mts` and `.cts` are JavaScript and TypeScript like
    // `.js` and `.ts`: a repository's scripts are often `.mjs`, and none of
    // them was parsed.
    let dir = tempfile::tempdir().expect("tempdir failed");
    let cwd = dir.path().to_string_lossy().to_string();
    let files = [
        ("package.json", r#"{ "name": "app", "type": "module" }"#),
        ("lib.mjs", "export function lockHolder(path) {\n  return path.length;\n}\n"),
        ("old.cjs", "function legacyRun() {\n  return 1;\n}\nmodule.exports = { legacyRun };\n"),
        ("typed.mts", "export function typedHelper(n: number): number {\n  return n * 2;\n}\n"),
        ("conf.cts", "export function confValue(): string {\n  return \"x\";\n}\n"),
        (
            "main.ts",
            "import { lockHolder } from \"./lib.mjs\";\n\nexport function main(): number {\n  return lockHolder(\"a\");\n}\n",
        ),
    ];
    for (name, text) in files {
        std::fs::write(dir.path().join(name), text).unwrap();
    }

    let json = graph_json(&cwd, &["."]);
    for (file, function) in [("lib.mjs", "lockHolder"), ("old.cjs", "legacyRun"), ("typed.mts", "typedHelper"), ("conf.cts", "confValue")] {
        node(&json, &format!("File:{}", file));
        node(&json, &format!("Function:{}:{}", file, function));
    }

    // A call from a `.ts` file into a `.mjs` one is a link like any other.
    let calls: HashSet<(String, String)> = edges(&json)
        .iter()
        .filter(|e| e["edge_type"] == "CALLS")
        .map(|e| (e["source"].as_str().unwrap().to_string(), e["target"].as_str().unwrap().to_string()))
        .collect();
    assert!(
        calls.contains(&("Function:main.ts:main".to_string(), "Function:lib.mjs:lockHolder".to_string())),
        "calls: {:?}",
        calls
    );
}

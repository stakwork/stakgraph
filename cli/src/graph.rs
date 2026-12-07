//! `stakgraph graph`: every node and edge of the parsed graph, without the
//! source text. It is the output for a consumer that keeps its own index of a
//! repository and reads the text from git: each node says where it is and
//! carries a hash of its text, so the consumer can tell what changed.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use ast::lang::graphs::{ArrayGraph, Node, NodeType};
use ast::utils::{create_node_key, create_node_key_from_ref};
use console::style;
use lsp::strip_tmp;
use serde::Serialize;
use shared::{Error, Result};

use super::args::GraphArgs;
use super::output::{write_json_success, JsonWarning, Output, OutputMode};
use super::progress::CliSpinner;
use super::utils::{build_graph, expand_dirs_for_parse_with_globs};

/// How many hex characters of a node's sha256 are printed. 64 bits is far more
/// than telling one version of a node from the next needs.
const HASH_LEN: usize = 16;

#[derive(Serialize)]
struct GraphNode {
    /// Type, file and name (a method's with its class, an endpoint's or
    /// request's with its verb), with `#2`, `#3`… for the later ones when
    /// several nodes in a file share all of them. No line number: the key
    /// survives edits elsewhere in the file.
    key: String,
    node_type: String,
    name: String,
    file: String,
    start: usize,
    end: usize,
    hash: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    verb: Option<String>,
    /// The class a method belongs to.
    #[serde(skip_serializing_if = "Option::is_none")]
    operand: Option<String>,
    /// Why a file was not parsed ("too_large", "unreadable").
    #[serde(skip_serializing_if = "Option::is_none")]
    skipped: Option<String>,
}

#[derive(Serialize, PartialEq, Eq, PartialOrd, Ord)]
struct GraphEdge {
    source: String,
    edge_type: String,
    target: String,
}

#[derive(Serialize)]
struct GraphData {
    nodes: Vec<GraphNode>,
    edges: Vec<GraphEdge>,
}

pub async fn run(
    args: &GraphArgs,
    out: &mut Output,
    show_progress: bool,
    output_mode: OutputMode,
) -> Result<()> {
    let files = expand_dirs_for_parse_with_globs(&args.files, &args.include, &args.exclude)?;
    if files.is_empty() {
        return Err(Error::validation(
            "no parseable files found in the given paths",
        ));
    }

    let spinner = if show_progress {
        Some(CliSpinner::new(&format!(
            "Parsing {} file(s)...",
            files.len()
        )))
    } else {
        None
    };

    let graph = build_graph(&files, false, args.skip_calls).await?;

    if let Some(sp) = &spinner {
        sp.finish_and_clear();
    }

    let (data, dangling) = graph_data(&graph);

    if output_mode.is_json() {
        let mut warnings = Vec::new();
        let skipped = data.nodes.iter().filter(|n| n.skipped.is_some()).count();
        if skipped > 0 {
            warnings.push(JsonWarning::new(
                "skipped_files",
                format!(
                    "{} file(s) were not parsed (see each node's `skipped`)",
                    skipped
                ),
            ));
        }
        if !dangling.is_empty() {
            let by_type: Vec<String> = dangling
                .iter()
                .map(|(edge_type, count)| format!("{} {}", count, edge_type))
                .collect();
            warnings.push(JsonWarning::new(
                "dangling_edges",
                format!(
                    "Left out edges with an end that is not a node in the graph: {}",
                    by_type.join(", ")
                ),
            ));
        }
        write_json_success(out, "graph", data, warnings)?;
        return Ok(());
    }

    let mut node_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for node in &data.nodes {
        *node_counts.entry(node.node_type.as_str()).or_insert(0) += 1;
    }
    let mut edge_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for edge in &data.edges {
        *edge_counts.entry(edge.edge_type.as_str()).or_insert(0) += 1;
    }
    out.writeln(
        style(format!("{} nodes", data.nodes.len()))
            .bold()
            .to_string(),
    )?;
    for (node_type, count) in &node_counts {
        out.writeln(format!("  {:<20} {}", node_type, count))?;
    }
    out.newline()?;
    out.writeln(
        style(format!("{} edges", data.edges.len()))
            .bold()
            .to_string(),
    )?;
    for (edge_type, count) in &edge_counts {
        out.writeln(format!("  {:<20} {}", edge_type, count))?;
    }
    out.newline()?;
    out.writeln("Run with --json (before `graph`) for every node and edge.")?;
    Ok(())
}

/// The parser names a route's anonymous handler after the route and the line
/// it is on: `get_users_handler_L120`, and `_lambda`, `_block`, `_func`,
/// `_callback` or `_closure` in other languages. The line is left off here:
/// with it, every handler in a file would be a new node whenever a line was
/// added above it. Two handlers of one route in one file are told apart as
/// any two nodes of one name are, by `#2`.
fn without_line(name: &str) -> &str {
    const KINDS: [&str; 6] = [
        "_handler",
        "_lambda",
        "_block",
        "_func",
        "_callback",
        "_closure",
    ];
    let Some(at) = name.rfind("_L") else {
        return name;
    };
    let (head, line) = (&name[..at], &name[at + 2..]);
    let is_line = !line.is_empty() && line.bytes().all(|b| b.is_ascii_digit());
    if is_line && KINDS.iter().any(|kind| head.ends_with(kind)) {
        head
    } else {
        name
    }
}

/// The graph as rows, and how many edges of each type were left out because
/// an end of theirs is not a node.
fn graph_data(graph: &ArrayGraph) -> (GraphData, BTreeMap<String, usize>) {
    let roots = roots();

    let mut ordered: Vec<(String, &Node)> = graph
        .nodes
        .iter()
        .map(|node| (rel_path(&node.node_data.file, &roots), node))
        .collect();
    ordered.sort_by(|(file_a, a), (file_b, b)| {
        (file_a, a.node_data.start, &a.node_type, &a.node_data.name).cmp(&(
            file_b,
            b.node_data.start,
            &b.node_type,
            &b.node_data.name,
        ))
    });

    // The graph's own key holds the line number, which the printed key leaves
    // out; edges are found by the first and printed with the second.
    let mut printed_key: HashMap<String, String> = HashMap::with_capacity(ordered.len());
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut nodes = Vec::with_capacity(ordered.len());

    for (file, node) in ordered {
        let nd = &node.node_data;
        let node_type = node.node_type.to_string();
        let verb = nd.meta.get("verb").cloned();
        let operand = nd.meta.get("operand").cloned();
        // An Import node is a file's import block, and the graph names it by
        // the file's absolute path: it prints with no name, as `parse` does.
        let name = match node.node_type {
            NodeType::Import => String::new(),
            NodeType::Function => without_line(&nd.name).to_string(),
            _ => nd.name.clone(),
        };

        let mut key = format!("{}:{}", node_type, file);
        if !matches!(
            node.node_type,
            NodeType::File | NodeType::Directory | NodeType::Import
        ) {
            key.push(':');
            if let Some(operand) = &operand {
                key.push_str(operand);
                key.push('.');
            }
            key.push_str(&name);
        }
        if let Some(verb) = &verb {
            key.push(':');
            key.push_str(verb);
        }
        let count = seen.entry(key.clone()).or_insert(0);
        *count += 1;
        if *count > 1 {
            key = format!("{}#{}", key, count);
        }

        printed_key.insert(create_node_key(node), key.clone());

        let mut hash = sha256::digest(&nd.body);
        hash.truncate(HASH_LEN);

        nodes.push(GraphNode {
            key,
            node_type,
            name,
            file,
            start: nd.start + 1,
            end: nd.end + 1,
            hash,
            verb,
            operand,
            skipped: nd.meta.get("skipped").cloned(),
        });
    }

    let mut edges: BTreeSet<GraphEdge> = BTreeSet::new();
    let mut dangling: BTreeMap<String, usize> = BTreeMap::new();
    for edge in &graph.edges {
        let source = printed_key.get(&create_node_key_from_ref(&edge.source));
        let target = printed_key.get(&create_node_key_from_ref(&edge.target));
        match (source, target) {
            (Some(source), Some(target)) => {
                edges.insert(GraphEdge {
                    source: source.clone(),
                    edge_type: edge.edge.to_string(),
                    target: target.clone(),
                });
            }
            // In practice a call made by a helper inside a test file: the
            // parser files the call under a test that is not a node.
            _ => *dangling.entry(edge.edge.to_string()).or_insert(0) += 1,
        }
    }

    (
        GraphData {
            nodes,
            edges: edges.into_iter().collect(),
        },
        dangling,
    )
}

/// The directories a node's file can be under: the current one, as given and
/// resolved, each of them as the graph stores a path under /tmp, and each of
/// those without its leading slash, which is how the graph stores a directory.
fn roots() -> Vec<PathBuf> {
    let cwd = std::env::current_dir().unwrap_or_default();
    let mut roots = vec![cwd.clone()];
    if let Ok(resolved) = std::fs::canonicalize(&cwd) {
        roots.push(resolved);
    }
    let stripped: Vec<PathBuf> = roots.iter().map(|root| strip_tmp(root)).collect();
    roots.extend(stripped);
    let relative: Vec<PathBuf> = roots
        .iter()
        .filter_map(|root| root.strip_prefix("/").ok().map(Path::to_path_buf))
        .collect();
    roots.extend(relative);
    roots
}

/// A file's path from the current directory, or as it is when it is elsewhere.
fn rel_path(file: &str, roots: &[PathBuf]) -> String {
    let path = Path::new(file);
    roots
        .iter()
        .find_map(|root| path.strip_prefix(root).ok())
        .unwrap_or(path)
        .to_string_lossy()
        .to_string()
}

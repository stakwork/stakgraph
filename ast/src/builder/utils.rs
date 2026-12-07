use crate::lang::{asg::NodeData, graphs::NodeType};
use crate::lang::{Graph, Node};
use crate::repo::Repo;
use crate::utils::create_node_key;
use lsp::{strip_tmp, Language};
use rayon::prelude::*;
use shared::error::Result;
use std::any::type_name;
use std::collections::{HashMap, HashSet, BTreeMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const MAX_FILE_SIZE: u64 = 500_000;

/// The largest file that is parsed, in bytes: `MAX_FILE_SIZE` in the
/// environment, else 500 KB. A larger file gets its File node and nothing else.
pub fn max_file_size() -> u64 {
    std::env::var("MAX_FILE_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(MAX_FILE_SIZE)
}

pub struct StageRunner<'a> {
    repo: &'a Repo,
    pub name: &'static str,
    step: u32,
    pub start: Instant,
    use_parallel: bool,
    failures: std::cell::RefCell<Vec<String>>,
}

impl<'a> StageRunner<'a> {
    pub fn new<G: Graph>(repo: &'a Repo, name: &'static str, step: u32) -> Self {
        let use_parallel = !type_name::<G>().contains("Neo4jGraph") && repo.lsp_tx.is_none();
        repo.send_status_update(name, step);
        Self {
            repo,
            name,
            step,
            start: Instant::now(),
            use_parallel,
            failures: std::cell::RefCell::new(Vec::new()),
        }
    }

    pub fn run_parallel<T, F, P>(
        &self,
        filez: &[(String, String)],
        filter_fn: P,
        process_fn: F,
    ) -> Result<Vec<T>>
    where
        F: Fn(&(String, String)) -> Result<T> + Sync,
        P: Fn(&(String, String)) -> bool + Sync,
        T: Send,
    {
        let (oks, failed) =
            process_files(filez, self.use_parallel, self.name, filter_fn, process_fn);
        self.failures.borrow_mut().extend(failed);
        Ok(oks)
    }

    pub fn progress(&self, i: usize, total: usize, cadence: usize) {
        if total > 0 && (i % cadence == 0 || i == total) {
            self.repo.send_status_progress(i, total, self.step);
        }
    }

    pub fn finish(self, mut stats: HashMap<String, usize>) {
        let failed = self.failures.borrow().len();
        if failed > 0 {
            stats.insert("failed_files".to_string(), failed);
        }
        let summary = stats
            .iter()
            .map(|(k, v)| format!("{}={}", k, v))
            .collect::<Vec<_>>()
            .join(";");
        self.repo.send_status_with_stats(stats);
        self.repo.send_status_progress(100, 100, self.step);
        log_stage_timing(self.name, self.start, Some(&summary));
    }
}

pub fn process_files<T, F, P>(
    filez: &[(String, String)],
    use_parallel: bool,
    stage_name: &str,
    filter_fn: P,
    process_fn: F,
) -> (Vec<T>, Vec<String>)
where
    F: Fn(&(String, String)) -> Result<T> + Sync,
    P: Fn(&(String, String)) -> bool + Sync,
    T: Send,
{
    let results: Vec<(&str, Result<T>)> = if use_parallel {
        tracing::debug!(
            "[parallel] {}: pool={} items={}",
            stage_name,
            rayon::current_num_threads(),
            filez.len()
        );
        filez
            .par_iter()
            .filter(|f| filter_fn(f))
            .map(|f| (f.0.as_str(), process_fn(f)))
            .collect()
    } else {
        filez
            .iter()
            .filter(|f| filter_fn(f))
            .map(|f| (f.0.as_str(), process_fn(f)))
            .collect()
    };
    let mut oks = Vec::with_capacity(results.len());
    let mut failed = Vec::new();
    for (filename, res) in results {
        match res {
            Ok(t) => oks.push(t),
            Err(e) => {
                tracing::warn!("[{}] failed to process {}: {}", stage_name, filename, e);
                failed.push(filename.to_string());
            }
        }
    }
    (oks, failed)
}

#[cfg(feature = "openssl")]
pub fn filter_by_revs<G: Graph>(root: &str, revs: Vec<String>, graph: G, lang_kind: Language) -> G {
    if revs.is_empty() {
        return graph;
    }
    match crate::repo::check_revs_files(root, revs) {
        Some(final_filter) => graph.create_filtered_graph(&final_filter, lang_kind),
        None => graph,
    }
}

#[cfg(not(feature = "openssl"))]
pub fn filter_by_revs<G: Graph>(
    _root: &str,
    _revs: Vec<String>,
    graph: G,
    _lang_kind: Language,
) -> G {
    graph
}

pub fn _filenamey(f: &Path) -> String {
    let full = f.display().to_string();
    if !f.starts_with("/tmp/") {
        return full;
    }
    let mut parts = full.split("/").collect::<Vec<&str>>();
    parts.drain(0..4);
    parts.join("/")
}

pub fn get_page_name(path: &str) -> Option<String> {
    let parts = path.split("/").collect::<Vec<&str>>();
    parts.last().map(|part| (*part).to_string())
}

pub fn combine_import_sections(nodes: Vec<NodeData>) -> Vec<NodeData> {
    if nodes.is_empty() {
        return Vec::new();
    }
    let import_name = create_node_key(&Node::new(NodeType::Import, nodes[0].clone()));
    let has_reexport = nodes
        .iter()
        .any(|node| node.meta.get("is_reexport").map(|v| v == "true").unwrap_or(false));

    let mut seen_starts = HashSet::new();
    let mut unique_nodes = Vec::new();
    for node in nodes {
        if !seen_starts.contains(&node.start) {
            seen_starts.insert(node.start);
            unique_nodes.push(node);
        }
    }

    let mut combined_body = String::new();
    let mut current_position = unique_nodes[0].start;
    for (i, node) in unique_nodes.iter().enumerate() {
        // Add extra newlines if there's a gap between this node and the previous position
        if node.start > current_position {
            let extra_newlines = node.start - current_position;
            combined_body.push_str(&"\n".repeat(extra_newlines));
        }
        // Add the node body
        combined_body.push_str(&node.body);
        // Add a newline separator between nodes (except after the last one)
        if i < unique_nodes.len() - 1 {
            combined_body.push('\n');
            current_position = node.end + 1; // +1 for the newline we just added
        } else {
            current_position = node.end;
        }
    }
    // Use the file from the first node
    let file = if !unique_nodes.is_empty() {
        unique_nodes[0].file.clone()
    } else {
        String::new()
    };

    let mut meta = BTreeMap::new();
    if has_reexport {
        meta.insert("is_reexport".to_string(), "true".to_string());
    }

    vec![NodeData {
        name: import_name,
        file,
        body: combined_body,
        start: unique_nodes[0].start,
        end: unique_nodes
            .last()
            .map(|node| node.end)
            .unwrap_or(unique_nodes[0].end),
        meta,
        ..Default::default()
    }]
}
pub fn is_allowed_file(path: &Path, lang: &Language) -> bool {
    let fname = path.display().to_string();
    if lang
        .pkg_files()
        .iter()
        .any(|pkg_file| fname.ends_with(pkg_file))
    {
        return true;
    }
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        if lang.exts().contains(&ext) {
            return true;
        }
    }
    false
}
pub fn log_stage_timing(stage: &str, start: Instant, extra: Option<&str>) {
    let duration = start.elapsed();
    tracing::info!(
        target: "stakgraph.timing",
        stage = %stage,
        duration_ms = %duration.as_millis(),
        extra = %extra.unwrap_or("")
    );
}


impl Repo {
    pub fn prepare_file_data(&self, path: &str, code: &str) -> NodeData {
        let mut file_data = NodeData::in_file(path);
        let filename = path.split('/').next_back().unwrap_or(path);
        file_data.name = filename.to_string();

        let skip_file_content = std::env::var("DEV_SKIP_FILE_CONTENT").is_ok();
        if !skip_file_content {
            file_data.body = code.to_string();
        }
        file_data.hash = Some(sha256::digest(&file_data.body));
        file_data
    }
    pub fn get_parent_info(&self, path: &Path) -> (NodeType, String) {
        let stripped_path = strip_tmp(path).display().to_string();

        let root_no_tmp = strip_tmp(&self.root).display().to_string();
        let mut dir_no_root = stripped_path
            .strip_prefix(&root_no_tmp)
            .unwrap_or(&stripped_path);
        dir_no_root = dir_no_root.trim_start_matches('/');

        let filepath = path.display().to_string();
        if dir_no_root.contains("/") {
            let mut paths: Vec<&str> = filepath.split('/').collect();
            paths.pop();
            let dirpath = paths.join("/");
            let fin = strip_tmp(&PathBuf::from(dirpath)).display().to_string();
            (NodeType::Directory, fin)
        } else {
            let repo_file = strip_tmp(&self.root).display().to_string();
            (NodeType::Repository, repo_file)
        }
    }
}

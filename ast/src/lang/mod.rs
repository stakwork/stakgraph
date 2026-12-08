pub mod asg;
pub mod call_finder;
#[cfg(feature = "openssl")]
pub mod embedding;
pub mod graphs;
pub mod linker;
pub mod parse;
pub mod queries;
pub mod registry;

use crate::builder::utils::log_stage_timing;
use crate::lang::parse::utils::trim_quotes;
pub use asg::NodeData;
use asg::*;
use consts::*;
pub use graphs::Edge;
pub use graphs::*;
use lsp::{CmdSender, Language};
use queries::*;
use shared::{Context, Result};
use dashmap::DashMap;
use std::collections::HashSet;
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use streaming_iterator::{IntoStreamingIterator, StreamingIterator};
use tracing::trace;
use tree_sitter::{Node as TreeNode, Query, QueryCursor, Tree};

static PARSE_COUNT: AtomicU64 = AtomicU64::new(0);
static PARSE_TIME_US: AtomicU64 = AtomicU64::new(0);

pub fn reset_parse_stats() {
    PARSE_COUNT.store(0, Ordering::Relaxed);
    PARSE_TIME_US.store(0, Ordering::Relaxed);
}

pub fn print_parse_stats() {
    let count = PARSE_COUNT.load(Ordering::Relaxed);
    let time_us = PARSE_TIME_US.load(Ordering::Relaxed);
    let time_ms = time_us / 1000;
    let avg_us = if count > 0 { time_us / count } else { 0 };
    tracing::info!(
        "[parse-stats] total_parses={} total_time={}ms avg_per_parse={}µs",
        count,
        time_ms,
        avg_us
    );
}

pub struct Lang {
    pub kind: Language,
    lang: Box<dyn Stack + Send + Sync + 'static>,
    query_cache: DashMap<(String, NodeType), Arc<Query>>,
}

impl fmt::Display for Lang {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Lang Kind: {:?}", self.kind)
    }
    //test
}

// function, operand, requests within, data models within, trait operand, return types, nested_in edges
pub type Function = (
    NodeData,
    Option<Operand>,
    Vec<NodeData>,
    Vec<Edge>,
    Option<Edge>,
    Vec<Edge>,
    Vec<Edge>,
);
// Calls, external function (from library or std), Class calls another Class
pub type FunctionCall = (Calls, Option<NodeData>, Option<NodeData>);

struct Comment {
    start: usize,
    end: usize,
    text: String,
}

impl Lang {
    fn collect_comments(&self, code: &str, node_type: &NodeType) -> Result<Vec<Comment>> {
        let mut out = Vec::new();
        let cq = match node_type {
            NodeType::Function => self.lang.comment_query(),
            NodeType::Class => self.lang.class_comment_query(),
            NodeType::DataModel => self.lang.data_model_comment_query(),
            NodeType::Trait => self.lang.trait_comment_query(),
            NodeType::Endpoint => self.lang.endpoint_comment_query(),
            NodeType::Var => self.lang.var_comment_query(),
            _ => return Ok(out),
        };
        let Some(cq_str) = cq else {
            return Ok(out);
        };
        let comment_q = self.q(&cq_str, node_type);
        let tree = self.parse(code, node_type)?;
        let mut cursor = QueryCursor::new();
        let mut matches = cursor.matches(&comment_q, tree.root_node(), code.as_bytes());

        let capture_name = match node_type {
            NodeType::Function => FUNCTION_COMMENT,
            NodeType::Class => CLASS_COMMENT,
            NodeType::DataModel => STRUCT_COMMENT,
            NodeType::Trait => TRAIT_COMMENT,
            NodeType::Endpoint => ENDPOINT_COMMENT,
            NodeType::Var => VAR_COMMENT,
            _ => return Ok(out),
        };

        while let Some(m) = matches.next() {
            for cap in m.captures.iter() {
                let name = &comment_q.capture_names()[cap.index as usize];
                if *name == capture_name {
                    if let Ok(txt) = cap.node.utf8_text(code.as_bytes()) {
                        out.push(Comment {
                            start: cap.node.start_position().row,
                            end: cap.node.end_position().row,
                            text: txt.to_string(),
                        });
                    }
                }
            }
        }
        Ok(out)
    }
    fn attach_comments(
        &self,
        code: &str,
        nodes: &mut [NodeData],
        node_type: &NodeType,
    ) -> Result<()> {
        if nodes.is_empty() {
            return Ok(());
        }
        let mut cs = self.collect_comments(code, node_type)?;
        if cs.is_empty() {
            return Ok(());
        }
        cs.sort_by_key(|c| c.end);
        for node in nodes.iter_mut() {
            if node.docs.is_some() {
                continue;
            }
            let start = node.start;
            let mut block: Vec<&Comment> = Vec::new();
            for c in cs.iter().rev() {
                if c.end > start {
                    continue;
                }
                if block.is_empty() {
                    if start - c.end <= 2 {
                        block.push(c);
                    } else {
                        break;
                    }
                } else {
                    let Some(last) = block.last() else {
                        break;
                    };
                    if last.start > 0 && last.start.saturating_sub(c.end) <= 2 {
                        block.push(c);
                    } else {
                        break;
                    }
                }
            }
            if block.is_empty() {
                continue;
            }
            block.sort_by_key(|c| c.start);
            let cleaned = self.clean_and_combine_comments(
                &block.iter().map(|c| c.text.clone()).collect::<Vec<_>>(),
            );
            if !cleaned.trim().is_empty() {
                node.docs = Some(cleaned);
            }
        }
        Ok(())
    }

    fn attach_function_comments(&self, code: &str, funcs: &mut [Function]) -> Result<()> {
        if funcs.is_empty() {
            return Ok(());
        }
        let mut node_datas: Vec<NodeData> = funcs.iter().map(|f| f.0.clone()).collect();
        self.attach_comments(code, &mut node_datas, &NodeType::Function)?;
        for (i, nd) in node_datas.into_iter().enumerate() {
            if nd.docs.is_some() {
                funcs[i].0.docs = nd.docs;
            }
        }
        Ok(())
    }
    pub fn new_python() -> Self {
        Self {
            kind: Language::Python,
            lang: Box::new(python::Python::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn new_go() -> Self {
        Self {
            kind: Language::Go,
            lang: Box::new(go::Go::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn new_rust() -> Self {
        Self {
            kind: Language::Rust,
            lang: Box::new(rust::Rust::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn new_typescript() -> Self {
        Self {
            kind: Language::Typescript,
            lang: Box::new(react_ts::TypeScriptReact::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn new_ruby() -> Self {
        Self {
            kind: Language::Ruby,
            lang: Box::new(ruby::Ruby::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn new_kotlin() -> Self {
        Self {
            kind: Language::Kotlin,
            lang: Box::new(kotlin::Kotlin::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn new_swift() -> Self {
        Self {
            kind: Language::Swift,
            lang: Box::new(swift::Swift::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn new_java() -> Self {
        Self {
            kind: Language::Java,
            lang: Box::new(java::Java::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn new_svelte() -> Self {
        Self {
            kind: Language::Svelte,
            lang: Box::new(svelte::Svelte::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn new_angular() -> Self {
        Self {
            kind: Language::Angular,
            lang: Box::new(angular::Angular::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn new_cpp() -> Self {
        Self {
            kind: Language::Cpp,
            lang: Box::new(cpp::Cpp::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn new_c() -> Self {
        Self {
            kind: Language::C,
            lang: Box::new(c::C::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn new_php() -> Self {
        Self {
            kind: Language::Php,
            lang: Box::new(php::Php::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn new_csharp() -> Self {
        Self {
            kind: Language::CSharp,
            lang: Box::new(csharp::CSharp::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn new_bash() -> Self {
        Self {
            kind: Language::Bash,
            lang: Box::new(bash::Bash::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn new_toml() -> Self {
        Self {
            kind: Language::Toml,
            lang: Box::new(toml::Toml::new()),
            query_cache: DashMap::new(),
        }
    }
    pub fn lang(&self) -> &dyn Stack {
        self.lang.as_ref()
    }
    pub fn q(&self, q: &str, nt: &NodeType) -> Arc<Query> {
        let key = (q.to_string(), nt.clone());
        if let Some(cached) = self.query_cache.get(&key) {
            return Arc::clone(cached.value());
        }
        let query = self.lang.q(q, nt);
        let arc = Arc::new(query);
        self.query_cache.insert(key, Arc::clone(&arc));
        arc
    }
    pub fn parse(&self, code: &str, nt: &NodeType) -> Result<Tree> {
        let start = std::time::Instant::now();
        let result = self.lang.parse(code, nt);
        let elapsed_us = start.elapsed().as_micros() as u64;
        PARSE_COUNT.fetch_add(1, Ordering::Relaxed);
        PARSE_TIME_US.fetch_add(elapsed_us, Ordering::Relaxed);
        result
    }
    pub fn filter_nested_datamodels(&self, code: &str, data_models: Vec<NodeData>) -> Vec<NodeData> {
        let Some(scope_query_str) = self.lang.nested_scope_query() else {
            return data_models;
        };
        let q = self.q(&scope_query_str, &NodeType::DataModel);
        let Ok(tree) = self.parse(code, &NodeType::DataModel) else {
            return data_models;
        };
        let mut cursor = QueryCursor::new();
        let mut matches = cursor.matches(&q, tree.root_node(), code.as_bytes());
        let mut scopes: Vec<(usize, usize)> = Vec::new();
        while let Some(m) = matches.next() {
            for cap in m.captures {
                scopes.push((cap.node.start_position().row, cap.node.end_position().row));
            }
        }
        if scopes.is_empty() {
            return data_models;
        }
        data_models
            .into_iter()
            .filter(|dm| !scopes.iter().any(|(s, e)| dm.start > *s && dm.end < *e))
            .collect()
    }

    pub fn get_libs<G: Graph>(&self, code: &str, file: &str) -> Result<Vec<NodeData>> {
        if let Some(qo) = self.lang.lib_query() {
            let qo = self.q(&qo, &NodeType::Library);
            Ok(self.collect::<G>(&qo, code, file, NodeType::Library)?)
        } else {
            Ok(Vec::new())
        }
    }
    pub fn get_classes<G: Graph>(&self, code: &str, file: &str) -> Result<Vec<NodeData>> {
        let qo = self.q(&self.lang.class_definition_query(), &NodeType::Class);
        let mut classes = self.collect::<G>(&qo, code, file, NodeType::Class)?;
        self.attach_comments(code, &mut classes, &NodeType::Class)?;
        Ok(classes)
    }
    pub fn get_traits<G: Graph>(&self, code: &str, file: &str) -> Result<Vec<NodeData>> {
        if let Some(qo) = self.lang.trait_query() {
            let qo = self.q(&qo, &NodeType::Trait);
            let mut traits = self.collect::<G>(&qo, code, file, NodeType::Trait)?;
            self.attach_comments(code, &mut traits, &NodeType::Trait)?;
            Ok(traits)
        } else {
            Ok(Vec::new())
        }
    }
    pub fn get_imports<G: Graph>(&self, code: &str, file: &str) -> Result<Vec<NodeData>> {
        if let Some(qo) = self.lang.imports_query() {
            let qo = self.q(&qo, &NodeType::Import);
            Ok(self.collect::<G>(&qo, code, file, NodeType::Import)?)
        } else {
            Ok(Vec::new())
        }
    }
    pub fn get_vars<G: Graph>(&self, code: &str, file: &str) -> Result<Vec<NodeData>> {
        if let Some(qo) = self.lang.variables_query() {
            let qo = self.q(&qo, &NodeType::Var);
            let mut vars = self.collect::<G>(&qo, code, file, NodeType::Var)?;
            self.attach_comments(code, &mut vars, &NodeType::Var)?;
            Ok(vars)
        } else {
            Ok(Vec::new())
        }
    }
    pub fn get_data_models<G: Graph>(&self, code: &str, file: &str) -> Result<Vec<NodeData>> {
        if let Some(qo) = self.lang.data_model_query() {
            let qo = self.q(&qo, &NodeType::DataModel);
            let mut models = self.collect::<G>(&qo, code, file, NodeType::DataModel)?;
            self.attach_comments(code, &mut models, &NodeType::DataModel)?;
            Ok(models)
        } else {
            Ok(Vec::new())
        }
    }
    pub fn get_pages<G: Graph>(
        &self,
        code: &str,
        file: &str,
        lsp_tx: &Option<CmdSender>,
        graph: &G,
    ) -> Result<Vec<(NodeData, Vec<Edge>)>> {
        if let Some(qo) = self.lang.page_query() {
            let qo = self.q(&qo, &NodeType::Page);
            Ok(self.collect_pages(&qo, code, file, lsp_tx, graph)?)
        } else {
            Ok(Vec::new())
        }
    }
    pub fn get_component_templates<G: Graph>(
        &self,
        code: &str,
        file: &str,
        _graph: &G,
    ) -> Result<Vec<Edge>> {
        if let Some(qo) = self.lang.component_template_query() {
            let qo = self.q(&qo, &NodeType::Class);
            let tree = self.parse(code, &NodeType::Class)?;
            let mut cursor = QueryCursor::new();
            let mut matches = cursor.matches(&qo, tree.root_node(), code.as_bytes());

            let mut template_urls = Vec::new();
            let mut style_urls = Vec::new();
            let mut component = NodeData::in_file(file);

            let class_query = self.q(&self.lang.class_definition_query(), &NodeType::Class);
            let mut class_cursor = QueryCursor::new();
            let mut class_matches =
                class_cursor.matches(&class_query, tree.root_node(), code.as_bytes());

            if let Some(class_match) = class_matches.next() {
                for o in class_query.capture_names().iter() {
                    if let Some(ci) = class_query.capture_index_for_name(o) {
                        let mut nodes = class_match.nodes_for_capture_index(ci);
                        if let Some(node) = nodes.next() {
                            if o == &CLASS_NAME {
                                component.name = node.utf8_text(code.as_bytes())?.to_string();
                            } else if o == &CLASS_DEFINITION {
                                component.start = node.start_position().row;
                            }
                        }
                    }
                }
            }

            if component.name.is_empty() {
                return Ok(Vec::new());
            }

            while let Some(m) = matches.next() {
                let mut key = String::new();
                let mut value = String::new();

                for o in qo.capture_names().iter() {
                    if let Some(ci) = qo.capture_index_for_name(o) {
                        let mut nodes = m.nodes_for_capture_index(ci);
                        if let Some(node) = nodes.next() {
                            let text = node.utf8_text(code.as_bytes())?.to_string();
                            if o == &TEMPLATE_KEY {
                                key = text;
                            } else if o == &TEMPLATE_VALUE {
                                value = text;
                            }
                        }
                    }
                }

                if !key.is_empty() && !value.is_empty() {
                    if key == "templateUrl" {
                        let template_url = parse::trim_quotes(&value);
                        template_urls.push(template_url.to_string());
                    } else if key == "styleUrls" && value.starts_with("[") && value.ends_with("]") {
                        let array_content = &value[1..value.len() - 1];
                        for style_url in array_content.split(",") {
                            let style_url = parse::trim_quotes(style_url.trim());
                            if !style_url.is_empty() {
                                style_urls.push(style_url.to_string());
                            }
                        }
                    }
                }
            }

            let mut edges = Vec::new();

            for template_url in template_urls {
                let mut path = template_url;
                if path.starts_with("./") {
                    path = path[2..].to_string();
                }

                let dir = std::path::Path::new(file)
                    .parent()
                    .map(|p| p.to_string_lossy().to_string())
                    .unwrap_or_default();

                let full_path = if dir.is_empty() {
                    path.clone()
                } else {
                    format!("{}/{}", dir, path)
                };

                let template_name = std::path::Path::new(&path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("template");

                let page = NodeData::name_file(template_name, &full_path);
                edges.push(Edge::render_from_class(&component, &page));
            }

            for style_url in style_urls {
                let mut path = style_url;
                if path.starts_with("./") {
                    path = path[2..].to_string();
                }

                let dir = std::path::Path::new(file)
                    .parent()
                    .map(|p| p.to_string_lossy().to_string())
                    .unwrap_or_default();

                let full_path = if dir.is_empty() {
                    path.clone()
                } else {
                    format!("{}/{}", dir, path)
                };

                let style_name = std::path::Path::new(&path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("style");

                let page = NodeData::name_file(style_name, &full_path);
                edges.push(Edge::render_from_class(&component, &page));
            }

            return Ok(edges);
        }

        Ok(Vec::new())
    }
    pub fn get_identifier_for_node(&self, node: TreeNode, code: &str) -> Result<Option<String>> {
        let query = self.q(&self.lang.identifier_query(), &NodeType::Function);
        let ident = Self::get_identifier_for_query(&query, node, code)?;
        Ok(ident)
    }
    pub fn get_identifier_for_query(
        query: &Query,
        node: TreeNode,
        code: &str,
    ) -> Result<Option<String>> {
        let mut cursor = QueryCursor::new();
        let mut matches = cursor.matches(query, node, code.as_bytes());
        let Some(first) = matches.next() else {
            return Ok(None);
        };
        let mut cs = first.captures.iter().into_streaming_iter_ref();
        let name_node = cs.next().context("no name_node")?;
        let name = name_node.node.utf8_text(code.as_bytes())?;
        Ok(Some(name.to_string()))
    }

    fn add_test_to_collections(
        &self,
        mut nd: NodeData,
        _file: &str,
        kind: NodeType,
        edge: Option<Edge>,
        tests: &mut Vec<TestRecord>,
        seen_tests: &mut HashSet<NodeKeys>,
        identified_tests: &mut HashSet<NodeKeys>,
    ) {
        let test_id = NodeKeys::new(&nd.name, &nd.file, nd.start);
        if seen_tests.contains(&test_id) {
            return;
        }

        seen_tests.insert(test_id.clone());
        identified_tests.insert(test_id);

        let meta_kind = match kind {
            NodeType::IntegrationTest => "integration",
            NodeType::E2eTest => "e2e",
            _ => "unit",
        };
        nd.meta.insert("test_kind".into(), meta_kind.into());
        tests.push(TestRecord::new(nd, kind, edge));
    }

    // returns (Vec<Function>, Vec<TestRecord>)
    pub fn get_functions_and_tests<G: Graph>(
        &self,
        code: &str,
        file: &str,
        graph: &G,
        lsp_tx: &Option<CmdSender>,
    ) -> Result<(Vec<Function>, Vec<TestRecord>)> {
        let mut tests: Vec<TestRecord> = Vec::new();
        let mut seen_tests = std::collections::HashSet::new();
        let mut identified_tests = HashSet::new();

        if let Some(tq) = self.lang.test_query() {
            let qo2 = self.q(&tq, &NodeType::UnitTest);
            let more_tests = self.collect_tests(&qo2, code, file, graph)?;
            for (mt, edge) in more_tests {
                let nd = mt.0.clone();
                if !self.lang.is_test(&nd.name, &nd.file, &nd.body) {
                    continue;
                }
                let kind = self.lang.classify_test(&nd.name, file, &nd.body);
                self.add_test_to_collections(
                    nd,
                    file,
                    kind,
                    edge,
                    &mut tests,
                    &mut seen_tests,
                    &mut identified_tests,
                );
            }
        }
        if let Ok(int_tests) = self.collect_integration_tests::<G>(code, file, graph) {
            for (nd, kind, edge) in int_tests {
                self.add_test_to_collections(
                    nd,
                    file,
                    kind,
                    edge,
                    &mut tests,
                    &mut seen_tests,
                    &mut identified_tests,
                );
            }
        }
        if let Ok(e2e_tests) = self.collect_e2e_tests(code, file) {
            for nd in e2e_tests {
                self.add_test_to_collections(
                    nd,
                    file,
                    NodeType::E2eTest,
                    None,
                    &mut tests,
                    &mut seen_tests,
                    &mut identified_tests,
                );
            }
        }

        let qo = self.q(&self.lang.function_definition_query(), &NodeType::Function);
        let mut funcs1 =
            self.collect_functions(&qo, code, file, graph, lsp_tx, &identified_tests)?;
        self.attach_function_comments(code, &mut funcs1)?;

        let nested_pairs = self.find_nested_functions(&funcs1);

        let mut nested_edges_by_child: std::collections::HashMap<NodeKeys, Vec<Edge>> =
            std::collections::HashMap::new();
        for (child, parent) in nested_pairs {
            let edge = Edge::new(
                EdgeType::NestedIn,
                NodeRef::from(child.into(), NodeType::Function),
                NodeRef::from(parent.into(), NodeType::Function),
            );
            nested_edges_by_child
                .entry(child.into())
                .or_default()
                .push(edge);
        }

        let all_variables = graph.find_nodes_by_type(NodeType::Var);
        let var_nested_pairs = self.find_functions_nested_in_variables(&mut funcs1, &all_variables);
        for (func, var) in var_nested_pairs {
            let edge = Edge::new(
                EdgeType::NestedIn,
                NodeRef::from(func.into(), NodeType::Function),
                NodeRef::from(var.into(), NodeType::Var),
            );
            nested_edges_by_child
                .entry(func.into())
                .or_default()
                .push(edge);
        }

        funcs1 = funcs1
            .into_iter()
            .map(|(func, op, reqs, dms, trait_op, return_types, _)| {
                let nested_edges = nested_edges_by_child
                    .get(&NodeKeys::from(&func))
                    .cloned()
                    .unwrap_or_default();
                (func, op, reqs, dms, trait_op, return_types, nested_edges)
            })
            .collect();

        let funcs = if self.lang.tests_are_functions() {
            let (funcs, filtered_tests) = self.lang.filter_tests(funcs1);
            for t in filtered_tests.iter() {
                let nd = t.0.clone();
                let kind = self.lang.classify_test(&nd.name, file, &nd.body);
                self.add_test_to_collections(
                    nd,
                    file,
                    kind,
                    None,
                    &mut tests,
                    &mut seen_tests,
                    &mut identified_tests,
                );
            }
            funcs
        } else {
            funcs1
        };

        Ok((funcs, tests))
    }
    pub fn get_query_opt<G: Graph>(
        &self,
        q: Option<String>,
        code: &str,
        file: &str,
        fmtr: NodeType,
    ) -> Result<Vec<NodeData>> {
        if let Some(qo) = q {
            let insts = self.collect::<G>(&self.q(&qo, &fmtr), code, file, fmtr)?;
            Ok(insts)
        } else {
            Ok(Vec::new())
        }
    }
    // returns (Vec<CallsFromFunctions>, Vec<CallsFromTests>, Vec<IntegrationTests>, Vec<ExtraCalls>)
    pub async fn get_function_calls<G: Graph>(
        &self,
        code: &str,
        file: &str,
        graph: &G,
        lsp_tx: &Option<CmdSender>,
        registry: Option<&dyn crate::lang::registry::Registry>,
    ) -> Result<(Vec<FunctionCall>, Vec<FunctionCall>, Vec<Edge>, Vec<Edge>)> {
        trace!("get_function_calls");
        let parse_start = std::time::Instant::now();
        let tree = self.parse(code, &NodeType::Function)?;
        log_stage_timing("finalize_parse", parse_start, Some(&format!("file={}", file)));
        // get each function
        let qo1 = self.q(&self.lang.function_definition_query(), &NodeType::Function);
        let mut cursor = QueryCursor::new();
        let mut matches = cursor.matches(&qo1, tree.root_node(), code.as_bytes());
        // calls from functions, calls from tests, integration tests
        let mut res = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        // get each function call within that function
        while let Some(m) = matches.next() {
            trace!("add_calls_for_function");
            let mut caller_name = "".to_string();
            let mut attributes = Vec::new();
            Self::loop_captures(&qo1, m, code, |body, node, o| {
                if o == FUNCTION_NAME {
                    caller_name = body;
                } else if o == ATTRIBUTES {
                    attributes.push(body);
                } else if o == FUNCTION_DEFINITION {
                    let caller_start = node.start_position().row;
                    // NOTE this should always be the last one
                    let q2 = self.q(&self.lang.function_call_query(), &NodeType::Function);
                    let calls = self.collect_calls_in_function(
                        &q2,
                        code,
                        file,
                        node,
                        &caller_name,
                        caller_start,
                        graph,
                        lsp_tx,
                        graph.get_allow_unverified_calls(),
                        registry,
                    )?;
                    let full_body = if !attributes.is_empty() {
                        format!("{} {}", attributes.join(" "), body)
                    } else {
                        body.to_string()
                    };
                    self.add_calls_inside(&mut res, &caller_name, file, &full_body, calls);
                    if self.lang.is_test(&caller_name, file, &full_body) {
                        let int_calls = self.collect_integration_test_calls(
                            code,
                            file,
                            node,
                            &caller_name,
                            caller_start,
                            graph,
                            lsp_tx,
                        )?;
                        res.2.extend(int_calls);
                    }
                    for eq in self.lang.extra_calls_queries() {
                        let qex = self.q(&eq, &NodeType::Function);
                        let extras = self.collect_extras_in_function(
                            &qex,
                            code,
                            file,
                            node,
                            &caller_name,
                            caller_start,
                            graph,
                            lsp_tx,
                        )?;
                        res.3.extend(extras);
                    }
                }
                Ok(())
            })?;
        }

        if self.lang.is_test_file(file) {
            if let Some(tq) = self.lang.test_query() {
                let q_tests = self.q(&tq, &NodeType::UnitTest);
                let tree_tests = self.parse(code, &NodeType::UnitTest)?;
                let mut cursor_tests = QueryCursor::new();
                let mut test_matches =
                    cursor_tests.matches(&q_tests, tree_tests.root_node(), code.as_bytes());
                // The endpoints a test's requests are matched to, normalized
                // once for the file when its first request needs them.
                let mut endpoint_routes: Option<Vec<(NodeData, String)>> = None;

                while let Some(tm) = test_matches.next() {
                    let mut caller_name = String::new();
                    let mut attributes = Vec::new();
                    Self::loop_captures(&q_tests, tm, code, |body, node, o| {
                        if o == FUNCTION_NAME {
                            caller_name = trim_quotes(&body).to_string();
                        } else if o == ATTRIBUTES {
                            attributes.push(body);
                        } else if o == FUNCTION_DEFINITION {
                            let caller_start = node.start_position().row;
                            let q2 = self.q(&self.lang.function_call_query(), &NodeType::Function);
                            let calls = self.collect_calls_in_function(
                                &q2,
                                code,
                                file,
                                node,
                                &caller_name,
                                caller_start,
                                graph,
                                lsp_tx,
                                graph.get_allow_unverified_calls(),
                                registry,
                            )?;
                            let full_body = if !attributes.is_empty() {
                                format!("{} {}", attributes.join(" "), body)
                            } else {
                                body.to_string()
                            };
                            self.add_calls_inside(&mut res, &caller_name, file, &full_body, calls);
                            // link test to endpoint: integration tests
                            if let Some(rq) = self.lang.request_finder() {
                                let rq_q = self.q(&rq, &NodeType::Request);
                                let mut cursor_r = QueryCursor::new();
                                let mut matches_r = cursor_r.matches(&rq_q, node, code.as_bytes());
                                let mut routes = None;
                                while let Some(mr) = matches_r.next() {
                                    if self.is_route_definition(
                                        mr,
                                        &rq_q,
                                        node,
                                        code,
                                        &NodeType::UnitTest,
                                        &mut routes,
                                    ) {
                                        continue;
                                    }
                                    if let Ok(reqs) = self
                                        .format_endpoint::<G>(mr, code, file, &rq_q, None, &None)
                                    {
                                        for (req_node, _edge_opt) in reqs {
                                            if req_node.name.is_empty() {
                                                continue;
                                            }
                                            // Matched by path segments, as the test
                                            // linker does: a substring of a path
                                            // (`/` in every one) is not a call to it.
                                            let Some(path) =
                                                linker::normalize_test_path(&req_node.name)
                                            else {
                                                continue;
                                            };
                                            if !linker::names_a_route(&path, true) {
                                                continue;
                                            }
                                            // A request that may send either
                                            // verb names both (`POST,PUT`).
                                            let verbs: Vec<String> = req_node
                                                .meta
                                                .get("verb")
                                                .map(|v| v.split(',').map(String::from).collect())
                                                .unwrap_or_else(|| vec!["GET".to_string()]);
                                            let owned = endpoint_routes.get_or_insert_with(|| {
                                                graph
                                                    .find_nodes_by_type(NodeType::Endpoint)
                                                    .into_iter()
                                                    .filter_map(|ep| {
                                                        let p = linker::normalize_backend_path(&ep.name)?;
                                                        Some((ep, p))
                                                    })
                                                    .collect()
                                            });
                                            let routes: Vec<(&NodeData, String)> =
                                                owned.iter().map(|(ep, p)| (ep, p.clone())).collect();
                                            let endpoints: Vec<NodeData> =
                                                linker::endpoints_for_path(
                                                    &path,
                                                    &verbs,
                                                    &routes,
                                                    !linker::on_another_host(&req_node.name),
                                                )
                                                    .into_iter()
                                                    .map(|i| routes[i].0.clone())
                                                    .collect();
                                            for ep in endpoints {
                                                let source =
                                                    NodeKeys::new(&caller_name, file, caller_start);
                                                let edge = Edge::new(
                                                    EdgeType::Calls,
                                                    NodeRef::from(
                                                        source,
                                                        NodeType::IntegrationTest,
                                                    ),
                                                    NodeRef::from(ep.into(), NodeType::Endpoint),
                                                );
                                                res.2.push(edge);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Ok(())
                    })?;
                }
            }
        }
        Ok(res)
    }
    fn add_calls_inside(
        &self,
        res: &mut (Vec<FunctionCall>, Vec<FunctionCall>, Vec<Edge>, Vec<Edge>),
        caller_name: &str,
        caller_file: &str,
        caller_body: &str,
        calls: Vec<FunctionCall>,
    ) {
        if self.lang.is_test(caller_name, caller_file, caller_body) {
            res.1.extend_from_slice(&calls);
        } else {
            res.0.extend_from_slice(&calls);
        }
    }
}

impl Lang {
    pub fn from_language(l: Language) -> Lang {
        match l {
            Language::Rust => Lang::new_rust(),
            Language::Python => Lang::new_python(),
            Language::Go => Lang::new_go(),
            Language::Typescript => Lang::new_typescript(),
            Language::Ruby => Lang::new_ruby(),
            Language::Bash => Lang::new_bash(),
            Language::Toml => Lang::new_toml(),
            Language::Kotlin => Lang::new_kotlin(),
            Language::Swift => Lang::new_swift(),
            Language::Java => Lang::new_java(),
            Language::Svelte => Lang::new_svelte(),
            Language::Angular => Lang::new_angular(),
            Language::Cpp => Lang::new_cpp(),
            Language::C => Lang::new_c(),
            Language::Php => Lang::new_php(),
            Language::CSharp => Lang::new_csharp(),
        }
    }
}
impl FromStr for Lang {
    type Err = shared::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "tsx" | "jsx" => Ok(Lang::new_typescript()),
            _ => {
                let ss = Language::from_str(s)?;
                Ok(Lang::from_language(ss))
            }
        }
    }
}

pub fn vecy(args: &[&str]) -> Vec<String> {
    args.iter().map(|s| s.to_string()).collect()
}

pub fn query_to_ident(query: Query, node: TreeNode, code: &str) -> Result<Option<String>> {
    let mut cursor = QueryCursor::new();
    let mut matches = cursor.matches(&query, node, code.as_bytes());
    let Some(first) = matches.next() else {
        return Ok(None);
    };
    let mut cs = first.captures.iter().into_streaming_iter_ref();
    let name_node = cs.next().context("no name_node")?;
    let name = name_node.node.utf8_text(code.as_bytes())?;
    Ok(Some(name.to_string()))
}

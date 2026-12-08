pub mod angular;
pub mod bash;
pub mod c;
pub mod consts;
pub mod cpp;
pub mod csharp;
pub mod erb;
pub mod go;
pub mod haml;
pub mod java;
pub mod kotlin;
pub mod php;
pub mod python;
mod rails_routes;
pub mod react_ts;
pub mod ruby;
pub mod rust;
pub mod skips;
pub mod svelte;
pub mod swift;
pub mod toml;

use crate::lang::asg::Operand;
use crate::lang::graphs::Edge;
use crate::lang::{Function, NodeData, NodeType};
use lsp::Language as LspLanguage;
use lsp::{CmdSender, Position};
use shared::Result;
use std::collections::HashMap;
use tree_sitter::{Node as TreeNode, Query, Tree};

#[derive(Default, Debug)]
pub enum HandlerItemType {
    Collection,
    Member,
    ResourceMember,
    Middleware,
    #[default]
    Namespace,
}

#[derive(Default, Debug)]
pub struct HandlerItem {
    pub item_type: HandlerItemType,
    pub name: String,
}

#[derive(Default, Debug)]
pub struct HandlerParams {
    pub actions_array: Option<String>,
    pub item: Option<HandlerItem>,
    pub parents: Vec<HandlerItem>, // nested resources OR namespaces in RoR
}

pub trait Stack {
    fn q(&self, q: &str, nt: &NodeType) -> Query;
    // use different parser for pkg files
    fn parse(&self, code: &str, nt: &NodeType) -> Result<Tree>;
    fn module_query(&self) -> Option<String> {
        None
    }
    fn lib_query(&self) -> Option<String> {
        None
    }
    fn is_lib_file(&self, file_name: &str) -> bool {
        // default: absolute path is library func
        file_name.starts_with("/")
    }
    fn is_component(&self, _func_name: &str) -> bool {
        false
    }
    // hack for now: imports are all concatenated into one section
    // so must be ONLY at the beginning of the file, with no other elements
    // only empty lines will be added between imports
    fn imports_query(&self) -> Option<String> {
        None
    }
    fn variables_query(&self) -> Option<String> {
        None
    }
    fn trait_query(&self) -> Option<String> {
        None
    }
    fn class_definition_query(&self) -> String;
    // Discriminator (e.g. "extension") for a CLASS_DEFINITION node, for grammars
    // that reuse one node kind for several declaration forms.
    fn class_declaration_kind(&self, _node: TreeNode, _code: &str) -> Option<String> {
        None
    }
    fn instance_definition_query(&self) -> Option<String> {
        None
    }
    fn implements_query(&self) -> Option<String> {
        None
    }
    fn function_definition_query(&self) -> String;
    fn test_query(&self) -> Option<String> {
        None
    }
    // fn method_definition_query(&self) -> Option<String>;
    fn function_call_query(&self) -> String;
    // this is optional if the one above captures both
    // fn method_call_query(&self) -> Option<String>;
    fn identifier_query(&self) -> String {
        "(identifier) @identifier".to_string()
    }
    fn comment_query(&self) -> Option<String> {
        None
    }
    fn class_comment_query(&self) -> Option<String> {
        self.comment_query()
    }
    fn data_model_comment_query(&self) -> Option<String> {
        self.comment_query()
    }
    fn trait_comment_query(&self) -> Option<String> {
        self.comment_query()
    }
    fn endpoint_comment_query(&self) -> Option<String> {
        self.comment_query()
    }
    fn var_comment_query(&self) -> Option<String> {
        self.comment_query()
    }
    fn type_identifier_node_name(&self) -> String {
        "type_identifier".to_string()
    }
    fn string_node_name(&self) -> String {
        "string".to_string()
    }
    fn program_node_name(&self) -> String {
        "program".to_string()
    }
    // data model definitions
    fn data_model_query(&self) -> Option<String> {
        None
    }
    fn nested_scope_query(&self) -> Option<String> {
        None
    }
    // data model CONTAINS edge within a function
    fn data_model_within_query(&self) -> Option<String> {
        None
    }
    fn data_model_path_filter(&self) -> Option<String> {
        None
    }
    fn use_data_model_within_finder(&self) -> bool {
        false
    }
    fn data_model_within_finder(
        &self,
        _dm: &NodeData,
        _find_fns_in: &dyn Fn(&str) -> Vec<NodeData>,
    ) -> Vec<Edge> {
        Vec::new()
    }
    fn data_model_name(&self, dm_name: &str) -> String {
        dm_name.to_string()
    }
    fn find_function_parent(
        &self,
        _node: TreeNode,
        _code: &str,
        _file: &str,
        _func_name: &str,
        _callback: &dyn Fn(&str) -> Option<(NodeData, NodeType)>,
        _parent_type: Option<&str>,
    ) -> Result<Option<Operand>> {
        Ok(None)
    }
    fn find_trait_operand(
        &self,
        _pos: Position,
        _nd: &NodeData,
        _callback: &dyn Fn(u32, &str) -> Option<NodeData>,
        _lsp_tx: &Option<CmdSender>,
    ) -> Result<Option<Edge>> {
        Ok(None)
    }
    // not used:
    // fn endpoint_handler_queries(&self) -> Vec<String> {
    //     Vec::new()
    // }
    fn endpoint_finders(&self) -> Vec<String> {
        Vec::new()
    }
    fn find_endpoint_parents(
        &self,
        _node: TreeNode,
        _code: &str,
        _file: &str,
        _callback: &dyn Fn(&str) -> Option<NodeData>,
    ) -> Result<Vec<HandlerItem>> {
        Ok(Vec::new())
    }
    fn endpoint_group_find(&self) -> Option<String> {
        None
    }
    fn endpoint_path_filter(&self) -> Option<String> {
        None
    }
    fn request_finder(&self) -> Option<String> {
        None
    }
    fn handler_method_query(&self) -> Option<String> {
        None
    }
    fn is_test(&self, _func_name: &str, _func_file: &str, _func_body: &str) -> bool {
        false
    }
    fn tests_are_functions(&self) -> bool {
        true
    }
    fn is_test_file(&self, _filename: &str) -> bool {
        false
    }
    fn is_e2e_test_file(&self, _file: &str, _code: &str) -> bool {
        false
    }
    fn classify_test(&self, _name: &str, _file: &str, _body: &str) -> NodeType {
        NodeType::UnitTest
    }
    fn add_endpoint_verb(&self, _nd: &mut NodeData, _call: &Option<String>) -> Option<String> {
        None
    }
    fn update_endpoint(&self, _nd: &mut NodeData, _call: &Option<String>) {}
    fn generate_anonymous_handler_name(
        &self,
        _method: &str,
        _path: &str,
        _line: usize,
    ) -> Option<String> {
        None
    }
    // this one should be the same for all langs?
    fn filter_tests(&self, funcs: Vec<Function>) -> (Vec<Function>, Vec<Function>) {
        let mut fs = Vec::new();
        let mut ts = Vec::new();
        for func in funcs {
            if self.is_test(&func.0.name, &func.0.file, &func.0.body) {
                // for JS, tests are not function, but describe, test, it CALLS
                if self.tests_are_functions() {
                    ts.push(func);
                } else {
                    fs.push(func);
                }
            } else {
                fs.push(func);
            }
        }
        (fs, ts)
    }
    fn filter_by_implements(&self) -> bool {
        false
    }
    fn e2e_test_id_finder_string(&self) -> Option<String> {
        None
    }
    fn use_handler_finder(&self) -> bool {
        false
    }
    fn handler_finder(
        &self,
        endpoint: NodeData,
        find_fn: &dyn Fn(&str, &str) -> Option<NodeData>,
        _find_fns_in: &dyn Fn(&str) -> Vec<NodeData>,
        _handler_params: HandlerParams,
    ) -> Vec<(NodeData, Option<Edge>)> {
        if let Some(handler) = endpoint.meta.get("handler") {
            if let Some(nd) = find_fn(handler, &endpoint.file) {
                //make sure you pass the suffix of the file
                let edge = Edge::handler(&endpoint, &nd);
                return vec![(endpoint, Some(edge))];
            }
        }
        Vec::new()
    }
    fn parse_imports_from_file(
        &self,
        _file: &str,
        _find_import_node: &dyn Fn(&str) -> Option<NodeData>,
    ) -> Option<Vec<(String, Vec<String>)>> {
        None
    }
    fn resolve_import_source(
        &self,
        imported_name: &str,
        current_file: &str,
        find_import_node: &dyn Fn(&str) -> Option<NodeData>,
    ) -> Option<String> {
        let import_map = self.parse_imports_from_file(current_file, find_import_node)?;

        for (resolved_path, imported_names) in import_map {
            if imported_names.contains(&imported_name.to_string()) {
                return Some(resolved_path);
            }
        }

        None
    }
    fn match_endpoint_groups(
        &self,
        _groups: &[NodeData],
        _endpoints: &[NodeData],
        _find_import_node: &dyn Fn(&str) -> Option<NodeData>,
    ) -> Vec<(NodeData, String)> {
        Vec::new()
    }
    fn integration_test_query(&self) -> Option<String> {
        None
    }
    fn e2e_test_query(&self) -> Option<String> {
        None
    }
    fn use_integration_test_finder(&self) -> bool {
        false
    }
    fn integration_test_edge_finder(
        &self,
        _nd: &NodeData,
        _callback: &dyn Fn(&str) -> Option<NodeData>,
        _tt: NodeType,
    ) -> Option<Edge> {
        None
    }
    fn is_router_file(&self, _file_name: &str, _code: &str) -> bool {
        false
    }
    fn page_query(&self) -> Option<String> {
        None
    }
    fn component_template_query(&self) -> Option<String> {
        None
    }
    fn component_selector_to_template_map(
        &self,
        _files: &[(String, String)],
    ) -> HashMap<String, String> {
        HashMap::new()
    }
    fn page_component_renders_finder(
        &self,
        _file_path: &str,
        _code: &str,
        _selector_map: &std::collections::HashMap<String, String>,
        _find_page_fn: &dyn Fn(&str) -> Option<NodeData>,
    ) -> Vec<Edge> {
        Vec::new()
    }
    fn template_ext(&self) -> Option<&str> {
        None
    }
    fn use_extra_page_finder(&self) -> bool {
        false
    }
    fn is_extra_page(&self, _file_name: &str) -> bool {
        false
    }
    fn extra_page_finder(
        &self,
        _file_name: &str,
        _find_fn: &dyn Fn(&str, &str) -> Option<NodeData>,
        _find_fns_in: &dyn Fn(&str) -> Vec<NodeData>,
    ) -> Option<(NodeData, Option<Edge>)> {
        None
    }
    fn clean_graph(&self, _callback: &mut dyn FnMut(NodeType, NodeType, &str)) {}
    fn direct_class_calls(&self) -> bool {
        false
    }
    fn should_skip_function_call(&self, _called: &str, _operand: &Option<String>) -> bool {
        false
    }
    fn convert_association_to_name(&self, name: &str) -> String {
        name.to_string()
    }
    fn resolve_import_path(&self, import_path: &str, _current_file: &str) -> String {
        import_path.to_string()
    }
    fn resolve_import_name(&self, import_name: &str) -> String {
        import_name.to_string()
    }
    fn extra_calls_queries(&self) -> Vec<String> {
        vec![]
    }
    fn class_contains_datamodel(
        &self,
        _datamodel: &NodeData,
        _find_class: &dyn Fn(&str) -> Option<NodeData>,
    ) -> Vec<NodeData> {
        Vec::new()
    }

    fn filter_attribute(&self, attr: &str, _capture_name: &str) -> Option<String> {
        Some(attr.to_string())
    }
}

static METHOD_PAIR: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
    regex::Regex::new(r#"(?s)^\s*["']?method["']?\s*:(.*)$"#).expect("method pair regex")
});
static VERB_LITERAL: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
    regex::Regex::new(r#"(?i)["'`](get|post|put|patch|delete|head|options)["'`]"#)
        .expect("verb literal regex")
});

/// The HTTP verbs a call's options name, read from the text inside the call's
/// parentheses (from any argument on): `fetch(url, { method: "POST" })`,
/// `new Request(url, { method: "PUT" })`, `axios({ url, method: "delete" })`.
/// Only a `method` at the top level of an options object counts, not one in
/// a body's JSON; an expression names each verb literal it holds
/// (`method: isNew ? "POST" : "PUT"`). Reading stops where the call's
/// parentheses close, or at a `;`. Empty when the options name no verb, or
/// name it with a variable.
pub fn http_methods_in_args(args: &str) -> Vec<String> {
    let mut verbs: Vec<String> = Vec::new();
    let mut read_pair = |pair: &str| {
        if let Some(value) = METHOD_PAIR.captures(pair) {
            for v in VERB_LITERAL.captures_iter(&value[1]) {
                let v = v[1].to_uppercase();
                if !verbs.contains(&v) {
                    verbs.push(v);
                }
            }
        }
    };
    // Open brackets inside the call's arguments; a pair of an options object
    // starts where `stack` is just that object's `{`.
    let mut stack: Vec<char> = Vec::new();
    let mut pair_start: Option<usize> = None;
    let mut chars = args.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '"' | '\'' | '`' => {
                let mut escaped = false;
                for (_, d) in chars.by_ref() {
                    if escaped {
                        escaped = false;
                    } else if d == '\\' {
                        escaped = true;
                    } else if d == c {
                        break;
                    }
                }
            }
            '(' | '[' | '{' => {
                stack.push(c);
                if c == '{' && stack.len() == 1 {
                    pair_start = Some(i + 1);
                }
            }
            ')' | ']' | '}' => {
                if stack.is_empty() {
                    break;
                }
                if c == '}' && stack.len() == 1 {
                    if let Some(s) = pair_start.take() {
                        read_pair(&args[s..i]);
                    }
                }
                stack.pop();
            }
            ',' if stack.len() == 1 && stack[0] == '{' => {
                if let Some(s) = pair_start {
                    read_pair(&args[s..i]);
                }
                pair_start = Some(i + 1);
            }
            ';' if stack.is_empty() => break,
            _ => {}
        }
    }
    verbs
}

/// `http_methods_in_args` for a whole call, `fetch("/x", { ... })`.
pub fn http_methods_in_call(call: &str) -> Vec<String> {
    match call.find('(') {
        Some(open) => http_methods_in_args(&call[open + 1..]),
        None => Vec::new(),
    }
}

pub fn treesitter_from_lsp_language(ll: LspLanguage) -> tree_sitter::Language {
    match ll {
        LspLanguage::Bash => tree_sitter_bash::LANGUAGE.into(),
        LspLanguage::Go => tree_sitter_go::LANGUAGE.into(),
        LspLanguage::Python => tree_sitter_python::LANGUAGE.into(),
        LspLanguage::Ruby => tree_sitter_ruby::LANGUAGE.into(),
        LspLanguage::Toml => tree_sitter_toml_ng::LANGUAGE.into(),
        LspLanguage::Kotlin => tree_sitter_kotlin_sg::LANGUAGE.into(),
        LspLanguage::Swift => tree_sitter_swift::LANGUAGE.into(),
        LspLanguage::Rust => tree_sitter_rust::LANGUAGE.into(),
        LspLanguage::Java => tree_sitter_java::LANGUAGE.into(),
        LspLanguage::Typescript => tree_sitter_typescript::LANGUAGE_TSX.into(),
        LspLanguage::Svelte => tree_sitter_svelte_ng::LANGUAGE.into(),
        LspLanguage::Angular => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
        LspLanguage::Cpp => tree_sitter_cpp::LANGUAGE.into(),
        LspLanguage::C => tree_sitter_c::LANGUAGE.into(),
        LspLanguage::Php => tree_sitter_php::LANGUAGE_PHP.into(),
        LspLanguage::CSharp => tree_sitter_c_sharp::LANGUAGE.into(),
    }
}

impl HandlerItem {
    pub fn new_member(name: &str) -> Self {
        HandlerItem {
            item_type: HandlerItemType::Member,
            name: name.to_string(),
        }
    }
    pub fn new_collection(name: &str) -> Self {
        HandlerItem {
            item_type: HandlerItemType::Collection,
            name: name.to_string(),
        }
    }
    pub fn new_resource_member(name: &str) -> Self {
        HandlerItem {
            item_type: HandlerItemType::ResourceMember,
            name: name.to_string(),
        }
    }
}

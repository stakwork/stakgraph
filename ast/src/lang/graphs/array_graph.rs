use super::{graph::Graph, *};
use crate::lang::asg::TestRecord;
use crate::lang::linker::normalize_backend_path;
use crate::lang::queries::skips::summary;
use crate::lang::{Function, FunctionCall, Lang};
use crate::utils::{create_node_key, create_node_key_from_ref, sanitize_string};
use lsp::Language;
use serde::{Deserialize, Serialize};
use shared::error::Result;
use std::collections::{BTreeMap, HashMap, HashSet};
use tracing::debug;

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct ArrayGraph {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    pub errors: Vec<String>,

    #[serde(skip)]
    allow_unverified_calls: bool,
    #[serde(skip)]
    node_keys: HashSet<String>,
    #[serde(skip)]
    edge_keys: HashSet<String>,
}

impl Graph for ArrayGraph {
    fn new(_root: String, _lang_kind: Language) -> Self {
        Self::default()
    }
    fn with_capacity(_nodes: usize, _edges: usize, _root: String, _lang_kind: Language) -> Self
    where
        Self: Sized,
    {
        Self::default()
    }
    fn analysis(&self) {
        for node in &self.nodes {
            let node_key = create_node_key(node);
            println!("Node: {}", node_key);
        }

        for edge in &self.edges {
            let source_key = create_node_key_from_ref(&edge.source);
            let target_key = create_node_key_from_ref(&edge.target);
            println!("Edge: {} - {:?} -> {}", source_key, edge.edge, target_key);
        }
    }
    fn create_filtered_graph(self, final_filter: &[String], lang_kind: Language) -> Self {
        let mut new_graph = Self::new(String::new(), lang_kind);

        for node in &self.nodes {
            if node.node_type == NodeType::Repository {
                let key = create_node_key(node);
                new_graph.node_keys.insert(key);
                new_graph.nodes.push(node.clone());
                continue;
            }
            if final_filter.contains(&node.node_data.file) {
                let key = create_node_key(node);
                new_graph.node_keys.insert(key);
                new_graph.nodes.push(node.clone());
            }
        }

        for edge in &self.edges {
            if final_filter.contains(&edge.source.node_data.file)
                || final_filter.contains(&edge.target.node_data.file)
            {
                let key = self.create_edge_key(edge);
                new_graph.edge_keys.insert(key);
                new_graph.edges.push(edge.clone());
            }
        }

        new_graph
    }

    fn extend_graph(&mut self, other: Self) {
        for node in &other.nodes {
            let key = create_node_key(node);
            if !self.node_keys.contains(&key) {
                self.node_keys.insert(key);
                self.nodes.push(node.clone());
            }
        }
        for edge in &other.edges {
            let key = self.create_edge_key(edge);
            if self.edge_keys.insert(key) {
                self.edges.push(edge.clone());
            }
        }
        self.errors.extend(other.errors);
    }

    fn get_graph_size(&self) -> (u32, u32) {
        ((self.nodes.len() as u32), (self.edges.len() as u32))
    }
    fn add_edge(&mut self, edge: &Edge) {
        let key = self.create_edge_key(edge);

        if self.edge_keys.insert(key) {
            self.edges.push(edge.clone());
        }
    }

    fn add_node(&mut self, node_type: &NodeType, node_data: &NodeData) {
        let new_node = Node::new(node_type.clone(), node_data.clone());
        let key = create_node_key(&new_node);

        if !self.node_keys.contains(&key) {
            self.node_keys.insert(key);
            self.nodes.push(new_node);
        }
    }

    fn get_graph_keys(&self) -> (HashSet<String>, HashSet<String>) {
        let node_keys: HashSet<String> = self.node_keys.iter().map(|s| s.to_lowercase()).collect();
        let edge_keys: HashSet<String> = self.edge_keys.iter().map(|s| s.to_lowercase()).collect();
        (node_keys, edge_keys)
    }

    fn iter_all_nodes(&self) -> Box<dyn Iterator<Item = (&NodeType, &NodeData)> + '_> {
        Box::new(
            self.nodes
                .iter()
                .map(|node| (&node.node_type, &node.node_data)),
        )
    }

    fn find_nodes_by_name(&self, node_type: NodeType, name: &str) -> Vec<NodeData> {
        self.nodes
            .iter()
            .filter(|node| node.node_type == node_type && node.node_data.name == name)
            .map(|node| node.node_data.clone())
            .collect()
    }

    fn find_node_in_range(&self, node_type: NodeType, row: u32, file: &str) -> Option<NodeData> {
        self.nodes.iter().find_map(|node| {
            if node.node_type == node_type
                && node.node_data.file == file
                && node.node_data.start as u32 <= row
                && node.node_data.end as u32 >= row
            {
                Some(node.node_data.clone())
            } else {
                None
            }
        })
    }
    fn find_node_at(&self, node_type: NodeType, file: &str, line: u32) -> Option<NodeData> {
        self.nodes.iter().find_map(|node| {
            if node.node_type == node_type
                && node.node_data.file == file
                && node.node_data.start == line as usize
            {
                Some(node.node_data.clone())
            } else {
                None
            }
        })
    }

    fn add_node_with_parent(
        &mut self,
        node_type: &NodeType,
        node_data: &NodeData,
        parent_type: &NodeType,
        parent_file: &str,
    ) {
        if let Some(parent) = self
            .nodes
            .iter()
            .find(|n| n.node_type == *parent_type && n.node_data.file == parent_file)
            .map(|n| n.node_data.clone())
        {
            let edge = Edge::contains(parent_type.clone(), &parent, node_type.clone(), node_data);
            self.add_node(node_type, node_data);
            self.add_edge(&edge);
        } else {
            self.add_node(node_type, node_data);
        };
    }
    fn process_endpoint_groups(&mut self, eg: &[NodeData], lang: &Lang) -> Result<()> {
        let endpoints: Vec<NodeData> = self
            .nodes
            .iter()
            .filter(|node| node.node_type == NodeType::Endpoint)
            .map(|node| node.node_data.clone())
            .collect();

        let find_import_node = |file: &str| -> Option<NodeData> {
            self.nodes
                .iter()
                .find(|node| node.node_type == NodeType::Import && node.node_data.file == file)
                .map(|node| node.node_data.clone())
        };

        let matches = lang
            .lang()
            .match_endpoint_groups(&eg, &endpoints, &find_import_node);

        let mut best_matches: HashMap<(String, String, usize, String), (NodeData, String)> =
            HashMap::new();

        for (endpoint, prefix) in matches {
            let endpoint_verb = endpoint.meta.get("verb").cloned().unwrap_or_default();
            let key = (
                endpoint.name.clone(),
                endpoint.file.clone(),
                endpoint.start,
                endpoint_verb,
            );

            match best_matches.get(&key) {
                Some((_existing_ep, existing_prefix)) if prefix.len() > existing_prefix.len() => {
                    best_matches.insert(key, (endpoint, prefix));
                }
                None => {
                    best_matches.insert(key, (endpoint, prefix));
                }
                _ => {}
            }
        }

        for ((_, _, _, _), (endpoint, prefix)) in best_matches {
            let endpoint_name = endpoint.name.clone();
            let endpoint_file = endpoint.file.clone();
            let endpoint_start = endpoint.start;
            let endpoint_verb = endpoint.meta.get("verb").map(|v| v.as_str()).unwrap_or("");
            let full_path = format!("{}{}", prefix, endpoint_name);

            for node in self.nodes.iter_mut() {
                if node.node_type == NodeType::Endpoint
                    && node.node_data.name == endpoint_name
                    && node.node_data.file == endpoint_file
                    && node.node_data.start == endpoint_start
                    && node
                        .node_data
                        .meta
                        .get("verb")
                        .map(|v| v.as_str())
                        .unwrap_or("")
                        == endpoint_verb
                {
                    node.node_data.name = full_path.clone();
                    break;
                }
            }

            for edge in self.edges.iter_mut() {
                if edge.source.node_type == NodeType::Endpoint
                    && edge.source.node_data.name == endpoint_name
                    && edge.source.node_data.file == endpoint_file
                    && edge.source.node_data.start == endpoint_start
                    && edge.source.node_data.verb.as_deref().unwrap_or("") == endpoint_verb
                {
                    edge.source.node_data.name = full_path.clone();
                }
            }
        }

        Ok(())
    }
    fn class_inherits(&mut self) {
        let mut edges_to_add: Vec<Edge> = Vec::new();
        for n in self.nodes.iter() {
            if n.node_type == NodeType::Class {
                if let Some(parent) = n.node_data.meta.get("parent") {
                    if let Some(parent_node) =
                        self.find_nodes_by_name(NodeType::Class, parent).first()
                    {
                        let edge = Edge::parent_of(parent_node, &n.node_data);
                        edges_to_add.push(edge);
                    }
                }
            }
        }
        for edge in edges_to_add {
            self.add_edge(&edge);
        }
    }
    fn class_includes(&mut self) {
        let mut edges_to_add = Vec::new();
        for n in self.nodes.iter() {
            if n.node_type == NodeType::Class {
                if let Some(includes) = n.node_data.meta.get("includes") {
                    let modules = includes.split(",").map(|m| m.trim()).collect::<Vec<&str>>();
                    for m in modules {
                        if let Some(m_node) = self.find_nodes_by_name(NodeType::Class, m).first() {
                            let edge = Edge::class_imports(&n.node_data, m_node);
                            edges_to_add.push(edge);
                        }
                    }
                }
            }
        }

        for edge in edges_to_add {
            self.add_edge(&edge);
        }
    }

    fn add_instances(&mut self, instances: &[NodeData]) {
        for inst in instances {
            if let Some(of) = &inst.data_type {
                if let Some(cl) = self.find_nodes_by_name(NodeType::Class, of).first() {
                    self.add_node_with_parent(
                        &NodeType::Instance,
                        inst,
                        &NodeType::File,
                        &inst.file,
                    );
                    let of_edge = Edge::of(&inst, cl);
                    self.add_edge(&of_edge);
                }
            }
        }
    }
    fn add_functions(&mut self, functions: &[Function]) {
        for f in functions {
            // HERE return_types
            let (node, method_of, reqs, dms, trait_operand, return_types, nested_in) = f;
            if let Some(ff) = self.file_data(&node.file) {
                let edge = Edge::contains(NodeType::File, &ff, NodeType::Function, &node);
                self.add_edge(&edge);
            }
            self.add_node(&NodeType::Function, node);
            if let Some(p) = method_of {
                let operand_edge = p.clone().into();
                self.add_edge(&operand_edge);
            }
            if let Some(to) = trait_operand {
                self.add_edge(to);
            }
            for rt in return_types {
                self.add_edge(rt);
            }
            for ne in nested_in {
                self.add_edge(ne);
            }
            for r in reqs {
                let edge = Edge::calls(NodeType::Function, &node, NodeType::Request, &r);
                self.add_edge(&edge);
                self.add_node(&NodeType::Request, r);
            }
            for dm in dms {
                self.add_edge(dm);
            }
        }
    }
    fn add_page(&mut self, page: (NodeData, Option<Edge>)) {
        let (p, e) = page;
        self.add_node(&NodeType::Page, &p);
        if let Some(edge) = e {
            self.add_edge(&edge);
        }
    }
    fn add_pages(&mut self, pages: &[(NodeData, Vec<Edge>)]) {
        for (p, e) in pages {
            self.add_node(&NodeType::Page, p);
            for edge in e {
                self.add_edge(edge);
            }
        }
    }
    fn find_endpoint(&self, name: &str, file: &str, verb: &str) -> Option<NodeData> {
        self.nodes.iter().find_map(|n| {
            if n.node_type == NodeType::Endpoint
                && n.node_data.name == name
                && n.node_data.file == file
                && n.node_data.meta.get("verb") == Some(&verb.to_string())
            {
                Some(n.node_data.clone())
            } else {
                None
            }
        })
    }
    // one endpoint can have multiple handlers like in Ruby on Rails (resources)
    fn add_endpoints(&mut self, endpoints: &[(NodeData, Option<Edge>)]) {
        for (e, h) in endpoints {
            if let Some(_handler) = e.meta.get("handler") {
                let default_verb = "".to_string();
                let verb = e.meta.get("verb").unwrap_or(&default_verb);

                if self.find_endpoint(&e.name, &e.file, verb).is_some() {
                    continue;
                }
                self.add_node(&NodeType::Endpoint, e);
                if let Some(edge) = h {
                    self.add_edge(edge);
                }
            } else {
                debug!("err missing handler on endpoint!");
            }
        }
    }
    fn add_tests(&mut self, tests: &[TestRecord]) {
        for tr in tests {
            self.add_node_with_parent(&tr.kind, &tr.node, &NodeType::File, &tr.node.file);
            for e in &tr.edges {
                self.add_edge(e);
            }
        }
    }

    //Add calls between function definitions not calls
    fn add_calls(
        &mut self,
        (funcs, tests, int_tests, extras): (&[FunctionCall], &[FunctionCall], &[Edge], &[Edge]),
        lang: &Lang,
    ) {
        let disable_test_class_edges = std::env::var("DISABLE_TEST_CLASS_CALLS").is_ok();
        let mut unique_edges: HashSet<(String, String, usize, String, String, usize)> =
            HashSet::new();
        for (fc, ext_func, class_call) in funcs {
            if let Some(class_call) = &class_call {
                let edge = Edge::new(
                    EdgeType::Calls,
                    NodeRef::from(fc.source.clone(), NodeType::Function),
                    NodeRef::from(class_call.into(), NodeType::Class),
                );
                self.add_edge(&edge);
            }
            if fc.target.is_empty() {
                continue;
            }

            if let Some(ext_nd) = ext_func {
                let edge_key = (
                    fc.source.name.clone(),
                    fc.source.file.clone(),
                    fc.source.start,
                    ext_nd.name.clone(),
                    ext_nd.file.clone(),
                    ext_nd.start,
                );

                if !unique_edges.contains(&edge_key) {
                    unique_edges.insert(edge_key);
                    let edge = Edge::uses(fc.source.clone(), &ext_nd);
                    self.add_edge(&edge);

                    if self
                        .find_node_by_name_in_file(NodeType::Function, &ext_nd.name, &ext_nd.file)
                        .is_none()
                    {
                        self.add_node(&NodeType::Function, ext_nd);
                    }
                }
            } else {
                let edge_key = (
                    fc.source.name.clone(),
                    fc.source.file.clone(),
                    fc.source.start,
                    fc.target.name.clone(),
                    fc.target.file.clone(),
                    fc.target.start,
                );

                if !unique_edges.contains(&edge_key) {
                    unique_edges.insert(edge_key);
                    let edge = fc.clone().into();
                    self.add_edge(&edge);
                }
            }
        }

        for (tc, ext_func, class_call) in tests {
            if let Some(class_nd) = class_call {
                if !disable_test_class_edges {
                    let class_edge_key = (
                        tc.source.name.clone(),
                        tc.source.file.clone(),
                        tc.source.start,
                        class_nd.name.clone(),
                        class_nd.file.clone(),
                        class_nd.start,
                    );

                    if !unique_edges.contains(&class_edge_key) {
                        unique_edges.insert(class_edge_key);

                        let edge = Edge::from_test_class_call(&tc, &class_nd, lang, self);
                        self.add_edge(&edge);
                        if self
                            .find_node_by_name_in_file(
                                NodeType::Class,
                                &class_nd.name,
                                &class_nd.file,
                            )
                            .is_none()
                        {
                            self.add_node(&NodeType::Class, class_nd);
                        }
                    }
                } else {
                    // Skipped intentionally for diagnosis
                    // tracing::debug!("Skipping test->class edge for {} -> {}", tc.source.name, class_nd.name);
                }
            }
            if let Some(ext_nd) = ext_func {
                let edge_key = (
                    tc.source.name.clone(),
                    tc.source.file.clone(),
                    tc.source.start,
                    ext_nd.name.clone(),
                    ext_nd.file.clone(),
                    ext_nd.start,
                );

                if !unique_edges.contains(&edge_key) {
                    unique_edges.insert(edge_key);
                    let edge = Edge::uses(tc.source.clone(), &ext_nd);
                    self.add_edge(&edge);

                    if self
                        .find_node_by_name_in_file(NodeType::Function, &ext_nd.name, &ext_nd.file)
                        .is_none()
                    {
                        self.add_node(&NodeType::Function, ext_nd);
                    }
                }
            } else if tc.target.is_empty() {
                continue;
            } else {
                let edge_key = (
                    tc.source.name.clone(),
                    tc.source.file.clone(),
                    tc.source.start,
                    tc.target.name.clone(),
                    tc.target.file.clone(),
                    tc.target.start,
                );

                if !unique_edges.contains(&edge_key) {
                    unique_edges.insert(edge_key);
                    let edge = Edge::from_test_call(&tc, lang, self);
                    self.add_edge(&edge);
                }
            }
        }
        for edge in int_tests {
            self.add_edge(edge);
        }
        for edge in extras {
            self.add_edge(edge);
        }
    }

    fn find_node_by_name_in_file(
        &self,
        node_type: NodeType,
        name: &str,
        file: &str,
    ) -> Option<NodeData> {
        self.nodes.iter().find_map(|node| {
            if node.node_type == node_type
                && node.node_data.name == name
                && node.node_data.file == file
            {
                Some(node.node_data.clone())
            } else {
                None
            }
        })
    }
    fn find_node_by_name_and_file_end_with(
        &self,
        node_type: NodeType,
        name: &str,
        suffix: &str,
    ) -> Option<NodeData> {
        self.nodes.iter().find_map(|node| {
            if node.node_type == node_type
                && node.node_data.name == name
                && node.node_data.file.ends_with(suffix)
            {
                Some(node.node_data.clone())
            } else {
                None
            }
        })
    }
    fn find_nodes_by_file_ends_with(&self, node_type: NodeType, file: &str) -> Vec<NodeData> {
        self.nodes
            .iter()
            .filter(|node| node.node_type == node_type && node.node_data.file.ends_with(file))
            .map(|node| node.node_data.clone())
            .collect()
    }
    fn find_source_edge_by_name_and_file(
        &self,
        edge_type: EdgeType,
        target_name: &str,
        target_file: &str,
    ) -> Option<NodeKeys> {
        self.edges
            .iter()
            .find(|edge| {
                edge.edge == edge_type
                    && edge.target.node_data.name == target_name
                    && edge.target.node_data.file == target_file
            })
            .map(|edge| edge.source.node_data.clone())
    }
    fn filter_out_nodes_without_children(
        &mut self,
        parent_type: NodeType,
        child_type: NodeType,
        child_meta_key: &str,
    ) {
        let mut has_children: BTreeMap<String, bool> = BTreeMap::new();

        // Mark all parents as having no children initially
        for node in &self.nodes {
            if node.node_type == parent_type {
                has_children.insert(node.node_data.name.clone(), false);
            }
        }

        // Mark parents that have children
        for node in &self.nodes {
            if node.node_type == child_type {
                if let Some(parent_name) = node.node_data.meta.get(child_meta_key) {
                    if let Some(entry) = has_children.get_mut(parent_name) {
                        *entry = true;
                    }
                }
            }
        }

        // Collect keys of nodes to remove
        let nodes_to_remove: Vec<_> = self
            .nodes
            .iter()
            .filter(|node| {
                node.node_type == parent_type
                    && !has_children.get(&node.node_data.name).unwrap_or(&true)
            })
            .map(create_node_key)
            .collect();

        // Remove nodes
        self.nodes.retain(|node| {
            node.node_type != parent_type
                || *has_children.get(&node.node_data.name).unwrap_or(&true)
        });

        // Remove edges where source or target is a removed node
        self.edges.retain(|edge| {
            let src_key = create_node_key_from_ref(&edge.source);
            let dst_key = create_node_key_from_ref(&edge.target);
            !nodes_to_remove.contains(&src_key) && !nodes_to_remove.contains(&dst_key)
        });

        // Also update node_keys and edge_keys sets
        for key in &nodes_to_remove {
            self.node_keys.remove(key);
        }
        self.edge_keys.retain(|key| {
            !nodes_to_remove
                .iter()
                .any(|rm| key.starts_with(rm) || key.contains(&format!("-{}-", rm)))
        });
    }

    fn remove_node(&mut self, node_type: NodeType, node_data: &NodeData) {
        let nodes_to_remove: Vec<Node> = self
            .nodes
            .iter()
            .filter(|node| {
                if node.node_type != node_type {
                    return false;
                }

                let name_match = node.node_data.name == node_data.name;
                let file_match = node.node_data.file == node_data.file;
                let start_match = node.node_data.start == node_data.start;

                let verb_match = if node_type == NodeType::Endpoint {
                    node.node_data.meta.get("verb") == node_data.meta.get("verb")
                } else {
                    true
                };

                name_match && file_match && start_match && verb_match
            })
            .cloned()
            .collect();

        let keys_to_remove: Vec<String> = nodes_to_remove
            .iter()
            .map(|node| create_node_key(node))
            .collect();

        self.nodes.retain(|node| {
            let key = create_node_key(node);
            !keys_to_remove.contains(&key)
        });
        self.edges.retain(|edge| {
            let src_key = create_node_key_from_ref(&edge.source);
            let dst_key = create_node_key_from_ref(&edge.target);
            !keys_to_remove.contains(&src_key) && !keys_to_remove.contains(&dst_key)
        });

        for key in &keys_to_remove {
            self.node_keys.remove(key);
        }
        self.edge_keys.retain(|key| {
            !keys_to_remove
                .iter()
                .any(|rm| key.starts_with(rm) || key.contains(&format!("-{}-", rm)))
        });
    }

    fn deduplicate_nodes(&mut self, remove_type: NodeType, keep_type: NodeType, _operation: &str) {
        let nodes_to_check: Vec<NodeData> = self
            .nodes
            .iter()
            .filter(|node| node.node_type == remove_type)
            .map(|node| node.node_data.clone())
            .collect();

        let mut keep_nodes_map: HashMap<(String, String), String> = HashMap::new();
        for node in self.nodes.iter().filter(|n| n.node_type == keep_type) {
            let key = (node.node_data.name.clone(), node.node_data.file.clone());
            let node_key = create_node_key(node);
            keep_nodes_map.insert(key, node_key);
        }

        let mut keys_with_methods: HashSet<String> = HashSet::new();
        for edge in &self.edges {
            if edge.edge == EdgeType::Operand {
                let src_key = create_node_key_from_ref(&edge.source);
                keys_with_methods.insert(src_key);
            }
        }

        for remove_node in nodes_to_check {
            let lookup_key = (remove_node.name.clone(), remove_node.file.clone());

            if let Some(keep_key) = keep_nodes_map.get(&lookup_key) {
                if keys_with_methods.contains(keep_key) {
                    self.remove_node(remove_type.clone(), &remove_node);
                }
            }
        }
    }

    fn prune_orphan_functions(&mut self, _lang: &Lang) {
        let func_keys: HashSet<String> = self
            .nodes
            .iter()
            .filter(|n| n.node_type == NodeType::Function)
            .map(create_node_key)
            .collect();

        // Source A: Functions with NestedIn→Function (excludes Var-nested functions).
        let nested_in_func_edges: Vec<(String, String)> = self
            .edges
            .iter()
            .filter(|e| {
                e.edge == EdgeType::NestedIn
                    && func_keys.contains(&create_node_key_from_ref(&e.source))
                    && func_keys.contains(&create_node_key_from_ref(&e.target))
            })
            .map(|e| (create_node_key_from_ref(&e.source), create_node_key_from_ref(&e.target)))
            .collect();

        let var_prefix = format!("{:?}-", NodeType::Var).to_lowercase();
        let parents_in_var: HashSet<String> = self
            .edges
            .iter()
            .filter(|e| {
                e.edge == EdgeType::NestedIn
                    && func_keys.contains(&create_node_key_from_ref(&e.source))
                    && create_node_key_from_ref(&e.target).starts_with(&var_prefix)
            })
            .map(|e| create_node_key_from_ref(&e.source))
            .collect();

        let nested_in_func_keys: HashSet<String> = nested_in_func_edges
            .iter()
            .filter(|(_, parent)| !parents_in_var.contains(parent))
            .map(|(src, _)| src.clone())
            .collect();

        let test_ranges: Vec<(&str, usize, usize)> = self
            .nodes
            .iter()
            .filter(|n| {
                matches!(
                    n.node_type,
                    NodeType::UnitTest | NodeType::IntegrationTest | NodeType::E2eTest
                )
            })
            .map(|n| (n.node_data.file.as_str(), n.node_data.start, n.node_data.end))
            .collect();

        let in_test_range_keys: HashSet<String> = self
            .nodes
            .iter()
            .filter(|n| {
                n.node_type == NodeType::Function
                    && test_ranges.iter().any(|(tf, ts, te)| {
                        n.node_data.file.as_str() == *tf
                            && n.node_data.start >= *ts
                            && n.node_data.end <= *te
                    })
            })
            .map(create_node_key)
            .collect();


        let var_nested_in_test_file_keys: HashSet<String> = self
            .nodes
            .iter()
            .filter(|n| {
                n.node_type == NodeType::Function
                    && parents_in_var.contains(&create_node_key(n))
                    && summary::is_test_file(&n.node_data.file)
            })
            .map(create_node_key)
            .collect();

        let source_a_candidates: HashSet<String> = nested_in_func_keys
            .union(&parents_in_var)
            .cloned()
            .collect::<HashSet<_>>()
            .difference(&in_test_range_keys)
            .cloned()
            .collect::<HashSet<_>>()
            .difference(&var_nested_in_test_file_keys)
            .cloned()
            .collect();

        if source_a_candidates.is_empty() && in_test_range_keys.is_empty() && var_nested_in_test_file_keys.is_empty() {
            return;
        }

        let has_incoming: HashSet<String> = self
            .edges
            .iter()
            .filter(|e| {
                let dst_key = create_node_key_from_ref(&e.target);
                source_a_candidates.contains(&dst_key)
                    && matches!(e.edge, EdgeType::Handler | EdgeType::Calls | EdgeType::Renders)
            })
            .map(|e| create_node_key_from_ref(&e.target))
            .collect();

        let has_outgoing_calls: HashSet<String> = self
            .edges
            .iter()
            .filter(|e| {
                let src_key = create_node_key_from_ref(&e.source);
                source_a_candidates.contains(&src_key)
                    && matches!(e.edge, EdgeType::Calls | EdgeType::Handler)
            })
            .map(|e| create_node_key_from_ref(&e.source))
            .collect();

        let source_a_remove: HashSet<String> = source_a_candidates
            .into_iter()
            .filter(|k| !has_incoming.contains(k) && !has_outgoing_calls.contains(k))
            .collect();

        let to_remove: HashSet<String> = source_a_remove
            .union(&in_test_range_keys)
            .cloned()
            .collect::<HashSet<_>>()
            .union(&var_nested_in_test_file_keys)
            .cloned()
            .collect();

        self.nodes
            .retain(|n| !to_remove.contains(&create_node_key(n)));
        self.edges.retain(|e| {
            let src = create_node_key_from_ref(&e.source);
            let dst = create_node_key_from_ref(&e.target);
            !to_remove.contains(&src) && !to_remove.contains(&dst)
        });
        for key in &to_remove {
            self.node_keys.remove(key);
        }
        // `edges` now holds only the survivors, and `edge_keys` mirrors it one to
        // one, so rebuild the set. Searching every edge key for every removed
        // node key was quadratic: minutes on a repo of about 1,000 files.
        self.edge_keys = self.edges.iter().map(|e| self.create_edge_key(e)).collect();
    }

    fn get_data_models_within(&mut self, lang: &Lang) {
        let data_model_nodes: Vec<NodeData> = self
            .nodes
            .iter()
            .filter(|n| n.node_type == NodeType::DataModel)
            .map(|n| n.node_data.clone())
            .collect();
        for data_model in data_model_nodes {
            let edges = lang.lang().data_model_within_finder(&data_model, &|file| {
                self.find_nodes_by_file_ends_with(NodeType::Function, file)
            });

            self.edges.extend(edges);
        }
    }
    fn find_nodes_by_name_contains(&self, node_type: NodeType, name: &str) -> Vec<NodeData> {
        self.nodes
            .iter()
            .filter(|n| n.node_type == node_type && n.node_data.name.contains(name))
            .map(|n| n.node_data.clone())
            .collect()
    }

    fn find_resource_nodes(&self, node_type: NodeType, verb: &str, path: &str) -> Vec<NodeData> {
        self.nodes
            .iter()
            .filter(|node| {
                if node.node_type != node_type {
                    return false;
                }

                let node_data = &node.node_data;
                let normalized_path = normalize_backend_path(&node_data.name);

                let path_matches = normalized_path.is_some_and(|p| p.contains(path))
                    || node_data.name.contains(path);

                let verb_matches = match node_data.meta.get("verb") {
                    Some(node_verb) => node_verb.to_uppercase().contains(&verb.to_uppercase()),
                    None => true,
                };

                path_matches && verb_matches
            })
            .map(|node| node.node_data.clone())
            .collect()
    }
    fn find_handlers_for_endpoint(&self, endpoint: &NodeData) -> Vec<NodeData> {
        let endp_node = self.nodes.iter().find(|n| {
            n.node_type == NodeType::Endpoint
                && n.node_data.name == endpoint.name
                && n.node_data.file == endpoint.file
        });

        if let Some(endpoint) = endp_node {
            self.edges
                .iter()
                .filter(|edge| {
                    edge.edge == EdgeType::Handler
                        && edge.source.node_type == NodeType::Endpoint
                        && edge.source.node_data.name == endpoint.node_data.name
                        && edge.source.node_data.file == endpoint.node_data.file
                })
                .filter_map(|edge| {
                    let handler_nodes = self.find_nodes_by_name(
                        edge.target.node_type.clone(),
                        &edge.target.node_data.name,
                    );
                    handler_nodes.first().cloned()
                })
                .collect()
        } else {
            Vec::new()
        }
    }

    fn check_direct_data_model_usage(&self, function_name: &str, data_model: &str) -> bool {
        self.edges.iter().any(|edge| {
            edge.edge == EdgeType::Contains
                && edge.source.node_data.name == function_name
                && edge.target.node_data.name.contains(data_model)
        })
    }

    fn find_functions_called_by(&self, function: &NodeData) -> Vec<NodeData> {
        let mut result = Vec::new();
        for edge in &self.edges {
            if let EdgeType::Calls = edge.edge {
                if edge.source.node_data.name == function.name
                    && edge.source.node_data.file == function.file
                {
                    if let Some(target_function) = self.find_node_by_name_in_file(
                        edge.target.node_type.clone(),
                        &edge.target.node_data.name,
                        &edge.target.node_data.file,
                    ) {
                        result.push(target_function);
                    }
                }
            }
        }

        result
    }

    fn find_nodes_with_edge_type(
        &self,
        source_type: NodeType,
        target_type: NodeType,
        edge_type: EdgeType,
    ) -> Vec<(NodeData, NodeData)> {
        self.edges
            .iter()
            .filter(|edge| {
                edge.edge == edge_type
                    && edge.source.node_type == source_type
                    && edge.target.node_type == target_type
            })
            .filter_map(|edge| {
                let source_nodes = self
                    .find_nodes_by_name(edge.source.node_type.clone(), &edge.source.node_data.name);
                let target_nodes = self
                    .find_nodes_by_name(edge.target.node_type.clone(), &edge.target.node_data.name);

                if let (Some(source), Some(target)) = (source_nodes.first(), target_nodes.first()) {
                    Some((source.clone(), target.clone()))
                } else {
                    None
                }
            })
            .collect::<Vec<(NodeData, NodeData)>>()
    }
    fn count_edges_of_type(&self, edge_type: EdgeType) -> usize {
        self.edges
            .iter()
            .filter(|edge| match (&edge.edge, &edge_type) {
                (EdgeType::Calls, EdgeType::Calls) => true,
                _ => edge.edge == edge_type,
            })
            .count()
    }

    fn find_nodes_by_type(&self, node_type: NodeType) -> Vec<NodeData> {
        self.nodes
            .iter()
            .filter(|node| node.node_type == node_type)
            .map(|node| node.node_data.clone())
            .collect()
    }
    fn has_edge(&self, source: &Node, target: &Node, edge_type: EdgeType) -> bool {
        self.edges.iter().any(|edge| {
            edge.edge == edge_type
                && edge.source.node_type == source.node_type
                && edge.source.node_data.name == source.node_data.name
                && edge.source.node_data.file.ends_with(&source.node_data.file)
                && edge.target.node_type == target.node_type
                && edge.target.node_data.name == target.node_data.name
                && edge.target.node_data.file.ends_with(&target.node_data.file)
        })
    }

    fn get_edges_vec(&self) -> Vec<Edge> {
        self.edges.clone()
    }

    fn set_allow_unverified_calls(&mut self, allow: bool) {
        self.allow_unverified_calls = allow;
    }

    fn get_allow_unverified_calls(&self) -> bool {
        self.allow_unverified_calls
    }
}

impl ArrayGraph {
    pub fn file_data(&self, filename: &str) -> Option<NodeData> {
        self.nodes.iter().find_map(|n| {
            if n.node_type == NodeType::File && n.node_data.file == filename {
                Some(n.node_data.clone())
            } else {
                None
            }
        })
    }

    pub fn find_index_by_name(&self, nt: NodeType, name: &str) -> Option<usize> {
        self.nodes
            .iter()
            .position(|n| n.node_type == nt && n.node_data.name == name)
    }

    pub fn find_edge_index_by_src(&self, name: &str, file: &str) -> Option<usize> {
        for (i, n) in self.edges.iter().enumerate() {
            if n.source.node_data.name == name && n.source.node_data.file == file {
                return Some(i);
            }
        }
        None
    }

    fn create_edge_key(&self, edge: &Edge) -> String {
        let source_key = create_node_key_from_ref(&edge.source);
        let target_key = create_node_key_from_ref(&edge.target);
        let edge_type = sanitize_string(&format!("{}", edge.edge));
        format!("{}-{}-{}", source_key, target_key, edge_type,)
    }

    pub fn find_dependents(
        &self,
        target_name: &str,
        target_file: &str,
        edge_types: &[EdgeType],
    ) -> Vec<(NodeRef, EdgeType)> {
        self.edges
            .iter()
            .filter(|e| {
                edge_types.contains(&e.edge)
                    && e.target.node_data.name == target_name
                    && e.target.node_data.file == target_file
            })
            .map(|e| (e.source.clone(), e.edge.clone()))
            .collect()
    }
}

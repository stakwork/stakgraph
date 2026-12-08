//! Request nodes are HTTP requests, and their links to endpoints are real:
//! a route definition is not also a request, a `.get(` is a request only on
//! an HTTP client, and a path made of placeholders alone links nowhere.

use crate::lang::graphs::{ArrayGraph, EdgeType, NodeType};
use crate::lang::{Graph, Lang, NodeData};
use crate::repo::{Repo, Repos};
use shared::error::Result;
use std::str::FromStr;

async fn graph() -> Result<ArrayGraph> {
    let repo = Repo::new(
        "src/testing/requests",
        Lang::from_str("ts").unwrap(),
        false,
        Vec::new(),
        Vec::new(),
    )?;
    Repos(vec![repo]).build_graphs_inner::<ArrayGraph>().await
}

fn in_file(nodes: Vec<NodeData>, file: &str) -> Vec<(String, String)> {
    let mut found: Vec<(String, String)> = nodes
        .into_iter()
        .filter(|n| n.file.ends_with(file))
        .map(|n| (n.name, n.meta.get("verb").cloned().unwrap_or_default()))
        .collect();
    found.sort();
    found
}

fn pairs(list: &[(&str, &str)]) -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = list
        .iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect();
    v.sort();
    v
}

/// The endpoints each request in `file` named `name` calls, as (name, verb, file).
fn endpoints_called(graph: &ArrayGraph, name: &str, file: &str) -> Vec<(String, String, String)> {
    let mut called: Vec<(String, String, String)> = graph
        .edges
        .iter()
        .filter(|e| {
            e.edge == EdgeType::Calls
                && e.source.node_type == NodeType::Request
                && e.target.node_type == NodeType::Endpoint
                && e.source.node_data.name == name
                && e.source.node_data.file.ends_with(file)
        })
        .map(|e| {
            let t = &e.target.node_data;
            (t.name.clone(), t.verb.clone().unwrap_or_default(), t.file.clone())
        })
        .collect();
    called.sort();
    called
}

#[tokio::test]
async fn route_definitions_are_not_requests() -> Result<()> {
    let graph = graph().await?;

    let endpoints = in_file(graph.find_nodes_by_type(NodeType::Endpoint), "server.ts");
    assert_eq!(
        endpoints,
        pairs(&[("/widgets", "GET"), ("/widgets/:id", "GET"), ("/widgets", "POST")]),
    );

    let requests = in_file(graph.find_nodes_by_type(NodeType::Request), "server.ts");
    assert!(requests.is_empty(), "route definitions read as requests: {requests:?}");
    Ok(())
}

#[tokio::test]
async fn only_http_clients_make_requests() -> Result<()> {
    let graph = graph().await?;

    let requests = in_file(graph.find_nodes_by_type(NodeType::Request), "client.ts");
    assert_eq!(
        requests,
        pairs(&[
            ("/widgets/${id}", "GET"),     // api.get, api = axios.create(...)
            ("/widgets", "GET"),           // api.get
            ("/widgets", "POST"),          // axios.post, shaped like a route
            ("/widgets", "GET"),           // client.get with a path
            ("${workflow}/${runId}", "GET"), // fetch
        ]),
        "a Map, URLSearchParams or cache lookup read as a request"
    );
    Ok(())
}

#[tokio::test]
async fn placeholder_paths_link_to_no_endpoint() -> Result<()> {
    let graph = graph().await?;

    assert_eq!(
        endpoints_called(&graph, "${workflow}/${runId}", "client.ts"),
        Vec::new(),
        "a path of placeholders alone matched every endpoint of its length"
    );

    // A placeholder beside a literal segment still links, to its route only.
    let called = endpoints_called(&graph, "/widgets/${id}", "client.ts");
    assert_eq!(
        called,
        vec![(
            "/widgets/:id".to_string(),
            "GET".to_string(),
            "src/testing/requests/src/server.ts".to_string()
        )]
    );
    Ok(())
}

use crate::lang::graphs::{EdgeType, Graph, NodeType};
use crate::lang::{Edge, Language, NodeData};
use lsp::language::PROGRAMMING_LANGUAGES;
use regex::Regex;
use shared::{Context, Error, Result};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::LazyLock;
use tracing::{debug, info};

type EdgeKey = (String, String, usize);
type EdgeIndex = HashMap<EdgeKey, HashSet<(EdgeKey, EdgeType)>>;

fn build_edge_index(edges: &[Edge]) -> EdgeIndex {
    let mut index: EdgeIndex = HashMap::new();
    for edge in edges {
        let source_key = (
            edge.source.node_data.name.clone(),
            edge.source.node_data.file.clone(),
            edge.source.node_data.start,
        );
        let target_key = (
            edge.target.node_data.name.clone(),
            edge.target.node_data.file.clone(),
            edge.target.node_data.start,
        );
        index
            .entry(source_key)
            .or_default()
            .insert((target_key, edge.edge.clone()));
    }
    index
}

pub fn link_integration_tests<G: Graph>(graph: &mut G) -> Result<()> {
    let tests = graph.find_nodes_by_type(NodeType::IntegrationTest);
    if tests.is_empty() {
        return Ok(());
    }
    let endpoints = graph.find_nodes_by_type(NodeType::Endpoint);
    if endpoints.is_empty() {
        return Ok(());
    }

    let all_functions = graph.find_nodes_by_type(NodeType::Function);
    let all_requests = graph.find_nodes_by_type(NodeType::Request);
    let all_edges = graph.get_edges_vec();
    let edge_index = build_edge_index(&all_edges);
    let edges_count = &all_edges.len();

    let mut endpoint_index: HashMap<(String, String), Vec<&NodeData>> = HashMap::new();
    for ep in &endpoints {
        if let Some(normalized_path) = normalize_backend_path(&ep.name) {
            if let Some(verb) = ep.meta.get("verb") {
                let key = (normalized_path, verb.to_uppercase());
                endpoint_index.entry(key).or_default().push(ep);
            }
        }
    }

    debug!(
        "linking {} integration tests against {} endpoints ({} functions, {} requests, {} edges)",
        tests.len(),
        endpoints.len(),
        all_functions.len(),
        all_requests.len(),
        edges_count
    );

    let routes: Vec<(&NodeData, String)> = endpoints
        .iter()
        .filter_map(|ep| normalize_backend_path(&ep.name).map(|p| (ep, p)))
        .collect();

    let mut added_direct = 0;
    let mut added_indirect = 0;

    for t in &tests {
        let test_verbs = extract_http_verbs_from_test(&t.body);

        // The endpoints this test calls, read from the paths in its source.
        let mut called: Vec<usize> = Vec::new();
        for (verb, path) in http_calls_in_test(&t.body) {
            // A path with no verb beside it takes the verbs the test uses; in a
            // test that names none, it is any string that starts with a slash.
            let verbs = match verb {
                Some(v) => vec![v],
                None if test_verbs.is_empty() => continue,
                None => test_verbs.clone(),
            };
            for i in endpoints_for_path(&path, &verbs, &routes) {
                if !called.contains(&i) {
                    called.push(i);
                }
            }
        }
        for i in called {
            let edge =
                Edge::test_calls(NodeType::IntegrationTest, t, NodeType::Endpoint, routes[i].0);
            graph.add_edge(&edge);
            added_direct += 1;
        }

        let helper_functions = get_called_helpers(&all_functions, &edge_index, t);

        if !helper_functions.is_empty() {
            debug!(
                "test '{}' calls {} helper functions",
                t.name,
                helper_functions.len()
            );
        }

        for helper in &helper_functions {
            let requests_in_helper =
                get_requests_from_helper(&all_functions, &all_requests, &edge_index, helper);

            for request in &requests_in_helper {
                let Some(req_path) = normalize_frontend_path(&request.name) else {
                    continue;
                };

                if let Some(req_verb) = request.meta.get("verb") {
                    let key = (req_path, req_verb.to_uppercase());
                    if let Some(matching_endpoints) = endpoint_index.get(&key) {
                        for ep in matching_endpoints {
                            debug!(
                                "indirect link: test '{}' -> helper '{}' -> request '{}' -> endpoint '{} {}'",
                                t.name, helper.name, request.name, req_verb, ep.name
                            );
                            let mut updated_ep = (*ep).clone();
                            updated_ep.add_indirect_test(&t.name);
                            updated_ep.add_test_helper(&helper.name);
                            graph.add_node(&NodeType::Endpoint, &updated_ep);
                            added_indirect += 1;
                        }
                    }
                }
            }
        }
    }

    info!(
        "linked {} direct + {} indirect integration test edges",
        added_direct, added_indirect
    );
    Ok(())
}

fn get_called_helpers(
    all_functions: &[NodeData],
    edge_index: &EdgeIndex,
    test: &NodeData,
) -> Vec<NodeData> {
    all_functions
        .iter()
        .filter(|function| has_edge_by_index(edge_index, test, function, &EdgeType::Calls))
        .cloned()
        .collect()
}

fn get_requests_from_helper(
    all_functions: &[NodeData],
    all_requests: &[NodeData],
    edge_index: &EdgeIndex,
    helper: &NodeData,
) -> Vec<NodeData> {
    let mut requests = Vec::new();

    for request in all_requests {
        if has_edge_by_index(edge_index, helper, request, &EdgeType::Calls)
            || (request.file == helper.file
                && request.start >= helper.start
                && request.start <= helper.end)
        {
            requests.push(request.clone());
        }
    }

    let nested_helpers = get_called_helpers(all_functions, edge_index, helper);
    for nested_helper in nested_helpers {
        let nested_requests =
            get_requests_from_nested_helper(all_requests, edge_index, &nested_helper);
        requests.extend(nested_requests);
    }

    requests
}

fn get_requests_from_nested_helper(
    all_requests: &[NodeData],
    edge_index: &EdgeIndex,
    helper: &NodeData,
) -> Vec<NodeData> {
    all_requests
        .iter()
        .filter(|request| {
            has_edge_by_index(edge_index, helper, request, &EdgeType::Calls)
                || (request.file == helper.file
                    && request.start >= helper.start
                    && request.start <= helper.end)
        })
        .cloned()
        .collect()
}

fn has_edge_by_index(
    edge_index: &EdgeIndex,
    source: &NodeData,
    target: &NodeData,
    edge_type: &EdgeType,
) -> bool {
    let source_key = (source.name.clone(), source.file.clone(), source.start);
    let target_key = (target.name.clone(), target.file.clone(), target.start);
    edge_index
        .get(&source_key)
        .map(|targets| targets.contains(&(target_key, edge_type.clone())))
        .unwrap_or(false)
}

pub fn link_e2e_tests_pages<G: Graph>(graph: &mut G) -> Result<()> {
    let tests = graph.find_nodes_by_type(NodeType::E2eTest);
    if tests.is_empty() {
        return Ok(());
    }
    let pages = graph.find_nodes_by_type(NodeType::Page);
    if pages.is_empty() {
        return Ok(());
    }
    let mut added = 0;
    for t in &tests {
        let body_lc = t.body.to_lowercase();
        for p in &pages {
            if body_lc.contains(&p.name.to_lowercase()) {
                let edge = Edge::test_calls(NodeType::E2eTest, t, NodeType::Page, p);
                graph.add_edge(&edge);
                added += 1;
            }
        }
    }
    info!("linked {} e2e test->page edges", added);
    Ok(())
}

pub fn link_tests<G: Graph>(graph: &mut G) -> Result<()> {
    link_integration_tests(graph)?;
    link_e2e_tests_pages(graph)?;
    link_e2e_tests(graph)?;
    Ok(())
}
pub fn link_e2e_tests<G: Graph>(graph: &mut G) -> Result<()> {
    let mut e2e_tests = Vec::new();
    let mut frontend_functions = Vec::new();

    let e2e_test_nodes = graph.find_nodes_by_type(NodeType::E2eTest);
    let function_nodes = graph.find_nodes_by_type(NodeType::Function);

    for node_data in e2e_test_nodes {
        if let Ok(lang) = infer_lang(&node_data) {
            if let Ok(test_ids) = extract_test_ids(&node_data.body, &lang) {
                e2e_tests.push((node_data.clone(), test_ids));
            }
        }
    }

    for node_data in function_nodes {
        if let Ok(lang) = infer_lang(&node_data) {
            if lang.is_frontend() {
                if let Ok(test_ids) = extract_test_ids(&node_data.body, &lang) {
                    frontend_functions.push((node_data.clone(), test_ids));
                }
            }
        }
    }

    let mut i = 0;
    for (t, test_ids) in &e2e_tests {
        for (f, frontend_test_ids) in &frontend_functions {
            for ftestid in frontend_test_ids {
                if test_ids.contains(ftestid) {
                    let edge = Edge::linked_e2e_test_call(t, f);
                    graph.add_edge(&edge);
                    i += 1;
                }
            }
        }
    }
    info!("linked {} e2e tests", i);
    Ok(())
}

pub fn infer_lang(nd: &NodeData) -> Result<Language> {
    for lang in PROGRAMMING_LANGUAGES {
        let pathy = &PathBuf::from(&nd.file);
        let ext = pathy
            .extension()
            .context("no extension")?
            .to_str()
            .context("bad extension")?;
        if lang.exts().contains(&ext) {
            return Ok(lang);
        }
    }
    Err(Error::validation(format!(
        "could not infer language for file {}",
        nd.file
    )))
}

pub fn extract_test_ids(content: &str, lang: &Language) -> Result<Vec<String>> {
    let Some(test_id_regex) = lang.test_id_regex() else {
        return Ok(Vec::new());
    };
    let re = Regex::new(test_id_regex)?;
    let mut test_ids = Vec::new();
    for capture in re.captures_iter(content) {
        if let Some(test_id) = capture.get(1) {
            test_ids.push(test_id.as_str().to_string());
        }
    }
    Ok(test_ids)
}

/*
The patterns catch things like:
GET("/path"), POST("/path")
.get("/path"), .post(url)
method: "PUT", type: 'DELETE'
client.get(...), request.post(...)
axios.get(...), axios.post(...), etc.
ky.get(...), ky.post(...), etc.
superagent.get(...), superagent.post(...), etc.
api.get(...), api.post(...), etc. (common API client pattern)
fetch(..., { method: "POST" }) pattern with explicit method option
*/

pub fn extract_http_verbs_from_test(body: &str) -> Vec<String> {
    let mut verbs = Vec::new();

    let patterns = [
        r#"(?i)\b(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s*\("#,
        r#"(?i)\.(get|post|put|delete|patch|head|options)\s*\("#,
        r#"(?i)method\s*:\s*["']?(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)["']?"#,
        r#"(?i)type\s*:\s*["']?(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)["']?"#,
        r#"(?i)axios\.(get|post|put|delete|patch|head|options)\("#,
        r#"(?i)ky\.(get|post|put|delete|patch|head|options)\("#,
        r#"(?i)superagent\.(get|post|put|delete|patch|head|options)\("#,
        r#"(?i)api\.(get|post|put|delete|patch|head|options)\("#,
        r#"(?i)client\.(get|post|put|delete|patch|head|options)\("#,
        r#"(?i)request\.(get|post|put|delete|patch|head|options)\("#,
        r#"(?i)fetch\s*\([^,)]*,\s*\{\s*method\s*:\s*["']?(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)["']?"#,
    ];

    for pattern in patterns.iter() {
        if let Ok(re) = Regex::new(pattern) {
            for capture in re.captures_iter(body) {
                if let Some(verb_match) = capture.get(1) {
                    let verb = verb_match.as_str().to_uppercase();
                    if !verbs.contains(&verb) {
                        verbs.push(verb);
                    }
                }
            }
        }
    }

    verbs
}

/// `DELETE /people/:id` in a test's name or a comment.
static VERB_AND_PATH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"\b(GET|POST|PUT|PATCH|DELETE)\s+(/[^\s"'`,)]*)"#).expect("verb and path regex")
});
/// A quoted path or URL: `"/person"`, `'http://localhost:3000/api/items'`,
/// `` `${base}/api/items` ``.
static PATH_LITERAL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"["'`]((?:https?://[^/"'`\s]*|[$#]\{[^}]*\})?/[^"'`\s]*)["'`]"#)
        .expect("path literal regex")
});
/// The verb named just before a path: `.get("/x"`, `post "/x"`,
/// `NewRequest("GET", "/x"`, `http.MethodPost, "/x"`, `client.GetAsync("/x"`,
/// `post(app, "/x"`.
static VERB_BEFORE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)(?:\b|method)(get|post|put|patch|delete)(?:as|from)?(?:json)?(?:async)?(?:\s*\(\s*[\w.]+\s*,)?\W*$"#,
    )
    .expect("verb before regex")
});
/// A call that is a GET unless its options say otherwise:
/// `fetch("/x")`, `new Request("/x")`, `app.request("/x")`.
static OPTIONS_CALL_BEFORE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"\b(fetch|request|Request)\s*\(\s*$"#).expect("options call regex")
});
static INTERPOLATION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[$#]\{[^}]*\}").expect("interpolation regex"));

/// A path as a test writes it, in the form endpoints are matched in: scheme
/// and host (or a leading `${base}`), query and fragment dropped; `${id}`,
/// `#{id}`, `:id`, `{id}` and `<id>` all become `:param`.
pub fn normalize_test_path(raw: &str) -> Option<String> {
    let path = match raw.find("://") {
        Some(pos) => match raw[pos + 3..].find('/') {
            Some(start) => &raw[pos + 3 + start..],
            None => "/",
        },
        None => raw,
    };
    // A leading placeholder is the base URL: `${base}/api/items`.
    let path = match path.strip_prefix("${").or_else(|| path.strip_prefix("#{")) {
        Some(rest) => &rest[rest.find('}')? + 1..],
        None => path,
    };
    if !path.starts_with('/') {
        return None;
    }
    let mut path = INTERPOLATION.replace_all(path, ":param").to_string();
    if let Some(cut) = path.find(['?', '#']) {
        path.truncate(cut);
    }
    normalize_backend_path(&path)
}

fn has_literal_segment(path: &str) -> bool {
    path.split('/').any(|s| !s.is_empty() && !s.starts_with(':'))
}

/// A path names a route when it has a literal segment. Placeholders alone
/// (`/${a}/${b}`) match every route of their length; a bare `/` is the root
/// only where the code says which verb it calls it with.
pub(crate) fn names_a_route(path: &str, verb_known: bool) -> bool {
    has_literal_segment(path) || (path == "/" && verb_known)
}

/// The HTTP calls a test's source makes, as (verb, normalized path). The verb
/// is None where the code does not say it next to the path.
pub fn http_calls_in_test(body: &str) -> Vec<(Option<String>, String)> {
    let mut calls = Vec::new();
    for c in VERB_AND_PATH.captures_iter(body) {
        if let Some(path) = normalize_test_path(&c[2]) {
            if names_a_route(&path, true) {
                calls.push((Some(c[1].to_string()), path));
            }
        }
    }
    for c in PATH_LITERAL.captures_iter(body) {
        let Some(path) = normalize_test_path(&c[1]) else {
            continue;
        };
        let whole = c.get(0).unwrap();
        let mut from = whole.start().saturating_sub(40);
        while !body.is_char_boundary(from) {
            from -= 1;
        }
        let before = &body[from..whole.start()];
        // The rest of the statement, where a call's options name its verb:
        // `json("/x", { method: "PUT" })`.
        let mut to = (whole.end() + 200).min(body.len());
        while !body.is_char_boundary(to) {
            to += 1;
        }
        let rest = &body[whole.end()..to];
        let rest = &rest[..rest.find(';').unwrap_or(rest.len())];
        let verb = if let Some(v) = VERB_BEFORE.captures(before) {
            Some(v[1].to_uppercase())
        } else if let Some(v) = crate::lang::queries::http_method_option(rest) {
            Some(v)
        } else if OPTIONS_CALL_BEFORE.is_match(before) {
            Some("GET".to_string())
        } else {
            None
        };
        // A full URL, or one on a `${base}`, with no verb beside it is data
        // (a server's address in a config), not a call the test makes.
        let raw = &c[1];
        if verb.is_none() && (raw.contains("://") || !raw.starts_with('/')) {
            continue;
        }
        if names_a_route(&path, verb.is_some()) {
            calls.push((verb, path));
        }
    }
    calls
}

fn segments(path: &str) -> Vec<&str> {
    path.split('/').filter(|s| !s.is_empty()).collect()
}

/// A called path's segment reaches an endpoint's segment when they are the
/// same, or the endpoint's is a parameter. A parameter in the called path
/// (`/users/${id}`) names no particular route, so it does not reach a
/// literal one (`/users/search`).
fn segment_matches(f: &str, b: &str) -> bool {
    f == b || b.starts_with(':')
}

fn literal_segments(path: &str) -> usize {
    segments(path).iter().filter(|s| !s.starts_with(':')).count()
}

/// Of the routes a path reaches (indexes, with each one's endpoint and
/// normalized path from `at`), the ones a router picks: for each verb, those
/// with the most literal segments. `/tasks/types` reaches `/tasks/types`,
/// not also `/tasks/:id`.
fn most_specific<'a>(found: Vec<usize>, at: impl Fn(usize) -> (&'a NodeData, &'a str)) -> Vec<usize> {
    let mut best: HashMap<Option<String>, usize> = HashMap::new();
    for &i in &found {
        let (ep, path) = at(i);
        let most = best.entry(endpoint_http_verb(ep)).or_insert(0);
        *most = (*most).max(literal_segments(path));
    }
    found
        .into_iter()
        .filter(|&i| {
            let (ep, path) = at(i);
            best.get(&endpoint_http_verb(ep)) == Some(&literal_segments(path))
        })
        .collect()
}

/// Whether an endpoint is registered on the application itself
/// (`app.get("/x")`): its name is then its whole path, with no mount prefix
/// the parser could have missed.
fn on_the_app(ep: &NodeData) -> bool {
    ep.meta
        .get("object")
        .is_some_and(|o| matches!(o.as_str(), "app" | "server" | "fastify"))
}

/// The HTTP verb an endpoint answers, read through the framework's spelling
/// (`HttpGet`, `MapGet`, `'POST'`). None when it answers any (`HandleFunc`, `use`).
fn endpoint_http_verb(ep: &NodeData) -> Option<String> {
    let v = ep.meta.get("verb")?.to_uppercase();
    let v = v.trim_matches(['\'', '"']);
    let v = v
        .strip_prefix("HTTP")
        .or_else(|| v.strip_prefix("MAP"))
        .unwrap_or(v);
    matches!(v, "GET" | "POST" | "PUT" | "PATCH" | "DELETE" | "HEAD" | "OPTIONS")
        .then(|| v.to_string())
}

/// The routes a test's call to `path` reaches, as indexes into `routes`
/// ((endpoint, normalized path) pairs). An endpoint with the same path wins;
/// failing that, the longest endpoint path that ends `path` with at least one
/// literal segment: a router mounted under a prefix the parser did not
/// resolve is named without it (`/users` for a test's `/api/users`). A route
/// on the application itself has its whole path, so it is never such a tail.
/// Of several, the most specific (`most_specific`). `verbs` empty matches
/// any verb, and so does an endpoint that answers any.
pub fn endpoints_for_path(path: &str, verbs: &[String], routes: &[(&NodeData, String)]) -> Vec<usize> {
    let verb_ok = |ep: &NodeData| match endpoint_http_verb(ep) {
        Some(v) => verbs.is_empty() || verbs.iter().any(|tv| tv.eq_ignore_ascii_case(&v)),
        None => true,
    };
    let segs = segments(path);
    let reaches = |ep_segs: &[&str], tail: &[&str]| {
        tail.iter().zip(ep_segs).all(|(f, b)| segment_matches(f, b))
    };
    let at = |i: usize| (routes[i].0, routes[i].1.as_str());

    let exact: Vec<usize> = routes
        .iter()
        .enumerate()
        .filter(|(_, (ep, p))| verb_ok(ep) && paths_match(path, p))
        .map(|(i, _)| i)
        .collect();
    if !exact.is_empty() {
        return most_specific(exact, at);
    }

    let mut best = 0;
    let mut found = Vec::new();
    for (i, (ep, p)) in routes.iter().enumerate() {
        let ep_segs = segments(p);
        if ep_segs.is_empty()
            || ep_segs.len() >= segs.len()
            || ep_segs.len() < best
            || !has_literal_segment(p)
            || on_the_app(ep)
            || !verb_ok(ep)
        {
            continue;
        }
        let tail = &segs[segs.len() - ep_segs.len()..];
        if reaches(&ep_segs, tail) {
            if ep_segs.len() > best {
                best = ep_segs.len();
                found.clear();
            }
            found.push(i);
        }
    }
    most_specific(found, at)
}

pub fn link_api_nodes<G: Graph>(graph: &mut G) -> Result<()> {
    // Collect requests and endpoints in a single pass
    let mut frontend_requests = Vec::new();
    let mut backend_endpoints = Vec::new();

    let request_nodes = graph.find_nodes_by_type(NodeType::Request);
    let endpoint_nodes = graph.find_nodes_by_type(NodeType::Endpoint);

    for node_data in request_nodes {
        if let Some(normalized_path) = normalize_frontend_path(&node_data.name) {
            frontend_requests.push((node_data, normalized_path));
        }
    }

    for node_data in endpoint_nodes {
        if let Some(normalized_path) = normalize_backend_path(&node_data.name) {
            backend_endpoints.push((node_data, normalized_path));
        }
    }

    // Create edges between matching paths and verbs
    let mut i = 0;
    for (req, req_path) in frontend_requests {
        let matched: Vec<usize> = backend_endpoints
            .iter()
            .enumerate()
            .filter(|(_, (endpoint, normalized))| {
                // A call that is read as both a request and an endpoint
                // (`axios.post("/users", user)` has a route's shape) does not
                // request itself.
                !(req.file == endpoint.file && req.start == endpoint.start)
                    && paths_match(&req_path, normalized)
                    && verbs_match(&req, endpoint)
            })
            .map(|(j, _)| j)
            .collect();
        let at = |j: usize| (&backend_endpoints[j].0, backend_endpoints[j].1.as_str());
        for j in most_specific(matched, at) {
            let endpoint = &backend_endpoints[j].0;
            let edge = Edge::calls(NodeType::Request, &req, NodeType::Endpoint, endpoint);
            graph.add_edge(&edge);
            i += 1;
        }
    }
    info!("linked {} api nodes", i);

    Ok(())
}

pub fn normalize_frontend_path(path: &str) -> Option<String> {
    if path.starts_with("${") && path.ends_with("}") && !path[2..].contains("${") {
        return None;
    }

    let path_stripped = if let Some(pos) = path.find("://") {
        match path[pos + 3..].find('/') {
            Some(start) => path[pos + 3 + start..].to_string(),
            None => String::new(),
        }
    } else {
        path.to_string()
    };

    let path_part = if path_stripped.starts_with("${") {
        if let Some(close_brace) = path_stripped.find('}') {
            &path_stripped[close_brace + 1..]
        } else {
            return None;
        }
    } else {
        &path_stripped
    };

    let re = Regex::new(r"\$\{[^}]+\}").ok()?;
    let mut normalized = re
        .replace_all(path_part, ":param")
        .to_string()
        .trim_start_matches('/')
        .to_string();
    // A query string or fragment is not part of the route:
    // `/index/packages?q=${q}` is `/index/packages`.
    if let Some(cut) = normalized.find(['?', '#']) {
        normalized.truncate(cut);
    }
    if normalized.ends_with('/') {
        normalized.pop();
    }

    // A path the code builds from placeholders alone (`${workflow}/${runId}`,
    // `${base}${path}`) names no route: every placeholder matches any segment,
    // so it would link to every endpoint of its length.
    if path.contains("${") && !normalized.split('/').any(|s| !s.is_empty() && s != ":param") {
        return None;
    }

    Some(format!("/{}", normalized))
}

/// The ways a framework writes a path parameter, compiled once: this runs for
/// every endpoint on every request lookup, and compiling them on each call was
/// most of the time linking a large repo's calls took.
static BACKEND_PARAM_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        r"<[^>]*:?[^>]+>",
        r":[^/]+",
        r"\{[^}]+\}",
        r"\([^)]+\)",
        r"\{[^}]+\?\}",
        r"\[\.\.\.[^\]]+\]",
        r"\[[^\]]+\]",
    ]
    .iter()
    .filter_map(|pattern| match Regex::new(pattern) {
        Ok(re) => Some(re),
        Err(err) => {
            tracing::warn!(
                "Failed to compile backend path regex '{}': {}",
                pattern,
                err
            );
            None
        }
    })
    .collect()
});

pub fn normalize_backend_path(path: &str) -> Option<String> {
    let mut normalized = path.to_string();
    for re in BACKEND_PARAM_PATTERNS.iter() {
        normalized = re.replace_all(&normalized, ":param").to_string();
    }

    // Remove trailing slashes except for root path
    if normalized.len() > 1 && normalized.ends_with('/') {
        normalized.pop();
    }

    // Ensure the path starts with /
    if !normalized.starts_with('/') {
        return Some(format!("/{}", normalized));
    }

    Some(normalized)
}

pub fn verbs_match(req: &NodeData, endpoint: &NodeData) -> bool {
    match (req.meta.get("verb"), endpoint.meta.get("verb")) {
        (Some(req_verb), Some(endpoint_verb)) => {
            req_verb.to_uppercase() == endpoint_verb.to_uppercase()
        }
        _ => false,
    }
}

/// Whether a called path reaches a route of the same length, segment by
/// segment (`segment_matches`).
pub fn paths_match(frontend_path: &str, backend_path: &str) -> bool {
    let called = segments(frontend_path);
    let route = segments(backend_path);
    called.len() == route.len()
        && called.iter().zip(&route).all(|(f, b)| segment_matches(f, b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::graphs::Node;

    #[test]
    fn test_normalize_frontend_path() {
        assert_eq!(
            normalize_frontend_path("${ROOT}/api/user/${id}"),
            Some("/api/user/:param".to_string())
        );
        assert_eq!(
            normalize_frontend_path("${SOME_CONSTANT}/user/${id}"),
            Some("/user/:param".to_string())
        );
        assert_eq!(normalize_frontend_path("${ENDPOINTS.something}"), None);
        assert_eq!(
            normalize_frontend_path("http://localhost:3000/api/user/${id}"),
            Some("/api/user/:param".to_string())
        );
        assert_eq!(
            normalize_frontend_path("http://localhost:8080/api/items"),
            Some("/api/items".to_string())
        );
        assert_eq!(
            normalize_frontend_path("https://api.example.com/users/${id}"),
            Some("/users/:param".to_string())
        );
        // Placeholders alone name no route.
        assert_eq!(normalize_frontend_path("${workflow}/${runId}"), None);
        assert_eq!(normalize_frontend_path("${voice.url}${path}"), None);
        assert_eq!(normalize_frontend_path("http://localhost${path}"), None);
        assert_eq!(normalize_frontend_path("${API}/${a}/${b}"), None);
        assert_eq!(normalize_frontend_path("/"), Some("/".to_string()));
        // A query string or fragment is not part of the route.
        assert_eq!(
            normalize_frontend_path("${indexUrl}/index/packages?q=${q}"),
            Some("/index/packages".to_string())
        );
        assert_eq!(
            normalize_frontend_path("/api/bounties?${params.toString()}"),
            Some("/api/bounties".to_string())
        );
        assert_eq!(normalize_frontend_path("${base}?q=${q}"), None);
        assert_eq!(
            normalize_frontend_path("${API}/users/${id}"),
            Some("/users/:param".to_string())
        );
    }

    #[test]
    fn test_http_calls_in_test() {
        let calls = |body: &str| http_calls_in_test(body);
        let one = |verb: Option<&str>, path: &str| vec![(verb.map(String::from), path.to_string())];

        assert_eq!(calls(r#"request(app).get("/api/users/1")"#), one(Some("GET"), "/api/users/1"));
        assert_eq!(calls(r#"post "/people/#{person.id}/articles", params: p"#), one(Some("POST"), "/people/:param/articles"));
        assert_eq!(calls(r#"http.NewRequest("DELETE", "/health", nil)"#), one(Some("DELETE"), "/health"));
        assert_eq!(
            calls(r#"fetch("http://localhost:3000/api/orders?id=1", { method: "PUT" })"#),
            one(Some("PUT"), "/api/orders")
        );
        // A leading placeholder is the base URL.
        assert_eq!(calls(r#"await fetch(`${base}/api/items`)"#), one(Some("GET"), "/api/items"));
        assert_eq!(calls(r##"get "#{base_url}/#{person.id}""##), Vec::new());
        assert_eq!(calls(r#"fetch("http://localhost/api/items")"#), one(Some("GET"), "/api/items"));
        assert_eq!(calls(r#"describe "DELETE /people/:id" do"#), one(Some("DELETE"), "/people/:param"));
        assert_eq!(calls(r#"let(:endpoint) { "/api/v1/profile" }"#), one(None, "/api/v1/profile"));
        // A slash alone, or placeholders alone, name no route.
        assert_eq!(calls(r#"path.split("/")"#), Vec::new());
        assert_eq!(calls(r#"get "/#{kind}/#{id}""#), Vec::new());
        // `budget(` is not a GET.
        assert_eq!(calls(r#"budget("/plans")"#), one(None, "/plans"));
        assert_eq!(calls(r#"client.GetAsync("/api/products/search?q=x")"#), one(Some("GET"), "/api/products/search"));
        assert_eq!(calls(r#"client.PostAsJsonAsync("/api/auth/login", body)"#), one(Some("POST"), "/api/auth/login"));
        assert_eq!(calls(r#"app.request("/public-view", { method: "PUT" })"#), one(Some("PUT"), "/public-view"));
        assert_eq!(calls(r#"app.request("/public-view")"#), one(Some("GET"), "/public-view"));
        assert_eq!(calls(r#"await post(strut, `/workflows/${w}/run`, body)"#), one(Some("POST"), "/workflows/:param/run"));
        // An address in data is not a call.
        assert_eq!(calls(r#"{ name: "hive", url: "https://hive.test/mcp" }"#), Vec::new());
        assert_eq!(calls(r#"json({ urls: [`${indexUrl}/index/catalog`] })"#), Vec::new());
        assert_eq!(calls(r#"json("/tasks/x", { method: "PATCH" }); get("/y")"#)[0], (Some("PATCH".to_string()), "/tasks/x".to_string()));
    }

    #[test]
    fn test_endpoints_for_path() {
        let ep = |name: &str, verb: &str| {
            let mut nd = NodeData::name_file(name, "routes.ts");
            nd.meta.insert("verb".to_string(), verb.to_string());
            nd
        };
        let eps = vec![
            ep("/users", "GET"),
            ep("/users/:id", "GET"),
            ep("/users/search", "GET"),
            ep("/admin/users", "GET"),
            ep("/health", "HandleFunc"),
            ep("search", "HttpGet"),
        ];
        let routes: Vec<(&NodeData, String)> = eps
            .iter()
            .map(|e| (e, normalize_backend_path(&e.name).unwrap()))
            .collect();
        let get = vec!["GET".to_string()];
        let names = |found: Vec<usize>| -> Vec<&str> {
            found.into_iter().map(|i| eps[i].name.as_str()).collect()
        };

        assert_eq!(names(endpoints_for_path("/users/7", &get, &routes)), vec!["/users/:id"]);
        // A router mounted under a prefix: the longest endpoint that ends the path.
        assert_eq!(names(endpoints_for_path("/api/admin/users", &get, &routes)), vec!["/admin/users"]);
        // A parameter in the test's path is no particular route.
        assert_eq!(names(endpoints_for_path("/users/:param", &get, &routes)), vec!["/users/:id"]);
        // The verb has to agree: HttpGet is GET, HandleFunc answers any.
        assert!(endpoints_for_path("/users", &["POST".to_string()], &routes).is_empty());
        assert_eq!(names(endpoints_for_path("/health", &["POST".to_string()], &routes)), vec!["/health"]);
        assert_eq!(names(endpoints_for_path("/api/products/search", &get, &routes)), vec!["search"]);
    }

    #[test]
    fn test_link_api_nodes_skips_its_own_call() -> Result<()> {
        use crate::lang::graphs::ArrayGraph;
        let mut graph = ArrayGraph::new(String::new(), Language::Typescript);

        // `axios.post("/users", user)` is read as a request and, by its shape,
        // as an endpoint on the same line: it does not request itself.
        let mut req = NodeData::name_file_start("/users", "src/api.ts", 7);
        req.meta.insert("verb".to_string(), "POST".to_string());
        let mut own = NodeData::name_file_start("/users", "src/api.ts", 7);
        own.meta.insert("verb".to_string(), "POST".to_string());
        let mut route = NodeData::name_file_start("/users", "src/routes.ts", 3);
        route.meta.insert("verb".to_string(), "POST".to_string());

        graph.nodes.push(Node::new(NodeType::Request, req));
        graph.nodes.push(Node::new(NodeType::Endpoint, own));
        graph.nodes.push(Node::new(NodeType::Endpoint, route));

        link_api_nodes(&mut graph)?;

        assert_eq!(graph.edges.len(), 1);
        assert_eq!(graph.edges[0].target.node_data.file, "src/routes.ts");
        Ok(())
    }

    #[test]
    fn test_normalize_backend_path() {
        let test_cases = vec![
            // Express.js/Rails
            ("api/users/:id", "/api/users/:param"),
            ("/users/:userId/posts/:postId", "/users/:param/posts/:param"),
            // Flask/FastAPI
            ("/api/users/<id>", "/api/users/:param"),
            ("/api/users/<int:id>", "/api/users/:param"),
            // Go/Rust
            ("/api/users/{id}", "/api/users/:param"),
            (
                "/users/{userId}/posts/{postId}",
                "/users/:param/posts/:param",
            ),
            // Optional parameters
            ("/api/users/(id)", "/api/users/:param"),
            ("/api/users/{id?}", "/api/users/:param"),
            // Trailing slashes
            ("/api/users/", "/api/users"),
            ("/", "/"),
        ];

        for (input, expected) in test_cases {
            assert_eq!(
                normalize_backend_path(input),
                Some(expected.to_string()),
                "Failed for input: {}",
                input
            );
        }
    }

    #[test]
    fn test_paths_match() {
        assert!(paths_match("/api/user/:param", "/api/user/:id"));
        assert!(paths_match("/api/users/123", "/api/users/:id"));
        assert!(!paths_match("/api/user/:param", "/api/posts/:id"));
        assert!(!paths_match("/user/:param", "/api/user/:id"));
        assert!(!paths_match("/api/user/:param/extra", "/api/user/:id"));
        let normalized = normalize_backend_path("/api/users/{id}").unwrap();
        assert!(paths_match("/api/users/123", &normalized));
        assert!(!paths_match("/api/users/123", "/api/users/{id}"));
    }

    #[test]
    fn test_link_api_nodes() -> Result<()> {
        use crate::lang::graphs::ArrayGraph;
        let mut graph = ArrayGraph::new(String::new(), Language::Typescript);

        // Valid matching pair
        let mut req1 = NodeData::name_file("api/user/${id}", "src/components/User.tsx");
        req1.meta.insert("verb".to_string(), "GET".to_string());

        let mut endpoint1 = NodeData::name_file("/api/user/:id", "src/routes/user.ts");
        endpoint1.meta.insert("verb".to_string(), "GET".to_string());

        // Non-matching pair (different verbs)
        let mut req2 = NodeData::name_file("/api/posts/${id}", "src/components/Post.tsx");
        req2.meta.insert("verb".to_string(), "POST".to_string());

        let mut endpoint2 = NodeData::name_file("/api/posts/:id", "src/routes/posts.ts");
        endpoint2.meta.insert("verb".to_string(), "GET".to_string());

        // Add nodes to graph
        graph.nodes.push(Node::new(NodeType::Request, req1));
        graph.nodes.push(Node::new(NodeType::Request, req2));
        graph.nodes.push(Node::new(NodeType::Endpoint, endpoint1));
        graph.nodes.push(Node::new(NodeType::Endpoint, endpoint2));

        link_api_nodes(&mut graph)?;

        // Should only create one edge for the matching pair
        assert_eq!(graph.edges.len(), 1);

        Ok(())
    }
}

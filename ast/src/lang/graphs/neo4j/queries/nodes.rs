use super::edges::add_edge_query;
use crate::lang::{
    helpers::*,
    migration::{update_endpoint_name_query, update_endpoint_relationships_query},
    Edge, Node, NodeData, NodeType, Operand, TestFilters,
};
use crate::utils::create_node_key;
use neo4rs::{BoltMap, BoltType};
/// Keys the ON MATCH change-detection ignores (identity / per-build values).
const UPDATED_AT_IGNORED_KEYS: &str = "['ref_id','node_key','namespace','token_count']";

/// Removes system-owned timestamps a caller may have put in node data/meta so
/// they can never reach `$properties`; the query stamps them from `$now`.
fn strip_system_stamps(properties: &mut BoltMap) {
    for key in ["updated_at", "date_added_to_graph"] {
        properties.value.retain(|k, _| k.value.as_str() != key);
    }
}

pub struct NodeQueryBuilder {
    node_type: NodeType,
    node_data: NodeData,
}

impl NodeQueryBuilder {
    pub fn new(node_type: &NodeType, node_data: &NodeData) -> Self {
        Self {
            node_type: node_type.clone(),
            node_data: node_data.clone(),
        }
    }

    pub fn build(&self) -> (String, BoltMap) {
        let mut properties: BoltMap = (&self.node_data).into();
        let ref_id = if std::env::var("TEST_REF_ID").is_ok() {
            "test_ref_id".to_string()
        } else {
            uuid::Uuid::new_v4().to_string()
        };

        boltmap_insert_str(&mut properties, "ref_id", &ref_id);

        let node_key = create_node_key(&Node::new(self.node_type.clone(), self.node_data.clone()));
        boltmap_insert_str(&mut properties, "node_key", &node_key);

        let token_count = calculate_token_count(&self.node_data.body).unwrap_or(0);
        boltmap_insert_int(&mut properties, "token_count", token_count);

        // `Data_Bank` — the node's search text — is seeded from the name so a
        // streamed node is searchable at once, and set ONCE on create, like
        // `date_added_to_graph` below: a later writer (strut's embedding pass,
        // jarvis) composes the richer text from the type's Schema `index`
        // fields, and a re-ingest must not reset it to the bare name. So it
        // stays out of `$properties` (which ON MATCH applies) and is read
        // from the map's `name` under ON CREATE alone.
        let data_bank_clause = if self.node_data.name.is_empty() {
            ""
        } else {
            ", node.Data_Bank = $properties.name"
        };

        // Add default namespace during node creation (fixes real-time streaming)
        boltmap_insert_str(&mut properties, "namespace", "default");
        strip_system_stamps(&mut properties);

        // println!("[NodeQueryBuilder] node_key: {}", node_key);

        // `date_added_to_graph` is set ONCE on create (epoch-ms Integer via
        // the shared `now_epoch_ms` helper bound in executor.rs). It is
        // deliberately absent from ON MATCH: re-ingesting an existing node
        // must not re-stamp its creation time. The binder attaches `$now`
        // for any query containing `$properties` + `$now`, so set-once here
        // relies on this query text alone — see the tests below.
        // `updated_at` is system-stamped (epoch-ms Integer, same source as
        // `date_added_to_graph`): on create alongside it, and on match only
        // when something actually changed (or the node has none yet). It is
        // computed BEFORE `+= $properties` so it compares against stored
        // values; ref_id (fresh uuid per build) and the system keys are
        // ignored by the comparison. A caller-supplied `updated_at` is
        // stripped from `$properties` above and can never win.
        let query = format!(
            "MERGE (node:{}:{} {{node_key: $node_key}})
         ON CREATE SET node += $properties, node.date_added_to_graph = $now, node.updated_at = $now{}
         ON MATCH SET node.updated_at = CASE
             WHEN node.updated_at IS NULL OR any(k IN keys($properties) WHERE NOT k IN {} AND coalesce(node[k] <> $properties[k], true))
             THEN $now ELSE node.updated_at END,
             node += $properties
         Return node",
            self.node_type.to_string(),
            DATA_BANK,
            data_bank_clause,
            UPDATED_AT_IGNORED_KEYS,
        );

        (query, properties)
    }

    pub fn build_stream(&self) -> (String, BoltMap) {
        let mut properties: BoltMap = (&self.node_data).into();
        let ref_id = if std::env::var("TEST_REF_ID").is_ok() {
            "test_ref_id".to_string()
        } else {
            uuid::Uuid::new_v4().to_string()
        };

        boltmap_insert_str(&mut properties, "ref_id", &ref_id);

        let node_key = create_node_key(&Node::new(self.node_type.clone(), self.node_data.clone()));
        boltmap_insert_str(&mut properties, "node_key", &node_key);

        let token_count = calculate_token_count(&self.node_data.body).unwrap_or(0);
        boltmap_insert_int(&mut properties, "token_count", token_count);

        // Add Data_Bank property during node creation (fixes real-time streaming)
        if !self.node_data.name.is_empty() {
            boltmap_insert_str(&mut properties, "Data_Bank", &self.node_data.name);
        }

        // Add default namespace during node creation (fixes real-time streaming)
        boltmap_insert_str(&mut properties, "namespace", "default");
        strip_system_stamps(&mut properties);

        // println!("[NodeQueryBuilder] node_key: {}", node_key);

        let query = format!(
            "MERGE (node:{}:{} {{node_key: $node_key}})
         ON CREATE SET node += $properties, node.date_added_to_graph = $now, node.updated_at = $now
         Return node",
            self.node_type.to_string(),
            DATA_BANK,
        );

        (query, properties)
    }
}

pub fn add_node_query(node_type: &NodeType, node_data: &NodeData) -> (String, BoltMap) {
    NodeQueryBuilder::new(node_type, node_data).build()
}

pub fn add_node_query_stream(node_type: &NodeType, node_data: &NodeData) -> (String, BoltMap) {
    NodeQueryBuilder::new(node_type, node_data).build_stream()
}

pub fn add_node_with_parent_query(
    node_type: &NodeType,
    node_data: &NodeData,
    parent_type: &NodeType,
    parent_file: &str,
) -> Vec<(String, BoltMap)> {
    let mut queries = Vec::new();

    queries.push(add_node_query(node_type, node_data));

    let mut params = BoltMap::new();
    boltmap_insert_str(&mut params, "node_name", &node_data.name);
    boltmap_insert_str(&mut params, "node_file", &node_data.file);
    boltmap_insert_int(&mut params, "node_start", node_data.start as i64);
    boltmap_insert_str(&mut params, "parent_file", parent_file);

    let query_str = format!(
        "MATCH (parent:{} {{file: $parent_file}})
         MATCH (node:{} {{name: $node_name, file: $node_file, start: $node_start}})
         MERGE (parent)-[:CONTAINS]->(node)",
        parent_type.to_string(),
        node_type.to_string()
    );

    queries.push((query_str, params));
    queries
}
pub fn add_functions_query(
    function_node: &NodeData,
    method_of: Option<&Operand>,
    reqs: &[NodeData],
    dms: &[Edge],
    trait_operand: Option<&Edge>,
    return_types: &[Edge],
    nested_in: &[Edge],
) -> Vec<(String, BoltMap)> {
    let mut queries = Vec::new();

    queries.push(add_node_query(&NodeType::Function, function_node));

    let mut params = BoltMap::new();
    boltmap_insert_str(&mut params, "function_name", &function_node.name);
    boltmap_insert_str(&mut params, "function_file", &function_node.file);
    boltmap_insert_int(&mut params, "function_start", function_node.start as i64);

    let query_str = format!(
        "MATCH (function:Function {{name: $function_name, file: $function_file, start: $function_start}}),
               (file:File {{file: $function_file}})
         MERGE (file)-[:CONTAINS]->(function)"
    );
    queries.push((query_str, params));

    if let Some(operand) = method_of {
        let edge = (*operand).clone().into();
        queries.push(add_edge_query(&edge));
    }

    if let Some(edge) = trait_operand {
        queries.push(add_edge_query(edge));
    }

    for edge in return_types {
        queries.push(add_edge_query(edge));
    }

    for req in reqs {
        queries.push(add_node_query(&NodeType::Request, req));

        let mut params = BoltMap::new();
        boltmap_insert_str(&mut params, "function_name", &function_node.name);
        boltmap_insert_str(&mut params, "function_file", &function_node.file);
        boltmap_insert_int(&mut params, "function_start", function_node.start as i64);
        boltmap_insert_str(&mut params, "req_name", &req.name);
        boltmap_insert_str(&mut params, "req_file", &req.file);
        boltmap_insert_int(&mut params, "req_start", req.start as i64);
        let query_str = format!(
            "MATCH (function:Function {{name: $function_name, file: $function_file, start: $function_start}}),
                   (request:Request {{name: $req_name, file: $req_file, start: $req_start}})
             MERGE (function)-[:CALLS]->(request)"
        );
        queries.push((query_str, params));
    }

    for dm_edge in dms {
        queries.push(add_edge_query(dm_edge));
    }
    for ne_edge in nested_in {
        queries.push(add_edge_query(ne_edge));
    }
    queries
}

pub fn add_page_query(page_data: &NodeData, edge_opt: &Option<Edge>) -> Vec<(String, BoltMap)> {
    let mut queries = Vec::new();

    queries.push(add_node_query(&NodeType::Page, page_data));

    if let Some(edge) = edge_opt {
        queries.push(add_edge_query(edge));
    }

    queries
}

pub fn add_pages_query(pages: &[(NodeData, Vec<Edge>)]) -> Vec<(String, BoltMap)> {
    let mut queries = Vec::new();

    for (page_data, edges) in pages {
        queries.push(add_node_query(&NodeType::Page, page_data));

        for edge in edges {
            queries.push(add_edge_query(edge));
        }
    }

    queries
}
pub fn add_instance_of_query(instance: &NodeData, class_name: &str) -> (String, BoltMap) {
    let mut params = BoltMap::new();
    boltmap_insert_str(&mut params, "instance_name", &instance.name);
    boltmap_insert_str(&mut params, "instance_file", &instance.file);
    boltmap_insert_int(&mut params, "instance_start", instance.start as i64);
    boltmap_insert_str(&mut params, "class_name", class_name);

    let query = "MATCH (instance:Instance {name: $instance_name, file: $instance_file, start: $instance_start}), 
                       (class:Class {name: $class_name}) 
                 MERGE (instance)-[:OF]->(class)";

    (query.to_string(), params)
}

pub fn add_endpoints_query(endpoints: &[(NodeData, Option<Edge>)]) -> Vec<(String, BoltMap)> {
    let mut queries = Vec::new();

    for (endpoint_data, handler_edge) in endpoints {
        queries.push(add_node_query(&NodeType::Endpoint, endpoint_data));

        if let Some(edge) = handler_edge {
            queries.push(add_edge_query(edge));
        }
    }

    queries
}

pub fn add_instance_contains_query(instance: &NodeData) -> (String, BoltMap) {
    let mut params = BoltMap::new();
    boltmap_insert_str(&mut params, "instance_name", &instance.name);
    boltmap_insert_str(&mut params, "instance_file", &instance.file);
    boltmap_insert_int(&mut params, "instance_start", instance.start as i64);

    let query = "MATCH (file:File {file: $instance_file}),
                       (instance:Instance {name: $instance_name, file: $instance_file, start: $instance_start})
                 MERGE (file)-[:CONTAINS]->(instance)";

    (query.to_string(), params)
}

pub fn find_nodes_by_type_query(node_type: &NodeType) -> (String, BoltMap) {
    let mut params = BoltMap::new();
    boltmap_insert_str(&mut params, "node_type", &node_type.to_string());

    let query = format!(
        "MATCH (n:{}) 
         RETURN n",
        node_type.to_string()
    );

    (query, params)
}
pub fn find_nodes_by_name_query(node_type: &NodeType, name: &str, root: &str) -> (String, BoltMap) {
    let mut param = BoltMap::new();
    param
        .value
        .insert("name".into(), BoltType::String(name.into()));
    param
        .value
        .insert("root".into(), BoltType::String(root.into()));

    let query = format!(
        "MATCH (n:{}) 
                       WHERE n.name = $name
                       AND n.file STARTS WITH $root
                       RETURN n",
        node_type.to_string()
    );

    (query, param)
}

pub fn find_node_by_name_file_query(
    node_type: &NodeType,
    name: &str,
    file: &str,
) -> (String, BoltMap) {
    let mut params = BoltMap::new();
    boltmap_insert_str(&mut params, "name", name);
    boltmap_insert_str(&mut params, "file", file);

    let query = format!(
        "MATCH (n:{}) 
                       WHERE n.name = $name AND n.file = $file 
                       RETURN n",
        node_type.to_string()
    );

    (query, params)
}

pub fn find_nodes_by_file_pattern_query(
    node_type: &NodeType,
    file_pattern: &str,
) -> (String, BoltMap) {
    let mut params = BoltMap::new();
    boltmap_insert_str(&mut params, "file_pattern", file_pattern);
    let query = format!(
        "MATCH (n:{}) 
                       WHERE n.file CONTAINS $file_pattern 
                       RETURN n",
        node_type.to_string()
    );

    (query, params)
}

pub fn find_nodes_by_name_contains_query(
    node_type: &NodeType,
    name_part: &str,
) -> (String, BoltMap) {
    let mut params = BoltMap::new();
    boltmap_insert_str(&mut params, "name_part", name_part);

    let query = format!(
        "MATCH (n:{}) 
         WHERE n.name CONTAINS $name_part 
         RETURN n",
        node_type.to_string()
    );

    (query, params)
}
pub fn find_nodes_in_range_query(node_type: &NodeType, file: &str, row: u32) -> (String, BoltMap) {
    let mut params = BoltMap::new();
    boltmap_insert_str(&mut params, "file", file);
    boltmap_insert_int(&mut params, "row", row as i64);

    let query = format!(
        "MATCH (n:{})
         WHERE n.file = $file AND
               toInteger(n.start) <= toInteger($row) AND
               toInteger(n.end) >= toInteger($row)
         RETURN n",
        node_type.to_string()
    );

    (query, params)
}
pub fn find_node_at_query(node_type: &NodeType, file: &str, line: u32) -> (String, BoltMap) {
    let mut params = BoltMap::new();
    boltmap_insert_str(&mut params, "node_type", &node_type.to_string());
    boltmap_insert_str(&mut params, "file", file);
    boltmap_insert_int(&mut params, "line", line as i64);

    let query = format!(
        "MATCH (n:{}) 
         WHERE n.file = $file AND 
               toInteger(n.start) <= toInteger($line) AND 
               toInteger(n.end) >= toInteger($line)
         RETURN n",
        node_type.to_string()
    );

    (query, params)
}

pub fn all_node_keys_query() -> String {
    "MATCH (n) WHERE n.node_key IS NOT NULL RETURN n.node_key as node_key".to_string()
}

pub fn filter_out_nodes_without_children_query(
    parent_type: NodeType,
    child_type: NodeType,
    _child_meta_key: &str,
) -> (String, BoltMap) {
    let mut params = BoltMap::new();

    boltmap_insert_str(&mut params, "parent_type", &parent_type.to_string());
    boltmap_insert_str(&mut params, "child_type", &child_type.to_string());

    let query = format!(
        "MATCH (parent:{})
        WHERE NOT EXISTS {{
            MATCH (parent)-[:OPERAND]->(child:{})
        }}
        AND NOT EXISTS {{
            MATCH (instance:Instance)-[:OF]->(parent)
        }}
        DETACH DELETE parent",
        parent_type.to_string(),
        child_type.to_string()
    );

    (query, params)
}

pub fn remove_node_query(node_type: NodeType, node_data: &NodeData) -> (String, BoltMap) {
    let mut params = BoltMap::new();
    boltmap_insert_str(&mut params, "name", &node_data.name);
    boltmap_insert_str(&mut params, "file", &node_data.file);
    boltmap_insert_int(&mut params, "start", node_data.start as i64);

    let verb_clause = if node_type == NodeType::Endpoint {
        if let Some(verb) = node_data.meta.get("verb") {
            boltmap_insert_str(&mut params, "verb", verb);
            "AND n.verb = $verb"
        } else {
            ""
        }
    } else {
        ""
    };

    let query = format!(
        "MATCH (n:{} {{name: $name, file: $file, start: $start}})
         WHERE true {}
         DETACH DELETE n",
        node_type.to_string(),
        verb_clause
    );

    (query, params)
}

pub fn find_group_function_query(group_function_name: &str) -> (String, BoltMap) {
    let mut params = BoltMap::new();
    boltmap_insert_str(&mut params, "group_function_name", group_function_name);

    let query = "MATCH (n:Function) 
                 WHERE n.name = $group_function_name 
                 RETURN n";

    (query.to_string(), params)
}

pub fn find_top_level_functions_query() -> (String, BoltMap) {
    let query = format!(
        "MATCH (n:Function)
        WHERE {}
        RETURN n
    ",
        unique_functions_filters().join(" AND ")
    )
    .to_string();
    (query, BoltMap::new())
}

pub fn process_endpoint_groups_queries(
    groups_with_endpoints: &[(NodeData, Vec<NodeData>)],
) -> Vec<(String, BoltMap)> {
    let mut queries = Vec::new();

    for (group, endpoints) in groups_with_endpoints {
        for endpoint in endpoints {
            let new_name = format!("{}{}", group.name, endpoint.name);
            let mut new_node_data = endpoint.clone();
            new_node_data.name = new_name.clone();
            let new_key = create_node_key(&Node::new(NodeType::Endpoint, new_node_data));
            let endpoint_verb = endpoint.meta.get("verb").map(|v| v.as_str());

            queries.push(update_endpoint_name_query(
                &endpoint.name,
                &endpoint.file,
                endpoint_verb,
                &new_name,
                &new_key,
            ));

            queries.push(update_endpoint_relationships_query(
                &endpoint.name,
                &endpoint.file,
                endpoint_verb,
                &new_name,
            ));
        }
    }

    queries
}

pub fn get_muted_nodes_for_files_query(files: &[String]) -> (String, BoltMap) {
    let mut params = BoltMap::new();
    let files_list = files
        .iter()
        .map(|f| BoltType::String(f.clone().into()))
        .collect::<Vec<_>>();
    boltmap_insert_list(&mut params, "files", files_list);

    let query = "MATCH (n:Data_Bank) 
                 WHERE n.file IN $files
                 AND (n.is_muted = true OR n.is_muted = 'true')
                 WITH n, [label IN labels(n) WHERE label IN ['Function', 'Class', 'DataModel', 'Endpoint', 'Request', 'File', 'Directory', 'Repository', 'Language', 'Library', 'Import', 'Instance', 'Page', 'Var', 'UnitTest', 'IntegrationTest', 'E2eTest', 'Trait']][0] as node_type
                 WHERE node_type IS NOT NULL
                 RETURN node_type, n.name as name, n.file as file".to_string();

    (query, params)
}

pub fn restore_muted_status_query(identifiers: &[MutedNodeIdentifier]) -> (String, BoltMap) {
    let mut params = BoltMap::new();
    let identifier_maps: Vec<BoltType> = identifiers
        .iter()
        .map(|ident| {
            let mut map = BoltMap::new();
            boltmap_insert_str(&mut map, "node_type", &ident.node_type.to_string());
            boltmap_insert_str(&mut map, "name", &ident.name);
            boltmap_insert_str(&mut map, "file", &ident.file);
            BoltType::Map(map)
        })
        .collect();
    boltmap_insert_list(&mut params, "identifiers", identifier_maps);

    let query = "UNWIND $identifiers as ident
                 MATCH (n)
                 WHERE ident.node_type IN labels(n) 
                 AND n.name = ident.name 
                 AND n.file = ident.file
                 SET n.is_muted = true, n.updated_at = $now
                 RETURN count(n) as restored_count"
        .to_string();

    (query, params)
}

fn escape_cypher_str(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\'', "\\'")
}

pub fn query_nodes_with_count(
    node_types: &[NodeType],
    offset: usize,
    limit: usize,
    sort_by_test_count: bool,
    coverage_filter: Option<&str>,
    body_length: bool,
    line_count: bool,
    repo: Option<&str>,
    test_filters: Option<TestFilters>,
    search: Option<&str>,
    is_muted: Option<bool>,
) -> (String, BoltMap) {
    let mut params = BoltMap::new();
    boltmap_insert_int(&mut params, "offset", offset as i64);
    boltmap_insert_int(&mut params, "limit", limit as i64);

    let node_types_list = node_types
        .iter()
        .map(|n| BoltType::String(n.to_string().into()))
        .collect::<Vec<_>>();

    boltmap_insert_list(&mut params, "node_types", node_types_list);

    if let Some(search_term) = search {
        boltmap_insert_str(&mut params, "search", search_term);
    }

    let ignore_dirs = test_filters
        .as_ref()
        .map(|f| f.ignore_dirs.clone())
        .unwrap_or_default();

    // Ends on the start line: nodes in one file can share a name (a route
    // file's GET and POST), and a tie orders differently from one page's
    // query to the next, so a node could show on two pages or on none.
    let order_clause = if body_length {
        "ORDER BY size(n.body) DESC, n.name ASC, n.file ASC, n.start ASC"
    } else if line_count {
        "ORDER BY (n.end - n.start) DESC, n.name ASC, n.file ASC, n.start ASC"
    } else if sort_by_test_count {
        "ORDER BY test_count DESC, n.name ASC, n.file ASC, n.start ASC"
    } else {
        "ORDER BY n.name ASC, n.file ASC, n.start ASC"
    };

    let (test_match_clauses, test_count_expr) = if let Some(filters) = &test_filters {
        let has_filters = !filters.unit_regexes.is_empty()
            || !filters.integration_regexes.is_empty()
            || !filters.e2e_regexes.is_empty();

        if has_filters {
            let mut clauses = Vec::new();
            let mut count_parts = Vec::new();

            if !filters.unit_regexes.is_empty() {
                let regex_conditions: Vec<String> = filters
                    .unit_regexes
                    .iter()
                    .map(|r| format!("ut.file =~ '{}'", escape_cypher_str(r)))
                    .collect();
                clauses.push(format!(
                    "OPTIONAL MATCH (ut:UnitTest)-[:CALLS]->(n) WHERE {}",
                    regex_conditions.join(" OR ")
                ));
                count_parts.push("COUNT(DISTINCT ut)");
            }

            if !filters.integration_regexes.is_empty() {
                let regex_conditions: Vec<String> = filters
                    .integration_regexes
                    .iter()
                    .map(|r| format!("it.file =~ '{}'", escape_cypher_str(r)))
                    .collect();
                clauses.push(format!(
                    "OPTIONAL MATCH (it:IntegrationTest)-[:CALLS]->(n) WHERE {}",
                    regex_conditions.join(" OR ")
                ));
                count_parts.push("COUNT(DISTINCT it)");
            }

            if !filters.e2e_regexes.is_empty() {
                let regex_conditions: Vec<String> = filters
                    .e2e_regexes
                    .iter()
                    .map(|r| format!("et.file =~ '{}'", escape_cypher_str(r)))
                    .collect();
                clauses.push(format!(
                    "OPTIONAL MATCH (et:E2etest)-[:CALLS]->(n) WHERE {}",
                    regex_conditions.join(" OR ")
                ));
                count_parts.push("COUNT(DISTINCT et)");
            }

            let test_count = if count_parts.is_empty() {
                "0".to_string()
            } else {
                count_parts.join(" + ")
            };

            (clauses.join("\n         "), test_count)
        } else {
            (
                "OPTIONAL MATCH (test)-[:CALLS]->(n) WHERE test:UnitTest OR test:IntegrationTest OR test:E2etest".to_string(),
                "count(DISTINCT test)".to_string(),
            )
        }
    } else {
        (
            "OPTIONAL MATCH (test)-[:CALLS]->(n) WHERE test:UnitTest OR test:IntegrationTest OR test:E2etest".to_string(),
            "count(DISTINCT test)".to_string(),
        )
    };

    let coverage_where = match coverage_filter {
        Some("tested") => "WHERE test_count > 0 OR n.indirect_test IS NOT NULL",
        Some("untested") => "WHERE test_count = 0 AND n.indirect_test IS NULL",
        _ => "",
    };

    let repo_filter = if let Some(r) = repo {
        if r.is_empty() || r == "all" {
            String::new()
        } else if r.contains(',') {
            let repos: Vec<&str> = r.split(',').map(|s| s.trim()).collect();
            let conditions: Vec<String> = repos
                .iter()
                .map(|repo_path| format!("n.file STARTS WITH '{}'", escape_cypher_str(repo_path)))
                .collect();
            format!("AND ({})", conditions.join(" OR "))
        } else {
            format!("AND n.file STARTS WITH '{}'", escape_cypher_str(r))
        }
    } else {
        String::new()
    };

    let ignore_dirs_filter = if !ignore_dirs.is_empty() {
        let conditions: Vec<String> = ignore_dirs
            .iter()
            .map(|dir| {
                format!(
                    "(NOT n.file CONTAINS '/{dir}/' AND NOT n.file =~ '.*/{dir}$')",
                    dir = escape_cypher_str(dir)
                )
            })
            .collect();
        format!("AND {}", conditions.join(" AND "))
    } else {
        String::new()
    };

    let regex_filter = test_filters
        .as_ref()
        .and_then(|f| f.target_regex.as_deref())
        .map(|pattern| format!("AND n.file =~ '{}'", escape_cypher_str(pattern)))
        .unwrap_or_default();

    let search_filter = search
        .map(|_| "AND toLower(n.name) CONTAINS toLower($search)".to_string())
        .unwrap_or_default();

    let is_muted_filter = match is_muted {
        Some(true) => "AND (n.is_muted = true OR n.is_muted = 'true')",
        Some(false) => "AND (n.is_muted IS NULL OR (n.is_muted <> true AND n.is_muted <> 'true'))",
        None => "",
    };

    let has_function_type = node_types.iter().any(|nt| nt == &NodeType::Function);

    let function_specific_filters = if has_function_type {
        format!("AND ({})", unique_functions_filters().join(" AND "))
    } else {
        "AND (n.body IS NOT NULL AND n.body <> '')".to_string()
    };

    let query = format!(
        "MATCH (n)
         WHERE ANY(label IN labels(n) WHERE label IN $node_types)
         {} {} {} {} {} {}
         {}
         WITH n, {} AS test_count
         {} 
         OPTIONAL MATCH (caller)-[:CALLS]->(n)
         WITH n, test_count, count(DISTINCT caller) AS usage_count, (test_count > 0 OR n.indirect_test IS NOT NULL) AS is_covered
         {}
         WITH collect({{
             node: n,
             usage_count: usage_count,
             is_covered: is_covered,
             test_count: test_count,
             body_length: size(n.body),
             line_count: (n.end - n.start + 1),
             is_muted: CASE 
                 WHEN n.is_muted = true OR n.is_muted = 'true' THEN true
                 WHEN n.is_muted = false OR n.is_muted = 'false' THEN false
                 ELSE null 
             END
         }}) AS all_items
         RETURN 
             size(all_items) AS total_count,
             [item IN all_items | item][$offset..($offset + $limit)] AS items",
        function_specific_filters,
        repo_filter,
        ignore_dirs_filter,
        regex_filter,
        search_filter,
        is_muted_filter,
        test_match_clauses,
        test_count_expr,
        coverage_where,
        order_clause
    );

    (query, params)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::graphs::neo4j::{
        helpers::boltmap_insert_str, Neo4jConfig, Neo4jConnectionManager, TransactionManager,
    };
    use neo4rs::{query, BoltMap};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn probe_node_data() -> NodeData {
        NodeData {
            name: "date_added_set_once_probe".to_string(),
            file: "__test__/date_added_set_once.rs".to_string(),
            body: "fn date_added_set_once_probe() {}".to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn build_sets_date_added_to_graph_only_on_create() {
        let (query, _) = NodeQueryBuilder::new(&NodeType::Function, &probe_node_data()).build();

        let create_idx = query
            .find("ON CREATE SET")
            .expect("build() must contain ON CREATE SET");
        let match_idx = query
            .find("ON MATCH SET")
            .expect("build() must contain ON MATCH SET");
        assert!(
            create_idx < match_idx,
            "ON CREATE SET must precede ON MATCH SET, got:\n{query}"
        );

        let create_clause = &query[create_idx..match_idx];
        let match_clause = &query[match_idx..];

        assert!(
            create_clause.contains("node.date_added_to_graph = $now"),
            "date_added_to_graph must be set under ON CREATE SET, got:\n{query}"
        );
        // Set-once semantics: the binder in executor.rs attaches `$now` to
        // any query containing `$properties` + `$now`, so the ON MATCH text
        // is the only thing preventing a re-stamp on every merge.
        assert!(
            !match_clause.contains("date_added_to_graph"),
            "date_added_to_graph must NOT be re-stamped under ON MATCH SET (set once on create), got:\n{query}"
        );
    }

    #[test]
    fn build_sets_data_bank_only_on_create_and_keeps_it_out_of_properties() {
        let (query, properties) =
            NodeQueryBuilder::new(&NodeType::Function, &probe_node_data()).build();

        assert!(
            properties.value.get("Data_Bank").is_none(),
            "Data_Bank must not ride in $properties (ON MATCH applies the whole map), got:\n{query}"
        );
        let create_idx = query.find("ON CREATE SET").expect("ON CREATE SET");
        let match_idx = query.find("ON MATCH SET").expect("ON MATCH SET");
        assert!(
            query[create_idx..match_idx].contains("node.Data_Bank = $properties.name"),
            "Data_Bank must be seeded from the name under ON CREATE SET, got:\n{query}"
        );
        // Set-once semantics: a re-ingest must not reset the search text a
        // later writer (strut's embedding pass, jarvis) composed from the
        // type's Schema index fields.
        assert!(
            !query[match_idx..].contains("Data_Bank"),
            "Data_Bank must NOT be reset under ON MATCH SET, got:\n{query}"
        );

        // An unnamed node seeds no search text, as before.
        let unnamed = NodeData {
            name: String::new(),
            ..probe_node_data()
        };
        let (query, properties) = NodeQueryBuilder::new(&NodeType::Function, &unnamed).build();
        // (`Data_Bank` the LABEL is still in the MERGE; the property is not set.)
        assert!(!query.contains("node.Data_Bank"), "got:\n{query}");
        assert!(properties.value.get("Data_Bank").is_none());
    }

    #[test]
    fn build_stream_sets_date_added_to_graph_only_on_create() {
        let (query, _) =
            NodeQueryBuilder::new(&NodeType::Function, &probe_node_data()).build_stream();

        assert!(
            query.contains("ON CREATE SET node += $properties, node.date_added_to_graph = $now"),
            "build_stream() must set date_added_to_graph under ON CREATE SET, got:\n{query}"
        );
        assert!(
            !query.contains("ON MATCH"),
            "build_stream() must not set anything on match, got:\n{query}"
        );
    }

    /// Reads the probe node's `date_added_to_graph` back as an `i64`.
    ///
    /// The `i64` read is the type assertion: neo4rs only deserializes a
    /// Neo4j **Integer** into `i64`, so a legacy string/float/null value
    /// fails here instead of silently passing.
    async fn read_probe_date_added(conn: &neo4rs::Graph, node_key: &str) -> Option<i64> {
        let read_query =
            query("MATCH (n:Data_Bank {node_key: $node_key}) RETURN n.date_added_to_graph AS d")
                .param("node_key", node_key);
        let mut result = conn.execute(read_query).await.expect("read probe query");
        let row = result.next().await.expect("read probe stream")?;
        Some(
            row.get("d").expect(
                "date_added_to_graph must be stored as a Neo4j Integer (i64); \
                 string/float/null values fail this read",
            ),
        )
    }

    async fn delete_probe(conn: &neo4rs::Graph, node_key: &str) {
        let mut params = BoltMap::new();
        boltmap_insert_str(&mut params, "node_key", node_key);
        let mut txn = TransactionManager::new(conn);
        txn.add_query((
            "MATCH (n:Data_Bank {node_key: $node_key}) DELETE n".to_string(),
            params,
        ));
        txn.execute().await.expect("probe cleanup");
    }

    #[tokio::test]
    async fn merge_twice_keeps_date_added_to_graph_set_once_and_integer() {
        let conn = match Neo4jConnectionManager::initialize(&Neo4jConfig::default()).await {
            Ok(conn) => conn,
            Err(e) => {
                eprintln!("skipping merge_twice test: no Neo4j reachable ({e})");
                return;
            }
        };

        let node_data = probe_node_data();
        let node_key = create_node_key(&Node::new(NodeType::Function, node_data.clone()));

        // Idempotent cleanup: a previously interrupted run may have left the probe.
        delete_probe(&conn, &node_key).await;

        // First merge — creates the probe via build()'s ON CREATE branch.
        let (q, p) = add_node_query(&NodeType::Function, &node_data);
        let mut txn = TransactionManager::new(&conn);
        txn.add_query((q, p));
        txn.execute().await.expect("first merge");

        let created_ms = read_probe_date_added(&conn, &node_key)
            .await
            .expect("probe node missing after first merge");

        // Must be epoch *milliseconds*: a seconds value (~1.7e9) or the
        // legacy `{:.7}` string would fail this bound against an ms clock
        // (~1.7e12+). (Non-Integer storage already failed the i64 read.)
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after 1970")
            .as_millis() as i64;
        assert!(
            (now_ms - created_ms).abs() < 60_000,
            "expected epoch milliseconds within a minute of now, got {created_ms} vs {now_ms}"
        );

        // Second identical merge — hits ON MATCH; must not re-stamp.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let (q, p) = add_node_query(&NodeType::Function, &node_data);
        let mut txn = TransactionManager::new(&conn);
        txn.add_query((q, p));
        txn.execute().await.expect("second merge");

        let remerged_ms = read_probe_date_added(&conn, &node_key)
            .await
            .expect("probe node missing after second merge");
        assert_eq!(
            created_ms, remerged_ms,
            "date_added_to_graph must be set once on create, not overwritten on merge"
        );

        delete_probe(&conn, &node_key).await;
    }

    #[test]
    fn build_stamps_updated_at_on_create_and_conditionally_on_match() {
        let (query, _) = NodeQueryBuilder::new(&NodeType::Function, &probe_node_data()).build();
        let create_idx = query.find("ON CREATE SET").unwrap();
        let match_idx = query.find("ON MATCH SET").unwrap();
        assert!(query[create_idx..match_idx].contains("node.updated_at = $now"));
        let match_clause = &query[match_idx..];
        assert!(match_clause.contains("node.updated_at = CASE"));
        // computed before `+= $properties` so it compares stored values
        assert!(
            match_clause.find("node.updated_at = CASE").unwrap()
                < match_clause.find("node += $properties").unwrap()
        );
        // unchanged re-ingest keeps the stored value
        assert!(match_clause.contains("ELSE node.updated_at END"));
    }

    #[test]
    fn build_stream_stamps_updated_at_on_create() {
        let (query, _) = NodeQueryBuilder::new(&NodeType::Function, &probe_node_data()).build_stream();
        assert!(query.contains("node.updated_at = $now"), "{query}");
    }

    #[test]
    fn caller_supplied_stamps_never_reach_properties() {
        let mut nd = probe_node_data();
        nd.meta.insert("updated_at".to_string(), "2020-01-01T00:00:00Z".to_string());
        nd.meta.insert("date_added_to_graph".to_string(), "x".to_string());
        for (_, props) in [
            NodeQueryBuilder::new(&NodeType::Function, &nd).build(),
            NodeQueryBuilder::new(&NodeType::Function, &nd).build_stream(),
        ] {
            assert!(!props.value.keys().any(|k| k.value == "updated_at"));
            assert!(!props.value.keys().any(|k| k.value == "date_added_to_graph"));
        }
    }

    #[test]
    fn node_mutating_set_queries_stamp_updated_at() {
        let (q, _) = restore_muted_status_query(&[]);
        assert!(q.contains("n.updated_at = $now"));
        assert!(crate::lang::graphs::neo4j::queries::analytics::endpoint_group_same_file_query()
            .contains("e.updated_at = $now"));
        assert!(crate::lang::graphs::neo4j::queries::analytics::endpoint_group_cross_file_query()
            .contains("e.updated_at = $now"));
        // An embedding is derived from the body: writing one changes nothing.
        let (q, _) = crate::lang::graphs::neo4j::operations::embedding::update_embedding_query("k", &[0.1]);
        assert!(!q.contains("updated_at"));
    }

    async fn read_probe_updated(conn: &neo4rs::Graph, node_key: &str) -> Option<i64> {
        let q = query("MATCH (n:Data_Bank {node_key: $node_key}) RETURN n.updated_at AS d")
            .param("node_key", node_key);
        let mut r = conn.execute(q).await.expect("read");
        r.next().await.expect("stream")?.get("d").ok()
    }

    #[tokio::test]
    async fn updated_at_stamped_on_create_bumped_on_change_kept_on_noop() {
        let conn = match Neo4jConnectionManager::initialize(&Neo4jConfig::default()).await {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping updated_at test: no Neo4j reachable ({e})");
                return;
            }
        };
        let mut nd = probe_node_data();
        nd.name = "updated_at_probe".into();
        nd.meta.insert("updated_at".to_string(), "bogus".to_string());
        let node_key = create_node_key(&Node::new(NodeType::Function, nd.clone()));
        delete_probe(&conn, &node_key).await;
        let run = |nd: NodeData| {
            let conn = &conn;
            async move {
                let (q, p) = add_node_query(&NodeType::Function, &nd);
                let mut txn = TransactionManager::new(conn);
                txn.add_query((q, p));
                txn.execute().await.expect("merge");
            }
        };
        run(nd.clone()).await;
        let created = read_probe_updated(&conn, &node_key).await.expect("updated_at is an Integer");
        assert_eq!(Some(created), read_probe_date_added(&conn, &node_key).await);
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        run(nd.clone()).await;
        assert_eq!(Some(created), read_probe_updated(&conn, &node_key).await, "no-op must not bump");
        let mut changed = nd.clone();
        changed.body = "fn changed() {}".into();
        run(changed).await;
        assert!(read_probe_updated(&conn, &node_key).await.unwrap() > created);
        delete_probe(&conn, &node_key).await;
    }
}

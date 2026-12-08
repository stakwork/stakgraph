use super::super::*;
use super::consts::*;
use shared::error::{Context, Result};
use tree_sitter::{Language, Node as TreeNode, Parser, Query, Tree};

pub struct Svelte(Language);

impl Default for Svelte {
    fn default() -> Self {
        Self::new()
    }
}

impl Svelte {
    pub fn new() -> Self {
        Svelte(tree_sitter_svelte_ng::LANGUAGE.into())
    }

    /// The file with everything outside its `<script>` blanked: byte offsets
    /// and lines stay those of the file, so a name or a request read from the
    /// script's tree is cut from the right place. None without a script.
    fn script_in_place(code: &str) -> Option<String> {
        let start_idx = code.find("<script")?;
        let tag_end = code[start_idx..].find('>')? + start_idx + 1;
        let end_idx = code.find("</script>")?;

        if end_idx <= tag_end {
            return None;
        }

        let blanked: Vec<u8> = code
            .bytes()
            .enumerate()
            .map(|(i, b)| {
                if (tag_end..end_idx).contains(&i) || b == b'\n' {
                    b
                } else {
                    b' '
                }
            })
            .collect();
        String::from_utf8(blanked).ok()
    }
}

impl Stack for Svelte {
    fn should_skip_function_call(&self, called: &str, operand: &Option<String>) -> bool {
        super::skips::svelte::should_skip(called, operand)
    }
    fn q(&self, q: &str, nt: &NodeType) -> Query {
        let grammar = match nt {
            // Requests are found in functions and tests, which are parsed
            // as their script.
            NodeType::Function
            | NodeType::UnitTest
            | NodeType::IntegrationTest
            | NodeType::E2eTest
            | NodeType::Request => tree_sitter_typescript::LANGUAGE_TSX.into(),
            _ => self.0.clone(),
        };

        match Query::new(&grammar, q) {
            Ok(query) => query,
            Err(err) => panic!("Failed to compile Svelte query '{}': {}", q, err),
        }
    }

    fn parse(&self, code: &str, nt: &NodeType) -> Result<Tree> {
        let mut parser = Parser::new();

        let (parse_code, grammar): (String, Language) = match nt {
            NodeType::Function
            | NodeType::UnitTest
            | NodeType::IntegrationTest
            | NodeType::E2eTest => {
                // A component's script, in place; a .js or .ts file whole. A
                // component with no script has none to read: its markup is
                // not code, however much of it reads like code. (The queries
                // for these are TSX ones, so the Svelte grammar's tree would
                // not do: run on it, they cut names from the wrong bytes.)
                let script = Self::script_in_place(code).unwrap_or_else(|| {
                    if code.trim_start().starts_with('<') {
                        let blank: Vec<u8> =
                            code.bytes().map(|b| if b == b'\n' { b } else { b' ' }).collect();
                        String::from_utf8(blank).unwrap_or_default()
                    } else {
                        code.to_string()
                    }
                });
                (script, tree_sitter_typescript::LANGUAGE_TSX.into())
            }
            _ => (code.to_string(), self.0.clone()),
        };

        parser.set_language(&grammar)?;
        parser.parse(&parse_code, None).context("failed to parse")
    }

    fn imports_query(&self) -> Option<String> {
        Some(format!(
            r#"
            (document
                (_) @{IMPORTS}
            )
        "#
        ))
    }

    fn class_definition_query(&self) -> String {
        format!(r#"(script_element) @{CLASS_DEFINITION}"#)
    }

    fn function_definition_query(&self) -> String {
        format!(
            r#"[
            (function_declaration
                name: (identifier) @{FUNCTION_NAME}
            ) @{FUNCTION_DEFINITION}
            
            (lexical_declaration
                (variable_declarator
                    name: (identifier) @{FUNCTION_NAME}
                    value: (arrow_function)
                )
            ) @{FUNCTION_DEFINITION}
            ]"#
        )
    }
    fn comment_query(&self) -> Option<String> {
        Some(format!(r#"(comment) @{FUNCTION_COMMENT}"#))
    }

    fn function_call_query(&self) -> String {
        r#"
            (expression
                (_) @args
            ) @FUNCTION_CALL
            "#
        .to_string()
    }

    fn find_function_parent(
        &self,
        node: TreeNode,
        code: &str,
        file: &str,
        func_name: &str,
        _callback: &dyn Fn(&str) -> Option<(NodeData, NodeType)>,
        _parent_type: Option<&str>,
    ) -> Result<Option<Operand>> {
        let mut parent = node.parent();
        while let Some(current) = parent {
            if current.kind() == "class_declaration" {
                break;
            }
            parent = current.parent();
        }
        let parent_of = match parent {
            Some(p) => {
                let query = self.q("(type_identifier) @class_name", &NodeType::Class);
                query_to_ident(query, p, code)?.map(|parent_name| Operand {
                    source: NodeKeys::new(&parent_name, file, p.start_position().row),
                    target: NodeKeys::new(func_name, file, node.start_position().row),
                    source_type: NodeType::Class,
                })
            }
            None => None,
        };
        Ok(parent_of)
    }

    fn request_finder(&self) -> Option<String> {
        Some(format!(
            r#"
            ;; fetch('/api/people'), fetch(`${{base}}/people`, {{ method: 'POST' }})
            (call_expression
                function: (identifier) @{REQUEST_CALL} (#eq? @{REQUEST_CALL} "fetch")
                arguments: (arguments . [ (string) (template_string) ] @{ENDPOINT})
            ) @{ROUTE}
            "#
        ))
    }

    fn add_endpoint_verb(&self, nd: &mut NodeData, call: &Option<String>) -> Option<String> {
        if call.as_deref() != Some("fetch") {
            return None;
        }
        let verbs = super::http_methods_in_call(&nd.body);
        let verb = if verbs.is_empty() { "GET".to_string() } else { verbs.join(",") };
        nd.add_verb(&verb);
        Some(verb)
    }

    fn data_model_query(&self) -> Option<String> {
        Some(format!(
            r#"
            (document
                (_
                    (_) + @{STRUCT_NAME}
                )
            ) @{STRUCT}
            "#
        ))
    }
    fn identifier_query(&self) -> String {
        r#"(tag_name) @identifier"#.to_string()
    }

    fn data_model_within_query(&self) -> Option<String> {
        Some(format!(
            r#"
            [
                    (_) @{STRUCT_NAME} (#match? @{STRUCT_NAME} "^[A-Z].*")
                (expression
                     (_) @{STRUCT_NAME} (#match? @{STRUCT_NAME} "^[A-Z].*")
                )
            ]
            "#
        ))
    }

    fn test_query(&self) -> Option<String> {
        Some(format!(
            r#"(function_declaration
                name: (identifier) @{FUNCTION_NAME}
                (#match? @{FUNCTION_NAME} "^(test|it)")
            ) @{FUNCTION_DEFINITION}"#
        ))
    }

    fn integration_test_query(&self) -> Option<String> {
        Some(format!(
            r#"(function_declaration
                name: (identifier) @{FUNCTION_NAME}
                (#match? @{FUNCTION_NAME} "^(test|it)")
            ) @{FUNCTION_DEFINITION}"#
        ))
    }

    fn e2e_test_query(&self) -> Option<String> {
        Some(format!(
            r#"(function_declaration
                name: (identifier) @{FUNCTION_NAME}
                (#match? @{FUNCTION_NAME} "^(test|it)")
            ) @{FUNCTION_DEFINITION}"#
        ))
    }

    fn is_test_file(&self, path: &str) -> bool {
        let normalized = path.replace("\\", "/");
        normalized.contains("/test/")
            || normalized.contains("/tests/")
            || normalized.contains("/__tests__/")
            || normalized.ends_with(".spec.svelte")
            || normalized.ends_with(".test.svelte")
            || normalized.ends_with(".spec.ts")
            || normalized.ends_with(".test.ts")
            || normalized.ends_with(".spec.js")
            || normalized.ends_with(".test.js")
            || normalized.ends_with(".spec.js")
            || normalized.ends_with(".test.js")
    }

    fn is_e2e_test_file(&self, path: &str, _code: &str) -> bool {
        let normalized = path.replace("\\", "/");
        normalized.contains("/e2e/")
            || normalized.contains("/integration/")
            || normalized.contains(".e2e.spec.")
            || normalized.contains(".e2e.test.")
    }

    fn is_test(&self, func_name: &str, _func_file: &str, func_body: &str) -> bool {
        func_name.starts_with("test")
            || func_body.contains("test(")
            || func_body.contains("it(")
            || func_body.contains("describe(")
    }

    fn tests_are_functions(&self) -> bool {
        true
    }

    fn classify_test(&self, _name: &str, file: &str, _body: &str) -> NodeType {
        let normalized = file.replace("\\", "/");

        // E2E tests
        if normalized.contains("/e2e/")
            || normalized.contains(".e2e.spec.")
            || normalized.contains(".e2e.test.")
        {
            return NodeType::E2eTest;
        }

        // Integration tests
        if normalized.contains("/integration/") {
            return NodeType::IntegrationTest;
        }

        // Unit tests (default)
        NodeType::UnitTest
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use streaming_iterator::StreamingIterator;
    use tree_sitter::QueryCursor;

    fn functions(code: &str) -> Vec<String> {
        let svelte = Svelte::new();
        let tree = svelte.parse(code, &NodeType::Function).unwrap();
        let q = svelte.q(&svelte.function_definition_query(), &NodeType::Function);
        let name = q.capture_index_for_name(FUNCTION_NAME).unwrap();
        let mut cursor = QueryCursor::new();
        let mut matches = cursor.matches(&q, tree.root_node(), code.as_bytes());
        let mut names = Vec::new();
        while let Some(m) = matches.next() {
            for c in m.captures.iter().filter(|c| c.index == name) {
                names.push(c.node.utf8_text(code.as_bytes()).unwrap().to_string());
            }
        }
        names
    }

    #[test]
    fn a_component_without_a_script_has_no_functions() {
        // Markup only: text in it that reads like code is not code.
        let code = "<h2>Usage</h2>\nconst add = (a, b) => a + b;\n<p>{add(1, 2)}</p>\n";
        assert_eq!(functions(code), Vec::<String>::new());
    }

    #[test]
    fn a_script_file_is_all_script() {
        assert_eq!(functions("export const add = (a, b) => a + b;\n"), vec!["add"]);
    }

    #[test]
    fn a_component_script_is_read_in_place() {
        let code = "<script>\n  function greet() {}\n</script>\n<p>hi</p>\n";
        assert_eq!(functions(code), vec!["greet"]);
    }
}

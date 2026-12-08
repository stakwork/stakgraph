pub const IDENTIFIER: &str = "identifier";
pub const LIBRARY: &str = "LIBRARY";
pub const LIBRARY_NAME: &str = "LIBRARY_NAME";
pub const LIBRARY_VERSION: &str = "LIBRARY_VERSION";
pub const IMPORTS: &str = "imports";
pub const IMPORTS_FROM: &str = "imports-from";
pub const IMPORTS_NAME: &str = "imports-name";
pub const IMPORTS_ALIAS: &str = "imports-alias";
pub const IMPORTS_REEXPORT: &str = "imports-reexport";
pub const TRAIT: &str = "trait";
pub const TRAIT_NAME: &str = "trait-name";
pub const TRAIT_METHOD_NAME: &str = "trait-method-name";
pub const MODULE_NAME: &str = "module-name";
pub const CLASS_NAME: &str = "class-name";
pub const CLASS_PARENT: &str = "class-parent";
pub const INCLUDED_MODULES: &str = "included-modules";
pub const INSTANCE: &str = "instance";
pub const INSTANCE_NAME: &str = "instance-name";
pub const CLASS_DEFINITION: &str = "class-definition";
pub const FUNCTION_NAME: &str = "function-name";
pub const FUNCTION_DEFINITION: &str = "function-definition";
pub const ARGUMENTS: &str = "arguments";
pub const RETURN_TYPES: &str = "return-types";
pub const PARENT_NAME: &str = "parent-name";
pub const PARENT_TYPE: &str = "parent-type";
pub const FUNCTION_CALL: &str = "function-call";
pub const FUNCTION_COMMENT: &str = "function-comment";
pub const CLASS_COMMENT: &str = "class-comment";
pub const STRUCT_COMMENT: &str = "struct-comment";
pub const TRAIT_COMMENT: &str = "trait-comment";
pub const OPERAND: &str = "operand";
pub const MEMBER_EXPRESSION: &str = "member-expression";
pub const ASSOCIATION_TYPE: &str = "association-type";
pub const ASSOCIATION_TARGET: &str = "association-target";
pub const ASSOCIATION_OPTION: &str = "association-option";

pub const HANDLER: &str = "handler";
pub const ANONYMOUS_FUNCTION: &str = "anonymous-function";
pub const HANDLER_ACTIONS_ARRAY: &str = "handler-actions-array";
pub const COLLECTION_ITEM: &str = "collection-item";
pub const MEMBER_ITEM: &str = "member-item";
pub const RESOURCE_ITEM: &str = "resource-item";
pub const ENDPOINT_ACTION: &str = "endpoint-action";
pub const ENDPOINT: &str = "endpoint";
pub const ENDPOINT_ALIAS: &str = "endpoint-alias";
pub const ENDPOINT_VERB: &str = "endpoint-verb";
pub const ENDPOINT_OBJECT: &str = "endpoint-object";
pub const ENDPOINT_COMMENT: &str = "endpoint-comment";
pub const ROUTE: &str = "route";
pub const REQUEST_CALL: &str = "call";
/// The receiver of a request call when it is an HTTP client library (axios,
/// Go's `http`, Python's `requests`). Such a call is a request even where an
/// endpoint finder also matches it: `axios.post("/users", user)` has the shape
/// of `app.post("/users", handler)`.
pub const REQUEST_LIB: &str = "lib";
pub const VAR_COMMENT: &str = "var-comment";
pub const ENDPOINT_GROUP: &str = "endpoint-group";
pub const SERVICE_REGISTRATION: &str = "service-registration";
pub const SCOPE_PREFIX: &str = "scope-prefix";
pub const HANDLER_REF: &str = "handler-ref";
pub const NAMESPACE_NAME: &str = "namespace-name";
pub const SCOPE_PATH: &str = "scope-path";
pub const SINGULAR_RESOURCE: &str = "singular-resource";
pub const CONTROLLER_CONTEXT: &str = "controller-context";

pub const INTEGRATION_TEST: &str = "integration-test";
pub const E2E_TEST: &str = "e2e-test";
pub const E2E_TEST_NAME: &str = "e2e-test-name";
pub const TEST_NAME: &str = "test-name";

pub const STRUCT: &str = "struct";
pub const STRUCT_NAME: &str = "struct-name";
pub const PAGE: &str = "page";
pub const PAGE_COMPONENT: &str = "page-component";
pub const PAGE_PATHS: &str = "page-paths";
pub const PAGE_HEADER: &str = "page-header";
pub const PAGE_CHILD: &str = "page-child";
pub const VARIABLE_DECLARATION: &str = "variable-declaration";
pub const VARIABLE_NAME: &str = "variable-name";
pub const VARIABLE_VALUE: &str = "variable-value";
pub const VARIABLE_TYPE: &str = "variable-type";

pub const EXTRA: &str = "extra";
pub const EXTRA_NAME: &str = "extra-name";
pub const EXTRA_PROP: &str = "extra-prop";

pub const DECORATOR_NAME: &str = "decorator_name";
pub const TEMPLATE_KEY: &str = "key";
pub const TEMPLATE_VALUE: &str = "value";

pub const IMPLEMENTS: &str = "implements";
pub const ATTRIBUTES: &str = "attributes";
pub const MACRO: &str = "macro";

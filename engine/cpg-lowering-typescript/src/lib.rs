use cpg_schema::{Call, Def, ResolutionTier};
use thiserror::Error;
#[derive(Debug, Error)]
pub enum LowerError {
    #[error("parser failed")]
    Parser,
}
pub fn lower(
    source: &str,
    file: impl Into<String>,
    tsx: bool,
) -> Result<(Vec<Def>, Vec<Call>), LowerError> {
    let mut parser = tree_sitter::Parser::new();
    let lang = if tsx {
        tree_sitter_typescript::LANGUAGE_TSX
    } else {
        tree_sitter_typescript::LANGUAGE_TYPESCRIPT
    };
    parser
        .set_language(&lang.into())
        .map_err(|_| LowerError::Parser)?;
    let tree = parser.parse(source, None).ok_or(LowerError::Parser)?;
    let file = file.into();
    let mut defs = Vec::new();
    let mut calls = Vec::new();
    // Calls outside any def belong to a per-file module node, so module-level
    // calls in different files stay distinct.
    let module = format!("{file}::<module>");
    walk(
        tree.root_node(),
        source,
        &file,
        module,
        &mut defs,
        &mut calls,
    );
    Ok((defs, calls))
}
/// A `const`/`let`/`var` binding is a def only at module scope (optionally
/// exported). Function locals are not API surface, and treating them as defs
/// would make them the caller of calls in their own initializers.
// ponytail: namespace-level bindings (`namespace N { const x }`) are skipped;
// add `internal_module` bodies if a corpus shows they matter.
fn is_module_level(declarator: tree_sitter::Node) -> bool {
    module_scope(declarator).is_some_and(|s| s.kind() == "program")
}
fn module_scope(declarator: tree_sitter::Node) -> Option<tree_sitter::Node> {
    let scope = declarator.parent()?.parent()?;
    if scope.kind() == "export_statement" {
        return scope.parent();
    }
    Some(scope)
}
fn line(n: tree_sitter::Node) -> u32 {
    n.start_position().row as u32 + 1
}
fn walk(
    n: tree_sitter::Node,
    src: &str,
    file: &str,
    owner: String,
    defs: &mut Vec<Def>,
    calls: &mut Vec<Call>,
) {
    let kind = n.kind();
    // `caller` is the enclosing def's `Def::key()`, so call edges join to
    // defs exactly and same-named symbols never merge into one node.
    let mut current = owner;
    if matches!(
        kind,
        "function_declaration"
            | "method_definition"
            | "class_declaration"
            | "interface_declaration"
            | "type_alias_declaration"
            | "enum_declaration"
    ) || (kind == "variable_declarator" && is_module_level(n))
    {
        if let Some(name) = n.child_by_field_name("name") {
            let def = Def {
                name: src[name.byte_range()].to_string(),
                file: file.into(),
                line_start: line(n),
                line_end: n.end_position().row as u32 + 1,
                resolution_tier: ResolutionTier::SyntacticHeuristic,
            };
            current = def.key();
            defs.push(def);
        }
    }
    if kind == "call_expression" {
        if let Some(f) = n.child_by_field_name("function") {
            let callee_name = if f.kind() == "member_expression" {
                if let Some(prop) = f.child_by_field_name("property") {
                    &src[prop.byte_range()]
                } else {
                    &src[f.byte_range()]
                }
            } else {
                &src[f.byte_range()]
            };
            calls.push(Call {
                caller: current.clone(),
                callee: callee_name.into(),
                file: file.into(),
                line: line(n),
                resolution_tier: ResolutionTier::SyntacticHeuristic,
            });
        }
    }
    let mut c = n.walk();
    for ch in n.children(&mut c) {
        walk(ch, src, file, current.clone(), defs, calls);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lowers_defs_calls() {
        let (d, c) = lower(
            "function greet() { console.log('x'); foo(); }",
            "a.ts",
            false,
        )
        .unwrap();
        assert!(d.iter().any(|x| x.name == "greet"));
        assert!(c.iter().any(|x| x.callee == "foo"));
        assert!(c.iter().any(|x| x.callee == "log"));
    }
    #[test]
    fn parses_tsx() {
        let (d, c) = lower(
            "const App = () => { render(); return <div/>; };",
            "a.tsx",
            true,
        )
        .unwrap();
        assert!(d.iter().any(|x| x.name == "App"));
        assert!(c
            .iter()
            .any(|x| x.caller == "a.tsx:App:1" && x.callee == "render"));
    }
    /// Module-level bindings (plain or exported) are defs; locals are not, so
    /// calls in a local's initializer stay attributed to the enclosing def.
    #[test]
    fn only_module_level_bindings_are_defs() {
        let src = "const a = 1;\nexport let b = 2;\nfunction f() { const local = g(); }\n";
        let (d, c) = lower(src, "m.ts", false).unwrap();
        let names: Vec<_> = d.iter().map(|x| x.name.as_str()).collect();
        assert_eq!(names, ["a", "b", "f"]);
        assert_eq!(c[0].caller, "m.ts:f:3");
    }
    /// Slice 2 precondition: blast radius walks callers, so module scope and
    /// same-named defs must not collapse into one node across files or lines.
    #[test]
    fn caller_identity_is_file_scoped() {
        let src = "init();\nfunction f() { a(); }\nfunction f() { b(); }\n";
        let (d1, c1) = lower(src, "x.ts", false).unwrap();
        let (_, c2) = lower(src, "y.ts", false).unwrap();
        let caller = |c: &[Call], callee: &str| {
            c.iter()
                .find(|x| x.callee == callee)
                .unwrap()
                .caller
                .clone()
        };
        assert_eq!(caller(&c1, "init"), "x.ts::<module>");
        assert_ne!(caller(&c1, "init"), caller(&c2, "init"));
        assert_ne!(caller(&c1, "a"), caller(&c1, "b"));
        assert!(d1.iter().any(|d| d.key() == caller(&c1, "a")));
    }
    #[test]
    fn member_expression_callee() {
        let (_, c) = lower("obj.doThing()", "a.ts", false).unwrap();
        assert_eq!(c[0].callee, "doThing");
    }
}

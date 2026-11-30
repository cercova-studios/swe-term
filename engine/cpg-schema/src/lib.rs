use serde::{Deserialize, Serialize};

/// v3: Adds compiler-backed `Symbol`, `Occurrence`, and `AnalysisProvenance`
/// tables alongside v2 `Def`/`Call`, plus pinned `analysis_config`.
/// v1/v2 snapshots must be rejected with an explicit reindex error.
pub const SCHEMA_VERSION: u32 = 3;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(rename_all = "kebab-case")]
pub enum ResolutionTier {
    SyntacticHeuristic,
    Compiler,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Span {
    pub start_line: u32,
    pub start_col: u32,
    pub end_line: u32,
    pub end_col: u32,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(rename_all = "snake_case")]
pub enum SymbolKind {
    Function,
    Method,
    Field,
    Type,
    Interface,
    Module,
    Variable,
}

impl SymbolKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Function => "function",
            Self::Method => "method",
            Self::Field => "field",
            Self::Type => "type",
            Self::Interface => "interface",
            Self::Module => "module",
            Self::Variable => "variable",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "function" => Some(Self::Function),
            "method" => Some(Self::Method),
            "field" => Some(Self::Field),
            "type" => Some(Self::Type),
            "interface" => Some(Self::Interface),
            "module" => Some(Self::Module),
            "variable" => Some(Self::Variable),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(rename_all = "snake_case")]
pub enum UseRole {
    Definition,
    Call,
    Read,
    Write,
    TypeRef,
    Import,
    DynamicAccess,
}

impl UseRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Definition => "definition",
            Self::Call => "call",
            Self::Read => "read",
            Self::Write => "write",
            Self::TypeRef => "type_ref",
            Self::Import => "import",
            Self::DynamicAccess => "dynamic_access",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "definition" => Some(Self::Definition),
            "call" => Some(Self::Call),
            "read" => Some(Self::Read),
            "write" => Some(Self::Write),
            "type_ref" => Some(Self::TypeRef),
            "import" => Some(Self::Import),
            "dynamic_access" => Some(Self::DynamicAccess),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ResolutionBasis {
    CompilerStatic,
    CompilerInterfaceStatic,
    UnresolvedDynamic,
    SyntacticHeuristic,
}

impl ResolutionBasis {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::CompilerStatic => "compiler_static",
            Self::CompilerInterfaceStatic => "compiler_interface_static",
            Self::UnresolvedDynamic => "unresolved_dynamic",
            Self::SyntacticHeuristic => "syntactic_heuristic",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "compiler_static" => Some(Self::CompilerStatic),
            "compiler_interface_static" => Some(Self::CompilerInterfaceStatic),
            "unresolved_dynamic" => Some(Self::UnresolvedDynamic),
            "syntactic_heuristic" => Some(Self::SyntacticHeuristic),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct Symbol {
    pub symbol_id: String,
    pub name: String,
    pub qualified_name: String,
    pub kind: SymbolKind,
    pub language: String,
    pub file: String,
    pub span: Span,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container_id: Option<String>,
    pub resolution_tier: ResolutionTier,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct Occurrence {
    pub occurrence_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_symbol_id: Option<String>,
    pub file: String,
    pub span: Span,
    pub enclosing_symbol_id: String,
    pub consumer_scope: String,
    pub role: UseRole,
    pub resolution_basis: ResolutionBasis,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_note: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct FileDigest {
    pub file: String,
    pub sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct AnalysisProvenance {
    pub revision: String,
    pub analysis_config: String,
    pub language: String,
    pub adapter_name: String,
    pub adapter_version: String,
    pub supported_roles: Vec<UseRole>,
    pub covered_files: Vec<FileDigest>,
    pub scope_complete: bool,
    #[serde(default)]
    pub coverage_gaps: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct AdapterOutput {
    pub provenance: AnalysisProvenance,
    pub symbols: Vec<Symbol>,
    pub occurrences: Vec<Occurrence>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct Def {
    pub name: String,
    pub file: String,
    pub line_start: u32,
    pub line_end: u32,
    pub resolution_tier: ResolutionTier,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct Call {
    pub caller: String,
    pub callee: String,
    pub file: String,
    pub line: u32,
    pub resolution_tier: ResolutionTier,
}

impl Def {
    pub fn key(&self) -> String {
        format!("{}:{}:{}", self.file, self.name, self.line_start)
    }
}

impl Call {
    pub fn key(&self) -> String {
        format!(
            "{}:{}:{}:{}",
            self.file, self.caller, self.callee, self.line
        )
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CpgSnapshot {
    pub schema_version: u32,
    pub revision: String,
    #[serde(default)]
    pub analysis_config: String,
    #[serde(default)]
    pub provenance: Vec<AnalysisProvenance>,
    #[serde(default)]
    pub symbols: Vec<Symbol>,
    #[serde(default)]
    pub occurrences: Vec<Occurrence>,
    #[serde(default)]
    pub defs: Vec<Def>,
    #[serde(default)]
    pub calls: Vec<Call>,
}

impl CpgSnapshot {
    pub fn new(revision: impl Into<String>, defs: Vec<Def>, calls: Vec<Call>) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            revision: revision.into(),
            analysis_config: "syntactic-default".into(),
            provenance: Vec::new(),
            symbols: Vec::new(),
            occurrences: Vec::new(),
            defs,
            calls,
        }
    }

    pub fn from_adapter(mut out: AdapterOutput) -> Self {
        out.symbols.sort();
        out.occurrences.sort_by(|a, b| {
            (&a.file, a.span.start_line, a.span.start_col, &a.occurrence_id).cmp(&(
                &b.file,
                b.span.start_line,
                b.span.start_col,
                &b.occurrence_id,
            ))
        });
        Self {
            schema_version: SCHEMA_VERSION,
            revision: out.provenance.revision.clone(),
            analysis_config: out.provenance.analysis_config.clone(),
            provenance: vec![out.provenance],
            symbols: out.symbols,
            occurrences: out.occurrences,
            defs: Vec::new(),
            calls: Vec::new(),
        }
    }

    pub fn from_adapters(
        revision: impl Into<String>,
        outputs: Vec<AdapterOutput>,
    ) -> Result<Self, String> {
        let rev = revision.into();
        for o in &outputs {
            if o.provenance.revision != rev {
                return Err(format!(
                    "adapter {} provenance revision '{}' does not match target revision '{}'",
                    o.provenance.adapter_name, o.provenance.revision, rev
                ));
            }
        }
        let mut configs: Vec<String> = outputs
            .iter()
            .map(|o| o.provenance.analysis_config.clone())
            .collect();
        configs.sort();
        let analysis_config = configs.join("+");
        let mut provenance = Vec::with_capacity(outputs.len());
        let mut symbols = Vec::new();
        let mut occurrences = Vec::new();
        for o in outputs {
            provenance.push(o.provenance);
            symbols.extend(o.symbols);
            occurrences.extend(o.occurrences);
        }
        provenance.sort_by(|a, b| {
            (
                &a.language,
                &a.adapter_name,
                &a.adapter_version,
                &a.revision,
            )
                .cmp(&(
                    &b.language,
                    &b.adapter_name,
                    &b.adapter_version,
                    &b.revision,
                ))
        });
        symbols.sort();
        symbols.dedup_by(|a, b| a.symbol_id == b.symbol_id);
        occurrences.sort_by(|a, b| {
            (&a.file, a.span.start_line, a.span.start_col, &a.occurrence_id).cmp(&(
                &b.file,
                b.span.start_line,
                b.span.start_col,
                &b.occurrence_id,
            ))
        });
        occurrences.dedup_by(|a, b| a.occurrence_id == b.occurrence_id);
        Ok(Self {
            schema_version: SCHEMA_VERSION,
            revision: rev,
            analysis_config,
            provenance,
            symbols,
            occurrences,
            defs: Vec::new(),
            calls: Vec::new(),
        })
    }

    /// Injective, content-bound deterministic token binding schema version, revision,
    /// analysis configuration, and the SHA-256 digest of all covered source files.
    pub fn snapshot_token(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut files: Vec<(&str, &str)> = self
            .provenance
            .iter()
            .flat_map(|p| p.covered_files.iter())
            .map(|fd| (fd.file.as_str(), fd.sha256.as_str()))
            .collect();
        files.sort_unstable();
        files.dedup();

        let mut hasher = Sha256::new();
        for (file, digest) in files {
            hasher.update((file.len() as u64).to_le_bytes());
            hasher.update(file.as_bytes());
            hasher.update((digest.len() as u64).to_le_bytes());
            hasher.update(digest.as_bytes());
        }
        let content_hash = hex::encode(hasher.finalize());
        format!(
            "v{}:{}:{}:{}:{}:{}",
            self.schema_version,
            self.revision.len(),
            self.revision,
            self.analysis_config.len(),
            self.analysis_config,
            &content_hash[..16]
        )
    }
}

/// Extracts text for a 1-based `(line, UTF-8 byte column)` span without ever panicking
/// on non-ASCII char boundaries or out-of-range coordinates. Supports single- and multi-line spans.
pub fn extract_span_text(lines: &[&str], span: Span) -> String {
    if span.start_line == 0 || span.start_line as usize > lines.len() || span.end_line < span.start_line {
        return String::new();
    }
    let floor_boundary = |s: &str, mut idx: usize| -> usize {
        idx = idx.min(s.len());
        while idx > 0 && !s.is_char_boundary(idx) {
            idx -= 1;
        }
        idx
    };
    let ceil_boundary = |s: &str, mut idx: usize| -> usize {
        idx = idx.min(s.len());
        while idx < s.len() && !s.is_char_boundary(idx) {
            idx += 1;
        }
        idx
    };

    if span.start_line == span.end_line {
        let line = lines[span.start_line as usize - 1];
        let start = floor_boundary(line, span.start_col.saturating_sub(1) as usize);
        let end = ceil_boundary(line, span.end_col.saturating_sub(1) as usize);
        return if start <= end {
            line[start..end].to_string()
        } else {
            String::new()
        };
    }

    let mut parts = Vec::new();
    let end_line = (span.end_line as usize).min(lines.len());
    for lno in span.start_line as usize..=end_line {
        let line = lines[lno - 1];
        if lno == span.start_line as usize {
            let start = floor_boundary(line, span.start_col.saturating_sub(1) as usize);
            parts.push(&line[start..]);
        } else if lno == end_line {
            let end = ceil_boundary(line, span.end_col.saturating_sub(1) as usize);
            parts.push(&line[..end]);
        } else {
            parts.push(line);
        }
    }
    parts.join("\n")
}

/// Confines a repo-relative `file` path to `source_root`, rejecting absolute paths,
/// parent traversal (`..`), and symlinks that escape `source_root`.
pub fn confine_path(source_root: &std::path::Path, file: &str) -> std::io::Result<std::path::PathBuf> {
    use std::io::{Error, ErrorKind};
    use std::path::{Component, Path};
    let rel = Path::new(file);
    if rel.is_absolute()
        || rel
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
    {
        return Err(Error::new(
            ErrorKind::PermissionDenied,
            format!("path escapes source root: {file}"),
        ));
    }
    let canon_root = std::fs::canonicalize(source_root)?;
    let canon_target = std::fs::canonicalize(canon_root.join(rel))?;
    if !canon_target.starts_with(&canon_root) {
        return Err(Error::new(
            ErrorKind::PermissionDenied,
            format!("canonical path escapes source root: {file}"),
        ));
    }
    Ok(canon_target)
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum QueryStatus {
    Complete,
    Partial,
    Stale,
    Truncated,
    Unsupported,
    Ambiguous,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SymbolSelector {
    ById(String),
    ByName(String),
    BySpan { file: String, line: u32, col: u32 },
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct LookupRequest {
    pub revision: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis_config: Option<String>,
    pub target: SymbolSelector,
    #[serde(default)]
    pub roles: Vec<UseRole>,
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub offset: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_snapshot_token: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct LookupResponse {
    pub status: QueryStatus,
    pub revision: String,
    pub analysis_config: String,
    pub snapshot_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol: Option<Symbol>,
    #[serde(default)]
    pub candidates: Vec<Symbol>,
    pub total_count: usize,
    pub occurrences: Vec<Occurrence>,
    #[serde(default)]
    pub coverage_notes: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DiffTarget {
    SameSymbolId(String),
    ExplicitPair { base_id: String, head_id: String },
    ByName(String),
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RevisionDiffRequest {
    pub base_revision: String,
    pub head_revision: String,
    pub target: DiffTarget,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RevisionDiffResponse {
    pub status: QueryStatus,
    pub base_symbol_id: Option<String>,
    pub head_symbol_id: Option<String>,
    pub added_occurrences: Vec<Occurrence>,
    pub removed_occurrences: Vec<Occurrence>,
    pub gained_consumers: Vec<String>,
    pub lost_consumers: Vec<String>,
    pub retained_consumers: Vec<String>,
    pub gained_consumer_scopes: Vec<String>,
    pub lost_consumer_scopes: Vec<String>,
    pub retained_consumer_scopes: Vec<String>,
    #[serde(default)]
    pub notes: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct GraphEdgeWitness {
    pub edge_id: i64,
    pub from_symbol_id: String,
    pub to_symbol_id: String,
    pub role: UseRole,
    pub file: String,
    pub span: Span,
    pub resolution_basis: ResolutionBasis,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PathExplanation {
    pub status: QueryStatus,
    pub snapshot_token: String,
    pub from_symbol_id: String,
    pub to_symbol_id: String,
    pub steps: Vec<GraphEdgeWitness>,
    pub hops_visited: usize,
    pub max_hops: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SearchCandidate {
    pub symbol: Symbol,
    pub score: f64,
    pub match_source: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct SpanExcerpt {
    pub file: String,
    pub span: Span,
    pub text: String,
    pub file_sha256: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_stable() {
        let d = Def {
            name: "x".into(),
            file: "a.ts".into(),
            line_start: 2,
            line_end: 2,
            resolution_tier: ResolutionTier::SyntacticHeuristic,
        };
        assert_eq!(d.key(), "a.ts:x:2");
    }

    #[test]
    fn json_round_trip() {
        let s = CpgSnapshot::new("abc", vec![], vec![]);
        assert_eq!(s.schema_version, 3);
        assert_eq!(
            serde_json::from_str::<CpgSnapshot>(&serde_json::to_string(&s).unwrap()).unwrap(),
            s
        );
    }

    #[test]
    fn tier_kebab_case() {
        assert_eq!(
            serde_json::to_string(&ResolutionTier::SyntacticHeuristic).unwrap(),
            "\"syntactic-heuristic\""
        );
        assert_eq!(
            serde_json::to_string(&ResolutionTier::Compiler).unwrap(),
            "\"compiler\""
        );
    }
}

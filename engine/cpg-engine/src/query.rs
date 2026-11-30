use crate::EngineError;
use cpg_schema::{
    confine_path, extract_span_text, AnalysisProvenance, Call, CpgSnapshot, Def, DiffTarget,
    LookupRequest, LookupResponse, Occurrence, QueryStatus, ResolutionBasis, ResolutionTier,
    RevisionDiffRequest, RevisionDiffResponse, Span, SpanExcerpt, Symbol, SymbolKind,
    SymbolSelector, UseRole,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

fn status_only(
    snap: &CpgSnapshot,
    status: QueryStatus,
    symbol: Option<Symbol>,
    candidates: Vec<Symbol>,
    coverage_notes: Vec<String>,
) -> LookupResponse {
    LookupResponse {
        status,
        revision: snap.revision.clone(),
        analysis_config: snap.analysis_config.clone(),
        snapshot_token: snap.snapshot_token(),
        symbol,
        candidates,
        total_count: 0,
        occurrences: vec![],
        coverage_notes,
    }
}

/// Consistent completeness rule shared by lookup and diff: at least one provenance entry
/// must exist for `language`, and all provenance entries for `language` must have `scope_complete`.
fn language_provenance_complete(provenance: &[AnalysisProvenance], language: &str) -> bool {
    let mut found = false;
    for p in provenance {
        if p.language == language {
            found = true;
            if !p.scope_complete {
                return false;
            }
        }
    }
    found
}

pub fn lookup_snapshot(snap: &CpgSnapshot, req: &LookupRequest) -> LookupResponse {
    let token = snap.snapshot_token();

    if let Some(expected_tok) = &req.expected_snapshot_token {
        if expected_tok != &token {
            return status_only(
                snap,
                QueryStatus::Stale,
                None,
                vec![],
                vec![format!(
                    "snapshot token mismatch: expected {expected_tok}, snapshot is {token}"
                )],
            );
        }
    }

    if let Some(req_cfg) = &req.analysis_config {
        if req_cfg != &snap.analysis_config {
            return status_only(
                snap,
                QueryStatus::Stale,
                None,
                vec![],
                vec![format!(
                    "analysis_config mismatch: requested {req_cfg}, snapshot has {}",
                    snap.analysis_config
                )],
            );
        }
    }

    let resolved: Vec<Symbol> = match &req.target {
        SymbolSelector::ById(id) => snap
            .symbols
            .iter()
            .filter(|s| &s.symbol_id == id)
            .cloned()
            .collect(),
        SymbolSelector::ByName(name) => snap
            .symbols
            .iter()
            .filter(|s| &s.name == name || &s.qualified_name == name)
            .cloned()
            .collect(),
        SymbolSelector::BySpan { file, line, col } => {
            let mut found = Vec::new();
            for s in &snap.symbols {
                if &s.file == file && span_contains(s.span, *line, *col) {
                    found.push(s.clone());
                }
            }
            if found.is_empty() {
                for occ in &snap.occurrences {
                    if &occ.file == file && span_contains(occ.span, *line, *col) {
                        if let Some(tid) = &occ.target_symbol_id {
                            if let Some(s) = snap.symbols.iter().find(|s| &s.symbol_id == tid) {
                                found.push(s.clone());
                            }
                        }
                    }
                }
            }
            found.sort();
            found.dedup_by(|a, b| a.symbol_id == b.symbol_id);
            found
        }
    };

    if resolved.len() > 1 {
        return status_only(
            snap,
            QueryStatus::Ambiguous,
            None,
            resolved,
            vec!["multiple symbols matched; select a symbol_id".into()],
        );
    }

    let Some(symbol) = resolved.into_iter().next() else {
        let all_complete = !snap.provenance.is_empty()
            && snap.provenance.iter().all(|p| p.scope_complete);
        return status_only(
            snap,
            if all_complete {
                QueryStatus::Complete
            } else {
                QueryStatus::Partial
            },
            None,
            vec![],
            vec![if all_complete {
                "symbol not found in complete snapshot".into()
            } else {
                "snapshot scope is incomplete; absence is not proven".into()
            }],
        );
    };

    let lang_provs: Vec<&AnalysisProvenance> = snap
        .provenance
        .iter()
        .filter(|p| p.language == symbol.language)
        .collect();
    let scope_complete = language_provenance_complete(&snap.provenance, &symbol.language);
    let mut coverage_notes = Vec::new();
    let mut unsupported_role = false;

    if lang_provs.is_empty() {
        coverage_notes.push(format!(
            "no provenance recorded for language {}",
            symbol.language
        ));
    } else {
        for p in &lang_provs {
            coverage_notes.extend(p.coverage_gaps.clone());
            for role in &req.roles {
                if !p.supported_roles.contains(role) {
                    unsupported_role = true;
                    coverage_notes.push(format!(
                        "adapter {} does not support role {}",
                        p.adapter_name,
                        role.as_str()
                    ));
                }
            }
        }
    }

    if unsupported_role {
        return status_only(
            snap,
            QueryStatus::Unsupported,
            Some(symbol),
            vec![],
            coverage_notes,
        );
    }

    let mut matched: Vec<Occurrence> = snap
        .occurrences
        .iter()
        .filter(|o| o.target_symbol_id.as_deref() == Some(symbol.symbol_id.as_str()))
        .filter(|o| req.roles.is_empty() || req.roles.contains(&o.role))
        .cloned()
        .collect();

    matched.sort_by(|a, b| {
        (&a.file, a.span.start_line, a.span.start_col, &a.occurrence_id).cmp(&(
            &b.file,
            b.span.start_line,
            b.span.start_col,
            &b.occurrence_id,
        ))
    });

    let total_count = matched.len();
    let paged: Vec<Occurrence> = if let Some(limit) = req.limit {
        matched.into_iter().skip(req.offset).take(limit).collect()
    } else {
        matched.into_iter().skip(req.offset).collect()
    };

    let truncated = req.offset + paged.len() < total_count;
    let adequate_resolution = symbol.resolution_tier == ResolutionTier::Compiler;

    let status = if truncated {
        QueryStatus::Truncated
    } else if !scope_complete || !adequate_resolution {
        if !adequate_resolution {
            coverage_notes.push(
                "symbol resolution_tier is not compiler; results may be partial".into(),
            );
        }
        QueryStatus::Partial
    } else {
        QueryStatus::Complete
    };

    LookupResponse {
        status,
        revision: snap.revision.clone(),
        analysis_config: snap.analysis_config.clone(),
        snapshot_token: token,
        symbol: Some(symbol),
        candidates: vec![],
        total_count,
        occurrences: paged,
        coverage_notes,
    }
}

/// Position-independent occurrence key `(enclosing_symbol_id, role, ordinal)` so pure
/// line shifts within the same enclosing declaration do not appear as add+remove noise.
fn index_occurrences_by_semantic_key(
    snap: &CpgSnapshot,
    target_id: &str,
) -> BTreeMap<(String, UseRole, usize), Occurrence> {
    let mut occs: Vec<Occurrence> = snap
        .occurrences
        .iter()
        .filter(|o| o.target_symbol_id.as_deref() == Some(target_id))
        .cloned()
        .collect();
    occs.sort_by(|a, b| {
        (&a.file, a.span.start_line, a.span.start_col, &a.occurrence_id).cmp(&(
            &b.file,
            b.span.start_line,
            b.span.start_col,
            &b.occurrence_id,
        ))
    });

    let mut counts: BTreeMap<(String, UseRole), usize> = BTreeMap::new();
    let mut map = BTreeMap::new();
    for o in occs {
        let ord = counts
            .entry((o.enclosing_symbol_id.clone(), o.role))
            .or_insert(0);
        let key = (o.enclosing_symbol_id.clone(), o.role, *ord);
        *ord += 1;
        map.insert(key, o);
    }
    map
}

pub fn diff_snapshots(
    base: &CpgSnapshot,
    head: &CpgSnapshot,
    req: &RevisionDiffRequest,
) -> RevisionDiffResponse {
    let (base_id, head_id) = match &req.target {
        DiffTarget::SameSymbolId(id) => (Some(id.clone()), Some(id.clone())),
        DiffTarget::ExplicitPair { base_id, head_id } => {
            (Some(base_id.clone()), Some(head_id.clone()))
        }
        DiffTarget::ByName(name) => {
            let base_matches: Vec<&Symbol> = base
                .symbols
                .iter()
                .filter(|s| &s.name == name || &s.qualified_name == name)
                .collect();
            let head_matches: Vec<&Symbol> = head
                .symbols
                .iter()
                .filter(|s| &s.name == name || &s.qualified_name == name)
                .collect();
            if base_matches.len() != 1 || head_matches.len() != 1 {
                return RevisionDiffResponse {
                    status: QueryStatus::Ambiguous,
                    base_symbol_id: base_matches.first().map(|s| s.symbol_id.clone()),
                    head_symbol_id: head_matches.first().map(|s| s.symbol_id.clone()),
                    added_occurrences: vec![],
                    removed_occurrences: vec![],
                    gained_consumers: vec![],
                    lost_consumers: vec![],
                    retained_consumers: vec![],
                    gained_consumer_scopes: vec![],
                    lost_consumer_scopes: vec![],
                    retained_consumer_scopes: vec![],
                    notes: vec![format!(
                        "symbol correspondence ambiguous for '{name}' (base matches={}, head matches={}); supply an explicit base_id/head_id pair",
                        base_matches.len(),
                        head_matches.len()
                    )],
                };
            }
            (
                Some(base_matches[0].symbol_id.clone()),
                Some(head_matches[0].symbol_id.clone()),
            )
        }
    };

    let base_sym = base_id
        .as_deref()
        .and_then(|id| base.symbols.iter().find(|s| s.symbol_id == id));
    let head_sym = head_id
        .as_deref()
        .and_then(|id| head.symbols.iter().find(|s| s.symbol_id == id));

    if base_sym.is_none() || head_sym.is_none() {
        return RevisionDiffResponse {
            status: QueryStatus::Ambiguous,
            base_symbol_id: base_id,
            head_symbol_id: head_id,
            added_occurrences: vec![],
            removed_occurrences: vec![],
            gained_consumers: vec![],
            lost_consumers: vec![],
            retained_consumers: vec![],
            gained_consumer_scopes: vec![],
            lost_consumer_scopes: vec![],
            retained_consumer_scopes: vec![],
            notes: vec![format!(
                "symbol missing in one revision (base_exists={}, head_exists={}); supply an explicit pair if renamed or moved",
                base_sym.is_some(),
                head_sym.is_some()
            )],
        };
    }

    let base_sym = base_sym.unwrap();
    let head_sym = head_sym.unwrap();

    let base_occs = index_occurrences_by_semantic_key(base, &base_sym.symbol_id);
    let head_occs = index_occurrences_by_semantic_key(head, &head_sym.symbol_id);

    let mut added_occurrences: Vec<Occurrence> = head_occs
        .iter()
        .filter(|(k, _)| !base_occs.contains_key(*k))
        .map(|(_, v)| v.clone())
        .collect();
    let mut removed_occurrences: Vec<Occurrence> = base_occs
        .iter()
        .filter(|(k, _)| !head_occs.contains_key(*k))
        .map(|(_, v)| v.clone())
        .collect();

    let sort_occ = |v: &mut Vec<Occurrence>| {
        v.sort_by(|a, b| {
            (&a.file, a.span.start_line, a.span.start_col, &a.occurrence_id).cmp(&(
                &b.file,
                b.span.start_line,
                b.span.start_col,
                &b.occurrence_id,
            ))
        });
    };
    sort_occ(&mut added_occurrences);
    sort_occ(&mut removed_occurrences);

    let base_consumers: BTreeSet<String> = base_occs
        .values()
        .map(|o| o.enclosing_symbol_id.clone())
        .collect();
    let head_consumers: BTreeSet<String> = head_occs
        .values()
        .map(|o| o.enclosing_symbol_id.clone())
        .collect();

    let base_scopes: BTreeSet<String> = base_occs
        .values()
        .map(|o| o.consumer_scope.clone())
        .collect();
    let head_scopes: BTreeSet<String> = head_occs
        .values()
        .map(|o| o.consumer_scope.clone())
        .collect();

    let base_prov_complete = language_provenance_complete(&base.provenance, &base_sym.language);
    let head_prov_complete = language_provenance_complete(&head.provenance, &head_sym.language);
    let compiler_resolved = base_sym.resolution_tier == ResolutionTier::Compiler
        && head_sym.resolution_tier == ResolutionTier::Compiler;
    let mut notes = Vec::new();
    if !compiler_resolved {
        notes.push("target symbol resolution_tier is not compiler; diff is partial".into());
    }
    if !base_prov_complete || !head_prov_complete {
        notes.push("snapshot provenance is missing or incomplete; diff is partial".into());
    }

    RevisionDiffResponse {
        status: if base_prov_complete && head_prov_complete && compiler_resolved {
            QueryStatus::Complete
        } else {
            QueryStatus::Partial
        },
        base_symbol_id: base_id,
        head_symbol_id: head_id,
        added_occurrences,
        removed_occurrences,
        gained_consumers: head_consumers.difference(&base_consumers).cloned().collect(),
        lost_consumers: base_consumers.difference(&head_consumers).cloned().collect(),
        retained_consumers: base_consumers.intersection(&head_consumers).cloned().collect(),
        gained_consumer_scopes: head_scopes.difference(&base_scopes).cloned().collect(),
        lost_consumer_scopes: base_scopes.difference(&head_scopes).cloned().collect(),
        retained_consumer_scopes: base_scopes.intersection(&head_scopes).cloned().collect(),
        notes,
    }
}

pub fn fetch_verified_span(
    snap: &CpgSnapshot,
    source_root: &Path,
    file: &str,
    span: Span,
) -> Result<SpanExcerpt, EngineError> {
    let expected = snap
        .provenance
        .iter()
        .flat_map(|p| p.covered_files.iter())
        .find(|fd| fd.file == file)
        .ok_or_else(|| EngineError::FileNotCovered(file.to_string()))?;

    let safe_path = confine_path(source_root, file)?;
    let bytes = fs::read(&safe_path)?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let actual_sha = hex::encode(hasher.finalize());
    if actual_sha != expected.sha256 {
        return Err(EngineError::StaleSpan {
            file: file.to_string(),
            expected_sha256: expected.sha256.clone(),
            actual_sha256: actual_sha,
        });
    }

    let content = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = content.lines().collect();
    let text = extract_span_text(&lines, span);

    Ok(SpanExcerpt {
        file: file.to_string(),
        span,
        text,
        file_sha256: actual_sha,
    })
}

/// Computes the transitive set of files invalidated by `changed_files` from `base_snap`:
/// starts with `changed_files` and repeatedly adds any file that references a symbol
/// declared in an already-invalidated file.
pub fn compute_invalidated_files(
    base_snap: &CpgSnapshot,
    changed_files: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut invalidated = changed_files.clone();
    loop {
        let invalidated_syms: BTreeSet<&str> = base_snap
            .symbols
            .iter()
            .filter(|s| invalidated.contains(&s.file))
            .map(|s| s.symbol_id.as_str())
            .collect();
        let before = invalidated.len();
        for occ in &base_snap.occurrences {
            if let Some(tid) = occ.target_symbol_id.as_deref() {
                if invalidated_syms.contains(tid) {
                    invalidated.insert(occ.file.clone());
                }
            }
        }
        if invalidated.len() == before {
            break;
        }
    }
    invalidated
}

/// Builds an incremental overlay from a clean head snapshot by emitting file-level
/// tombstones for all invalidated files (changed files + their dependents) and
/// inserting only the refreshed symbols, occurrences, defs, and calls for those files.
pub fn build_file_overlay(
    head_clean: &CpgSnapshot,
    invalidated_files: &BTreeSet<String>,
) -> CpgSnapshot {
    let mut symbols = Vec::new();
    let mut occurrences = Vec::new();
    let mut defs = Vec::new();
    let mut calls = Vec::new();

    for f in invalidated_files {
        symbols.push(Symbol {
            symbol_id: format!("tombstone:{f}"),
            name: String::new(),
            qualified_name: String::new(),
            kind: SymbolKind::Module,
            language: String::new(),
            file: f.clone(),
            span: Span {
                start_line: 0,
                start_col: 0,
                end_line: 0,
                end_col: 0,
            },
            container_id: None,
            resolution_tier: ResolutionTier::Compiler,
        });
        occurrences.push(Occurrence {
            occurrence_id: String::new(),
            target_symbol_id: None,
            file: f.clone(),
            span: Span {
                start_line: 0,
                start_col: 0,
                end_line: 0,
                end_col: 0,
            },
            enclosing_symbol_id: String::new(),
            consumer_scope: String::new(),
            role: UseRole::Read,
            resolution_basis: ResolutionBasis::CompilerStatic,
            uncertainty_note: None,
        });
        defs.push(Def {
            name: String::new(),
            file: f.clone(),
            line_start: 0,
            line_end: 0,
            resolution_tier: ResolutionTier::Compiler,
        });
        calls.push(Call {
            caller: String::new(),
            callee: String::new(),
            file: f.clone(),
            line: 0,
            resolution_tier: ResolutionTier::Compiler,
        });
    }

    for s in &head_clean.symbols {
        if invalidated_files.contains(&s.file) {
            symbols.push(s.clone());
        }
    }
    for o in &head_clean.occurrences {
        if invalidated_files.contains(&o.file) {
            occurrences.push(o.clone());
        }
    }
    for d in &head_clean.defs {
        if invalidated_files.contains(&d.file) {
            defs.push(d.clone());
        }
    }
    for c in &head_clean.calls {
        if invalidated_files.contains(&c.file) {
            calls.push(c.clone());
        }
    }

    CpgSnapshot {
        schema_version: head_clean.schema_version,
        revision: head_clean.revision.clone(),
        analysis_config: head_clean.analysis_config.clone(),
        provenance: head_clean.provenance.clone(),
        symbols,
        occurrences,
        defs,
        calls,
    }
}

fn span_contains(span: Span, line: u32, col: u32) -> bool {
    if line < span.start_line || line > span.end_line {
        return false;
    }
    if line == span.start_line && col < span.start_col {
        return false;
    }
    if line == span.end_line && col >= span.end_col {
        return false;
    }
    true
}

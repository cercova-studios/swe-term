use cpg_schema::{
    confine_path, extract_span_text, AnalysisProvenance, CpgSnapshot, GraphEdgeWitness,
    LookupRequest, LookupResponse, Occurrence, PathExplanation, QueryStatus, ResolutionBasis,
    ResolutionTier, SearchCandidate, Span, SpanExcerpt, Symbol, SymbolKind, SymbolSelector,
    UseRole, SCHEMA_VERSION,
};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use sha2::{Digest, Sha256};
use sqlite_vec::sqlite3_vec_init;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Once;
use thiserror::Error;
use vecsearch_query::fuse_rrf_i64;

pub const DEFAULT_WITNESS_WORK_LIMIT: i64 = 100_000;
pub const DEFAULT_WITNESS_MEMORY_BYTES: i64 = 16 * 1024 * 1024;

static VEC_INIT: Once = Once::new();
static PUBLISH_SEQ: AtomicU64 = AtomicU64::new(0);

fn ensure_sqlite_vec_registered() {
    VEC_INIT.call_once(|| unsafe {
        rusqlite::ffi::sqlite3_auto_extension(Some(std::mem::transmute(
            sqlite3_vec_init as *const (),
        )));
    });
}

#[derive(Debug, Error)]
pub enum ReadIndexError {
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("incompatible snapshot schema v{found} (expected v{expected}): reindex required")]
    IncompatibleSchema { found: u32, expected: u32 },
    #[error("stale snapshot token: expected {expected}, actual {actual}")]
    StaleSnapshot { expected: String, actual: String },
    #[error("stale span for {file}: expected sha256 {expected_sha256}, got {actual_sha256}")]
    StaleSpan {
        file: String,
        expected_sha256: String,
        actual_sha256: String,
    },
    #[error("file not covered in snapshot: {0}")]
    FileNotCovered(String),
    #[error("unknown symbol in snapshot: {0}")]
    UnknownSymbol(String),
    #[error("injected publication failure: {0}")]
    InjectedFailure(String),
}

#[derive(Clone, Debug, Default)]
pub struct ProjectionOptions {
    /// Optional vector dimension. When `None`, embeddings are disabled and no `vec0` table is created.
    pub embedding_dim: Option<usize>,
    /// Optional precomputed embeddings keyed by `symbol_id`.
    pub embeddings: HashMap<String, Vec<f32>>,
}

pub struct SqliteReadIndex {
    path: PathBuf,
    conn: Connection,
}

impl SqliteReadIndex {
    /// Atomically builds a fresh SQLite read projection from canonical `CpgSnapshot` facts
    /// and renames it into `db_path`. A failure before rename leaves any previous complete
    /// snapshot at `db_path` untouched and readable.
    pub fn publish_atomic(
        db_path: impl AsRef<Path>,
        snap: &CpgSnapshot,
        opts: &ProjectionOptions,
    ) -> Result<Self, ReadIndexError> {
        Self::publish_atomic_with_hook(db_path, snap, opts, || Ok(()))
    }

    /// Internal/test hook allowing simulation of an interrupted publication before atomic swap.
    pub fn publish_atomic_with_hook<F>(
        db_path: impl AsRef<Path>,
        snap: &CpgSnapshot,
        opts: &ProjectionOptions,
        before_swap: F,
    ) -> Result<Self, ReadIndexError>
    where
        F: FnOnce() -> Result<(), ReadIndexError>,
    {
        if snap.schema_version != SCHEMA_VERSION {
            return Err(ReadIndexError::IncompatibleSchema {
                found: snap.schema_version,
                expected: SCHEMA_VERSION,
            });
        }
        ensure_sqlite_vec_registered();
        let db_path = db_path.as_ref();
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let seq = PUBLISH_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = db_path.with_extension(format!("sqlite.tmp.{}.{seq}", std::process::id()));
        if tmp_path.exists() {
            let _ = fs::remove_file(&tmp_path);
        }

        let build_result: Result<(), ReadIndexError> = (|| {
            let mut conn = Connection::open(&tmp_path)?;
            build_schema(&conn, opts.embedding_dim)?;
            populate_snapshot(&mut conn, snap, opts)?;
            // Flush & fsync temp DB before atomic swap so a crash cannot leave a torn DB.
            drop(conn);
            fs::File::open(&tmp_path)?.sync_all()?;
            before_swap()?;
            fs::rename(&tmp_path, db_path)?;
            if let Some(parent) = db_path.parent() {
                let dir = if parent.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    parent
                };
                if let Ok(dir_file) = fs::File::open(dir) {
                    let _ = dir_file.sync_all();
                }
            }
            Ok(())
        })();

        if let Err(err) = build_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        Self::open_readonly(db_path)
    }

    pub fn open_readonly(db_path: impl AsRef<Path>) -> Result<Self, ReadIndexError> {
        ensure_sqlite_vec_registered();
        let path = db_path.as_ref().to_path_buf();
        let conn = Connection::open_with_flags(
            &path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        Ok(Self { path, conn })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn snapshot_token(&self) -> Result<String, ReadIndexError> {
        let tok: String = self.conn.query_row(
            "SELECT snapshot_token FROM snapshot_meta LIMIT 1",
            [],
            |r| r.get(0),
        )?;
        Ok(tok)
    }

    pub fn meta(&self) -> Result<(String, String, String), ReadIndexError> {
        let row = self.conn.query_row(
            "SELECT snapshot_token, revision, analysis_config FROM snapshot_meta LIMIT 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        Ok(row)
    }

    pub fn lookup(&self, req: &LookupRequest) -> Result<LookupResponse, ReadIndexError> {
        let (token, revision, analysis_config) = self.meta()?;

        if let Some(expected) = &req.expected_snapshot_token {
            if expected != &token {
                return Ok(LookupResponse {
                    status: QueryStatus::Stale,
                    revision,
                    analysis_config,
                    snapshot_token: token,
                    symbol: None,
                    candidates: vec![],
                    total_count: 0,
                    occurrences: vec![],
                    coverage_notes: vec![format!("snapshot token mismatch: expected {expected}")],
                });
            }
        }
        if revision != req.revision {
            return Ok(LookupResponse {
                status: QueryStatus::Stale,
                revision,
                analysis_config,
                snapshot_token: token,
                symbol: None,
                candidates: vec![],
                total_count: 0,
                occurrences: vec![],
                coverage_notes: vec![format!(
                    "revision mismatch: requested {}",
                    req.revision
                )],
            });
        }
        if let Some(req_cfg) = &req.analysis_config {
            if req_cfg != &analysis_config {
                return Ok(LookupResponse {
                    status: QueryStatus::Stale,
                    revision,
                    analysis_config,
                    snapshot_token: token,
                    symbol: None,
                    candidates: vec![],
                    total_count: 0,
                    occurrences: vec![],
                    coverage_notes: vec![format!(
                        "analysis_config mismatch: requested {req_cfg}"
                    )],
                });
            }
        }

        let resolved = self.resolve_selector(&req.target)?;
        if resolved.len() > 1 {
            return Ok(LookupResponse {
                status: QueryStatus::Ambiguous,
                revision,
                analysis_config,
                snapshot_token: token,
                symbol: None,
                candidates: resolved,
                total_count: 0,
                occurrences: vec![],
                coverage_notes: vec!["multiple symbols matched; select a symbol_id".into()],
            });
        }

        let Some(symbol) = resolved.into_iter().next() else {
            let provs = self.load_provenance()?;
            let all_complete = !provs.is_empty() && provs.iter().all(|p| p.scope_complete);
            return Ok(LookupResponse {
                status: if all_complete {
                    QueryStatus::Complete
                } else {
                    QueryStatus::Partial
                },
                revision,
                analysis_config,
                snapshot_token: token,
                symbol: None,
                candidates: vec![],
                total_count: 0,
                occurrences: vec![],
                coverage_notes: vec![if all_complete {
                    "symbol not found in complete snapshot".into()
                } else {
                    "snapshot scope is incomplete; absence is not proven".into()
                }],
            });
        };

        let provs = self.load_provenance()?;
        let prov = provs.iter().find(|p| p.language == symbol.language);
        let mut coverage_notes = Vec::new();
        let mut unsupported_role = false;
        let mut scope_complete = false;
        if let Some(p) = prov {
            scope_complete = p.scope_complete;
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
        if unsupported_role {
            return Ok(LookupResponse {
                status: QueryStatus::Unsupported,
                revision,
                analysis_config,
                snapshot_token: token,
                symbol: Some(symbol),
                candidates: vec![],
                total_count: 0,
                occurrences: vec![],
                coverage_notes,
            });
        }

        // Indexed SQL lookup on occurrences(target_symbol_id, file, start_line, start_col).
        let mut stmt = self.conn.prepare(
            "SELECT occurrence_id, target_symbol_id, file, start_line, start_col, end_line, end_col,
                    enclosing_symbol_id, consumer_scope, role, resolution_basis, uncertainty_note
             FROM occurrences
             WHERE target_symbol_id = ?1
             ORDER BY file, start_line, start_col, occurrence_id",
        )?;
        let rows = stmt.query_map([&symbol.symbol_id], row_to_occurrence)?;
        let mut matched = Vec::new();
        for r in rows {
            let occ = r?;
            if req.roles.is_empty() || req.roles.contains(&occ.role) {
                matched.push(occ);
            }
        }

        let total_count = matched.len();
        let paged: Vec<Occurrence> = if let Some(limit) = req.limit {
            matched.into_iter().skip(req.offset).take(limit).collect()
        } else {
            matched.into_iter().skip(req.offset).collect()
        };

        let truncated = req.offset + paged.len() < total_count;
        let adequate = symbol.resolution_tier == ResolutionTier::Compiler;
        let status = if truncated {
            QueryStatus::Truncated
        } else if !scope_complete || !adequate {
            QueryStatus::Partial
        } else {
            QueryStatus::Complete
        };

        Ok(LookupResponse {
            status,
            revision,
            analysis_config,
            snapshot_token: token,
            symbol: Some(symbol),
            candidates: vec![],
            total_count,
            occurrences: paged,
            coverage_notes,
        })
    }

    /// Hybrid candidate discovery: FTS5 lexical search + optional `sqlite-vec` `vec0` KNN search
    /// fused via the fork's `vecsearch_query::fuse_rrf_i64`. Works cleanly with embeddings disabled (`query_vec = None`).
    pub fn hybrid_search(
        &self,
        query: &str,
        query_vec: Option<&[f32]>,
        limit: usize,
        expected_snapshot_token: Option<&str>,
    ) -> Result<(String, Vec<SearchCandidate>), ReadIndexError> {
        let token = self.snapshot_token()?;
        if let Some(exp) = expected_snapshot_token {
            if exp != token {
                return Err(ReadIndexError::StaleSnapshot {
                    expected: exp.to_string(),
                    actual: token,
                });
            }
        }

        let mut branches: Vec<Vec<(i64, f64)>> = Vec::new();
        let mut sources: HashMap<i64, Vec<&'static str>> = HashMap::new();
        let cap = (limit * 4).max(20) as i64;

        // 1. FTS5 lexical search.
        let sanitized = sanitize_fts_query(query);
        if !sanitized.is_empty() {
            let mut stmt = self.conn.prepare(
                "SELECT s.id, -bm25(symbols_fts)
                 FROM symbols_fts
                 JOIN symbols s ON s.symbol_id = symbols_fts.symbol_id
                 WHERE symbols_fts MATCH ?1
                 ORDER BY bm25(symbols_fts), s.id
                 LIMIT ?2",
            )?;
            let fts_rows: Vec<(i64, f64)> = stmt
                .query_map(params![sanitized, cap], |r| {
                    Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?.max(0.0001)))
                })?
                .collect::<Result<_, _>>()?;
            for &(id, _) in &fts_rows {
                sources.entry(id).or_default().push("fts5");
            }
            if !fts_rows.is_empty() {
                branches.push(fts_rows);
            }
        }

        // 2. Optional sqlite-vec KNN search (when vec0 table exists and query_vec is provided).
        if let Some(qvec) = query_vec {
            let has_vec: bool = self.conn.query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='symbols_vec')",
                [],
                |r| r.get(0),
            )?;
            if has_vec {
                let blob = floats_to_le_bytes(qvec);
                let mut stmt = self.conn.prepare(
                    "SELECT s.id, v.distance
                     FROM symbols_vec v
                     JOIN symbols s ON s.symbol_id = v.symbol_id
                     WHERE v.embedding MATCH ?1 AND k = ?2
                     ORDER BY v.distance, s.id",
                )?;
                let vec_rows: Vec<(i64, f64)> = stmt
                    .query_map(params![blob, cap], |r| {
                        let dist: f64 = r.get(1)?;
                        Ok((r.get::<_, i64>(0)?, 1.0 / (1.0 + dist.max(0.0))))
                    })?
                    .collect::<Result<_, _>>()?;
                for &(id, _) in &vec_rows {
                    sources.entry(id).or_default().push("sqlite-vec");
                }
                if !vec_rows.is_empty() {
                    branches.push(vec_rows);
                }
            }
        }

        let mut fused = fuse_rrf_i64(&branches, 60.0, None);
        fused.truncate(limit);

        let mut out = Vec::with_capacity(fused.len());
        for (rowid, score) in fused {
            if let Some(sym) = self.get_symbol_by_rowid(rowid)? {
                let match_source = sources
                    .get(&rowid)
                    .map(|v| v.join("+"))
                    .unwrap_or_default();
                out.push(SearchCandidate {
                    symbol: sym,
                    score,
                    match_source,
                });
            }
        }
        Ok((token, out))
    }

    /// Bounded witness-path traversal via the sqlite-vec fork's native `graph_witness`
    /// SQL function, enforcing hop, work, and memory limits and preserving exact `edge_id` evidence.
    pub fn explain_path(
        &self,
        from_symbol_id: &str,
        to_symbol_id: &str,
        max_hops: usize,
        expected_snapshot_token: Option<&str>,
    ) -> Result<PathExplanation, ReadIndexError> {
        self.explain_path_bounded(
            from_symbol_id,
            to_symbol_id,
            max_hops,
            DEFAULT_WITNESS_WORK_LIMIT,
            DEFAULT_WITNESS_MEMORY_BYTES,
            expected_snapshot_token,
        )
    }

    /// Bounded witness-path traversal with explicit native `graph_witness` work and memory budgets.
    pub fn explain_path_bounded(
        &self,
        from_symbol_id: &str,
        to_symbol_id: &str,
        max_hops: usize,
        work_limit: i64,
        memory_limit_bytes: i64,
        expected_snapshot_token: Option<&str>,
    ) -> Result<PathExplanation, ReadIndexError> {
        let token = self.snapshot_token()?;
        if let Some(exp) = expected_snapshot_token {
            if exp != token {
                return Ok(PathExplanation {
                    status: QueryStatus::Stale,
                    snapshot_token: token,
                    from_symbol_id: from_symbol_id.to_string(),
                    to_symbol_id: to_symbol_id.to_string(),
                    steps: vec![],
                    hops_visited: 0,
                    max_hops,
                });
            }
        }

        if from_symbol_id == to_symbol_id {
            return Ok(PathExplanation {
                status: QueryStatus::Complete,
                snapshot_token: token,
                from_symbol_id: from_symbol_id.to_string(),
                to_symbol_id: to_symbol_id.to_string(),
                steps: vec![],
                hops_visited: 0,
                max_hops,
            });
        }

        let provs = self.load_provenance()?;
        let scope_complete = !provs.is_empty() && provs.iter().all(|p| p.scope_complete);

        let src_id: Option<i64> = self
            .conn
            .query_row(
                "SELECT id FROM symbols WHERE symbol_id = ?1",
                [from_symbol_id],
                |r| r.get(0),
            )
            .optional()?;
        let dst_id: Option<i64> = self
            .conn
            .query_row(
                "SELECT id FROM symbols WHERE symbol_id = ?1",
                [to_symbol_id],
                |r| r.get(0),
            )
            .optional()?;

        // An unknown endpoint is a caller error, not evidence that no path exists.
        let src_id = src_id.ok_or_else(|| ReadIndexError::UnknownSymbol(from_symbol_id.into()))?;
        let dst_id = dst_id.ok_or_else(|| ReadIndexError::UnknownSymbol(to_symbol_id.into()))?;

        let raw_json: String = match self.conn.query_row(
            "SELECT graph_witness('graph_edges', 'src', 'dst', 'edge_id', ?1, ?2, ?3, ?4)",
            params![src_id, dst_id, work_limit, memory_limit_bytes],
            |r| r.get(0),
        ) {
            Ok(text) => text,
            Err(e) if is_witness_limit_error(&e) => {
                return Ok(PathExplanation {
                    status: QueryStatus::Truncated,
                    snapshot_token: token,
                    from_symbol_id: from_symbol_id.to_string(),
                    to_symbol_id: to_symbol_id.to_string(),
                    steps: vec![],
                    hops_visited: 0,
                    max_hops,
                });
            }
            Err(e) => return Err(e.into()),
        };

        let pairs: Vec<(i64, Option<i64>)> = serde_json::from_str(&raw_json)?;
        if pairs.len() <= 1 {
            return Ok(PathExplanation {
                status: if scope_complete {
                    QueryStatus::Complete
                } else {
                    QueryStatus::Partial
                },
                snapshot_token: token,
                from_symbol_id: from_symbol_id.to_string(),
                to_symbol_id: to_symbol_id.to_string(),
                steps: vec![],
                hops_visited: 0,
                max_hops,
            });
        }

        let edge_ids: Vec<i64> = pairs[1..].iter().filter_map(|&(_, eid)| eid).collect();
        if edge_ids.len() > max_hops {
            return Ok(PathExplanation {
                status: QueryStatus::Truncated,
                snapshot_token: token,
                from_symbol_id: from_symbol_id.to_string(),
                to_symbol_id: to_symbol_id.to_string(),
                steps: vec![],
                hops_visited: edge_ids.len(),
                max_hops,
            });
        }

        let mut stmt = self.conn.prepare(
            "SELECT edge_id, enclosing_symbol_id, target_symbol_id, role, file,
                    start_line, start_col, end_line, end_col, resolution_basis
             FROM occurrences
             WHERE edge_id = ?1",
        )?;
        let mut steps = Vec::with_capacity(edge_ids.len());
        for eid in &edge_ids {
            let w = stmt.query_row([eid], |r| {
                Ok(GraphEdgeWitness {
                    edge_id: r.get(0)?,
                    from_symbol_id: r.get(1)?,
                    to_symbol_id: r.get(2)?,
                    role: decode(r, 3, UseRole::parse)?,
                    file: r.get(4)?,
                    span: Span {
                        start_line: r.get(5)?,
                        start_col: r.get(6)?,
                        end_line: r.get(7)?,
                        end_col: r.get(8)?,
                    },
                    resolution_basis: decode(r, 9, ResolutionBasis::parse)?,
                })
            })?;
            steps.push(w);
        }

        Ok(PathExplanation {
            status: QueryStatus::Complete,
            snapshot_token: token,
            from_symbol_id: from_symbol_id.to_string(),
            to_symbol_id: to_symbol_id.to_string(),
            hops_visited: steps.len(),
            steps,
            max_hops,
        })
    }

    /// Revision-aware span fetch: confines path to `source_root` and verifies disk file SHA-256 against `covered_files`.
    pub fn fetch_span(
        &self,
        source_root: impl AsRef<Path>,
        file: &str,
        span: Span,
        expected_snapshot_token: Option<&str>,
    ) -> Result<SpanExcerpt, ReadIndexError> {
        let token = self.snapshot_token()?;
        if let Some(exp) = expected_snapshot_token {
            if exp != token {
                return Err(ReadIndexError::StaleSnapshot {
                    expected: exp.to_string(),
                    actual: token,
                });
            }
        }
        let expected_sha: Option<String> = self
            .conn
            .query_row(
                "SELECT sha256 FROM covered_files WHERE file = ?1",
                [file],
                |r| r.get(0),
            )
            .optional()?;
        let expected_sha =
            expected_sha.ok_or_else(|| ReadIndexError::FileNotCovered(file.to_string()))?;

        let safe_path = confine_path(source_root.as_ref(), file)?;
        let bytes = fs::read(&safe_path)?;
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let actual_sha = hex::encode(hasher.finalize());
        if actual_sha != expected_sha {
            return Err(ReadIndexError::StaleSpan {
                file: file.to_string(),
                expected_sha256: expected_sha,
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

    fn resolve_selector(&self, sel: &SymbolSelector) -> Result<Vec<Symbol>, ReadIndexError> {
        match sel {
            SymbolSelector::ById(id) => Ok(self.get_symbol_by_id(id)?.into_iter().collect()),
            SymbolSelector::ByName(name) => {
                let mut stmt = self.conn.prepare(
                    "SELECT symbol_id, name, qualified_name, kind, language, file,
                            start_line, start_col, end_line, end_col, container_id, resolution_tier
                     FROM symbols
                     WHERE name = ?1 OR qualified_name = ?1
                     ORDER BY symbol_id",
                )?;
                let mut out: Vec<Symbol> = stmt
                    .query_map([name], row_to_symbol)?
                    .collect::<Result<_, _>>()?;
                out.sort();
                Ok(out)
            }
            SymbolSelector::BySpan { file, line, col } => {
                let mut stmt = self.conn.prepare(
                    "SELECT symbol_id, name, qualified_name, kind, language, file,
                            start_line, start_col, end_line, end_col, container_id, resolution_tier
                     FROM symbols
                     WHERE file = ?1
                       AND start_line <= ?2 AND end_line >= ?2
                       AND (start_line < ?2 OR start_col <= ?3)
                       AND (end_line > ?2 OR end_col > ?3)
                     ORDER BY symbol_id",
                )?;
                let mut out: Vec<Symbol> = stmt
                    .query_map(params![file, *line, *col], row_to_symbol)?
                    .collect::<Result<_, _>>()?;
                if out.is_empty() {
                    let mut ostmt = self.conn.prepare(
                        "SELECT DISTINCT target_symbol_id FROM occurrences
                         WHERE file = ?1 AND target_symbol_id IS NOT NULL
                           AND start_line <= ?2 AND end_line >= ?2
                           AND (start_line < ?2 OR start_col <= ?3)
                           AND (end_line > ?2 OR end_col > ?3)",
                    )?;
                    let tids: Vec<String> = ostmt
                        .query_map(params![file, *line, *col], |r| r.get(0))?
                        .collect::<Result<_, _>>()?;
                    for tid in tids {
                        if let Some(s) = self.get_symbol_by_id(&tid)? {
                            out.push(s);
                        }
                    }
                }
                out.sort();
                out.dedup_by(|a, b| a.symbol_id == b.symbol_id);
                Ok(out)
            }
        }
    }

    fn get_symbol_by_id(&self, id: &str) -> Result<Option<Symbol>, ReadIndexError> {
        Ok(self
            .conn
            .query_row(
                "SELECT symbol_id, name, qualified_name, kind, language, file,
                        start_line, start_col, end_line, end_col, container_id, resolution_tier
                 FROM symbols WHERE symbol_id = ?1",
                [id],
                row_to_symbol,
            )
            .optional()?)
    }

    fn get_symbol_by_rowid(&self, rowid: i64) -> Result<Option<Symbol>, ReadIndexError> {
        Ok(self
            .conn
            .query_row(
                "SELECT symbol_id, name, qualified_name, kind, language, file,
                        start_line, start_col, end_line, end_col, container_id, resolution_tier
                 FROM symbols WHERE id = ?1",
                [rowid],
                row_to_symbol,
            )
            .optional()?)
    }

    fn load_provenance(&self) -> Result<Vec<AnalysisProvenance>, ReadIndexError> {
        let mut stmt = self.conn.prepare(
            "SELECT revision, analysis_config, language, adapter_name, adapter_version,
                    supported_roles_json, scope_complete, coverage_gaps_json
             FROM provenance",
        )?;
        let rows = stmt.query_map([], |r| {
            let roles_json: String = r.get(5)?;
            let gaps_json: String = r.get(7)?;
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                roles_json,
                r.get::<_, i64>(6)? != 0,
                gaps_json,
            ))
        })?;
        let mut out = Vec::new();
        for r in rows {
            let (rev, cfg, lang, aname, aver, roles_json, complete, gaps_json) = r?;
            out.push(AnalysisProvenance {
                revision: rev,
                analysis_config: cfg,
                language: lang,
                adapter_name: aname,
                adapter_version: aver,
                supported_roles: serde_json::from_str(&roles_json)?,
                covered_files: vec![],
                scope_complete: complete,
                coverage_gaps: serde_json::from_str(&gaps_json)?,
            });
        }
        Ok(out)
    }
}

fn build_schema(conn: &Connection, embedding_dim: Option<usize>) -> Result<(), ReadIndexError> {
    conn.execute_batch(
        "
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        CREATE TABLE snapshot_meta (
            snapshot_token TEXT NOT NULL,
            schema_version INTEGER NOT NULL,
            revision TEXT NOT NULL,
            analysis_config TEXT NOT NULL
        );
        CREATE TABLE provenance (
            revision TEXT NOT NULL,
            analysis_config TEXT NOT NULL,
            language TEXT NOT NULL,
            adapter_name TEXT NOT NULL,
            adapter_version TEXT NOT NULL,
            supported_roles_json TEXT NOT NULL,
            scope_complete INTEGER NOT NULL,
            coverage_gaps_json TEXT NOT NULL
        );
        CREATE TABLE covered_files (
            file TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL
        );
        CREATE TABLE symbols (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol_id TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            qualified_name TEXT NOT NULL,
            kind TEXT NOT NULL,
            language TEXT NOT NULL,
            file TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            start_col INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            end_col INTEGER NOT NULL,
            container_id TEXT,
            resolution_tier TEXT NOT NULL
        );
        CREATE INDEX idx_sym_name ON symbols(name);
        CREATE INDEX idx_sym_qname ON symbols(qualified_name);
        CREATE INDEX idx_sym_file ON symbols(file);

        CREATE TABLE occurrences (
            edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
            occurrence_id TEXT NOT NULL UNIQUE,
            target_symbol_id TEXT,
            file TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            start_col INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            end_col INTEGER NOT NULL,
            enclosing_symbol_id TEXT NOT NULL,
            consumer_scope TEXT NOT NULL,
            role TEXT NOT NULL,
            resolution_basis TEXT NOT NULL,
            uncertainty_note TEXT
        );
        CREATE INDEX idx_occ_target ON occurrences(target_symbol_id, file, start_line, start_col);
        CREATE INDEX idx_occ_enclosing ON occurrences(enclosing_symbol_id);
        CREATE INDEX idx_occ_file ON occurrences(file);

        CREATE TABLE graph_edges (
            edge_id INTEGER PRIMARY KEY,
            src INTEGER NOT NULL,
            dst INTEGER NOT NULL
        );
        CREATE INDEX idx_graph_edges_src ON graph_edges(src);

        CREATE VIRTUAL TABLE symbols_fts USING fts5(
            symbol_id UNINDEXED,
            name,
            qualified_name,
            kind,
            file
        );
        ",
    )?;
    if let Some(dim) = embedding_dim {
        conn.execute(
            &format!(
                "CREATE VIRTUAL TABLE symbols_vec USING vec0(symbol_id text primary key, embedding float[{dim}])"
            ),
            [],
        )?;
    }
    Ok(())
}

fn populate_snapshot(
    conn: &mut Connection,
    snap: &CpgSnapshot,
    opts: &ProjectionOptions,
) -> Result<(), ReadIndexError> {
    let tx = conn.transaction()?;
    tx.execute(
        "INSERT INTO snapshot_meta (snapshot_token, schema_version, revision, analysis_config) VALUES (?1, ?2, ?3, ?4)",
        params![
            snap.snapshot_token(),
            snap.schema_version,
            snap.revision,
            snap.analysis_config,
        ],
    )?;

    for p in &snap.provenance {
        tx.execute(
            "INSERT INTO provenance (revision, analysis_config, language, adapter_name, adapter_version, supported_roles_json, scope_complete, coverage_gaps_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                p.revision,
                p.analysis_config,
                p.language,
                p.adapter_name,
                p.adapter_version,
                serde_json::to_string(&p.supported_roles)?,
                if p.scope_complete { 1i64 } else { 0i64 },
                serde_json::to_string(&p.coverage_gaps)?,
            ],
        )?;
        for fd in &p.covered_files {
            tx.execute(
                "INSERT OR REPLACE INTO covered_files (file, sha256) VALUES (?1, ?2)",
                params![fd.file, fd.sha256],
            )?;
        }
    }

    let mut sym_rowids: HashMap<&str, i64> = HashMap::with_capacity(snap.symbols.len());
    for s in &snap.symbols {
        let tier_str = match s.resolution_tier {
            ResolutionTier::Compiler => "compiler",
            ResolutionTier::SyntacticHeuristic => "syntactic-heuristic",
        };
        tx.execute(
            "INSERT INTO symbols (symbol_id, name, qualified_name, kind, language, file, start_line, start_col, end_line, end_col, container_id, resolution_tier)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                s.symbol_id,
                s.name,
                s.qualified_name,
                s.kind.as_str(),
                s.language,
                s.file,
                s.span.start_line,
                s.span.start_col,
                s.span.end_line,
                s.span.end_col,
                s.container_id,
                tier_str,
            ],
        )?;
        sym_rowids.insert(s.symbol_id.as_str(), tx.last_insert_rowid());
        tx.execute(
            "INSERT INTO symbols_fts (symbol_id, name, qualified_name, kind, file) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![s.symbol_id, s.name, s.qualified_name, s.kind.as_str(), s.file],
        )?;
        if let Some(dim) = opts.embedding_dim {
            if let Some(vec) = opts.embeddings.get(&s.symbol_id) {
                if vec.len() == dim {
                    tx.execute(
                        "INSERT INTO symbols_vec (symbol_id, embedding) VALUES (?1, ?2)",
                        params![s.symbol_id, floats_to_le_bytes(vec)],
                    )?;
                }
            }
        }
    }

    for o in &snap.occurrences {
        tx.execute(
            "INSERT INTO occurrences (occurrence_id, target_symbol_id, file, start_line, start_col, end_line, end_col, enclosing_symbol_id, consumer_scope, role, resolution_basis, uncertainty_note)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                o.occurrence_id,
                o.target_symbol_id,
                o.file,
                o.span.start_line,
                o.span.start_col,
                o.span.end_line,
                o.span.end_col,
                o.enclosing_symbol_id,
                o.consumer_scope,
                o.role.as_str(),
                o.resolution_basis.as_str(),
                o.uncertainty_note,
            ],
        )?;
        let edge_id = tx.last_insert_rowid();
        if let Some(target) = o.target_symbol_id.as_deref() {
            if let (Some(&src), Some(&dst)) = (
                sym_rowids.get(o.enclosing_symbol_id.as_str()),
                sym_rowids.get(target),
            ) {
                tx.execute(
                    "INSERT INTO graph_edges (edge_id, src, dst) VALUES (?1, ?2, ?3)",
                    params![edge_id, src, dst],
                )?;
            }
        }
    }

    tx.commit()?;
    Ok(())
}

fn row_to_symbol(r: &rusqlite::Row<'_>) -> rusqlite::Result<Symbol> {
    let tier_str: String = r.get(11)?;
    Ok(Symbol {
        symbol_id: r.get(0)?,
        name: r.get(1)?,
        qualified_name: r.get(2)?,
        kind: decode(r, 3, SymbolKind::parse)?,
        language: r.get(4)?,
        file: r.get(5)?,
        span: Span {
            start_line: r.get(6)?,
            start_col: r.get(7)?,
            end_line: r.get(8)?,
            end_col: r.get(9)?,
        },
        container_id: r.get(10)?,
        resolution_tier: if tier_str == "compiler" {
            ResolutionTier::Compiler
        } else {
            ResolutionTier::SyntacticHeuristic
        },
    })
}

fn row_to_occurrence(r: &rusqlite::Row<'_>) -> rusqlite::Result<Occurrence> {
    Ok(Occurrence {
        occurrence_id: r.get(0)?,
        target_symbol_id: r.get(1)?,
        file: r.get(2)?,
        span: Span {
            start_line: r.get(3)?,
            start_col: r.get(4)?,
            end_line: r.get(5)?,
            end_col: r.get(6)?,
        },
        enclosing_symbol_id: r.get(7)?,
        consumer_scope: r.get(8)?,
        role: decode(r, 9, UseRole::parse)?,
        resolution_basis: decode(r, 10, ResolutionBasis::parse)?,
        uncertainty_note: r.get(11)?,
    })
}

fn floats_to_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for f in v {
        out.extend_from_slice(&f.to_le_bytes());
    }
    out
}

/// Decodes a stored enum column. An unknown value is corruption and fails the read, rather
/// than being reported as a plausible default such as `Read` or `CompilerStatic`.
fn decode<T>(
    r: &rusqlite::Row<'_>,
    idx: usize,
    parse: fn(&str) -> Option<T>,
) -> rusqlite::Result<T> {
    let raw: String = r.get(idx)?;
    parse(&raw).ok_or_else(|| {
        rusqlite::Error::FromSqlConversionFailure(
            idx,
            rusqlite::types::Type::Text,
            format!("unknown enum value {raw:?}").into(),
        )
    })
}

/// True only for the fork's `graph_witness` budget errors. An interrupt is a cancellation,
/// not an exhausted budget, so it propagates as an error instead of becoming `Truncated`.
fn is_witness_limit_error(e: &rusqlite::Error) -> bool {
    matches!(
        e,
        rusqlite::Error::SqliteFailure(_, Some(msg))
            if msg == "graph_witness: work limit exceeded"
                || msg == "graph_witness: memory limit exceeded"
    )
}

fn sanitize_fts_query(q: &str) -> String {
    q.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|tok| !tok.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

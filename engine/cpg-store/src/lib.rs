use arrow::array::{StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use cpg_schema::{
    AnalysisProvenance, Call, CpgSnapshot, Def, Occurrence, ResolutionBasis, ResolutionTier, Span,
    Symbol, SymbolKind, UseRole, SCHEMA_VERSION,
};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::Cursor,
    path::{Path, PathBuf},
    sync::Arc,
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("arrow: {0}")]
    Arrow(#[from] arrow::error::ArrowError),
    #[error("incompatible snapshot schema v{found} (expected v{expected}): reindex required")]
    IncompatibleSchema { found: u32, expected: u32 },
    #[error("invalid revision: {0}")]
    InvalidRevision(String),
    #[error("invalid path: {0}")]
    InvalidPath(String),
    #[error("unknown resolution tier: {0}")]
    UnknownTier(String),
    #[error("unknown enum value in {field}: {value}")]
    UnknownEnum { field: &'static str, value: String },
    #[error("revision not found: {0}")]
    RevisionNotFound(String),
    #[error("inconsistent layer chain: {0}")]
    Chain(String),
}

fn validate_revision(rev: &str) -> Result<(), StoreError> {
    if rev.is_empty()
        || rev.contains("..")
        || rev.contains('/')
        || rev.contains('\\')
        || rev.starts_with('.')
    {
        return Err(StoreError::InvalidRevision(rev.to_string()));
    }
    Ok(())
}

fn validate_filename(name: &str) -> Result<(), StoreError> {
    if name.is_empty()
        || name.contains("..")
        || name.contains('/')
        || name.contains('\\')
        || name.starts_with('.')
    {
        return Err(StoreError::InvalidPath(name.to_string()));
    }
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Manifest {
    pub schema_version: u32,
    #[serde(default)]
    pub generation: u64,
    pub revision: String,
    #[serde(default)]
    pub analysis_config: String,
    pub parent_revision: Option<String>,
    pub layer: u32,
    pub defs_file: String,
    pub calls_file: String,
    #[serde(default)]
    pub symbols_file: String,
    #[serde(default)]
    pub occurrences_file: String,
    #[serde(default)]
    pub provenance_file: String,
}

#[derive(Clone, Debug)]
pub struct SnapshotStore {
    root: PathBuf,
}

impl SnapshotStore {
    pub fn open(root: impl AsRef<Path>) -> Result<Self, StoreError> {
        fs::create_dir_all(root.as_ref())?;
        Ok(Self {
            root: root.as_ref().to_path_buf(),
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn max_generation(&self) -> Result<u64, StoreError> {
        let mut max_gen = 0u64;
        if self.root.exists() {
            for entry in fs::read_dir(&self.root)? {
                let path = entry?.path();
                if path.is_file() {
                    if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                        if name.ends_with(".manifest.json") {
                            let data = fs::read(&path)?;
                            let m: Manifest = serde_json::from_slice(&data)?;
                            if m.generation > max_gen {
                                max_gen = m.generation;
                            }
                        }
                    }
                }
            }
        }
        Ok(max_gen)
    }

    pub fn write_snapshot(&self, snapshot: &CpgSnapshot) -> Result<Manifest, StoreError> {
        let next_gen = self.max_generation()? + 1;
        self.write_layer(snapshot, None, 0, next_gen)
    }

    pub fn write_overlay(
        &self,
        snapshot: &CpgSnapshot,
        parent: &str,
    ) -> Result<Manifest, StoreError> {
        let gen = self.max_generation()?.max(1);
        self.write_overlay_at_layer(snapshot, parent, 1, gen)
    }

    pub fn write_overlay_at_layer(
        &self,
        snapshot: &CpgSnapshot,
        parent: &str,
        layer: u32,
        generation: u64,
    ) -> Result<Manifest, StoreError> {
        self.write_layer(snapshot, Some(parent), layer, generation)
    }

    fn write_layer(
        &self,
        s: &CpgSnapshot,
        parent: Option<&str>,
        layer: u32,
        generation: u64,
    ) -> Result<Manifest, StoreError> {
        if s.schema_version != SCHEMA_VERSION {
            return Err(StoreError::IncompatibleSchema {
                found: s.schema_version,
                expected: SCHEMA_VERSION,
            });
        }
        validate_revision(&s.revision)?;
        if let Some(p) = parent {
            validate_revision(p)?;
        }
        let stem = format!("g{generation}-{}-{layer}", s.revision);
        let defs = format!("{stem}.defs.arrow");
        let calls = format!("{stem}.calls.arrow");
        let symbols = format!("{stem}.symbols.arrow");
        let occurrences = format!("{stem}.occurrences.arrow");
        let provenance = format!("{stem}.provenance.json");

        write_defs(&self.root.join(&defs), &s.defs)?;
        write_calls(&self.root.join(&calls), &s.calls)?;
        write_symbols(&self.root.join(&symbols), &s.symbols)?;
        write_occurrences(&self.root.join(&occurrences), &s.occurrences)?;
        fs::write(
            self.root.join(&provenance),
            serde_json::to_vec_pretty(&s.provenance)?,
        )?;

        let m = Manifest {
            schema_version: SCHEMA_VERSION,
            generation,
            revision: s.revision.clone(),
            analysis_config: s.analysis_config.clone(),
            parent_revision: parent.map(str::to_owned),
            layer,
            defs_file: defs,
            calls_file: calls,
            symbols_file: symbols,
            occurrences_file: occurrences,
            provenance_file: provenance,
        };
        let manifest_path = self.root.join(format!("{stem}.manifest.json"));
        let tmp_path = self.root.join(format!("{stem}.manifest.json.tmp"));
        fs::write(&tmp_path, serde_json::to_vec_pretty(&m)?)?;
        fs::rename(&tmp_path, &manifest_path)?;
        Ok(m)
    }

    pub fn discover_manifests(&self) -> Result<Vec<Manifest>, StoreError> {
        let mut manifests = Vec::new();
        if self.root.exists() {
            for entry in fs::read_dir(&self.root)? {
                let entry = entry?;
                let path = entry.path();
                if path.is_file() {
                    if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                        if name.ends_with(".manifest.json") {
                            let data = fs::read(&path)?;
                            let m: Manifest = serde_json::from_slice(&data)?;
                            if m.schema_version != SCHEMA_VERSION {
                                return Err(StoreError::IncompatibleSchema {
                                    found: m.schema_version,
                                    expected: SCHEMA_VERSION,
                                });
                            }
                            manifests.push(m);
                        }
                    }
                }
            }
        }
        // A re-ingested base starts a new generation; older generations are dead history.
        if let Some(max_gen) = manifests.iter().map(|m| m.generation).max() {
            manifests.retain(|m| m.generation == max_gen);
        }
        // Within the live generation, replay base-first along parent_revision and refuse an
        // ambiguous chain rather than guess an order.
        order_by_parent_chain(manifests)
    }

    pub fn query_revision(
        &self,
        manifests: &[Manifest],
        revision: &str,
    ) -> Result<CpgSnapshot, StoreError> {
        let mut by_rev: HashMap<&str, &Manifest> = HashMap::new();
        for m in manifests {
            if by_rev.insert(m.revision.as_str(), m).is_some() {
                return Err(StoreError::InvalidRevision(format!(
                    "duplicate manifest for revision '{}' in generation {}",
                    m.revision, m.generation
                )));
            }
        }
        let mut chain: Vec<Manifest> = Vec::new();
        let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut curr = revision;
        loop {
            if !seen.insert(curr) {
                return Err(StoreError::InvalidRevision(format!(
                    "manifest cycle involving revision '{curr}'"
                )));
            }
            let m = by_rev
                .get(curr)
                .ok_or_else(|| StoreError::RevisionNotFound(curr.to_string()))?;
            chain.push((*m).clone());
            match m.parent_revision.as_deref() {
                Some(parent) => curr = parent,
                None => break,
            }
        }
        chain.reverse();
        self.query(&chain)
    }

    pub fn query(&self, manifests: &[Manifest]) -> Result<CpgSnapshot, StoreError> {
        let mut defs: HashMap<String, Def> = HashMap::new();
        let mut calls: HashMap<String, Call> = HashMap::new();
        let mut symbols: HashMap<String, Symbol> = HashMap::new();
        let mut occurrences: HashMap<String, Occurrence> = HashMap::new();
        let mut provenance: Vec<AnalysisProvenance> = Vec::new();

        for m in manifests {
            if m.schema_version != SCHEMA_VERSION {
                return Err(StoreError::IncompatibleSchema {
                    found: m.schema_version,
                    expected: SCHEMA_VERSION,
                });
            }
            validate_filename(&m.defs_file)?;
            validate_filename(&m.calls_file)?;
            validate_filename(&m.symbols_file)?;
            validate_filename(&m.occurrences_file)?;
            validate_filename(&m.provenance_file)?;

            // Two-pass application per layer: tombstones first, then live inserts,
            // so row ordering within an overlay layer can never delete fresh rows.
            let layer_defs = read_defs(&self.root.join(&m.defs_file))?;
            for d in layer_defs.iter().filter(|d| d.name.is_empty()) {
                defs.retain(|_, old: &mut Def| {
                    !(old.file == d.file
                        && (d.line_start == 0 || old.line_start == d.line_start))
                });
            }
            for d in layer_defs.into_iter().filter(|d| !d.name.is_empty()) {
                defs.insert(d.key(), d);
            }

            let layer_calls = read_calls(&self.root.join(&m.calls_file))?;
            for c in layer_calls.iter().filter(|c| c.callee.is_empty()) {
                calls.retain(|_, old: &mut Call| {
                    !(old.file == c.file && (c.line == 0 || old.line == c.line))
                });
            }
            for c in layer_calls.into_iter().filter(|c| !c.callee.is_empty()) {
                calls.insert(c.key(), c);
            }

            let layer_syms = read_symbols(&self.root.join(&m.symbols_file))?;
            for sym in layer_syms.iter().filter(|s| s.name.is_empty()) {
                symbols.retain(|_, old| old.file != sym.file);
            }
            for sym in layer_syms.into_iter().filter(|s| !s.name.is_empty()) {
                symbols.insert(sym.symbol_id.clone(), sym);
            }

            let layer_occs = read_occurrences(&self.root.join(&m.occurrences_file))?;
            for occ in layer_occs.iter().filter(|o| o.occurrence_id.is_empty()) {
                occurrences.retain(|_, old| old.file != occ.file);
            }
            for occ in layer_occs.into_iter().filter(|o| !o.occurrence_id.is_empty()) {
                occurrences.insert(occ.occurrence_id.clone(), occ);
            }
            let prov_bytes = fs::read(self.root.join(&m.provenance_file))?;
            let layer_prov: Vec<AnalysisProvenance> = serde_json::from_slice(&prov_bytes)?;
            if !layer_prov.is_empty() {
                // Newest layer's provenance replaces prior provenance for the same language.
                for lp in layer_prov {
                    provenance.retain(|p| p.language != lp.language);
                    provenance.push(lp);
                }
            }
        }

        let revision = manifests
            .last()
            .map(|m| m.revision.clone())
            .unwrap_or_default();
        let analysis_config = manifests
            .last()
            .map(|m| m.analysis_config.clone())
            .unwrap_or_default();

        let mut defs_vec: Vec<Def> = defs.into_values().collect();
        defs_vec.sort();
        let mut calls_vec: Vec<Call> = calls.into_values().collect();
        calls_vec.sort();
        let mut symbols_vec: Vec<Symbol> = symbols.into_values().collect();
        symbols_vec.sort();
        let mut occurrences_vec: Vec<Occurrence> = occurrences.into_values().collect();
        occurrences_vec.sort_by(|a, b| {
            (&a.file, a.span.start_line, a.span.start_col, &a.occurrence_id).cmp(&(
                &b.file,
                b.span.start_line,
                b.span.start_col,
                &b.occurrence_id,
            ))
        });
        provenance.sort_by(|a, b| a.language.cmp(&b.language));

        Ok(CpgSnapshot {
            schema_version: SCHEMA_VERSION,
            revision,
            analysis_config,
            provenance,
            symbols: symbols_vec,
            occurrences: occurrences_vec,
            defs: defs_vec,
            calls: calls_vec,
        })
    }
}

/// Orders manifests base-first by following `parent_revision`.
///
/// Overlays replay newest-wins, so their order is the snapshot's meaning, and
/// directory listing order is not. A store whose chain cannot be read
/// unambiguously (no single base, a fork, or an unreachable manifest) is an
/// error, never a guess.
fn order_by_parent_chain(manifests: Vec<Manifest>) -> Result<Vec<Manifest>, StoreError> {
    if manifests.is_empty() {
        return Ok(manifests);
    }
    let total = manifests.len();
    let mut bases = Vec::new();
    let mut children: HashMap<String, Vec<Manifest>> = HashMap::new();
    for m in manifests {
        match m.parent_revision.clone() {
            None => bases.push(m),
            Some(p) => children.entry(p).or_default().push(m),
        }
    }
    if bases.len() != 1 {
        return Err(StoreError::Chain(format!(
            "expected exactly one base snapshot, found {}",
            bases.len()
        )));
    }
    let mut ordered = bases;
    // Each step removes a parent's entry, so the walk ends even on a cycle.
    while let Some(mut next) = children.remove(&ordered[ordered.len() - 1].revision) {
        if next.len() > 1 {
            return Err(StoreError::Chain(format!(
                "{} overlays share parent {}",
                next.len(),
                ordered[ordered.len() - 1].revision
            )));
        }
        ordered.push(next.remove(0));
    }
    if ordered.len() != total {
        return Err(StoreError::Chain(format!(
            "{} of {total} manifests are not reachable from the base",
            total - ordered.len()
        )));
    }
    Ok(ordered)
}

fn schema(fields: Vec<Field>) -> Arc<Schema> {
    Arc::new(Schema::new(fields))
}

fn str_col<'a>(b: &'a RecordBatch, idx: usize, name: &str) -> Result<&'a StringArray, StoreError> {
    if idx >= b.num_columns() {
        return Err(StoreError::Arrow(arrow::error::ArrowError::SchemaError(
            format!(
                "missing column {idx} ({name}): batch has {} columns",
                b.num_columns()
            ),
        )));
    }
    b.column(idx)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| {
            StoreError::Arrow(arrow::error::ArrowError::SchemaError(format!(
                "column {idx} ({name}) is not StringArray"
            )))
        })
}

fn u32_col<'a>(b: &'a RecordBatch, idx: usize, name: &str) -> Result<&'a UInt32Array, StoreError> {
    if idx >= b.num_columns() {
        return Err(StoreError::Arrow(arrow::error::ArrowError::SchemaError(
            format!(
                "missing column {idx} ({name}): batch has {} columns",
                b.num_columns()
            ),
        )));
    }
    b.column(idx)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .ok_or_else(|| {
            StoreError::Arrow(arrow::error::ArrowError::SchemaError(format!(
                "column {idx} ({name}) is not UInt32Array"
            )))
        })
}

fn write_defs(path: &Path, rows: &[Def]) -> Result<(), StoreError> {
    let f = File::create(path)?;
    let sch = schema(vec![
        Field::new("name", DataType::Utf8, false),
        Field::new("file", DataType::Utf8, false),
        Field::new("start", DataType::UInt32, false),
        Field::new("end", DataType::UInt32, false),
        Field::new("tier", DataType::Utf8, false),
    ]);
    let b = RecordBatch::try_new(
        sch,
        vec![
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.name.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.file.as_str()),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|x| x.line_start),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|x| x.line_end),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| tier(x.resolution_tier.clone())),
            )),
        ],
    )?;
    let mut w = StreamWriter::try_new(f, &b.schema())?;
    w.write(&b)?;
    w.finish()?;
    Ok(())
}

fn write_calls(path: &Path, rows: &[Call]) -> Result<(), StoreError> {
    let f = File::create(path)?;
    let sch = schema(vec![
        Field::new("caller", DataType::Utf8, false),
        Field::new("callee", DataType::Utf8, false),
        Field::new("file", DataType::Utf8, false),
        Field::new("line", DataType::UInt32, false),
        Field::new("tier", DataType::Utf8, false),
    ]);
    let b = RecordBatch::try_new(
        sch,
        vec![
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.caller.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.callee.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.file.as_str()),
            )),
            Arc::new(UInt32Array::from_iter_values(rows.iter().map(|x| x.line))),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| tier(x.resolution_tier.clone())),
            )),
        ],
    )?;
    let mut w = StreamWriter::try_new(f, &b.schema())?;
    w.write(&b)?;
    w.finish()?;
    Ok(())
}

fn write_symbols(path: &Path, rows: &[Symbol]) -> Result<(), StoreError> {
    let f = File::create(path)?;
    let sch = schema(vec![
        Field::new("symbol_id", DataType::Utf8, false),
        Field::new("name", DataType::Utf8, false),
        Field::new("qualified_name", DataType::Utf8, false),
        Field::new("kind", DataType::Utf8, false),
        Field::new("language", DataType::Utf8, false),
        Field::new("file", DataType::Utf8, false),
        Field::new("start_line", DataType::UInt32, false),
        Field::new("start_col", DataType::UInt32, false),
        Field::new("end_line", DataType::UInt32, false),
        Field::new("end_col", DataType::UInt32, false),
        Field::new("container_id", DataType::Utf8, false),
        Field::new("tier", DataType::Utf8, false),
    ]);
    let b = RecordBatch::try_new(
        sch,
        vec![
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.symbol_id.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.name.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.qualified_name.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.kind.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.language.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.file.as_str()),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|x| x.span.start_line),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|x| x.span.start_col),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|x| x.span.end_line),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|x| x.span.end_col),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.container_id.as_deref().unwrap_or("")),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| tier(x.resolution_tier.clone())),
            )),
        ],
    )?;
    let mut w = StreamWriter::try_new(f, &b.schema())?;
    w.write(&b)?;
    w.finish()?;
    Ok(())
}

fn write_occurrences(path: &Path, rows: &[Occurrence]) -> Result<(), StoreError> {
    let f = File::create(path)?;
    let sch = schema(vec![
        Field::new("occurrence_id", DataType::Utf8, false),
        Field::new("target_symbol_id", DataType::Utf8, false),
        Field::new("file", DataType::Utf8, false),
        Field::new("start_line", DataType::UInt32, false),
        Field::new("start_col", DataType::UInt32, false),
        Field::new("end_line", DataType::UInt32, false),
        Field::new("end_col", DataType::UInt32, false),
        Field::new("enclosing_symbol_id", DataType::Utf8, false),
        Field::new("consumer_scope", DataType::Utf8, false),
        Field::new("role", DataType::Utf8, false),
        Field::new("resolution_basis", DataType::Utf8, false),
        Field::new("uncertainty_note", DataType::Utf8, false),
    ]);
    let b = RecordBatch::try_new(
        sch,
        vec![
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.occurrence_id.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter()
                    .map(|x| x.target_symbol_id.as_deref().unwrap_or("")),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.file.as_str()),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|x| x.span.start_line),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|x| x.span.start_col),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|x| x.span.end_line),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|x| x.span.end_col),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.enclosing_symbol_id.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.consumer_scope.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.role.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|x| x.resolution_basis.as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter()
                    .map(|x| x.uncertainty_note.as_deref().unwrap_or("")),
            )),
        ],
    )?;
    let mut w = StreamWriter::try_new(f, &b.schema())?;
    w.write(&b)?;
    w.finish()?;
    Ok(())
}

fn tier(t: ResolutionTier) -> &'static str {
    match t {
        ResolutionTier::SyntacticHeuristic => "syntactic-heuristic",
        ResolutionTier::Compiler => "compiler",
    }
}

fn read_defs(path: &Path) -> Result<Vec<Def>, StoreError> {
    let f = File::open(path)?;
    let m = unsafe { Mmap::map(&f)? };
    let mut r = StreamReader::try_new(Cursor::new(m), None)?;
    let mut out = Vec::new();
    while let Some(b) = r.next() {
        let b = b?;
        let n = str_col(&b, 0, "name")?;
        let fi = str_col(&b, 1, "file")?;
        let st = u32_col(&b, 2, "start")?;
        let en = u32_col(&b, 3, "end")?;
        let t = str_col(&b, 4, "tier")?;
        for i in 0..b.num_rows() {
            out.push(Def {
                name: n.value(i).into(),
                file: fi.value(i).into(),
                line_start: st.value(i),
                line_end: en.value(i),
                resolution_tier: parse_tier(t.value(i))?,
            });
        }
    }
    Ok(out)
}

fn read_calls(path: &Path) -> Result<Vec<Call>, StoreError> {
    let f = File::open(path)?;
    let m = unsafe { Mmap::map(&f)? };
    let mut r = StreamReader::try_new(Cursor::new(m), None)?;
    let mut out = Vec::new();
    while let Some(b) = r.next() {
        let b = b?;
        let a = str_col(&b, 0, "caller")?;
        let c = str_col(&b, 1, "callee")?;
        let fi = str_col(&b, 2, "file")?;
        let l = u32_col(&b, 3, "line")?;
        let t = str_col(&b, 4, "tier")?;
        for i in 0..b.num_rows() {
            out.push(Call {
                caller: a.value(i).into(),
                callee: c.value(i).into(),
                file: fi.value(i).into(),
                line: l.value(i),
                resolution_tier: parse_tier(t.value(i))?,
            });
        }
    }
    Ok(out)
}

fn read_symbols(path: &Path) -> Result<Vec<Symbol>, StoreError> {
    let f = File::open(path)?;
    let m = unsafe { Mmap::map(&f)? };
    let mut r = StreamReader::try_new(Cursor::new(m), None)?;
    let mut out = Vec::new();
    while let Some(b) = r.next() {
        let b = b?;
        let sid = str_col(&b, 0, "symbol_id")?;
        let name = str_col(&b, 1, "name")?;
        let qname = str_col(&b, 2, "qualified_name")?;
        let kind = str_col(&b, 3, "kind")?;
        let lang = str_col(&b, 4, "language")?;
        let file = str_col(&b, 5, "file")?;
        let sl = u32_col(&b, 6, "start_line")?;
        let sc = u32_col(&b, 7, "start_col")?;
        let el = u32_col(&b, 8, "end_line")?;
        let ec = u32_col(&b, 9, "end_col")?;
        let cid = str_col(&b, 10, "container_id")?;
        let t = str_col(&b, 11, "tier")?;
        for i in 0..b.num_rows() {
            let k = SymbolKind::parse(kind.value(i)).ok_or_else(|| StoreError::UnknownEnum {
                field: "kind",
                value: kind.value(i).into(),
            })?;
            let cval = cid.value(i);
            out.push(Symbol {
                symbol_id: sid.value(i).into(),
                name: name.value(i).into(),
                qualified_name: qname.value(i).into(),
                kind: k,
                language: lang.value(i).into(),
                file: file.value(i).into(),
                span: Span {
                    start_line: sl.value(i),
                    start_col: sc.value(i),
                    end_line: el.value(i),
                    end_col: ec.value(i),
                },
                container_id: if cval.is_empty() {
                    None
                } else {
                    Some(cval.into())
                },
                resolution_tier: parse_tier(t.value(i))?,
            });
        }
    }
    Ok(out)
}

fn read_occurrences(path: &Path) -> Result<Vec<Occurrence>, StoreError> {
    let f = File::open(path)?;
    let m = unsafe { Mmap::map(&f)? };
    let mut r = StreamReader::try_new(Cursor::new(m), None)?;
    let mut out = Vec::new();
    while let Some(b) = r.next() {
        let b = b?;
        let oid = str_col(&b, 0, "occurrence_id")?;
        let tid = str_col(&b, 1, "target_symbol_id")?;
        let file = str_col(&b, 2, "file")?;
        let sl = u32_col(&b, 3, "start_line")?;
        let sc = u32_col(&b, 4, "start_col")?;
        let el = u32_col(&b, 5, "end_line")?;
        let ec = u32_col(&b, 6, "end_col")?;
        let enc = str_col(&b, 7, "enclosing_symbol_id")?;
        let scope = str_col(&b, 8, "consumer_scope")?;
        let role = str_col(&b, 9, "role")?;
        let basis = str_col(&b, 10, "resolution_basis")?;
        let note = str_col(&b, 11, "uncertainty_note")?;
        for i in 0..b.num_rows() {
            let r_val = UseRole::parse(role.value(i)).ok_or_else(|| StoreError::UnknownEnum {
                field: "role",
                value: role.value(i).into(),
            })?;
            let b_val = ResolutionBasis::parse(basis.value(i)).ok_or_else(|| {
                StoreError::UnknownEnum {
                    field: "resolution_basis",
                    value: basis.value(i).into(),
                }
            })?;
            let tval = tid.value(i);
            let nval = note.value(i);
            out.push(Occurrence {
                occurrence_id: oid.value(i).into(),
                target_symbol_id: if tval.is_empty() {
                    None
                } else {
                    Some(tval.into())
                },
                file: file.value(i).into(),
                span: Span {
                    start_line: sl.value(i),
                    start_col: sc.value(i),
                    end_line: el.value(i),
                    end_col: ec.value(i),
                },
                enclosing_symbol_id: enc.value(i).into(),
                consumer_scope: scope.value(i).into(),
                role: r_val,
                resolution_basis: b_val,
                uncertainty_note: if nval.is_empty() {
                    None
                } else {
                    Some(nval.into())
                },
            });
        }
    }
    Ok(out)
}

fn parse_tier(s: &str) -> Result<ResolutionTier, StoreError> {
    match s {
        "compiler" => Ok(ResolutionTier::Compiler),
        "syntactic-heuristic" => Ok(ResolutionTier::SyntacticHeuristic),
        other => Err(StoreError::UnknownTier(other.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn overlay_newest_wins() {
        let d = tempdir().unwrap();
        let st = SnapshotStore::open(d.path()).unwrap();
        let base = CpgSnapshot::new(
            "b",
            vec![Def {
                name: "x".into(),
                file: "a.ts".into(),
                line_start: 1,
                line_end: 1,
                resolution_tier: ResolutionTier::Compiler,
            }],
            vec![],
        );
        let over = CpgSnapshot::new(
            "h",
            vec![Def {
                name: "y".into(),
                file: "a.ts".into(),
                line_start: 2,
                line_end: 2,
                resolution_tier: ResolutionTier::Compiler,
            }],
            vec![],
        );
        let m1 = st.write_snapshot(&base).unwrap();
        let m2 = st.write_overlay(&over, "b").unwrap();
        let got = st.query(&[m1, m2]).unwrap();
        assert_eq!(got.defs.len(), 2);
        assert_eq!(got.revision, "h");
    }

    #[test]
    fn rejects_incompatible_schema_v2_manifest() {
        let d = tempdir().unwrap();
        fs::write(
            d.path().join("old-0.manifest.json"),
            r#"{"schema_version":2,"revision":"old","parent_revision":null,"layer":0,"defs_file":"x","calls_file":"y"}"#,
        )
        .unwrap();
        let st = SnapshotStore::open(d.path()).unwrap();
        assert!(matches!(
            st.discover_manifests(),
            Err(StoreError::IncompatibleSchema {
                found: 2,
                expected: 3
            })
        ));
    }

    #[test]
    fn rejects_invalid_revision() {
        let d = tempdir().unwrap();
        let st = SnapshotStore::open(d.path()).unwrap();
        let bad = CpgSnapshot::new("../escape", vec![], vec![]);
        assert!(matches!(
            st.write_snapshot(&bad),
            Err(StoreError::InvalidRevision(_))
        ));
    }

    // A store whose overlay chain cannot be read unambiguously must refuse to
    // load rather than pick an order: picking one silently changes the facts.
    #[test]
    fn ambiguous_overlay_chain_is_rejected() {
        let snap = |rev: &str| CpgSnapshot::new(rev, vec![], vec![]);
        let chain_err = |st: &SnapshotStore| {
            matches!(st.discover_manifests(), Err(StoreError::Chain(_)))
        };

        let fork = tempdir().unwrap();
        let st = SnapshotStore::open(fork.path()).unwrap();
        st.write_snapshot(&snap("b")).unwrap();
        st.write_overlay(&snap("h1"), "b").unwrap();
        st.write_overlay(&snap("h2"), "b").unwrap();
        assert!(chain_err(&st), "two overlays on one parent");

        let orphan = tempdir().unwrap();
        let st = SnapshotStore::open(orphan.path()).unwrap();
        st.write_snapshot(&snap("b")).unwrap();
        st.write_overlay(&snap("h"), "missing").unwrap();
        assert!(chain_err(&st), "overlay whose parent is absent");

        // write_snapshot starts a new generation, so a second base through the public API is a
        // re-ingest, not an ambiguity. Two bases inside one generation still are.
        let two_bases = tempdir().unwrap();
        let st = SnapshotStore::open(two_bases.path()).unwrap();
        let b1 = st.write_snapshot(&snap("b1")).unwrap();
        st.write_layer(&snap("b2"), None, 0, b1.generation).unwrap();
        assert!(chain_err(&st), "two base snapshots in one generation");
    }
}

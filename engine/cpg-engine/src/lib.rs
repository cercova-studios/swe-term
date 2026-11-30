pub mod query;

use cpg_schema::{
    CpgSnapshot, LookupRequest, LookupResponse, RevisionDiffRequest, RevisionDiffResponse, Span,
    SpanExcerpt,
};
use cpg_store::{Manifest, SnapshotStore, StoreError};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("no base snapshot ingested")]
    NoBase,
    #[error("stale base: expected {expected}, got {actual}")]
    Stale { expected: String, actual: String },
    #[error("analysis config mismatch: expected {expected}, got {actual} (clean rebuild required)")]
    ConfigMismatch { expected: String, actual: String },
    #[error("stale span for {file}: expected sha256 {expected_sha256}, got {actual_sha256}")]
    StaleSpan {
        file: String,
        expected_sha256: String,
        actual_sha256: String,
    },
    #[error("file not covered in snapshot: {0}")]
    FileNotCovered(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Store(#[from] StoreError),
}

pub struct Engine {
    store: SnapshotStore,
    layers: Vec<Manifest>,
    generation: u64,
    head: Option<String>,
    analysis_config: Option<String>,
}

impl Engine {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let store = SnapshotStore::open(path)?;
        let layers = store.discover_manifests()?;
        let generation = layers.last().map(|m| m.generation).unwrap_or(0);
        let head = layers.last().map(|m| m.revision.clone());
        let analysis_config = layers.last().map(|m| m.analysis_config.clone());
        Ok(Self {
            store,
            layers,
            generation,
            head,
            analysis_config,
        })
    }

    pub fn head(&self) -> Option<&str> {
        self.head.as_deref()
    }

    pub fn analysis_config(&self) -> Option<&str> {
        self.analysis_config.as_deref()
    }

    pub fn store(&self) -> &SnapshotStore {
        &self.store
    }

    pub fn ingest_base(&mut self, s: CpgSnapshot) -> Result<(), EngineError> {
        let m = self.store.write_snapshot(&s)?;
        self.generation = m.generation;
        self.analysis_config = Some(s.analysis_config);
        self.head = Some(s.revision);
        self.layers = vec![m];
        Ok(())
    }

    pub fn commit_overlay(&mut self, parent: &str, s: CpgSnapshot) -> Result<(), EngineError> {
        let head = self.head.as_ref().ok_or(EngineError::NoBase)?;
        if head != parent {
            return Err(EngineError::Stale {
                expected: head.clone(),
                actual: parent.into(),
            });
        }
        if let Some(cfg) = &self.analysis_config {
            if cfg != &s.analysis_config {
                return Err(EngineError::ConfigMismatch {
                    expected: cfg.clone(),
                    actual: s.analysis_config,
                });
            }
        }
        let next_layer = self.layers.last().map(|m| m.layer + 1).unwrap_or(1);
        let m = self
            .store
            .write_overlay_at_layer(&s, parent, next_layer, self.generation)?;
        self.layers.push(m);
        self.head = Some(s.revision);
        Ok(())
    }

    pub fn differential_step(
        &mut self,
        parent: &str,
        revision: impl Into<String>,
        defs: Vec<cpg_schema::Def>,
        calls: Vec<cpg_schema::Call>,
    ) -> Result<(), EngineError> {
        self.commit_overlay(parent, CpgSnapshot::new(revision, defs, calls))
    }

    pub fn snapshot(&self) -> Result<CpgSnapshot, EngineError> {
        if self.layers.is_empty() {
            return Err(EngineError::NoBase);
        }
        Ok(self.store.query(&self.layers)?)
    }

    pub fn snapshot_at(&self, revision: &str) -> Result<CpgSnapshot, EngineError> {
        if self.layers.is_empty() {
            return Err(EngineError::NoBase);
        }
        Ok(self.store.query_revision(&self.layers, revision)?)
    }

    pub fn lookup(&self, req: &LookupRequest) -> Result<LookupResponse, EngineError> {
        let snap = self.snapshot_at(&req.revision)?;
        Ok(query::lookup_snapshot(&snap, req))
    }

    pub fn diff_revisions(
        &self,
        req: &RevisionDiffRequest,
    ) -> Result<RevisionDiffResponse, EngineError> {
        let base = self.snapshot_at(&req.base_revision)?;
        let head = self.snapshot_at(&req.head_revision)?;
        Ok(query::diff_snapshots(&base, &head, req))
    }

    pub fn fetch_span(
        &self,
        revision: &str,
        source_root: impl AsRef<Path>,
        file: &str,
        span: Span,
    ) -> Result<SpanExcerpt, EngineError> {
        let snap = self.snapshot_at(revision)?;
        query::fetch_verified_span(&snap, source_root.as_ref(), file, span)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn rejects_stale() {
        let d = tempdir().unwrap();
        let mut e = Engine::open(d.path()).unwrap();
        e.ingest_base(CpgSnapshot::new("a", vec![], vec![]))
            .unwrap();
        assert!(matches!(
            e.commit_overlay("wrong", CpgSnapshot::new("b", vec![], vec![])),
            Err(EngineError::Stale { .. })
        ));
    }

    #[test]
    fn rejects_config_mismatch_on_overlay() {
        let d = tempdir().unwrap();
        let mut e = Engine::open(d.path()).unwrap();
        let mut base = CpgSnapshot::new("rev1", vec![], vec![]);
        base.analysis_config = "go:1.27:darwin/arm64".into();
        e.ingest_base(base).unwrap();
        let mut over = CpgSnapshot::new("rev2", vec![], vec![]);
        over.analysis_config = "go:1.27:linux/amd64".into();
        assert!(matches!(
            e.commit_overlay("rev1", over),
            Err(EngineError::ConfigMismatch { .. })
        ));
    }

    #[test]
    fn rejects_overlay_without_base() {
        let d = tempdir().unwrap();
        let mut e = Engine::open(d.path()).unwrap();
        assert!(matches!(
            e.commit_overlay("", CpgSnapshot::new("b", vec![], vec![])),
            Err(EngineError::NoBase)
        ));
    }

    #[test]
    fn rejects_snapshot_without_base() {
        let d = tempdir().unwrap();
        let e = Engine::open(d.path()).unwrap();
        assert!(matches!(e.snapshot(), Err(EngineError::NoBase)));
    }

    #[test]
    fn reopens_populated_store() {
        let d = tempdir().unwrap();
        {
            let mut e = Engine::open(d.path()).unwrap();
            e.ingest_base(CpgSnapshot::new("rev1", vec![], vec![]))
                .unwrap();
            e.commit_overlay("rev1", CpgSnapshot::new("rev2", vec![], vec![]))
                .unwrap();
        }
        let e = Engine::open(d.path()).unwrap();
        assert_eq!(e.head(), Some("rev2"));
        let s = e.snapshot().unwrap();
        assert_eq!(s.revision, "rev2");
    }

    fn def(name: &str, line: u32) -> cpg_schema::Def {
        cpg_schema::Def {
            name: name.into(),
            file: "a.ts".into(),
            line_start: line,
            line_end: line,
            resolution_tier: cpg_schema::ResolutionTier::SyntacticHeuristic,
        }
    }

    // Overlays replay newest-wins, so their order after a restart is the
    // snapshot's meaning. Revisions are deliberately non-alphabetical so a
    // directory-listing order cannot pass by accident.
    #[test]
    fn reopen_replays_overlays_in_commit_order() {
        let d = tempdir().unwrap();
        let chain = ["rev-c", "rev-a", "rev-e", "rev-b", "rev-d"];
        {
            let mut e = Engine::open(d.path()).unwrap();
            e.ingest_base(CpgSnapshot::new("base", vec![def("x", 0)], vec![]))
                .unwrap();
            let mut parent = "base";
            for (i, rev) in chain.iter().enumerate() {
                let line = i as u32 + 1;
                // Tombstone the previous position, then move `x` down a line.
                let defs = vec![def("", line - 1), def("x", line)];
                e.commit_overlay(parent, CpgSnapshot::new(*rev, defs, vec![]))
                    .unwrap();
                parent = rev;
            }
        }
        let e = Engine::open(d.path()).unwrap();
        assert_eq!(e.head(), Some("rev-d"));
        let s = e.snapshot().unwrap();
        assert_eq!(s.revision, "rev-d");
        assert_eq!(s.defs, vec![def("x", chain.len() as u32)]);
    }
}

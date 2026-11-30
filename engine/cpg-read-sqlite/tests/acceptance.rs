use cpg_engine::query::{build_file_overlay, compute_invalidated_files};
use cpg_engine::Engine;
use cpg_read_sqlite::{ProjectionOptions, ReadIndexError, SqliteReadIndex};
use cpg_schema::{
    AdapterOutput, CpgSnapshot, DiffTarget, LookupRequest, QueryStatus, ResolutionBasis,
    ResolutionTier, RevisionDiffRequest, Span, SymbolSelector, UseRole,
};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::tempdir;

fn engine_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

fn run_go_adapter(root: &Path, revision: &str) -> AdapterOutput {
    let go_bin = std::env::var("GO_BIN").unwrap_or_else(|_| "go".into());
    let adapter = engine_root().join("adapters/go/main.go");
    let out = Command::new(&go_bin)
        .args([
            "run",
            adapter.to_str().unwrap(),
            "-root",
            root.to_str().unwrap(),
            "-revision",
            revision,
        ])
        .current_dir(engine_root().parent().unwrap())
        .output()
        .expect("failed to execute go adapter");
    assert!(
        out.status.success(),
        "go adapter failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("invalid json from go adapter")
}

fn run_ts_adapter(root: &Path, revision: &str) -> AdapterOutput {
    let ts_mod = engine_root().join("adapters/ts/node_modules/typescript");
    assert!(
        ts_mod.exists(),
        "TypeScript adapter dependency missing at {}. Install with: npm ci --prefix engine/adapters/ts",
        ts_mod.display()
    );
    let node_bin = std::env::var("NODE_BIN").unwrap_or_else(|_| "node".into());
    let adapter = engine_root().join("adapters/ts/index.mjs");
    let out = Command::new(&node_bin)
        .args([
            adapter.to_str().unwrap(),
            "--root",
            root.to_str().unwrap(),
            "--revision",
            revision,
        ])
        .output()
        .expect("failed to execute ts adapter");
    assert!(
        out.status.success(),
        "ts adapter failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("invalid json from ts adapter")
}

#[test]
fn acceptance_1_go_and_ts_members_cross_package_and_imported_types() {
    let expected: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(engine_root().join("fixtures/expected.json")).unwrap(),
    )
    .unwrap();

    for (lang, adapter_out, sym_key, other_sym_key, type_key, helper_key, ambig_name) in [
        (
            "go",
            run_go_adapter(&engine_root().join("fixtures/go/rev1"), "rev1"),
            "account_id",
            "invoice_id",
            "account_type",
            "helper_fn",
            "ID",
        ),
        (
            "typescript",
            run_ts_adapter(&engine_root().join("fixtures/ts/rev1"), "rev1"),
            "account_id",
            "invoice_id",
            "account_type",
            "helper_fn",
            "id",
        ),
    ] {
        let snap = CpgSnapshot::from_adapter(adapter_out);
        let dir = tempdir().unwrap();
        let mut eng = Engine::open(dir.path().join("arrow")).unwrap();
        eng.ingest_base(snap.clone()).unwrap();

        let sqlite = SqliteReadIndex::publish_atomic(
            dir.path().join("read.sqlite"),
            &snap,
            &ProjectionOptions::default(),
        )
        .unwrap();

        let sym_id = expected[lang]["symbols"][sym_key].as_str().unwrap();
        let other_id = expected[lang]["symbols"][other_sym_key].as_str().unwrap();
        let type_id = expected[lang]["symbols"][type_key].as_str().unwrap();
        let helper_id = expected[lang]["symbols"][helper_key].as_str().unwrap();

        // Direct lookup with embeddings disabled: Arrow and SQLite must agree identically.
        let req = LookupRequest {
            revision: "rev1".into(),
            analysis_config: None,
            target: SymbolSelector::ById(sym_id.into()),
            roles: vec![],
            limit: None,
            offset: 0,
            expected_snapshot_token: None,
        };
        let arrow_res = eng.lookup(&req).unwrap();
        let sqlite_res = sqlite.lookup(&req).unwrap();
        assert_eq!(arrow_res, sqlite_res, "{lang}: Arrow vs SQLite mismatch");
        assert_eq!(arrow_res.status, QueryStatus::Complete);

        // Verify exact hand-labeled spans from expected.json.
        let exp_refs = expected[lang]["rev1"]["account_id_refs"].as_array().unwrap();
        assert_eq!(
            arrow_res.total_count,
            exp_refs.len(),
            "{lang}: unexpected ref count for {sym_id}"
        );
        for (got, exp) in arrow_res.occurrences.iter().zip(exp_refs.iter()) {
            assert_eq!(got.file, exp["file"].as_str().unwrap(), "{lang} file");
            assert_eq!(got.span.start_line, exp["start_line"].as_u64().unwrap() as u32);
            assert_eq!(got.span.start_col, exp["start_col"].as_u64().unwrap() as u32);
            assert_eq!(got.span.end_line, exp["end_line"].as_u64().unwrap() as u32);
            assert_eq!(got.span.end_col, exp["end_col"].as_u64().unwrap() as u32);
            assert_eq!(got.role.as_str(), exp["role"].as_str().unwrap());
            assert_eq!(got.enclosing_symbol_id, exp["enclosing"].as_str().unwrap());
            assert_eq!(got.consumer_scope, exp["consumer_scope"].as_str().unwrap());
        }

        // Distinguish identically named member on Invoice.
        let inv_res = sqlite
            .lookup(&LookupRequest {
                revision: "rev1".into(),
                analysis_config: None,
                target: SymbolSelector::ById(other_id.into()),
                roles: vec![],
                limit: None,
                offset: 0,
                expected_snapshot_token: None,
            })
            .unwrap();
        assert_eq!(inv_res.status, QueryStatus::Complete);
        assert!(inv_res.total_count >= 2);
        // Same-line distinct occurrences in billing: Account.ID and Invoice.ID have different columns.
        let acc_billing = arrow_res
            .occurrences
            .iter()
            .find(|o| o.file.contains("billing") && o.enclosing_symbol_id.to_lowercase().contains("renderboth"))
            .unwrap();
        let inv_billing = inv_res
            .occurrences
            .iter()
            .find(|o| o.file.contains("billing") && o.enclosing_symbol_id.to_lowercase().contains("renderboth"))
            .unwrap();
        assert_eq!(acc_billing.span.start_line, inv_billing.span.start_line);
        assert_ne!(acc_billing.span.start_col, inv_billing.span.start_col);

        // Cross-package / cross-module calls to Helper / helper.
        let helper_res = sqlite
            .lookup(&LookupRequest {
                revision: "rev1".into(),
                analysis_config: None,
                target: SymbolSelector::ById(helper_id.into()),
                roles: vec![UseRole::Call],
                limit: None,
                offset: 0,
                expected_snapshot_token: None,
            })
            .unwrap();
        assert_eq!(helper_res.status, QueryStatus::Complete);
        assert_eq!(helper_res.total_count, 2, "{lang}: expected 2 cross-package calls to helper");

        // Imported type references to Account.
        let type_res = sqlite
            .lookup(&LookupRequest {
                revision: "rev1".into(),
                analysis_config: None,
                target: SymbolSelector::ById(type_id.into()),
                roles: vec![UseRole::TypeRef],
                limit: None,
                offset: 0,
                expected_snapshot_token: None,
            })
            .unwrap();
        assert_eq!(type_res.status, QueryStatus::Complete);
        assert!(
            type_res.occurrences.iter().any(|o| o.file.contains("billing")),
            "{lang}: missing imported type_ref in billing"
        );
        assert!(
            type_res.occurrences.iter().any(|o| o.file.contains("reporting")),
            "{lang}: missing imported type_ref in reporting"
        );

        // Ambiguous ByName returns candidates for selection.
        let ambig_res = sqlite
            .lookup(&LookupRequest {
                revision: "rev1".into(),
                analysis_config: None,
                target: SymbolSelector::ByName(ambig_name.into()),
                roles: vec![],
                limit: None,
                offset: 0,
                expected_snapshot_token: None,
            })
            .unwrap();
        assert_eq!(ambig_res.status, QueryStatus::Ambiguous);
        assert_eq!(ambig_res.candidates.len(), 2);
    }
}

#[test]
fn acceptance_2_two_revision_diff_line_shift_untouched_rebind_and_incremental_parity() {
    let expected: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(engine_root().join("fixtures/expected.json")).unwrap(),
    )
    .unwrap();

    for (lang, rev1_out, rev2_out, changed, expected_rebind_dep, expected_untouched) in [
        (
            "go",
            run_go_adapter(&engine_root().join("fixtures/go/rev1"), "rev1"),
            run_go_adapter(&engine_root().join("fixtures/go/rev2"), "rev2"),
            vec![
                "core/types.go",
                "billing/billing.go",
                "reporting/reporting.go",
            ],
            "rebind/rebind.go",
            "unrelated/unrelated.go",
        ),
        (
            "typescript",
            run_ts_adapter(&engine_root().join("fixtures/ts/rev1"), "rev1"),
            run_ts_adapter(&engine_root().join("fixtures/ts/rev2"), "rev2"),
            vec![
                "src/core/types.ts",
                "src/billing/billing.ts",
                "src/reporting/reporting.ts",
            ],
            "src/rebind/rebind.ts",
            "src/unrelated/unrelated.ts",
        ),
    ] {
        let snap1 = CpgSnapshot::from_adapter(rev1_out);
        let snap2_clean = CpgSnapshot::from_adapter(rev2_out);

        // Compute invalidated files from ONLY the changed files: dependent `rebind` must be
        // included automatically, while independent `unrelated` stays outside the overlay.
        let changed_set: BTreeSet<String> = changed.into_iter().map(String::from).collect();
        let inv_set = compute_invalidated_files(&snap1, &changed_set);
        assert!(
            inv_set.contains(expected_rebind_dep),
            "{lang}: compute_invalidated_files missed dependent file {expected_rebind_dep}"
        );
        assert!(
            !inv_set.contains(expected_untouched),
            "{lang}: compute_invalidated_files unnecessarily invalidated independent file {expected_untouched}"
        );

        let overlay = build_file_overlay(&snap2_clean, &inv_set);

        let dir = tempdir().unwrap();
        let mut eng = Engine::open(dir.path().join("arrow")).unwrap();
        eng.ingest_base(snap1.clone()).unwrap();
        eng.commit_overlay("rev1", overlay).unwrap();

        let snap2_inc = eng.snapshot_at("rev2").unwrap();
        assert_eq!(
            snap2_inc.symbols, snap2_clean.symbols,
            "{lang}: incremental vs clean symbols diverged"
        );
        assert_eq!(
            snap2_inc.occurrences, snap2_clean.occurrences,
            "{lang}: incremental vs clean occurrences diverged"
        );

        // Diff Account.ID / Account.id: retained consumer (RenderBoth shifted down 1 line) vs lost consumers.
        let acc_id = expected[lang]["symbols"]["account_id"].as_str().unwrap();
        let diff = eng
            .diff_revisions(&RevisionDiffRequest {
                base_revision: "rev1".into(),
                head_revision: "rev2".into(),
                target: DiffTarget::SameSymbolId(acc_id.into()),
            })
            .unwrap();
        assert_eq!(diff.status, QueryStatus::Complete);
        // Pure line shift in RenderBoth must NOT produce spurious added occurrences.
        assert!(
            diff.added_occurrences.is_empty(),
            "{lang}: line shift produced spurious added_occurrences: {:?}",
            diff.added_occurrences
        );
        assert_eq!(
            diff.removed_occurrences.len(),
            2,
            "{lang}: expected exactly 2 removed occurrences (Summarize + Audit)"
        );

        let to_vec = |v: &serde_json::Value| -> Vec<String> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_str().unwrap().to_string())
                .collect()
        };
        assert_eq!(
            diff.retained_consumers,
            to_vec(&expected[lang]["diff_account_id"]["retained_consumers"]),
            "{lang}: retained consumers mismatch (line shift should not drop RenderBoth)"
        );
        assert_eq!(
            diff.lost_consumers,
            to_vec(&expected[lang]["diff_account_id"]["lost_consumers"]),
            "{lang}: lost consumers mismatch"
        );
        assert_eq!(
            diff.lost_consumer_scopes,
            to_vec(&expected[lang]["diff_account_id"]["lost_consumer_scopes"]),
            "{lang}: lost consumer scopes mismatch"
        );
        assert_eq!(
            diff.retained_consumer_scopes,
            to_vec(&expected[lang]["diff_account_id"]["retained_consumer_scopes"]),
            "{lang}: retained consumer scopes mismatch"
        );

        // Untouched-file rebind: Active changed from Account -> Invoice, so untouched rebind file
        // is now a gained consumer of Invoice.Format / Invoice.format and lost consumer of Account.Format.
        let inv_fmt = expected[lang]["symbols"]["invoice_format"].as_str().unwrap();
        let acc_fmt = expected[lang]["symbols"]["account_format"].as_str().unwrap();
        let rebind_consumer = expected[lang]["diff_rebind_invoice_format_gained_consumer"]
            .as_str()
            .unwrap();

        let inv_diff = eng
            .diff_revisions(&RevisionDiffRequest {
                base_revision: "rev1".into(),
                head_revision: "rev2".into(),
                target: DiffTarget::SameSymbolId(inv_fmt.into()),
            })
            .unwrap();
        assert!(
            inv_diff.gained_consumers.contains(&rebind_consumer.to_string()),
            "{lang}: untouched file did not rebind to Invoice.Format"
        );

        let acc_fmt_diff = eng
            .diff_revisions(&RevisionDiffRequest {
                base_revision: "rev1".into(),
                head_revision: "rev2".into(),
                target: DiffTarget::SameSymbolId(acc_fmt.into()),
            })
            .unwrap();
        assert!(
            acc_fmt_diff.lost_consumers.contains(&rebind_consumer.to_string()),
            "{lang}: untouched file still bound to Account.Format"
        );

        // Ambiguous rename/name diff requests explicit pair.
        let ambig_diff = eng
            .diff_revisions(&RevisionDiffRequest {
                base_revision: "rev1".into(),
                head_revision: "rev2".into(),
                target: DiffTarget::ByName(if lang == "go" { "ID" } else { "id" }.into()),
            })
            .unwrap();
        assert_eq!(ambig_diff.status, QueryStatus::Ambiguous);
    }
}

#[test]
fn acceptance_3_uncertainty_and_explicit_status_contracts() {
    let go_snap = CpgSnapshot::from_adapter(run_go_adapter(
        &engine_root().join("fixtures/go/rev1"),
        "rev1",
    ));
    let ts_snap = CpgSnapshot::from_adapter(run_ts_adapter(
        &engine_root().join("fixtures/ts/rev1"),
        "rev1",
    ));

    let dir = tempdir().unwrap();
    let go_idx = SqliteReadIndex::publish_atomic(
        dir.path().join("go.sqlite"),
        &go_snap,
        &ProjectionOptions::default(),
    )
    .unwrap();
    let ts_idx = SqliteReadIndex::publish_atomic(
        dir.path().join("ts.sqlite"),
        &ts_snap,
        &ProjectionOptions::default(),
    )
    .unwrap();

    // Go interface call recorded against static Formatter.Format with CompilerInterfaceStatic.
    let fmt_res = go_idx
        .lookup(&LookupRequest {
            revision: "rev1".into(),
            analysis_config: None,
            target: SymbolSelector::ById("go:example.com/fixture/core#Formatter.Format".into()),
            roles: vec![UseRole::Call],
            limit: None,
            offset: 0,
            expected_snapshot_token: None,
        })
        .unwrap();
    assert_eq!(fmt_res.status, QueryStatus::Complete);
    assert_eq!(fmt_res.total_count, 1);
    assert_eq!(
        fmt_res.occurrences[0].resolution_basis,
        ResolutionBasis::CompilerInterfaceStatic
    );
    assert!(fmt_res.occurrences[0].uncertainty_note.is_some());

    // TypeScript computed property with unknown runtime key preserved as unresolved_dynamic.
    let dyn_occs: Vec<_> = ts_snap
        .occurrences
        .iter()
        .filter(|o| o.resolution_basis == ResolutionBasis::UnresolvedDynamic)
        .collect();
    assert_eq!(dyn_occs.len(), 1);
    assert!(dyn_occs[0].target_symbol_id.is_none());
    assert_eq!(dyn_occs[0].role, UseRole::DynamicAccess);
    assert!(dyn_occs[0].uncertainty_note.is_some());

    // Unsupported role on Go adapter returns Unsupported.
    let unsup = go_idx
        .lookup(&LookupRequest {
            revision: "rev1".into(),
            analysis_config: None,
            target: SymbolSelector::ById("go:example.com/fixture/core#Account.ID".into()),
            roles: vec![UseRole::DynamicAccess],
            limit: None,
            offset: 0,
            expected_snapshot_token: None,
        })
        .unwrap();
    assert_eq!(unsup.status, QueryStatus::Unsupported);

    // Truncated paging preserves exact total_count and returns Truncated.
    let paged = go_idx
        .lookup(&LookupRequest {
            revision: "rev1".into(),
            analysis_config: None,
            target: SymbolSelector::ById("go:example.com/fixture/core#Account.ID".into()),
            roles: vec![],
            limit: Some(1),
            offset: 0,
            expected_snapshot_token: None,
        })
        .unwrap();
    assert_eq!(paged.status, QueryStatus::Truncated);
    assert_eq!(paged.total_count, 4);
    assert_eq!(paged.occurrences.len(), 1);

    // Incomplete snapshot cannot establish zero uses as Complete.
    let mut partial_snap = go_snap.clone();
    partial_snap.provenance[0].scope_complete = false;
    partial_snap.occurrences.clear();
    let partial_idx = SqliteReadIndex::publish_atomic(
        dir.path().join("partial.sqlite"),
        &partial_snap,
        &ProjectionOptions::default(),
    )
    .unwrap();
    let partial_res = partial_idx
        .lookup(&LookupRequest {
            revision: "rev1".into(),
            analysis_config: None,
            target: SymbolSelector::ById("go:example.com/fixture/core#Account.ID".into()),
            roles: vec![],
            limit: None,
            offset: 0,
            expected_snapshot_token: None,
        })
        .unwrap();
    assert_eq!(partial_res.status, QueryStatus::Partial);
    assert_eq!(partial_res.total_count, 0);

    // Incomplete graph absence in explain_path must return Partial, never Complete.
    let partial_path = partial_idx
        .explain_path(
            "go:example.com/fixture/billing#Summarize",
            "go:example.com/fixture/core#Account.Format",
            4,
            None,
        )
        .unwrap();
    assert_eq!(partial_path.status, QueryStatus::Partial);

    // Publishing an incompatible schema version fails closed before creating the DB.
    let mut bad_ver = go_snap.clone();
    bad_ver.schema_version = 2;
    let bad_pub = SqliteReadIndex::publish_atomic(
        dir.path().join("bad_v2.sqlite"),
        &bad_ver,
        &ProjectionOptions::default(),
    );
    assert!(matches!(
        bad_pub,
        Err(ReadIndexError::IncompatibleSchema {
            found: 2,
            expected: 3
        })
    ));

    // Span extraction handles non-ASCII UTF-8 and multi-line spans without panicking.
    let sample_lines = ["const café = a.id;", "return a.format();"];
    let multi = cpg_schema::extract_span_text(
        &sample_lines,
        Span {
            start_line: 1,
            start_col: 7,
            end_line: 2,
            end_col: 18,
        },
    );
    assert!(multi.contains("café") && multi.contains("return a.format()"));

    // Path confinement rejects parent traversal in fetch_span.
    let escape = cpg_schema::confine_path(&engine_root().join("fixtures/go/rev1"), "../rev2/go.mod");
    assert!(escape.is_err());

    // Snapshot token changes when covered file content changes even at the same revision name.
    let mut edited = go_snap.clone();
    edited.provenance[0].covered_files[0].sha256 = "0000000000000000".into();
    assert_ne!(go_snap.snapshot_token(), edited.snapshot_token());

    // Reopening Engine after re-ingesting a fresh base picks the new base & config, not stale overlays.
    let reopen_dir = tempdir().unwrap();
    {
        let mut e = Engine::open(reopen_dir.path()).unwrap();
        let mut b1 = CpgSnapshot::new("rev1", vec![], vec![]);
        b1.analysis_config = "cfg-old".into();
        let mut o2 = CpgSnapshot::new("rev2", vec![], vec![]);
        o2.analysis_config = "cfg-old".into();
        let mut b9 = CpgSnapshot::new("rev9", vec![], vec![]);
        b9.analysis_config = "cfg-new".into();
        e.ingest_base(b1).unwrap();
        e.commit_overlay("rev1", o2).unwrap();
        e.ingest_base(b9).unwrap();
    }
    let reopened_eng = Engine::open(reopen_dir.path()).unwrap();
    assert_eq!(reopened_eng.head(), Some("rev9"));
    assert_eq!(reopened_eng.analysis_config(), Some("cfg-new"));

    // Lookup by position inside a TypeScript constructor resolves the referenced field (`this.id`),
    // not the enclosing constructor declaration.
    let ctor_ref = ts_idx
        .lookup(&LookupRequest {
            revision: "rev1".into(),
            analysis_config: None,
            target: SymbolSelector::BySpan {
                file: "src/core/types.ts".into(),
                line: 8,
                col: 10,
            },
            roles: vec![],
            limit: None,
            offset: 0,
            expected_snapshot_token: None,
        })
        .unwrap();
    assert_eq!(ctor_ref.status, QueryStatus::Complete);
    assert_eq!(
        ctor_ref.symbol.as_ref().map(|s| s.symbol_id.as_str()),
        Some("ts:src/core/types.ts#Account.id")
    );

    // SyntacticHeuristic symbol cannot establish zero uses as Complete.
    let mut heur_snap = go_snap.clone();
    heur_snap.occurrences.clear();
    for s in &mut heur_snap.symbols {
        s.resolution_tier = ResolutionTier::SyntacticHeuristic;
    }
    let heur_idx = SqliteReadIndex::publish_atomic(
        dir.path().join("heur.sqlite"),
        &heur_snap,
        &ProjectionOptions::default(),
    )
    .unwrap();
    let heur_res = heur_idx
        .lookup(&LookupRequest {
            revision: "rev1".into(),
            analysis_config: None,
            target: SymbolSelector::ById("go:example.com/fixture/core#Account.ID".into()),
            roles: vec![],
            limit: None,
            offset: 0,
            expected_snapshot_token: None,
        })
        .unwrap();
    assert_eq!(heur_res.status, QueryStatus::Partial);

    // Stale token returns Stale.
    let stale_res = ts_idx
        .lookup(&LookupRequest {
            revision: "rev1".into(),
            analysis_config: None,
            target: SymbolSelector::ById("ts:src/core/types.ts#Account.id".into()),
            roles: vec![],
            limit: None,
            offset: 0,
            expected_snapshot_token: Some("v3@wrong#token".into()),
        })
        .unwrap();
    assert_eq!(stale_res.status, QueryStatus::Stale);
}

#[test]
fn acceptance_4_sqlite_vec_hybrid_search_witness_paths_atomic_publish_and_stale_span() {
    let go_snap1 = CpgSnapshot::from_adapter(run_go_adapter(
        &engine_root().join("fixtures/go/rev1"),
        "rev1",
    ));
    let go_snap2 = CpgSnapshot::from_adapter(run_go_adapter(
        &engine_root().join("fixtures/go/rev2"),
        "rev2",
    ));

    // Attach deterministic 4-d embeddings to test sqlite-vec vec0 hybrid search.
    let mut embeddings = HashMap::new();
    for s in &go_snap1.symbols {
        let v = if s.symbol_id.ends_with("#Account.ID") {
            vec![1.0_f32, 0.0, 0.0, 0.0]
        } else if s.symbol_id.ends_with("#Invoice.ID") {
            vec![0.0_f32, 1.0, 0.0, 0.0]
        } else {
            vec![0.0_f32, 0.0, 1.0, 0.0]
        };
        embeddings.insert(s.symbol_id.clone(), v);
    }
    let opts = ProjectionOptions {
        embedding_dim: Some(4),
        embeddings,
    };

    let dir = tempdir().unwrap();
    let db_path = dir.path().join("index.sqlite");
    let idx = SqliteReadIndex::publish_atomic(&db_path, &go_snap1, &opts).unwrap();
    let tok1 = idx.snapshot_token().unwrap();

    // Hybrid search (FTS5 + sqlite-vec) discovers Account.ID, and selecting it yields the exact
    // same references as direct lookup.
    let (search_tok, candidates) = idx
        .hybrid_search("Account ID", Some(&[1.0, 0.0, 0.0, 0.0]), 5, Some(&tok1))
        .unwrap();
    assert_eq!(search_tok, tok1);
    assert!(!candidates.is_empty());
    assert_eq!(
        candidates[0].symbol.symbol_id,
        "go:example.com/fixture/core#Account.ID"
    );
    assert!(candidates[0].match_source.contains("fts5"));
    assert!(candidates[0].match_source.contains("sqlite-vec"));

    let selected_refs = idx
        .lookup(&LookupRequest {
            revision: "rev1".into(),
            analysis_config: None,
            target: SymbolSelector::ById(candidates[0].symbol.symbol_id.clone()),
            roles: vec![],
            limit: None,
            offset: 0,
            expected_snapshot_token: Some(tok1.clone()),
        })
        .unwrap();
    let direct_refs = idx
        .lookup(&LookupRequest {
            revision: "rev1".into(),
            analysis_config: None,
            target: SymbolSelector::ById("go:example.com/fixture/core#Account.ID".into()),
            roles: vec![],
            limit: None,
            offset: 0,
            expected_snapshot_token: None,
        })
        .unwrap();
    assert_eq!(selected_refs, direct_refs);

    // Witness graph path: Summarize -> Account.ID (direct 1-hop) and Summarize -> Account.Format (via Helper, 2-hop).
    let path_2hop = idx
        .explain_path(
            "go:example.com/fixture/billing#Summarize",
            "go:example.com/fixture/core#Account.Format",
            4,
            Some(&tok1),
        )
        .unwrap();
    assert_eq!(path_2hop.status, QueryStatus::Complete);
    assert_eq!(path_2hop.steps.len(), 2);
    assert_eq!(
        path_2hop.steps[0].to_symbol_id,
        "go:example.com/fixture/core#Helper"
    );
    assert_eq!(
        path_2hop.steps[1].to_symbol_id,
        "go:example.com/fixture/core#Account.Format"
    );
    assert!(path_2hop.steps[0].edge_id > 0);

    // Exhausted traversal budget returns Truncated explicitly (both hop limit and native graph_witness work/memory limits).
    let truncated_path = idx
        .explain_path(
            "go:example.com/fixture/billing#Summarize",
            "go:example.com/fixture/core#Account.Format",
            1,
            Some(&tok1),
        )
        .unwrap();
    assert_eq!(truncated_path.status, QueryStatus::Truncated);
    assert!(truncated_path.steps.is_empty());

    let work_limited = idx
        .explain_path_bounded(
            "go:example.com/fixture/billing#Summarize",
            "go:example.com/fixture/core#Account.Format",
            4,
            1,
            16 * 1024 * 1024,
            Some(&tok1),
        )
        .unwrap();
    assert_eq!(work_limited.status, QueryStatus::Truncated);

    let mem_limited = idx
        .explain_path_bounded(
            "go:example.com/fixture/billing#Summarize",
            "go:example.com/fixture/core#Account.Format",
            4,
            100_000,
            128,
            Some(&tok1),
        )
        .unwrap();
    assert_eq!(mem_limited.status, QueryStatus::Truncated);

    // An unknown endpoint is an explicit error, never a Complete "no path".
    let unknown = idx.explain_path(
        "go:example.com/fixture/billing#Summarize",
        "go:example.com/fixture/core#DoesNotExist",
        4,
        Some(&tok1),
    );
    assert!(
        matches!(&unknown, Err(ReadIndexError::UnknownSymbol(id)) if id.ends_with("#DoesNotExist")),
        "unknown endpoint returned {unknown:?}"
    );

    // Revision-aware span fetch succeeds on matching rev1 bytes and rejects mismatched bytes.
    let excerpt = idx
        .fetch_span(
            engine_root().join("fixtures/go/rev1"),
            "billing/billing.go",
            Span {
                start_line: 6,
                start_col: 51,
                end_line: 6,
                end_col: 53,
            },
            Some(&tok1),
        )
        .unwrap();
    assert_eq!(excerpt.text, "ID");

    // Passing rev2's directory (different bytes for billing/billing.go) must fail closed with StaleSpan.
    let stale_err = idx.fetch_span(
        engine_root().join("fixtures/go/rev2"),
        "billing/billing.go",
        Span {
            start_line: 6,
            start_col: 51,
            end_line: 6,
            end_col: 53,
        },
        Some(&tok1),
    );
    assert!(matches!(stale_err, Err(ReadIndexError::StaleSpan { .. })));

    // Interrupted publication leaves previous complete rev1 snapshot readable.
    let failed_pub = SqliteReadIndex::publish_atomic_with_hook(
        &db_path,
        &go_snap2,
        &ProjectionOptions::default(),
        || Err(ReadIndexError::InjectedFailure("simulated crash before rename".into())),
    );
    assert!(matches!(failed_pub, Err(ReadIndexError::InjectedFailure(_))));
    let reopened = SqliteReadIndex::open_readonly(&db_path).unwrap();
    assert_eq!(reopened.snapshot_token().unwrap(), tok1);

    // Publishing rev2 atomically advances token; cross-call using tok1 is rejected as Stale.
    let idx2 =
        SqliteReadIndex::publish_atomic(&db_path, &go_snap2, &ProjectionOptions::default())
            .unwrap();
    let tok2 = idx2.snapshot_token().unwrap();
    assert_ne!(tok1, tok2);
    let cross_call = idx2
        .hybrid_search("Account", None, 5, Some(&tok1));
    assert!(matches!(cross_call, Err(ReadIndexError::StaleSnapshot { .. })));

    // A corrupt enum column fails loudly instead of decoding as a plausible default role.
    rusqlite::Connection::open(&db_path)
        .unwrap()
        .execute("UPDATE occurrences SET role = 'bogus'", [])
        .unwrap();
    let corrupt = SqliteReadIndex::open_readonly(&db_path)
        .unwrap()
        .lookup(&LookupRequest {
            revision: "rev2".into(),
            analysis_config: None,
            target: SymbolSelector::ById("go:example.com/fixture/core#Account.ID".into()),
            roles: vec![],
            limit: None,
            offset: 0,
            expected_snapshot_token: None,
        });
    assert!(
        matches!(
            &corrupt,
            Err(ReadIndexError::Sqlite(
                rusqlite::Error::FromSqlConversionFailure(..)
            ))
        ),
        "corrupt role decoded as {corrupt:?}"
    );
}

#[test]
fn self_host_go_adapter_on_swe_term_itself() {
    let repo_root = engine_root().parent().unwrap().to_path_buf();
    let out = run_go_adapter(&repo_root, "swe-term-head");
    assert!(out.provenance.scope_complete);
    assert!(out.symbols.len() > 100);
    assert!(out.occurrences.len() > 500);

    let snap = CpgSnapshot::from_adapter(out);
    let dir = tempdir().unwrap();
    let idx = SqliteReadIndex::publish_atomic(
        dir.path().join("sweterm.sqlite"),
        &snap,
        &ProjectionOptions::default(),
    )
    .unwrap();

    let (_, cands) = idx.hybrid_search("Provider", None, 5, None).unwrap();
    assert!(
        cands.iter().any(|c| c.symbol.name == "Provider"),
        "expected Provider symbol in swe-term"
    );
    let provider = cands.iter().find(|c| c.symbol.name == "Provider").unwrap();
    let refs = idx
        .lookup(&LookupRequest {
            revision: "swe-term-head".into(),
            analysis_config: None,
            target: SymbolSelector::ById(provider.symbol.symbol_id.clone()),
            roles: vec![],
            limit: None,
            offset: 0,
            expected_snapshot_token: None,
        })
        .unwrap();
    assert_eq!(refs.status, QueryStatus::Complete);
    assert!(
        refs.total_count > 5,
        "expected >5 compiler-resolved references to core.Provider across swe-term, got {}",
        refs.total_count
    );
}

#[test]
#[ignore = "storage tradeoff measurement on swe-term"]
fn measure_arrow_vs_sqlite_on_swe_term() {
    use std::time::Instant;
    let repo_root = engine_root().parent().unwrap().to_path_buf();
    let t_adapt = Instant::now();
    let out = run_go_adapter(&repo_root, "swe-term-head");
    let adapt_ms = t_adapt.elapsed().as_secs_f64() * 1000.0;
    let sym_count = out.symbols.len();
    let occ_count = out.occurrences.len();
    let snap = CpgSnapshot::from_adapter(out);

    let dir = tempdir().unwrap();
    let arrow_dir = dir.path().join("arrow");
    let t_arrow_build = Instant::now();
    let mut eng = Engine::open(&arrow_dir).unwrap();
    eng.ingest_base(snap.clone()).unwrap();
    let arrow_build_ms = t_arrow_build.elapsed().as_secs_f64() * 1000.0;

    let arrow_bytes: u64 = fs::read_dir(&arrow_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.metadata().unwrap().len())
        .sum();

    let sqlite_path = dir.path().join("read.sqlite");
    let t_sqlite_build = Instant::now();
    let idx = SqliteReadIndex::publish_atomic(&sqlite_path, &snap, &ProjectionOptions::default())
        .unwrap();
    let sqlite_build_ms = t_sqlite_build.elapsed().as_secs_f64() * 1000.0;
    let sqlite_bytes = fs::metadata(&sqlite_path).unwrap().len();

    let req = LookupRequest {
        revision: "swe-term-head".into(),
        analysis_config: None,
        target: SymbolSelector::ById("go:swe-term/internal/core#Provider".into()),
        roles: vec![],
        limit: None,
        offset: 0,
        expected_snapshot_token: None,
    };

    let t_ac = Instant::now();
    let arrow_cold = eng.lookup(&req).unwrap();
    let arrow_cold_ms = t_ac.elapsed().as_secs_f64() * 1000.0;

    let t_aw = Instant::now();
    for _ in 0..50 {
        let _ = eng.lookup(&req).unwrap();
    }
    let arrow_warm_ms = t_aw.elapsed().as_secs_f64() * 1000.0 / 50.0;

    let t_sc = Instant::now();
    let sqlite_cold = idx.lookup(&req).unwrap();
    let sqlite_cold_ms = t_sc.elapsed().as_secs_f64() * 1000.0;

    let t_sw = Instant::now();
    for _ in 0..50 {
        let _ = idx.lookup(&req).unwrap();
    }
    let sqlite_warm_ms = t_sw.elapsed().as_secs_f64() * 1000.0 / 50.0;

    assert_eq!(arrow_cold, sqlite_cold);
    eprintln!(
        "MEASURE symbols={sym_count} occurrences={occ_count} refs={} adapt_ms={adapt_ms:.1} arrow_build_ms={arrow_build_ms:.2} arrow_bytes={arrow_bytes} arrow_cold_ms={arrow_cold_ms:.3} arrow_warm_ms={arrow_warm_ms:.3} sqlite_build_ms={sqlite_build_ms:.2} sqlite_bytes={sqlite_bytes} sqlite_cold_ms={sqlite_cold_ms:.3} sqlite_warm_ms={sqlite_warm_ms:.3}",
        arrow_cold.total_count
    );
}

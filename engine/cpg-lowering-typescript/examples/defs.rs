//! Print the defs of every `.ts`/`.tsx` file under a directory as JSONL, one
//! `cpg_schema::Def` per line, files in sorted path order. `file` is relative
//! to the directory. Used by experiment index producers, for example
//! `experiments/specs/code-search-sqlite-vec-zod/fixtures/produce_index.py`.
//!
//! ```text
//! cargo run -q --release -p cpg-lowering-typescript --example defs -- <dir>
//! ```

use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::{env, fs, process};

fn collect(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect(&path, out)?;
        } else if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("ts" | "tsx")
        ) {
            out.push(path);
        }
    }
    Ok(())
}

fn main() {
    let Some(root) = env::args().nth(1).map(PathBuf::from) else {
        eprintln!("usage: defs <dir>");
        process::exit(2);
    };
    let mut files = Vec::new();
    if let Err(e) = collect(&root, &mut files) {
        eprintln!("defs: {}: {e}", root.display());
        process::exit(1);
    }
    files.sort();
    let mut out = BufWriter::new(std::io::stdout().lock());
    for path in files {
        let rel = path
            .strip_prefix(&root)
            .expect("under root")
            .to_string_lossy()
            .replace('\\', "/");
        let tsx = path.extension().and_then(|e| e.to_str()) == Some("tsx");
        let source = fs::read_to_string(&path).unwrap_or_else(|e| {
            eprintln!("defs: {rel}: {e}");
            process::exit(1);
        });
        let (defs, _) =
            cpg_lowering_typescript::lower(&source, rel.clone(), tsx).unwrap_or_else(|e| {
                eprintln!("defs: {rel}: {e}");
                process::exit(1);
            });
        for def in defs {
            serde_json::to_writer(&mut out, &def).expect("serialize def");
            out.write_all(b"\n").expect("write stdout");
        }
    }
    out.flush().expect("flush stdout");
}

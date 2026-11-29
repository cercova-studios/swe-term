import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import ts from "typescript";

function parseArgs(argv) {
  const args = { root: ".", revision: "working" };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === "--root" && argv[i + 1]) {
      args.root = argv[++i];
    } else if (argv[i] === "--revision" && argv[i + 1]) {
      args.revision = argv[++i];
    }
  }
  return args;
}

function sha256Hex(buf) {
  return crypto.createHash("sha256").update(buf).digest("hex");
}

function toRelPosix(rootAbs, filePath) {
  return path.relative(rootAbs, filePath).split(path.sep).join("/");
}

function makeSpan(sf, node) {
  const start = sf.getLineAndCharacterOfPosition(node.getStart(sf));
  const end = sf.getLineAndCharacterOfPosition(node.getEnd());
  return {
    start_line: start.line + 1,
    start_col: start.character + 1,
    end_line: end.line + 1,
    end_col: end.character + 1,
  };
}

function indexTypeScript(rootAbs, revision) {
  const configPath = ts.findConfigFile(rootAbs, ts.sys.fileExists, "tsconfig.json");
  if (!configPath) {
    throw new Error(`tsconfig.json not found under ${rootAbs}`);
  }
  const configRaw = fs.readFileSync(configPath);
  const configFile = ts.readConfigFile(configPath, ts.sys.readFile);
  if (configFile.error) {
    throw new Error(ts.flattenDiagnosticMessageText(configFile.error.messageText, "\n"));
  }
  const parsed = ts.parseJsonConfigFileContent(
    configFile.config,
    ts.sys,
    path.dirname(configPath)
  );
  const program = ts.createProgram({
    rootNames: parsed.fileNames,
    options: parsed.options,
  });
  const checker = program.getTypeChecker();

  const diagnostics = ts.getPreEmitDiagnostics(program);
  const coverageGaps = [];
  let scopeComplete = true;
  for (const d of diagnostics) {
    if (d.category === ts.DiagnosticCategory.Error) {
      scopeComplete = false;
      coverageGaps.push(
        `ts diagnostic: ${ts.flattenDiagnosticMessageText(d.messageText, " ")}`
      );
    }
  }

  const projectFiles = program
    .getSourceFiles()
    .filter((sf) => !sf.isDeclarationFile && sf.fileName.startsWith(rootAbs));

  const coveredFiles = [];
  for (const sf of projectFiles) {
    const rel = toRelPosix(rootAbs, sf.fileName);
    const bytes = fs.readFileSync(sf.fileName);
    coveredFiles.push({ file: rel, sha256: sha256Hex(bytes) });
  }
  coveredFiles.sort((a, b) => a.file.localeCompare(b.file));

  const symbolsMap = new Map();
  const occMap = new Map();

  function canonicalSymbolInfo(sym) {
    if (!sym) return null;
    let resolved = sym;
    if (resolved.flags & ts.SymbolFlags.Alias) {
      resolved = checker.getAliasedSymbol(resolved);
    }
    const decl = resolved.valueDeclaration || (resolved.declarations && resolved.declarations[0]);
    if (!decl) return null;
    const sf = decl.getSourceFile();
    if (!sf || sf.isDeclarationFile || !sf.fileName.startsWith(rootAbs)) return null;
    const rel = toRelPosix(rootAbs, sf.fileName);

    let name = resolved.getName();
    let kind = null;
    let containerName = null;
    let nameNode = decl.name || decl;

    if (ts.isClassDeclaration(decl) && decl.name) {
      kind = "type";
    } else if (ts.isInterfaceDeclaration(decl) && decl.name) {
      kind = "interface";
    } else if (ts.isTypeAliasDeclaration(decl) && decl.name) {
      kind = "type";
    } else if (ts.isFunctionDeclaration(decl) && decl.name) {
      kind = "function";
    } else if (ts.isMethodDeclaration(decl) || ts.isMethodSignature(decl)) {
      kind = "method";
      if (decl.parent && decl.parent.name) {
        containerName = decl.parent.name.getText(sf);
      }
    } else if (ts.isConstructorDeclaration(decl)) {
      kind = "method";
      name = "constructor";
      if (decl.parent && decl.parent.name) {
        containerName = decl.parent.name.getText(sf);
      }
    } else if (ts.isPropertyDeclaration(decl) || ts.isPropertySignature(decl)) {
      kind = "field";
      if (decl.parent && decl.parent.name) {
        containerName = decl.parent.name.getText(sf);
      }
    } else if (
      ts.isVariableDeclaration(decl) &&
      decl.parent &&
      decl.parent.parent &&
      ts.isVariableStatement(decl.parent.parent) &&
      ts.isSourceFile(decl.parent.parent.parent)
    ) {
      kind = "variable";
    } else {
      return null;
    }

    const modDisplay = rel.replace(/^src\//, "").replace(/\.tsx?$/, "");
    const symbol_id = containerName
      ? `ts:${rel}#${containerName}.${name}`
      : `ts:${rel}#${name}`;
    const qualified_name = containerName
      ? `${modDisplay}.${containerName}.${name}`
      : `${modDisplay}.${name}`;
    const container_id = containerName ? `ts:${rel}#${containerName}` : undefined;
    const isInterfaceMember =
      (ts.isMethodSignature(decl) || ts.isPropertySignature(decl)) &&
      decl.parent &&
      ts.isInterfaceDeclaration(decl.parent);

    return {
      symbol: {
        symbol_id,
        name,
        qualified_name,
        kind,
        language: "typescript",
        file: rel,
        span: makeSpan(sf, nameNode),
        ...(container_id ? { container_id } : {}),
        resolution_tier: "compiler",
      },
      isInterfaceMember,
    };
  }

  function registerDecl(decl) {
    let sym = null;
    if (ts.isConstructorDeclaration(decl)) {
      const sf = decl.getSourceFile();
      const rel = toRelPosix(rootAbs, sf.fileName);
      const containerName = decl.parent && decl.parent.name ? decl.parent.name.getText(sf) : null;
      if (!containerName) return null;
      const modDisplay = rel.replace(/^src\//, "").replace(/\.tsx?$/, "");
      const symbol_id = `ts:${rel}#${containerName}.constructor`;
      const s = {
        symbol_id,
        name: "constructor",
        qualified_name: `${modDisplay}.${containerName}.constructor`,
        kind: "method",
        language: "typescript",
        file: rel,
        span: makeSpan(sf, decl),
        container_id: `ts:${rel}#${containerName}`,
        resolution_tier: "compiler",
      };
      symbolsMap.set(symbol_id, s);
      return symbol_id;
    }
    if (decl.name) {
      sym = checker.getSymbolAtLocation(decl.name);
    }
    const info = canonicalSymbolInfo(sym);
    if (!info) return null;
    symbolsMap.set(info.symbol.symbol_id, info.symbol);
    return info.symbol.symbol_id;
  }

  function isWriteTarget(node) {
    const p = node.parent;
    if (!p) return false;
    if (
      ts.isBinaryExpression(p) &&
      p.left === node &&
      p.operatorToken.kind >= ts.SyntaxKind.FirstAssignment &&
      p.operatorToken.kind <= ts.SyntaxKind.LastAssignment
    ) {
      return true;
    }
    if (
      (ts.isPrefixUnaryExpression(p) || ts.isPostfixUnaryExpression(p)) &&
      (p.operator === ts.SyntaxKind.PlusPlusToken || p.operator === ts.SyntaxKind.MinusMinusToken)
    ) {
      return true;
    }
    return false;
  }

  for (const sf of projectFiles) {
    const rel = toRelPosix(rootAbs, sf.fileName);
    const moduleScope = `${rel}::<module>`;
    const enclosingStack = [moduleScope];

    function visit(node) {
      let pushed = false;
      if (
        ts.isClassDeclaration(node) ||
        ts.isInterfaceDeclaration(node) ||
        ts.isTypeAliasDeclaration(node) ||
        ts.isFunctionDeclaration(node) ||
        ts.isMethodDeclaration(node) ||
        ts.isMethodSignature(node) ||
        ts.isConstructorDeclaration(node) ||
        ts.isPropertyDeclaration(node) ||
        ts.isPropertySignature(node) ||
        (ts.isVariableDeclaration(node) &&
          node.parent &&
          node.parent.parent &&
          ts.isVariableStatement(node.parent.parent) &&
          ts.isSourceFile(node.parent.parent.parent))
      ) {
        const sid = registerDecl(node);
        if (
          sid &&
          (ts.isFunctionDeclaration(node) ||
            ts.isMethodDeclaration(node) ||
            ts.isConstructorDeclaration(node) ||
            ts.isClassDeclaration(node) ||
            ts.isInterfaceDeclaration(node))
        ) {
          enclosingStack.push(sid);
          pushed = true;
        }
      }

      // Dynamic computed property access with non-literal runtime key: obj[key]
      if (ts.isElementAccessExpression(node)) {
        const arg = node.argumentExpression;
        const isLiteral =
          ts.isStringLiteral(arg) ||
          ts.isNoSubstitutionTemplateLiteral(arg) ||
          ts.isNumericLiteral(arg);
        if (!isLiteral) {
          const span = makeSpan(sf, node);
          const enclosing = enclosingStack[enclosingStack.length - 1];
          const occId = `${rel}:${span.start_line}:${span.start_col}:${span.end_line}:${span.end_col}:dynamic_access:unresolved`;
          occMap.set(occId, {
            occurrence_id: occId,
            file: rel,
            span,
            enclosing_symbol_id: enclosing,
            consumer_scope: rel,
            role: "dynamic_access",
            resolution_basis: "unresolved_dynamic",
            uncertainty_note:
              "computed property access with unknown runtime key; static target cannot be determined",
          });
        }
      }

      // Identifiers that are references (not declaration names).
      if (ts.isIdentifier(node)) {
        const parent = node.parent;
        const isDeclName =
          (ts.isClassDeclaration(parent) ||
            ts.isInterfaceDeclaration(parent) ||
            ts.isTypeAliasDeclaration(parent) ||
            ts.isFunctionDeclaration(parent) ||
            ts.isMethodDeclaration(parent) ||
            ts.isMethodSignature(parent) ||
            ts.isPropertyDeclaration(parent) ||
            ts.isPropertySignature(parent) ||
            ts.isVariableDeclaration(parent) ||
            ts.isParameter(parent)) &&
          parent.name === node;

        if (!isDeclName) {
          const isImportSpec = ts.isImportSpecifier(parent) && parent.name === node;
          const sym = checker.getSymbolAtLocation(node);
          const info = canonicalSymbolInfo(sym);
          if (info) {
            symbolsMap.set(info.symbol.symbol_id, info.symbol);
            const span = makeSpan(sf, node);
            const enclosing = enclosingStack[enclosingStack.length - 1];

            let role = "read";
            let basis = info.isInterfaceMember
              ? "compiler_interface_static"
              : "compiler_static";
            let uncertainty_note = info.isInterfaceMember
              ? `static call on TypeScript interface member ${info.symbol.name}; runtime concrete targets are separate facts`
              : undefined;

            const exprNode =
              ts.isPropertyAccessExpression(parent) && parent.name === node ? parent : node;

            if (isImportSpec) {
              role = "import";
              basis = "compiler_static";
              uncertainty_note = undefined;
            } else if (
              ts.isTypeReferenceNode(parent) ||
              ts.isExpressionWithTypeArguments(parent)
            ) {
              role = "type_ref";
              basis = "compiler_static";
              uncertainty_note = undefined;
            } else if (ts.isCallExpression(exprNode.parent) && exprNode.parent.expression === exprNode) {
              role = "call";
            } else if (isWriteTarget(exprNode)) {
              role = "write";
            }

            const occId = `${rel}:${span.start_line}:${span.start_col}:${span.end_line}:${span.end_col}:${role}:${info.symbol.symbol_id}`;
            occMap.set(occId, {
              occurrence_id: occId,
              target_symbol_id: info.symbol.symbol_id,
              file: rel,
              span,
              enclosing_symbol_id: enclosing,
              consumer_scope: rel,
              role,
              resolution_basis: basis,
              ...(uncertainty_note ? { uncertainty_note } : {}),
            });
          }
        }
      }

      ts.forEachChild(node, visit);
      if (pushed) {
        enclosingStack.pop();
      }
    }

    visit(sf);
  }

  const symbols = Array.from(symbolsMap.values()).sort((a, b) =>
    a.symbol_id.localeCompare(b.symbol_id)
  );
  const occurrences = Array.from(occMap.values()).sort((a, b) => {
    if (a.file !== b.file) return a.file.localeCompare(b.file);
    if (a.span.start_line !== b.span.start_line) return a.span.start_line - b.span.start_line;
    if (a.span.start_col !== b.span.start_col) return a.span.start_col - b.span.start_col;
    return a.occurrence_id.localeCompare(b.occurrence_id);
  });

  coverageGaps.push(
    "computed properties with non-literal runtime keys are emitted as unresolved dynamic_access facts"
  );

  return {
    provenance: {
      revision,
      analysis_config: `ts:${ts.version}:tsconfig:${sha256Hex(configRaw).slice(0, 12)}`,
      language: "typescript",
      adapter_name: "cpg-adapter-typescript",
      adapter_version: "0.1.0",
      supported_roles: ["definition", "call", "read", "write", "type_ref", "import", "dynamic_access"],
      covered_files: coveredFiles,
      scope_complete: scopeComplete,
      coverage_gaps: coverageGaps,
    },
    symbols,
    occurrences,
  };
}

const args = parseArgs(process.argv);
const rootAbs = path.resolve(args.root);
const result = indexTypeScript(rootAbs, args.revision);
process.stdout.write(JSON.stringify(result, null, 2) + "\n");

package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"go/ast"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
)

type Span struct {
	StartLine uint32 `json:"start_line"`
	StartCol  uint32 `json:"start_col"`
	EndLine   uint32 `json:"end_line"`
	EndCol    uint32 `json:"end_col"`
}

type Symbol struct {
	SymbolID       string  `json:"symbol_id"`
	Name           string  `json:"name"`
	QualifiedName  string  `json:"qualified_name"`
	Kind           string  `json:"kind"`
	Language       string  `json:"language"`
	File           string  `json:"file"`
	Span           Span    `json:"span"`
	ContainerID    *string `json:"container_id,omitempty"`
	ResolutionTier string  `json:"resolution_tier"`
}

type Occurrence struct {
	OccurrenceID      string  `json:"occurrence_id"`
	TargetSymbolID    *string `json:"target_symbol_id,omitempty"`
	File              string  `json:"file"`
	Span              Span    `json:"span"`
	EnclosingSymbolID string  `json:"enclosing_symbol_id"`
	ConsumerScope     string  `json:"consumer_scope"`
	Role              string  `json:"role"`
	ResolutionBasis   string  `json:"resolution_basis"`
	UncertaintyNote   *string `json:"uncertainty_note,omitempty"`
}

type FileDigest struct {
	File   string `json:"file"`
	SHA256 string `json:"sha256"`
}

type AnalysisProvenance struct {
	Revision       string       `json:"revision"`
	AnalysisConfig string       `json:"analysis_config"`
	Language       string       `json:"language"`
	AdapterName    string       `json:"adapter_name"`
	AdapterVersion string       `json:"adapter_version"`
	SupportedRoles []string     `json:"supported_roles"`
	CoveredFiles   []FileDigest `json:"covered_files"`
	ScopeComplete  bool         `json:"scope_complete"`
	CoverageGaps   []string     `json:"coverage_gaps"`
}

type AdapterOutput struct {
	Provenance  AnalysisProvenance `json:"provenance"`
	Symbols     []Symbol           `json:"symbols"`
	Occurrences []Occurrence       `json:"occurrences"`
}

type goListPkg struct {
	Dir            string   `json:"Dir"`
	ImportPath     string   `json:"ImportPath"`
	Name           string   `json:"Name"`
	ForTest        string   `json:"ForTest"`
	GoFiles        []string `json:"GoFiles"`
	CgoFiles       []string `json:"CgoFiles"`
	TestGoFiles    []string `json:"TestGoFiles"`
	XTestGoFiles   []string `json:"XTestGoFiles"`
	IgnoredGoFiles []string `json:"IgnoredGoFiles"`
	Imports        []string `json:"Imports"`
	Export         string   `json:"Export"`
	Module         *struct {
		Path string `json:"Path"`
		Dir  string `json:"Dir"`
	} `json:"Module"`
}

func main() {
	rootFlag := flag.String("root", ".", "Go module root directory")
	revFlag := flag.String("revision", "working", "Revision identifier")
	patternFlag := flag.String("pattern", "./...", "Go package pattern")
	flag.Parse()

	rootAbs, err := filepath.Abs(*rootFlag)
	if err != nil {
		fatalf("abs root: %v", err)
	}

	out, err := indexGoModule(rootAbs, *revFlag, *patternFlag)
	if err != nil {
		fatalf("index go module: %v", err)
	}

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(out); err != nil {
		fatalf("encode json: %v", err)
	}
}

func fatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, format+"\n", args...)
	os.Exit(1)
}

func goBinPath() string {
	if b := os.Getenv("GO_BIN"); b != "" {
		return b
	}
	return "go"
}

func resolveGoAnalysisConfig(goBin, rootAbs, pattern string) string {
	cmd := exec.Command(goBin, "env", "GOVERSION", "GOOS", "GOARCH")
	cmd.Dir = rootAbs
	if out, err := cmd.Output(); err == nil {
		lines := strings.Split(strings.TrimSpace(string(out)), "\n")
		if len(lines) == 3 {
			return fmt.Sprintf("go:%s:%s/%s:pattern=%s",
				strings.TrimSpace(lines[0]),
				strings.TrimSpace(lines[1]),
				strings.TrimSpace(lines[2]),
				pattern,
			)
		}
	}
	return fmt.Sprintf("go:%s:%s/%s:pattern=%s", runtime.Version(), runtime.GOOS, runtime.GOARCH, pattern)
}

func indexGoModule(rootAbs, revision, pattern string) (*AdapterOutput, error) {
	goBin := goBinPath()
	// Collect local packages + dependency export paths (including test deps) via `go list -test`.
	cmd := exec.Command(goBin, "list", "-export", "-json", "-deps", "-test", pattern)
	cmd.Dir = rootAbs
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("go list failed: %v: %s", err, stderr.String())
	}

	dec := json.NewDecoder(&stdout)
	allPkgs := map[string]*goListPkg{}
	exportPaths := map[string]string{}
	localSeen := map[string]bool{}
	localPaths := []string{}
	for {
		var p goListPkg
		if err := dec.Decode(&p); err == io.EOF {
			break
		} else if err != nil {
			return nil, fmt.Errorf("decode go list: %w", err)
		}
		cp := p
		if p.Export != "" && !strings.Contains(p.ImportPath, " ") {
			exportPaths[p.ImportPath] = p.Export
		}
		// Skip synthetic test-main wrappers and duplicate test-variant entries.
		if p.ForTest != "" || strings.Contains(p.ImportPath, " ") || strings.HasSuffix(p.ImportPath, ".test") {
			continue
		}
		allPkgs[p.ImportPath] = &cp
		if p.Dir != "" && (p.Dir == rootAbs || strings.HasPrefix(p.Dir, rootAbs+string(filepath.Separator))) {
			if !localSeen[p.ImportPath] {
				localSeen[p.ImportPath] = true
				localPaths = append(localPaths, p.ImportPath)
			}
		}
	}
	sort.Strings(localPaths)
	localSet := map[string]bool{}
	for _, lp := range localPaths {
		localSet[lp] = true
	}

	// Add synthetic entries for external test packages (XTestGoFiles) so they are also indexed.
	for _, lp := range append([]string(nil), localPaths...) {
		meta := allPkgs[lp]
		if meta != nil && len(meta.XTestGoFiles) > 0 {
			xPath := lp + "_test"
			allPkgs[xPath] = &goListPkg{
				Dir:        meta.Dir,
				ImportPath: xPath,
				Name:       meta.Name + "_test",
				GoFiles:    meta.XTestGoFiles,
			}
			localSet[xPath] = true
			localPaths = append(localPaths, xPath)
		}
	}
	sort.Strings(localPaths)

	fset := token.NewFileSet()
	gcImporter := importer.ForCompiler(fset, "gc", func(path string) (io.ReadCloser, error) {
		if exp, ok := exportPaths[path]; ok && exp != "" {
			return os.Open(exp)
		}
		return nil, fmt.Errorf("no export data for %s", path)
	})

	checked := map[string]*types.Package{}
	pkgASTs := map[string][]*ast.File{}
	pkgInfos := map[string]*types.Info{}
	coveredFilesMap := map[string]string{}
	scopeComplete := true
	var coverageGaps []string

	var checkPkg func(importPath string) (*types.Package, error)
	checkPkg = func(importPath string) (*types.Package, error) {
		if p, ok := checked[importPath]; ok {
			return p, nil
		}
		meta, ok := allPkgs[importPath]
		if !ok || !localSet[importPath] {
			p, err := gcImporter.Import(importPath)
			if err == nil {
				checked[importPath] = p
			}
			return p, err
		}

		if len(meta.CgoFiles) > 0 {
			scopeComplete = false
			coverageGaps = append(coverageGaps, fmt.Sprintf("cgo files in %s are not indexed: %s", importPath, strings.Join(meta.CgoFiles, ", ")))
		}
		if len(meta.IgnoredGoFiles) > 0 {
			scopeComplete = false
			coverageGaps = append(coverageGaps, fmt.Sprintf("build-tag/platform-excluded files in %s are not indexed: %s", importPath, strings.Join(meta.IgnoredGoFiles, ", ")))
		}
		allFileNames := make([]string, 0, len(meta.GoFiles)+len(meta.TestGoFiles))
		allFileNames = append(allFileNames, meta.GoFiles...)
		allFileNames = append(allFileNames, meta.TestGoFiles...)
		sort.Strings(allFileNames)
		var files []*ast.File
		for _, fname := range allFileNames {
			full := filepath.Join(meta.Dir, fname)
			src, err := os.ReadFile(full)
			if err != nil {
				return nil, err
			}
			rel, err := filepath.Rel(rootAbs, full)
			if err != nil {
				rel = full
			}
			rel = filepath.ToSlash(rel)
			sum := sha256.Sum256(src)
			coveredFilesMap[rel] = hex.EncodeToString(sum[:])

			f, err := parser.ParseFile(fset, full, src, parser.ParseComments)
			if err != nil {
				scopeComplete = false
				coverageGaps = append(coverageGaps, fmt.Sprintf("parse error in %s: %v", rel, err))
				continue
			}
			files = append(files, f)
		}

		info := &types.Info{
			Types:      map[ast.Expr]types.TypeAndValue{},
			Defs:       map[*ast.Ident]types.Object{},
			Uses:       map[*ast.Ident]types.Object{},
			Selections: map[*ast.SelectorExpr]*types.Selection{},
		}
		conf := types.Config{
			Importer: importerFunc(func(path string) (*types.Package, error) {
				if localSet[path] {
					return checkPkg(path)
				}
				return gcImporter.Import(path)
			}),
			Error: func(err error) {
				scopeComplete = false
				coverageGaps = append(coverageGaps, fmt.Sprintf("type error in %s: %v", importPath, err))
			},
		}
		tpkg, _ := conf.Check(importPath, fset, files, info)
		checked[importPath] = tpkg
		pkgASTs[importPath] = files
		pkgInfos[importPath] = info
		return tpkg, nil
	}

	for _, lp := range localPaths {
		if _, err := checkPkg(lp); err != nil {
			scopeComplete = false
			coverageGaps = append(coverageGaps, fmt.Sprintf("check %s: %v", lp, err))
		}
	}

	symbolsMap := map[string]Symbol{}
	occMap := map[string]Occurrence{}

	// Map *types.Var (struct fields) to their owning struct TypeName so Account.ID != Invoice.ID.
	fieldOwner := map[types.Object]string{}
	for _, lp := range localPaths {
		tpkg := checked[lp]
		if tpkg == nil {
			continue
		}
		scope := tpkg.Scope()
		for _, name := range scope.Names() {
			obj := scope.Lookup(name)
			tn, ok := obj.(*types.TypeName)
			if !ok || tn.IsAlias() {
				continue
			}
			if st, ok := tn.Type().Underlying().(*types.Struct); ok {
				for i := 0; i < st.NumFields(); i++ {
					fieldOwner[st.Field(i)] = tn.Name()
				}
			}
			if iface, ok := tn.Type().Underlying().(*types.Interface); ok {
				for i := 0; i < iface.NumExplicitMethods(); i++ {
					fieldOwner[iface.ExplicitMethod(i)] = tn.Name()
				}
			}
		}
	}

	makeSpan := func(pos, end token.Pos) (string, Span) {
		p1 := fset.Position(pos)
		p2 := fset.Position(end)
		rel, err := filepath.Rel(rootAbs, p1.Filename)
		if err != nil {
			rel = p1.Filename
		}
		return filepath.ToSlash(rel), Span{
			StartLine: uint32(p1.Line),
			StartCol:  uint32(p1.Column),
			EndLine:   uint32(p2.Line),
			EndCol:    uint32(p2.Column),
		}
	}

	canonicalID := func(obj types.Object) (string, string, string, *string, bool) {
		if obj == nil || obj.Pkg() == nil {
			return "", "", "", nil, false
		}
		pkgPath := obj.Pkg().Path()
		pkgName := obj.Pkg().Name()
		if !localSet[pkgPath] {
			return "", "", "", nil, false
		}
		switch o := obj.(type) {
		case *types.Func:
			sig := o.Type().(*types.Signature)
			if recv := sig.Recv(); recv != nil {
				recvName := receiverTypeName(recv.Type())
				if recvName == "" {
					if owner, ok := fieldOwner[o]; ok {
						recvName = owner
					}
				}
				if recvName != "" {
					cid := fmt.Sprintf("go:%s#%s", pkgPath, recvName)
					return fmt.Sprintf("go:%s#%s.%s", pkgPath, recvName, o.Name()),
						fmt.Sprintf("%s.%s.%s", pkgName, recvName, o.Name()),
						"method", &cid, true
				}
			}
			if owner, ok := fieldOwner[o]; ok {
				cid := fmt.Sprintf("go:%s#%s", pkgPath, owner)
				return fmt.Sprintf("go:%s#%s.%s", pkgPath, owner, o.Name()),
					fmt.Sprintf("%s.%s.%s", pkgName, owner, o.Name()),
					"method", &cid, true
			}
			if o.Name() == "init" {
				rel, sp := makeSpan(o.Pos(), o.Pos())
				return fmt.Sprintf("go:%s#init@%s:%d:%d", pkgPath, rel, sp.StartLine, sp.StartCol),
					fmt.Sprintf("%s.init@%s:%d", pkgName, rel, sp.StartLine),
					"function", nil, true
			}
			if o.Parent() != o.Pkg().Scope() {
				return "", "", "", nil, false
			}
			return fmt.Sprintf("go:%s#%s", pkgPath, o.Name()),
				fmt.Sprintf("%s.%s", pkgName, o.Name()),
				"function", nil, true
		case *types.Var:
			if o.IsField() {
				if owner, ok := fieldOwner[o]; ok {
					cid := fmt.Sprintf("go:%s#%s", pkgPath, owner)
					return fmt.Sprintf("go:%s#%s.%s", pkgPath, owner, o.Name()),
						fmt.Sprintf("%s.%s.%s", pkgName, owner, o.Name()),
						"field", &cid, true
				}
			}
			// Package-level var only
			if o.Parent() == o.Pkg().Scope() {
				return fmt.Sprintf("go:%s#%s", pkgPath, o.Name()),
					fmt.Sprintf("%s.%s", pkgName, o.Name()),
					"variable", nil, true
			}
			return "", "", "", nil, false
		case *types.TypeName:
			// Only package-level types get package-scoped symbol IDs; function-local types
			// are excluded so they cannot collide with package-level types or across functions.
			if o.Parent() != o.Pkg().Scope() {
				return "", "", "", nil, false
			}
			kind := "type"
			if _, ok := o.Type().Underlying().(*types.Interface); ok && !o.IsAlias() {
				kind = "interface"
			}
			return fmt.Sprintf("go:%s#%s", pkgPath, o.Name()),
				fmt.Sprintf("%s.%s", pkgName, o.Name()),
				kind, nil, true
		case *types.Const:
			if o.Parent() == o.Pkg().Scope() {
				return fmt.Sprintf("go:%s#%s", pkgPath, o.Name()),
					fmt.Sprintf("%s.%s", pkgName, o.Name()),
					"variable", nil, true
			}
			return "", "", "", nil, false
		default:
			return "", "", "", nil, false
		}
	}

	for _, lp := range localPaths {
		info := pkgInfos[lp]
		files := pkgASTs[lp]
		if info == nil {
			continue
		}

		// Record symbols deterministically by walking parsed files in sorted order
		// (avoiding Go map iteration non-determinism on info.Defs) and flag any ID collision.
		for _, f := range files {
			ast.Inspect(f, func(n ast.Node) bool {
				ident, ok := n.(*ast.Ident)
				if !ok {
					return true
				}
				obj, ok := info.Defs[ident]
				if !ok || obj == nil {
					return true
				}
				symID, qname, kind, containerID, ok := canonicalID(obj)
				if !ok {
					return true
				}
				rel, span := makeSpan(ident.Pos(), ident.End())
				sym := Symbol{
					SymbolID:       symID,
					Name:           ident.Name,
					QualifiedName:  qname,
					Kind:           kind,
					Language:       "go",
					File:           rel,
					Span:           span,
					ContainerID:    containerID,
					ResolutionTier: "compiler",
				}
				if prev, exists := symbolsMap[symID]; exists && (prev.File != sym.File || prev.Span != sym.Span) {
					scopeComplete = false
					coverageGaps = append(coverageGaps, fmt.Sprintf("symbol ID collision for %s between %s:%d and %s:%d", symID, prev.File, prev.Span.StartLine, sym.File, sym.Span.StartLine))
				} else {
					symbolsMap[symID] = sym
				}
				return true
			})
		}

		// Walk each file to record occurrences with accurate enclosing symbol & use roles.
		for _, f := range files {
			filePos := fset.Position(f.Pos())
			relFile, _ := filepath.Rel(rootAbs, filePos.Filename)
			relFile = filepath.ToSlash(relFile)
			moduleScope := fmt.Sprintf("%s::<module>", relFile)

			// Direct-parent stack walk for role classification (call vs read vs write vs type_ref).
			parents := map[ast.Node]ast.Node{}
			var stack []ast.Node
			var enclosingStack []string
			enclosingStack = append(enclosingStack, moduleScope)

			var walk func(n ast.Node)
			walk = func(n ast.Node) {
				if n == nil {
					return
				}
				pushedEnclosing := false
				switch decl := n.(type) {
				case *ast.FuncDecl:
					if obj := info.Defs[decl.Name]; obj != nil {
						if sid, _, _, _, ok := canonicalID(obj); ok {
							enclosingStack = append(enclosingStack, sid)
							pushedEnclosing = true
						}
					}
				case *ast.TypeSpec:
					if obj := info.Defs[decl.Name]; obj != nil {
						if sid, _, _, _, ok := canonicalID(obj); ok {
							enclosingStack = append(enclosingStack, sid)
							pushedEnclosing = true
						}
					}
				}

				if len(stack) > 0 {
					parents[n] = stack[len(stack)-1]
				}
				stack = append(stack, n)

				if ident, ok := n.(*ast.Ident); ok {
					if obj, used := info.Uses[ident]; used && obj != nil {
						if targetID, _, _, _, ok := canonicalID(obj); ok {
							rel, span := makeSpan(ident.Pos(), ident.End())
							enclosing := enclosingStack[len(enclosingStack)-1]
							role, basis, note := classifyGoUse(ident, obj, parents, info)
							occID := fmt.Sprintf("%s:%d:%d:%d:%d:%s:%s",
								rel, span.StartLine, span.StartCol, span.EndLine, span.EndCol, role, targetID)
							tid := targetID
							occMap[occID] = Occurrence{
								OccurrenceID:      occID,
								TargetSymbolID:    &tid,
								File:              rel,
								Span:              span,
								EnclosingSymbolID: enclosing,
								ConsumerScope:     lp,
								Role:              role,
								ResolutionBasis:   basis,
								UncertaintyNote:   note,
							}
						}
					}
				}

				ast.Inspect(n, func(child ast.Node) bool {
					if child == nil || child == n {
						return true
					}
					walk(child)
					return false
				})

				stack = stack[:len(stack)-1]
				if pushedEnclosing {
					enclosingStack = enclosingStack[:len(enclosingStack)-1]
				}
			}
			walk(f)
		}
	}

	symbols := make([]Symbol, 0, len(symbolsMap))
	for _, s := range symbolsMap {
		symbols = append(symbols, s)
	}
	sort.Slice(symbols, func(i, j int) bool {
		return symbols[i].SymbolID < symbols[j].SymbolID
	})

	occurrences := make([]Occurrence, 0, len(occMap))
	for _, o := range occMap {
		occurrences = append(occurrences, o)
	}
	sort.Slice(occurrences, func(i, j int) bool {
		a, b := occurrences[i], occurrences[j]
		if a.File != b.File {
			return a.File < b.File
		}
		if a.Span.StartLine != b.Span.StartLine {
			return a.Span.StartLine < b.Span.StartLine
		}
		if a.Span.StartCol != b.Span.StartCol {
			return a.Span.StartCol < b.Span.StartCol
		}
		return a.OccurrenceID < b.OccurrenceID
	})

	coveredFiles := make([]FileDigest, 0, len(coveredFilesMap))
	for f, h := range coveredFilesMap {
		coveredFiles = append(coveredFiles, FileDigest{File: f, SHA256: h})
	}
	sort.Slice(coveredFiles, func(i, j int) bool {
		return coveredFiles[i].File < coveredFiles[j].File
	})

	coverageGaps = append(coverageGaps, "reflect-based dynamic calls and runtime interface dispatch targets are not reconstructed")

	return &AdapterOutput{
		Provenance: AnalysisProvenance{
			Revision:       revision,
			AnalysisConfig: resolveGoAnalysisConfig(goBin, rootAbs, pattern),
			Language:       "go",
			AdapterName:    "cpg-adapter-go",
			AdapterVersion: "0.1.0",
			SupportedRoles: []string{"call", "read", "write", "type_ref"},
			CoveredFiles:   coveredFiles,
			ScopeComplete:  scopeComplete,
			CoverageGaps:   coverageGaps,
		},
		Symbols:     symbols,
		Occurrences: occurrences,
	}, nil
}

func classifyGoUse(ident *ast.Ident, obj types.Object, parents map[ast.Node]ast.Node, info *types.Info) (string, string, *string) {
	basis := "compiler_static"
	var note *string

	// Check if ident is the selector in a SelectorExpr (e.g. f.Format or a.ID or core.Helper).
	parent := parents[ident]
	var exprNode ast.Node = ident
	if sel, ok := parent.(*ast.SelectorExpr); ok && sel.Sel == ident {
		exprNode = sel
		if selection, ok := info.Selections[sel]; ok && selection != nil {
			if types.IsInterface(selection.Recv().Underlying()) {
				basis = "compiler_interface_static"
				n := fmt.Sprintf("static call on Go interface method %s; runtime concrete targets are separate facts", obj.Name())
				note = &n
			}
		}
	}

	if _, isType := obj.(*types.TypeName); isType {
		return "type_ref", basis, note
	}

	exprParent := parents[exprNode]
	if call, ok := exprParent.(*ast.CallExpr); ok && call.Fun == exprNode {
		return "call", basis, note
	}
	if assign, ok := exprParent.(*ast.AssignStmt); ok {
		for _, lhs := range assign.Lhs {
			if lhs == exprNode {
				return "write", basis, note
			}
		}
	}
	if rng, ok := exprParent.(*ast.RangeStmt); ok && rng.Tok == token.ASSIGN {
		if rng.Key == exprNode || rng.Value == exprNode {
			return "write", basis, note
		}
	}
	if inc, ok := exprParent.(*ast.IncDecStmt); ok && inc.X == exprNode {
		return "write", basis, note
	}
	return "read", basis, note
}

func receiverTypeName(t types.Type) string {
	if ptr, ok := t.(*types.Pointer); ok {
		t = ptr.Elem()
	}
	if named, ok := t.(*types.Named); ok {
		return named.Obj().Name()
	}
	return ""
}

type importerFunc func(path string) (*types.Package, error)

func (f importerFunc) Import(path string) (*types.Package, error) { return f(path) }

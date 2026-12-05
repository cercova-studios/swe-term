// Command go-complexity reports advisory ArchGraph scores for the Go declarations
// changed in the current Jujutsu diff.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"
	"time"
)

const fileset = "glob:**/*.go"

const diffEntries = `source.path().display() ++ "\0" ++ source.file_type() ++ "\0" ++ target.path().display() ++ "\0" ++ target.file_type() ++ "\0"`

type score struct {
	Cyclomatic *int `json:"cyclomatic"`
	Cognitive  *int `json:"cognitive"`
	Nesting    *int `json:"max_nesting"`
}

type declaration struct {
	path, name, source string
	line               int
	score              score
}

type row struct {
	location, name, status string
	before, after          score
}

func (r row) growth() int {
	value := func(score *int) int {
		if score == nil {
			return 0
		}
		return *score
	}
	return max(value(r.after.Cognitive)-value(r.before.Cognitive),
		value(r.after.Cyclomatic)-value(r.before.Cyclomatic),
		value(r.after.Nesting)-value(r.before.Nesting))
}

func main() {
	limit := flag.Int("limit", 30, "maximum displayed rows (0 shows all)")
	flag.Parse()
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()

	var err error
	switch args := flag.Args(); {
	case *limit < 0 || (len(args) != 0 && (len(args) != 5 || args[0] != "compare")):
		flag.Usage()
		os.Exit(2)
	case len(args) == 5:
		err = compare(ctx, args[1], args[2], args[3], args[4], *limit)
	default:
		err = report(ctx, os.Stdout, *limit)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "go-complexity:", err)
		os.Exit(1)
	}
}

func run(ctx context.Context, program string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, program, args...)
	cmd.Stderr = os.Stderr
	output, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("%s: %w", filepath.Base(program), err)
	}
	return output, nil
}

func report(ctx context.Context, out io.Writer, limit int) error {
	// Freeze @ once so the file pairs and Jujutsu's merged-parent diff agree.
	revision, err := run(ctx, "jj", "--color=never", "--no-pager", "log", "-r", "@", "--no-graph", "-T", "commit_id")
	if err != nil {
		return err
	}
	diff := []string{"--ignore-working-copy", "--color=never", "--no-pager", "diff", "-r", string(revision)}
	entries, err := run(ctx, "jj", append(append([]string{}, diff...), "-T", diffEntries, "--", fileset)...)
	if err != nil {
		return err
	}
	if len(entries) == 0 {
		_, err = fmt.Fprintln(out, "No changed Go files in the current jj diff.")
		return err
	}

	binary := os.Getenv("ARCHGRAPH_BIN")
	if binary == "" {
		binary = "archgraph-mcp"
	}
	binary, err = exec.LookPath(binary)
	if err != nil {
		return errors.New("ArchGraph is unavailable. Put archgraph-mcp on PATH or set ARCHGRAPH_BIN to its executable path")
	}
	binary, err = filepath.Abs(binary)
	if err != nil {
		return err
	}
	self, err := os.Executable()
	if err != nil {
		return err
	}
	work, err := os.MkdirTemp("", "swe-term-go-complexity-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(work)
	pairs := filepath.Join(work, "pairs")
	if err := os.WriteFile(pairs, entries, 0600); err != nil {
		return err
	}
	program, _ := json.Marshal(self)
	args, _ := json.Marshal([]string{"-limit", strconv.Itoa(limit), "compare", binary, pairs, "$left", "$right"})
	// Use jj's directory diff to get the exact trees, including merged parents.
	options := []string{
		"--config", "merge-tools.swe-term-complexity.program=" + string(program),
		"--config", "merge-tools.swe-term-complexity.diff-args=" + string(args),
		"--config", `merge-tools.swe-term-complexity.diff-invocation-mode="dir"`,
	}
	result, err := run(ctx, "jj", append(options, append(diff, "--tool", "swe-term-complexity", "--", fileset)...)...)
	if err != nil {
		return err
	}
	// jj treats an external diff failure as a warning. Require its complete frame.
	result, ok := bytes.CutSuffix(result, []byte{0})
	if !ok {
		return errors.New("comparison did not produce a report")
	}
	_, err = out.Write(result)
	return err
}

type snapshot struct {
	root, dir    string
	files        int
	declarations map[metricKey]*declaration
}

type metricKey struct {
	File string `json:"file"`
	Name string `json:"name"`
	Line int    `json:"start_line"`
}

func compare(ctx context.Context, binary, pairs, left, right string, limit int) error {
	data, err := os.ReadFile(pairs)
	if err != nil {
		return err
	}
	fields := strings.Split(strings.TrimSuffix(string(data), "\x00"), "\x00")
	if len(fields)%4 != 0 || len(data) == 0 || data[len(data)-1] != 0 {
		return errors.New("invalid jj file list")
	}
	work := filepath.Dir(pairs)
	sides := [2]snapshot{
		{root: left, dir: filepath.Join(work, "before"), declarations: make(map[metricKey]*declaration)},
		{root: right, dir: filepath.Join(work, "after"), declarations: make(map[metricKey]*declaration)},
	}
	for _, side := range sides {
		if err := os.Mkdir(side.dir, 0700); err != nil {
			return err
		}
	}
	var changed [][2][]*declaration
	for i := 0; i < len(fields); i += 4 {
		var files [2][]*declaration
		for side := range sides {
			files[side], err = sides[side].stage(fields[i+2*side], fields[i+2*side+1])
			if err != nil {
				return err
			}
		}
		changed = append(changed, files)
	}
	for side := range sides {
		if err := sides[side].analyze(ctx, binary); err != nil {
			return err
		}
	}
	var rows []row
	for _, files := range changed {
		rows = append(rows, changes(files[0], files[1])...)
	}
	if err := printReport(os.Stdout, rows, limit); err != nil {
		return err
	}
	_, err = os.Stdout.Write([]byte{0})
	return err
}

func (s *snapshot) stage(path, kind string) ([]*declaration, error) {
	if filepath.Ext(path) != ".go" {
		return nil, nil
	}
	if kind == "conflict" {
		return nil, fmt.Errorf("%s is conflicted; resolve it before comparing complexity", path)
	}
	if kind != "file" {
		return nil, nil
	}
	if !filepath.IsLocal(path) {
		return nil, fmt.Errorf("unsafe jj path %q", path)
	}
	src, err := os.ReadFile(filepath.Join(s.root, path))
	if err != nil {
		return nil, err
	}
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, path, src, parser.SkipObjectResolution)
	if err != nil {
		return nil, fmt.Errorf("parse Go source: %w", err)
	}
	s.files++
	staged := strconv.Itoa(s.files) + ".go"
	if err := os.WriteFile(filepath.Join(s.dir, staged), src, 0600); err != nil {
		return nil, err
	}
	var declarations []*declaration
	for _, node := range file.Decls {
		fn, ok := node.(*ast.FuncDecl)
		if !ok {
			continue
		}
		start, end := fset.PositionFor(fn.Pos(), false), fset.PositionFor(fn.End(), false)
		name := fn.Name.Name
		if fn.Recv != nil {
			if len(fn.Recv.List) != 1 {
				return nil, fmt.Errorf("%s:%d: expected one method receiver", path, start.Line)
			}
			recv := receiver(fn.Recv.List[0].Type)
			if recv == "" {
				return nil, fmt.Errorf("%s:%d: expected a named method receiver", path, start.Line)
			}
			name = recv + "." + name
		}
		item := &declaration{path: path, name: name, line: start.Line, source: string(src[start.Offset:end.Offset])}
		key := metricKey{staged, fn.Name.Name, start.Line}
		if _, duplicate := s.declarations[key]; duplicate {
			return nil, fmt.Errorf("%s:%d: ArchGraph cannot distinguish same-name declarations on one line", path, start.Line)
		}
		s.declarations[key] = item
		declarations = append(declarations, item)
	}
	return declarations, nil
}

func receiver(expr ast.Expr) string {
	switch t := expr.(type) {
	case *ast.Ident:
		return t.Name
	case *ast.StarExpr:
		return receiver(t.X)
	case *ast.IndexExpr:
		return receiver(t.X)
	case *ast.IndexListExpr:
		return receiver(t.X)
	case *ast.ParenExpr:
		return receiver(t.X)
	default:
		return ""
	}
}

func (s *snapshot) analyze(ctx context.Context, binary string) error {
	if s.files == 0 {
		return nil
	}
	if _, err := run(ctx, binary, "analyze", s.dir, "--max-commits", "0", "--save-baseline"); err != nil {
		return err
	}
	data, err := os.ReadFile(filepath.Join(s.dir, ".archgraph", "baseline.json"))
	if err != nil {
		return err
	}
	var result struct {
		ParsedFiles int `json:"parsed_files"`
		Functions   []struct {
			metricKey
			score
		} `json:"functions"`
	}
	if err := json.Unmarshal(data, &result); err != nil {
		return fmt.Errorf("read ArchGraph snapshot: %w", err)
	}
	if result.ParsedFiles != s.files || len(result.Functions) != len(s.declarations) {
		return fmt.Errorf("incomplete ArchGraph snapshot: scored %d/%d files and %d/%d declarations",
			result.ParsedFiles, s.files, len(result.Functions), len(s.declarations))
	}
	for _, item := range result.Functions {
		fn := s.declarations[item.metricKey]
		if fn == nil || fn.score.Cyclomatic != nil || item.Cyclomatic == nil || item.Cognitive == nil || item.Nesting == nil {
			return fmt.Errorf("unmatched or incomplete ArchGraph score for %s:%d %s", item.File, item.Line, item.Name)
		}
		fn.score = item.score
	}
	return nil
}

func changes(before, after []*declaration) []row {
	groups := make(map[string][2][]*declaration)
	for side, decls := range [][]*declaration{before, after} {
		for _, fn := range decls {
			group := groups[fn.name]
			group[side] = append(group[side], fn)
			groups[fn.name] = group
		}
	}
	var rows []row
	for _, group := range groups {
		old, current := unmatched(group[0], group[1])
		if len(old) == 1 && len(current) == 1 {
			rows = append(rows, makeRow(old[0], current[0], "changed"))
			continue
		}
		removed, added := "removed", "added"
		if len(old) > 0 && len(current) > 0 {
			removed, added = "unpaired before", "unpaired after"
		}
		for _, fn := range old {
			rows = append(rows, makeRow(fn, nil, removed))
		}
		for _, fn := range current {
			rows = append(rows, makeRow(nil, fn, added))
		}
	}
	return rows
}

func unmatched(before, after []*declaration) ([]*declaration, []*declaration) {
	// Remove exact matches first so repeated init functions can move freely.
	var changed []*declaration
	for _, fn := range before {
		idx := slices.IndexFunc(after, func(other *declaration) bool { return fn.source == other.source })
		if idx == -1 {
			changed = append(changed, fn)
		} else {
			after = slices.Delete(after, idx, idx+1)
		}
	}
	return changed, after
}

func makeRow(before, after *declaration, status string) row {
	result := row{status: status}
	if before != nil {
		result.location, result.name, result.before = location(before), before.name, before.score
	}
	if after != nil {
		result.location, result.name, result.after = location(after), after.name, after.score
	}
	return result
}

func location(fn *declaration) string {
	return fmt.Sprintf("%s:%d", fn.path, fn.line)
}

func printReport(out io.Writer, rows []row, limit int) error {
	if len(rows) == 0 {
		_, err := fmt.Fprintln(out, "No changed Go declarations in the current jj diff.")
		return err
	}
	sort.Slice(rows, func(i, j int) bool {
		a, b := rows[i], rows[j]
		if a.growth() != b.growth() {
			return a.growth() > b.growth()
		}
		if a.location != b.location {
			return a.location < b.location
		}
		return a.name < b.name
	})
	total := len(rows)
	if limit > 0 && total > limit {
		rows = rows[:limit]
	}
	w := tabwriter.NewWriter(out, 0, 4, 2, ' ', 0)
	fmt.Fprintf(w, "Advisory Go complexity (%d of %d declarations)\n", len(rows), total)
	fmt.Fprintln(w, "LOCATION\tFUNCTION\tSTATUS\tCYCLOMATIC\tCOGNITIVE\tNESTING")
	for _, row := range rows {
		fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\t%s\n", row.location, row.name, row.status,
			delta(row.before.Cyclomatic, row.after.Cyclomatic), delta(row.before.Cognitive, row.after.Cognitive),
			delta(row.before.Nesting, row.after.Nesting))
	}
	if len(rows) < total {
		fmt.Fprintln(w, "Run just go-complexity 0 for all rows.")
	}
	return w.Flush()
}

func delta(before, after *int) string {
	number := func(value *int) string {
		if value == nil {
			return "-"
		}
		return strconv.Itoa(*value)
	}
	return number(before) + " -> " + number(after)
}

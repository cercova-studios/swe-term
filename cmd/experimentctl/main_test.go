package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestPreregistrationGateFailsClosed(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*manifest)
		want   string
	}{
		{
			name: "draft status",
			mutate: func(m *manifest) {
				m.Status = "draft"
			},
			want: "status must be preregistered",
		},
		{
			name: "duplicate variant",
			mutate: func(m *manifest) {
				m.Variants[1].Name = m.Variants[0].Name
			},
			want: "variant name \"control\" is duplicated",
		},
		{
			name: "network without justification",
			mutate: func(m *manifest) {
				m.Environment.Network = "inherit"
			},
			want: "network_justification is required",
		},
		{
			name: "jj source without revision",
			mutate: func(m *manifest) {
				m.Source.Kind = "jj"
				m.Source.Revision = ""
			},
			want: "source.revision is required",
		},
		{
			name: "model experiment under repeated",
			mutate: func(m *manifest) {
				m.Model.Required = true
				m.Model.Provider = "test"
				m.Model.ID = "model"
				m.Model.PromptDigest = testDigest("b")
				m.Model.ToolSchemaDigest = testDigest("c")
				m.Repetitions = 2
			},
			want: "model-dependent experiments require at least three repetitions",
		},
		{
			name: "seed schedule does not cover repetitions",
			mutate: func(m *manifest) {
				m.Randomness.Mode = "seeded"
				m.Randomness.Seeds = []int{1}
				m.Repetitions = 2
			},
			want: "seeded randomness mode requires one unique seed per repetition",
		},
		{
			name: "evidence escapes repository",
			mutate: func(m *manifest) {
				m.Evidence.RawRuns = "../runs"
			},
			want: "evidence.raw_runs must be a safe repository-relative path",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			m := validReadyManifest("test-experiment")
			test.mutate(&m)
			errs := validateManifest(m, "test-experiment", true)
			if !hasErrorContaining(errs, test.want) {
				t.Fatalf("expected error containing %q, got %v", test.want, errs)
			}
		})
	}
}

func TestBenchmarkKindRequiresDesignReferenceNotPaper(t *testing.T) {
	m := validReadyManifest("test-experiment")
	m.Kind = "benchmark"
	m.Papers = nil

	errs := validateManifest(m, "test-experiment", true)
	if !hasErrorContaining(errs, "at least one design reference is required for benchmark experiments") {
		t.Fatalf("expected missing design reference error, got %v", errs)
	}
	if hasErrorContaining(errs, "at least one paper claim is required") {
		t.Fatalf("benchmark experiments must not require a paper claim, got %v", errs)
	}

	m.DesignReferences = []paper{{Title: "Design doc", URL: "https://example.com/design", Claim: "Baseline claim under measurement"}}
	errs = validateManifest(m, "test-experiment", true)
	if hasErrorContaining(errs, "design reference") {
		t.Fatalf("expected a satisfied design reference requirement, got %v", errs)
	}
}

func TestUnsupportedKindFailsClosed(t *testing.T) {
	m := validReadyManifest("test-experiment")
	m.Kind = "vibes"
	errs := validateManifest(m, "test-experiment", false)
	if !hasErrorContaining(errs, "kind is unsupported") {
		t.Fatalf("expected kind rejection, got %v", errs)
	}
}

func TestNewExperimentProducesValidDraftAndBlocksPrematureRun(t *testing.T) {
	root := t.TempDir()
	projectRoot, err := findRepositoryRoot()
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"manifest.json", "FIXTURES.md"} {
		source := filepath.Join(projectRoot, "experiments", "templates", name)
		target := filepath.Join(root, "experiments", "templates", name)
		copyTestFile(t, source, target)
	}

	created, err := newExperiment(root, "test-experiment")
	if err != nil {
		t.Fatal(err)
	}
	if !created {
		t.Fatal("expected a new experiment directory")
	}
	created, err = newExperiment(root, "test-experiment")
	if err != nil {
		t.Fatal(err)
	}
	if created {
		t.Fatal("expected repeated creation to be an idempotent no-op")
	}

	draftErrors := validateExperiment(root, "test-experiment", false)
	if len(draftErrors) != 0 {
		t.Fatalf("new draft should pass structural validation, got %v", draftErrors)
	}
	readyErrors := validateExperiment(root, "test-experiment", true)
	if !hasErrorContaining(readyErrors, "status must be preregistered") {
		t.Fatalf("new draft should fail the preregistration gate, got %v", readyErrors)
	}

	fixtures := filepath.Join(root, "experiments", "specs", "test-experiment", "fixtures")
	digest, err := digestDirectory(fixtures)
	if err != nil {
		t.Fatal(err)
	}
	ready := validReadyManifest("test-experiment")
	ready.Source.ContentDigest = digest
	content, err := json.MarshalIndent(ready, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	manifestPath := filepath.Join(root, "experiments", "specs", "test-experiment", "manifest.json")
	if err := os.WriteFile(manifestPath, append(content, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	readyErrors = validateExperiment(root, "test-experiment", true)
	if len(readyErrors) != 0 {
		t.Fatalf("completed preregistration should pass, got %v", readyErrors)
	}
}

func TestDirectoryDigestBindsRelativePaths(t *testing.T) {
	root := t.TempDir()
	first := filepath.Join(root, "first.txt")
	if err := os.WriteFile(first, []byte("same content"), 0o644); err != nil {
		t.Fatal(err)
	}
	before, err := digestDirectory(root)
	if err != nil {
		t.Fatal(err)
	}
	second := filepath.Join(root, "second.txt")
	if err := os.Rename(first, second); err != nil {
		t.Fatal(err)
	}
	after, err := digestDirectory(root)
	if err != nil {
		t.Fatal(err)
	}
	if before == after {
		t.Fatal("directory digest must change when a fixture path changes")
	}
}

func TestEvaluatorCommandRejectsEmptyArg(t *testing.T) {
	m := validReadyManifest("test-experiment")
	m.Evaluator.Kind = "command"
	m.Evaluator.Command = []string{""}
	errs := validateManifest(m, "test-experiment", true)
	if !hasErrorContaining(errs, "evaluator.command[0] must not be empty") {
		t.Fatalf("expected empty evaluator command rejection, got %v", errs)
	}
}

func TestManifestPresenceRequiresModelObject(t *testing.T) {
	root := t.TempDir()
	id := "test-experiment"
	m := validReadyManifest(id)
	content, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	var generic map[string]any
	if err := json.Unmarshal(content, &generic); err != nil {
		t.Fatal(err)
	}
	delete(generic, "model")
	encoded, err := json.Marshal(generic)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(root, "experiments", "specs", id, "manifest.json")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, encoded, 0o644); err != nil {
		t.Fatal(err)
	}
	errs := validateExperiment(root, id, true)
	if !hasErrorContaining(errs, "model is required") {
		t.Fatalf("expected missing model key rejection, got %v", errs)
	}
}

func TestDigestRejectsSymlinkRootAndEntry(t *testing.T) {
	outside := t.TempDir()
	if err := os.WriteFile(filepath.Join(outside, "secret.txt"), []byte("nope"), 0o644); err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "ok.txt"), []byte("ok"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(root, "escape")); err != nil {
		t.Fatal(err)
	}
	if _, err := digestDirectory(root); err == nil || !strings.Contains(err.Error(), "symlink") {
		t.Fatalf("expected a symlink entry to fail closed, got %v", err)
	}

	linked := filepath.Join(t.TempDir(), "linked")
	real := t.TempDir()
	if err := os.WriteFile(filepath.Join(real, "ok.txt"), []byte("ok"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(real, linked); err != nil {
		t.Fatal(err)
	}
	if _, err := digestDirectory(linked); err == nil || !strings.Contains(err.Error(), "symlink") {
		t.Fatalf("expected a symlinked root to fail closed, got %v", err)
	}
}

func TestEmptyDirectoryDoesNotChangeDigest(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "ok.txt"), []byte("ok"), 0o644); err != nil {
		t.Fatal(err)
	}
	before, err := digestDirectory(root)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(root, "empty"), 0o755); err != nil {
		t.Fatal(err)
	}
	after, err := digestDirectory(root)
	if err != nil {
		t.Fatal(err)
	}
	if before != after {
		t.Fatal("empty directories are not part of the fixture digest")
	}
}

func TestDecodeManifestRejectsUnknownFields(t *testing.T) {
	path := filepath.Join(t.TempDir(), "manifest.json")
	content := `{"schema_version":1,"unexpected":true}`
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := decodeManifest(path)
	if err == nil || !strings.Contains(err.Error(), "unknown field") {
		t.Fatalf("expected unknown field error, got %v", err)
	}
}

// A generated source's digest covers the generator's output, which the ready
// gate cannot rebuild. The gate must still fail when the generator is missing,
// and digest must refuse an output directory for any other source kind.
func TestGeneratedSourceDigestFailsClosed(t *testing.T) {
	root := t.TempDir()
	id := "generated-test"
	spec := filepath.Join(root, "experiments", "specs", id)
	if err := os.MkdirAll(filepath.Join(spec, "fixtures"), 0o755); err != nil {
		t.Fatal(err)
	}
	writeManifest := func(m manifest) {
		data, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(spec, "manifest.json"), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	m := validReadyManifest(id)
	m.Source.Kind = "generated"
	m.Source.Locator = "fixtures/generate.py"
	writeManifest(m)
	output := t.TempDir()
	if err := os.WriteFile(filepath.Join(output, "queries.jsonl"), []byte("{}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	if errs := validateExperiment(root, id, true); !hasErrorContaining(errs, "source generator") {
		t.Fatalf("ready gate must fail without the generator, got %v", errs)
	}
	if _, err := digestExperimentSource(root, id, output); err == nil {
		t.Fatal("digest must fail without the generator")
	}

	if err := os.WriteFile(filepath.Join(spec, "fixtures", "generate.py"), []byte("print()\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if errs := validateExperiment(root, id, true); hasErrorContaining(errs, "source generator") {
		t.Fatalf("ready gate must accept a present generator, got %v", errs)
	}
	if _, err := digestExperimentSource(root, id, ""); err == nil {
		t.Fatal("digest of a generated source must require an output directory")
	}
	got, err := digestExperimentSource(root, id, output)
	if err != nil {
		t.Fatal(err)
	}
	want, err := digestDirectory(output)
	if err != nil {
		t.Fatal(err)
	}
	if got != want {
		t.Fatalf("generated digest %s, want output tree digest %s", got, want)
	}

	m.Source.Kind = "directory"
	m.Source.Locator = "fixtures"
	writeManifest(m)
	if _, err := digestExperimentSource(root, id, output); err == nil {
		t.Fatal("a directory source must reject an output directory argument")
	}
}

func validReadyManifest(id string) manifest {
	return manifest{
		SchemaVersion:       1,
		ExperimentID:        id,
		Status:              "preregistered",
		Kind:                "mechanism-hypothesis",
		Papers:              []paper{{Title: "Paper", URL: "https://example.com/paper", Claim: "Mechanism claim"}},
		Hypothesis:          "The treatment changes the primary metric.",
		NullHypothesis:      "The treatment does not change the primary metric.",
		IndependentVariable: "Structured feedback is enabled only in the treatment.",
		Source: source{
			Kind:          "directory",
			Locator:       "fixtures",
			ContentDigest: testDigest("a"),
		},
		Environment: environment{
			Adapter:    "process",
			Network:    "disabled",
			AllowedEnv: []string{"PATH"},
			Resources: resources{
				TimeoutSeconds: 300,
				MaxParallelism: 1,
				MaxOutputBytes: 1 << 20,
			},
		},
		Model: model{Required: false, Parameters: map[string]any{}},
		Variants: []variant{
			{Name: "control", Description: "Baseline", Command: []string{"true"}, Config: map[string]any{}},
			{Name: "treatment", Description: "Mechanism enabled", Command: []string{"true"}, Config: map[string]any{}},
		},
		Repetitions: 1,
		Randomness:  randomness{Mode: "deterministic", Seeds: []int{}},
		Metrics: metrics{
			Primary:        "completion",
			Secondary:      []string{"elapsed"},
			AcceptanceRule: "Treatment completes every frozen fixture.",
		},
		Evaluator: evaluator{
			Kind:         "manual",
			Rubric:       "Score completion from the frozen expected result.",
			RubricDigest: testDigest("d"),
		},
		Evidence: evidence{
			RawRuns: "experiments/runs/" + id,
			Curated: "experiments/evidence/" + id,
		},
	}
}

func testDigest(character string) string {
	return "sha256:" + strings.Repeat(character, 64)
}

func hasErrorContaining(errs []string, expected string) bool {
	for _, err := range errs {
		if strings.Contains(err, expected) {
			return true
		}
	}
	return false
}

func copyTestFile(t *testing.T, source, target string) {
	t.Helper()
	content, err := os.ReadFile(source)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(target, content, 0o644); err != nil {
		t.Fatal(err)
	}
}

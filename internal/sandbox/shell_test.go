package sandbox

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/cercova-studios/swe-term/core"
)

// Exercise the actual Podman policy only when explicitly requested.
func TestOfflineSession(t *testing.T) {
	if os.Getenv("SWE_TEST_PODMAN") != "1" {
		t.Skip("set SWE_TEST_PODMAN=1 with the local Python image available")
	}
	s, shell := testOfflineBackend(t, Podman{})
	runtime := s.runtime.(*podmanRuntime)
	if err := runtime.command(t.Context(), "rm", "--force", runtime.name).Run(); err != nil {
		t.Fatal(err)
	}
	if got := shell("echo restarted"); got.Output != "restarted\n" {
		t.Fatalf("lost container: %+v", got)
	}
}

// Every real backend must pass this journey with its production policy.
func testOfflineBackend(t *testing.T, backend Backend) (*Session, func(string) core.ToolResult) {
	t.Helper()
	t.Setenv("SWE_HOST_CANARY", "host-only")
	t.Setenv("OPENAI_API_KEY", "synthetic-isolation-canary")
	s, err := Open(backend)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := s.Close(); err != nil {
			t.Error(err)
		}
	})
	shell := func(command string) core.ToolResult {
		t.Helper()
		args, _ := json.Marshal(map[string]string{"command": command})
		result, err := s.Dispatch(t.Context(), core.ToolCall{Name: "shell", ID: rand.Text(), Args: args})
		if err != nil {
			t.Fatal(err)
		}
		return result
	}
	host, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	check := fmt.Sprintf(`python - <<'PY'
import os, socket
assert os.getuid() != 0
assert os.getcwd() == '/work'
assert os.statvfs('/').f_flag & os.ST_RDONLY
assert not os.path.exists(%q)
assert not os.path.exists('/run/podman/podman.sock')
assert 'SWE_HOST_CANARY' not in os.environ
assert 'OPENAI_API_KEY' not in os.environ
assert [name for _,name in socket.if_nameindex()] == ['lo']
open('x','w').write('persisted')
PY`, host)
	if got := shell(check); got.Outcome != core.ToolOutcomeOK {
		t.Fatalf("isolation: %+v", got)
	}
	if got := shell("cat x"); got.Output != "persisted" {
		t.Fatalf("follow-up: %+v", got)
	}
	if got := shell("exit 7"); got.Outcome != core.ToolOutcomeFailed {
		t.Fatal(got)
	}
	large := shell("python -c 'print(4096*\"x\" + \"end\")'")
	if large.Outcome != core.ToolOutcomeTruncated || large.Artifact == nil {
		t.Fatal("missing output artifact")
	}
	read := func(id string) core.ToolResult {
		args, _ := json.Marshal(map[string]any{"id": id, "offset": 4096})
		result, err := s.Dispatch(t.Context(), core.ToolCall{Name: "read_output", ID: rand.Text(), Args: args})
		if err != nil {
			t.Fatal(err)
		}
		return result
	}
	if got := read(large.Artifact.ID); got.Output != "end\n" {
		t.Fatal(got)
	}
	checkLostOutput(t, s, large.Artifact.ID, read, shell)
	if got := read("../control.jsonl"); got.Outcome != core.ToolOutcomeDenied {
		t.Fatal(got)
	}
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	got, err := s.Dispatch(ctx, core.ToolCall{Name: "shell", ID: rand.Text(), Args: json.RawMessage(`{"command":"sleep 90"}`)})
	if err != nil || got.Outcome != core.ToolOutcomeCancelled {
		t.Fatalf("interruption: %+v %v", got, err)
	}
	if got := shell("test ! -e x"); got.Outcome != core.ToolOutcomeOK {
		t.Fatalf("reset: %+v", got)
	}
	if got := shell("touch before_overflow && python -c 'print(1048576*chr(120))'"); got.Outcome != core.ToolOutcomeFailed || got.Artifact != nil {
		t.Fatalf("output cap: %s", got.Outcome)
	}
	if got := shell("test ! -e before_overflow"); got.Outcome != core.ToolOutcomeOK {
		t.Fatalf("reset after overflow: %+v", got)
	}
	return s, shell
}

func checkLostOutput(t *testing.T, s *Session, id string, read, shell func(string) core.ToolResult) {
	t.Helper()
	if err := os.Remove(s.dir + "/" + id); err != nil {
		t.Fatal(err)
	}
	if got := read(id); got.Outcome != core.ToolOutcomeFailed {
		t.Fatalf("missing artifact: %+v", got)
	}
	if got := shell("cat x"); got.Output != "persisted" {
		t.Fatalf("blocked after failed read: %+v", got)
	}
}

func TestLostArtifactStorage(t *testing.T) {
	s := &Session{dir: t.TempDir() + "/absent"}
	got := s.preview(make([]byte, 4097), nil)
	if got.Outcome != core.ToolOutcomeFailed {
		t.Fatalf("unsettled save: %+v", got)
	}
}

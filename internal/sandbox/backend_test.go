package sandbox

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/cercova-studios/swe-term/core"
)

// No host execution. Exercise admission and observation without a container.
type fixtureBackend struct {
	profile  Profile
	observed string
	resets   int
	resetErr error
}

func (b *fixtureBackend) Profile() Profile                              { return b.profile }
func (b *fixtureBackend) Open(context.Context, string) (Runtime, error) { return b, nil }
func (b *fixtureBackend) Reset() error                                  { b.resets++; return b.resetErr }
func (b *fixtureBackend) Start(ctx context.Context, command string) (Command, error) {
	if _, ok := ctx.Deadline(); !ok {
		return Command{}, errors.New("missing command deadline")
	}
	return Command{Process: b.observed, Output: strings.NewReader(command), Wait: func() error { return nil }}, nil
}

func TestSandboxAdmission(t *testing.T) {
	p := Podman{}.Profile()
	for _, flag := range []*bool{&p.Offline, &p.PrivateWorkspace, &p.NoHostCredentials, &p.NonRoot, &p.ReadOnlyRoot, &p.ResourceLimits, &p.KillOnReset} {
		*flag = false
		if s, err := Open(&fixtureBackend{profile: p}); err == nil {
			t.Cleanup(func() {
				if err := s.Close(); err != nil {
					t.Error(err)
				}
			})
			t.Fatalf("accepted incomplete isolation: %+v", p)
		}
		*flag = true
	}
}

func TestSandboxProcessBoundary(t *testing.T) {
	b := &fixtureBackend{profile: Podman{}.Profile(), observed: "fixture"}
	b.profile.Process = "fixture"
	s, err := Open(b)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := s.Close(); err != nil {
			t.Error(err)
		}
	})
	run := func(id string) core.ToolResult {
		t.Helper()
		got, err := s.Dispatch(t.Context(), core.ToolCall{ID: id, Name: "shell", Args: json.RawMessage(`{"command":"hello"}`)})
		if err != nil {
			t.Fatal(err)
		}
		return got
	}
	if got := run("ok"); got.Outcome != core.ToolOutcomeOK || got.Output != "hello" {
		t.Fatal(got)
	}
	b.observed = "unexpected"
	if got := run("mismatch"); got.Outcome != core.ToolOutcomeFailed || b.resets != 1 {
		t.Fatalf("mismatch: %+v resets=%d", got, b.resets)
	}
}

func TestFailedResetBlocksReuse(t *testing.T) {
	failure := errors.New("reset failed")
	b := &fixtureBackend{profile: Podman{}.Profile(), observed: "unexpected", resetErr: failure}
	s, err := Open(b)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		b.resetErr = nil
		if err := s.Close(); err != nil {
			t.Error(err)
		}
	})
	for _, id := range []string{"mismatch", "retry"} {
		_, err := s.Dispatch(t.Context(), core.ToolCall{ID: id, Name: "shell", Args: json.RawMessage(`{"command":"hello"}`)})
		if !errors.Is(err, failure) || b.resets != 1 {
			t.Fatalf("%s: %v resets=%d", id, err, b.resets)
		}
		b.observed = b.profile.Process
	}
}

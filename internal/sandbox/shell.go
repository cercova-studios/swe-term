// Package sandbox runs an opt-in shell in a disposable offline workspace.
package sandbox

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/cercova-studios/swe-term/agent"
	"github.com/cercova-studios/swe-term/core"
)

var Shell = core.ToolDefinition{
	Name:        "shell",
	Description: "Run a POSIX sh command in an offline disposable Linux sandbox with Python 3. Files under /work persist during this session. No access to the user's checkout. Each command starts in /work, has 30 seconds and returns up to 4096 bytes. Use short outputs. A timeout resets the sandbox.",
	Schema:      json.RawMessage(`{"type":"object","properties":{"command":{"type":"string"}},"required":["command"],"additionalProperties":false}`),
}

type Session struct {
	mu       sync.Mutex
	journal  *agent.ToolJournal
	dir      string
	runtime  Runtime
	resetErr error
	declared core.EffectDeclaration
	outputs  map[string]core.ArtifactHandle
}

func Open(backend Backend) (*Session, error) {
	if backend == nil {
		return nil, errors.New("missing sandbox backend")
	}
	profile := backend.Profile()
	declared := core.EffectDeclaration{Processes: []string{profile.Process}, Observation: core.ObservationObserved}
	if !profile.permitsShell() || !declared.Validate() {
		return nil, errors.New("sandbox backend does not meet the offline shell policy")
	}
	dir, err := os.MkdirTemp("", "swe-term-")
	if err != nil {
		return nil, err
	}
	journal, err := agent.OpenToolJournal(filepath.Join(dir, "control.jsonl"))
	if err != nil {
		return nil, errors.Join(err, os.RemoveAll(dir))
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	runtime, err := backend.Open(ctx, dir)
	if err != nil {
		return nil, errors.Join(err, journal.Close(), os.RemoveAll(dir))
	}
	return &Session{journal: journal, dir: dir, runtime: runtime, declared: declared, outputs: make(map[string]core.ArtifactHandle)}, nil
}

func (s *Session) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	err := errors.Join(s.runtime.Reset(), s.journal.Close(), os.RemoveAll(s.dir))
	s.journal = nil
	return err
}

func (s *Session) Dispatch(ctx context.Context, call core.ToolCall) (core.ToolResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.journal == nil {
		return core.ToolResult{}, errors.New("session closed")
	}
	if s.resetErr != nil {
		return core.ToolResult{}, s.resetErr
	}
	if call.Name == ReadOutput.Name {
		return s.readOutput(ctx, call)
	}
	var args struct {
		Command string `json:"command"`
	}
	if call.Name != Shell.Name || json.Unmarshal(call.Args, &args) != nil || strings.TrimSpace(args.Command) == "" || strings.ContainsRune(args.Command, 0) || len(args.Command) > 32768 {
		return core.ToolResult{}, errors.New("invalid shell command")
	}
	declared := s.declared
	req := agent.DispatchRequest{Call: call, Declared: declared, Version: "1"}
	// --agent authorizes only this fixed offline sandbox for the session.
	approve := func(ctx context.Context, r agent.DispatchRequest) error {
		if r.Call.Name != Shell.Name || !r.Declared.Equal(declared) {
			return errors.New("outside agent scope")
		}
		return ctx.Err()
	}
	result, err := agent.Dispatch(ctx, s.journal, req, approve, func(ctx context.Context, _ core.Invocation, observe func(core.ObservedEffect) error) (core.ToolResult, error) {
		return s.run(ctx, args.Command, observe)
	})
	// A mismatch can already be settled when cleanup fails. Never reuse
	// the guest or lose the cleanup failure behind the settled result.
	if s.resetErr != nil {
		return core.ToolResult{}, s.resetErr
	}
	return result, err
}

func (s *Session) run(parent context.Context, command string, observe func(core.ObservedEffect) error) (core.ToolResult, error) {
	ctx, cancel := context.WithTimeout(parent, 30*time.Second)
	defer cancel()
	cmd, err := s.runtime.Start(ctx, command)
	if err != nil && ctx.Err() == nil {
		return core.ToolResult{Outcome: core.ToolOutcomeFailed, Output: err.Error()}, nil
	}
	if err != nil {
		return s.interrupted(parent, nil, false)
	}
	if err := observe(core.ObservedEffect{Class: core.EffectClassProcess, Target: cmd.Process, Observation: core.ObservationObserved}); err != nil {
		cancel()
		cmd.Wait()
		s.resetErr = s.runtime.Reset()
		return core.ToolResult{}, err
	}
	const limit = 1 << 20
	data, readErr := io.ReadAll(io.LimitReader(cmd.Output, limit+1))
	if len(data) > limit || readErr != nil {
		cancel()
	}
	err = cmd.Wait()
	if ctx.Err() != nil {
		return s.interrupted(parent, readErr, len(data) > limit)
	}
	return s.preview(data, err), nil
}

func (s *Session) interrupted(parent context.Context, readErr error, overflow bool) (core.ToolResult, error) {
	if s.resetErr = s.runtime.Reset(); s.resetErr != nil {
		return core.ToolResult{}, s.resetErr
	}
	if parent.Err() != nil {
		return core.ToolResult{Outcome: core.ToolOutcomeCancelled}, nil
	}
	if readErr != nil {
		return core.ToolResult{Outcome: core.ToolOutcomeFailed, Output: "Cannot read output. Sandbox reset."}, nil
	}
	if overflow {
		return core.ToolResult{Outcome: core.ToolOutcomeFailed, Output: "Output exceeded 1 MiB. Sandbox reset."}, nil
	}
	return core.ToolResult{Outcome: core.ToolOutcomeTimeout, Output: "Sandbox reset."}, nil
}

func (s *Session) preview(data []byte, err error) core.ToolResult {
	result := core.ToolResult{Outcome: core.ToolOutcomeOK}
	if err != nil {
		result.Outcome = core.ToolOutcomeFailed
		result.Output = err.Error() + "\n"
	}
	if len(data) > 4096 {
		handle, saveErr := s.saveOutput(data)
		if saveErr != nil {
			return core.ToolResult{Outcome: core.ToolOutcomeFailed, Output: "The command ran but its output could not be saved."}
		}
		result.Artifact = handle
		result.TruncatedFields = []string{"output"}
		if err == nil {
			result.Outcome = core.ToolOutcomeTruncated
		}
		data = data[:4096]
	}
	result.Output += strings.ToValidUTF8(string(data), "�")
	return result
}

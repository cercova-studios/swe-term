// Package sandbox runs an opt-in shell in a disposable local Podman container.
package sandbox

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/cercova-studios/swe-term/agent"
	"github.com/cercova-studios/swe-term/core"
)

const image = "docker.io/library/python:3.12-slim"

var Shell = core.ToolDefinition{
	Name:        "shell",
	Description: "Run a POSIX sh command in an offline disposable Linux sandbox with Python 3. Files under /work persist during this session. No access to the user's checkout. Each command starts in /work, has 30 seconds and returns up to 4096 bytes. Use short outputs. A timeout resets the sandbox.",
	Schema:      json.RawMessage(`{"type":"object","properties":{"command":{"type":"string"}},"required":["command"],"additionalProperties":false}`),
}

type Session struct {
	mu      sync.Mutex
	journal *agent.ToolJournal
	dir     string
	name    string
	running bool
	outputs map[string]core.ArtifactHandle
}

func Open() (*Session, error) {
	if _, err := exec.LookPath("podman"); err != nil {
		return nil, err
	}
	dir, err := os.MkdirTemp("", "swe-term-")
	if err != nil {
		return nil, err
	}
	journal, err := agent.OpenToolJournal(filepath.Join(dir, "control.jsonl"))
	if err != nil {
		os.RemoveAll(dir)
		return nil, err
	}
	s := &Session{journal: journal, dir: dir, name: "swe-term-" + rand.Text(), outputs: make(map[string]core.ArtifactHandle)}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := s.command(ctx, "image", "exists", image).Run(); err != nil {
		return nil, errors.Join(fmt.Errorf("agent requires running Podman and %s locally (on macOS try podman machine start): %w", image, err), s.Close())
	}
	return s, nil
}

// Podman receives only local configuration paths. Never forward provider keys,
// proxy settings, remote endpoint overrides or the caller's working directory.
func (s *Session) command(ctx context.Context, args ...string) *exec.Cmd {
	cmd := exec.CommandContext(ctx, "podman", args...)
	cmd.Dir = s.dir
	cmd.Env = []string{}
	for _, k := range []string{"HOME", "PATH", "TMPDIR", "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME"} {
		if v, ok := os.LookupEnv(k); ok {
			cmd.Env = append(cmd.Env, k+"="+v)
		}
	}
	cmd.WaitDelay = 2 * time.Second
	return cmd
}

func (s *Session) start(ctx context.Context) error {
	if s.running {
		// The container can exit between commands, including on its own timeout.
		names, err := s.command(ctx, "ps", "--filter", "name=^"+s.name+"$", "--format", "{{.Names}}").Output()
		if err != nil {
			return fmt.Errorf("check sandbox state: %w", err)
		}
		if strings.TrimSpace(string(names)) == s.name {
			return nil
		}
		if err := s.stop(); err != nil {
			return err
		}
	}
	cmd := s.command(ctx, "run", "--name", s.name, "--detach", "--rm", "--pull=never",
		"--network=none", "--http-proxy=false", "--no-hosts", "--read-only",
		"--cap-drop=all", "--security-opt=no-new-privileges", "--user=65534:65534",
		"--pids-limit=64", "--memory=256m", "--cpus=1", "--timeout=3600",
		"--tmpfs=/work:rw,size=64m,mode=1777", "--workdir=/work", image, "sleep", "3600")
	s.running = true
	if err := cmd.Run(); err != nil {
		return errors.Join(fmt.Errorf("start offline sandbox: check Podman and local image %s: %w", image, err), s.stop())
	}
	return nil
}

func (s *Session) stop() error {
	if !s.running {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := s.command(ctx, "rm", "--force", "--time=0", "--ignore", s.name).Run(); err != nil {
		return fmt.Errorf("remove sandbox %s: %w", s.name, err)
	}
	s.running = false
	return nil
}

func (s *Session) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	err := errors.Join(s.stop(), s.journal.Close(), os.RemoveAll(s.dir))
	s.journal = nil
	return err
}

func (s *Session) Dispatch(ctx context.Context, call core.ToolCall) (core.ToolResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.journal == nil {
		return core.ToolResult{}, errors.New("session closed")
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
	// Observe the host process boundary. Container-internal paths are private.
	declared := core.EffectDeclaration{Processes: []string{"podman"}, Observation: core.ObservationObserved}
	req := agent.DispatchRequest{Call: call, Declared: declared, Version: "1"}
	// --agent authorizes only this fixed offline sandbox for the session.
	approve := func(ctx context.Context, r agent.DispatchRequest) error {
		if r.Call.Name != Shell.Name || !r.Declared.Equal(declared) {
			return errors.New("outside agent scope")
		}
		return ctx.Err()
	}
	return agent.Dispatch(ctx, s.journal, req, approve, func(ctx context.Context, _ core.Invocation, observe func(core.ObservedEffect) error) (core.ToolResult, error) {
		return s.run(ctx, args.Command, observe)
	})
}

func (s *Session) run(parent context.Context, command string, observe func(core.ObservedEffect) error) (core.ToolResult, error) {
	ctx, cancel := context.WithTimeout(parent, 30*time.Second)
	defer cancel()
	if err := s.start(ctx); err != nil {
		if parent.Err() != nil {
			return core.ToolResult{Outcome: core.ToolOutcomeCancelled}, nil
		}
		return core.ToolResult{Outcome: core.ToolOutcomeFailed, Output: err.Error()}, nil
	}
	cmd := s.command(ctx, "exec", s.name, "/bin/sh", "-c", command)
	pipe, err := cmd.StdoutPipe()
	if err != nil {
		return core.ToolResult{Outcome: core.ToolOutcomeFailed, Output: "Cannot open sandbox output."}, nil
	}
	cmd.Stderr = cmd.Stdout
	if err := cmd.Start(); err != nil {
		return core.ToolResult{Outcome: core.ToolOutcomeFailed, Output: "Cannot start sandbox command."}, nil
	}
	if err := observe(core.ObservedEffect{Class: core.EffectClassProcess, Target: "podman", Observation: core.ObservationObserved}); err != nil {
		cancel()
		cmd.Wait()
		return core.ToolResult{}, errors.Join(err, s.stop())
	}
	const limit = 1 << 20
	data, readErr := io.ReadAll(io.LimitReader(pipe, limit+1))
	if len(data) > limit || readErr != nil {
		cancel()
	}
	err = cmd.Wait()
	if ctx.Err() != nil {
		if stopErr := s.stop(); stopErr != nil {
			return core.ToolResult{}, stopErr
		}
		if parent.Err() != nil {
			return core.ToolResult{Outcome: core.ToolOutcomeCancelled}, nil
		}
		if readErr != nil {
			return core.ToolResult{Outcome: core.ToolOutcomeFailed, Output: "Cannot read output. Sandbox reset."}, nil
		}
		if len(data) > limit {
			return core.ToolResult{Outcome: core.ToolOutcomeFailed, Output: "Output exceeded 1 MiB. Sandbox reset."}, nil
		}
		return core.ToolResult{Outcome: core.ToolOutcomeTimeout, Output: "Sandbox reset."}, nil
	}
	return s.preview(data, err), nil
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

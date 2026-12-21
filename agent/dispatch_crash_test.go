package agent

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/cercova-studios/swe-term/core"
)

const fixtureComment = "// swe-term self-edit recovery fixture"

func TestSelfEditCrashRecovery(t *testing.T) {
	if runtime.GOOS != "darwin" && runtime.GOOS != "linux" {
		t.Skip("shell fixture requires macOS or Linux")
	}
	source, err := os.ReadFile("../main.go")
	if err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		name    string
		want    core.ToolOutcome
		effects int
	}{
		{"read-pending", core.ToolOutcomeOK, 2},
		{"edit-pending", core.ToolOutcomeInterrupted, 1},
		{"result-saved", core.ToolOutcomeOK, 1},
		{"read-retry-pending", core.ToolOutcomeInterrupted, 2},
	} {
		t.Run(test.name, func(t *testing.T) {
			dir := t.TempDir()
			workspace := filepath.Join(dir, "workspace")
			if err := os.Mkdir(workspace, 0700); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(workspace, "main.go"), source, 0600); err != nil {
				t.Fatal(err)
			}
			mode := test.name
			if mode == "read-retry-pending" {
				mode = "read-pending"
			}
			killAtBarrier(t, dir, mode)
			if test.name == "read-retry-pending" {
				killAtBarrier(t, dir, mode)
			}

			owner, err := OpenToolJournal(filepath.Join(dir, "session.jsonl"))
			if err != nil {
				t.Fatal(err)
			}
			defer owner.Close()
			call, declaration := fixtureCall(mode)
			approvals := 0
			dispatch := func(ctx context.Context, call core.ToolCall) (core.ToolResult, error) {
				declaration.Call = call
				return Dispatch(ctx, owner, declaration, func(context.Context, DispatchRequest) error {
					approvals++
					return nil
				}, fixtureExecute(workspace, mode, nil))
			}
			request := fixtureRequest(call)
			request.Messages = append(request.Messages, core.Message{Role: core.RoleAssistant, Call: &call})
			providerCalls := 0
			provider := fixtureProvider(func(req core.StreamRequest) ([]core.StreamEvent, error) {
				providerCalls++
				if len(req.Messages) != 3 {
					return nil, fmt.Errorf("expected one recovered exchange, got %d messages", len(req.Messages))
				}
				reply := req.Messages[2]
				if reply.Role != core.RoleTool || reply.CallID != call.ID || reply.Result == nil || reply.Result.Outcome != test.want {
					return nil, fmt.Errorf("unexpected recovered exchange: %+v", reply)
				}
				if test.want == core.ToolOutcomeOK && reply.Result.Output == "" {
					return nil, errors.New("expected saved result bytes")
				}
				return []core.StreamEvent{{Kind: core.EventText, Text: "recovered"}, {Kind: core.EventComplete}}, nil
			})
			loop := Agent{Provider: provider, MaxTurns: 1, Dispatch: dispatch, Recovery: owner}
			response, err := recoverWithObserver(t, loop, request, call.ID, test.want)
			if err != nil || response.Text != "recovered" || providerCalls != 1 {
				t.Fatalf("response=%+v calls=%d err=%v", response, providerCalls, err)
			}
			wantApprovals := 0
			if test.name == "read-pending" {
				wantApprovals = 1
			}
			if approvals != wantApprovals {
				t.Fatalf("resume approvals=%d want=%d", approvals, wantApprovals)
			}
			if _, err := dispatch(t.Context(), call); err != nil || approvals != wantApprovals {
				t.Fatalf("second delivery approvals=%d err=%v", approvals, err)
			}
			other := call
			other.Args = json.RawMessage(`{"different":true}`)
			if _, err := dispatch(t.Context(), other); err == nil {
				t.Fatal("recovered a different invocation under the same ID")
			}

			effects := 0
			if err := owner.journal.Replay(func(event core.ControlEvent) error {
				if event.Kind == core.ControlEffectObserved && event.Observed.Target == "main.go" {
					effects++
				}
				return nil
			}); err != nil || effects != test.effects {
				t.Fatalf("effect count=%d want=%d err=%v", effects, test.effects, err)
			}
			state, err := core.ReplayControlMonitor(owner.journal)
			if err != nil || state.ActiveLease != "" || state.PendingTool.ID != "" {
				t.Fatalf("reopened journal did not settle the lease: %+v, %v", state, err)
			}
			wantSource := string(source)
			if mode != "read-pending" {
				wantSource += fixtureComment + "\n"
			}
			current, err := os.ReadFile(filepath.Join(workspace, "main.go"))
			if err != nil || string(current) != wantSource {
				t.Fatalf("workspace differs from independently expected content: %v", err)
			}
		})
	}
}

func recoverWithObserver(t *testing.T, loop Agent, request core.StreamRequest, id string, want core.ToolOutcome) (core.Response, error) {
	t.Helper()
	loop.Tools = request.Tools
	stream, err := loop.Stream(t.Context(), request)
	if err != nil {
		t.Fatal(err)
	}
	var events []core.StreamEvent
	response, err := core.ObserveResponse(stream, func(e core.StreamEvent) { events = append(events, e) })
	if len(events) < 2 || events[0].Kind != core.EventStep || !events[0].Recovered || events[0].Call.ID != id || events[1].Kind != core.EventProgress || events[1].Text != string(want) {
		t.Fatalf("missing recovery events: %+v", events)
	}
	return response, err
}

func killAtBarrier(t *testing.T, dir, mode string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestSelfEditCrashWorker$")
	cmd.Env = []string{"SWE_TEST_RECOVERY_DIR=" + dir, "SWE_TEST_RECOVERY_CASE=" + mode}
	cmd.Stderr = os.Stderr
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	defer stdin.Close()
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if cmd.ProcessState == nil {
			cmd.Process.Kill()
			cmd.Wait()
		}
	}()
	line, err := bufio.NewReader(stdout).ReadString('\n')
	if err != nil || line != "ready\n" {
		t.Fatalf("worker missed crash barrier: %q %v", line, err)
	}
	if competing, err := OpenToolJournal(filepath.Join(dir, "session.jsonl")); err == nil {
		competing.Close()
		t.Fatal("competing process acquired the active journal")
	}
	if err := cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	if err := cmd.Wait(); err == nil {
		t.Fatal("worker exited without being killed")
	}
}

func TestSelfEditCrashWorker(t *testing.T) {
	dir := os.Getenv("SWE_TEST_RECOVERY_DIR")
	if dir == "" {
		return
	}
	mode := os.Getenv("SWE_TEST_RECOVERY_CASE")
	owner, err := OpenToolJournal(filepath.Join(dir, "session.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer owner.Close()
	barrier := func() error {
		if _, err := fmt.Fprintln(os.Stdout, "ready"); err != nil {
			return err
		}
		_, err := os.Stdin.Read(make([]byte, 1))
		return err
	}
	call, declaration := fixtureCall(mode)
	provider := fixtureProvider(func(core.StreamRequest) ([]core.StreamEvent, error) {
		return []core.StreamEvent{{Kind: core.EventComplete, Call: &call}}, nil
	})
	request := fixtureRequest(call)
	execute := fixtureExecute(filepath.Join(dir, "workspace"), mode, barrier)
	if mode == "result-saved" {
		execute = fixtureExecute(filepath.Join(dir, "workspace"), mode, nil)
	}
	_, _, err = RunLoop(t.Context(), provider, request, 2, func(ctx context.Context, call core.ToolCall) (core.ToolResult, error) {
		declaration.Call = call
		result, err := Dispatch(ctx, owner, declaration, func(context.Context, DispatchRequest) error { return nil }, execute)
		if err == nil && mode == "result-saved" {
			err = barrier()
		}
		return result, err
	})
	fmt.Fprintf(os.Stderr, "worker passed crash barrier: %v\n", err)
	t.FailNow()
}

func fixtureCall(mode string) (core.ToolCall, DispatchRequest) {
	call := core.ToolCall{ID: "call-1", Name: "inspect", Args: json.RawMessage(`{}`)}
	effects := core.EffectDeclaration{Reads: []core.PathEffect{{Path: "main.go"}}, Observation: core.ObservationObserved}
	if mode != "read-pending" {
		call.Name = "fixture_edit"
		effects.Reads = nil
		effects.Writes = []core.PathEffect{{Path: "main.go"}}
		effects.Processes = []string{"/bin/sh"}
	}
	return call, DispatchRequest{Call: call, Version: "fixture-v1", Declared: effects, RetryRead: mode == "read-pending"}
}

func fixtureRequest(call core.ToolCall) core.StreamRequest {
	return core.StreamRequest{
		Messages: []core.Message{{Role: core.RoleUser, Content: "Inspect or edit the isolated fixture."}},
		Tools:    []core.ToolDefinition{{Name: call.Name, Schema: json.RawMessage(`{"type":"object","additionalProperties":false}`)}},
	}
}

func fixtureExecute(workspace, mode string, barrier func() error) func(context.Context, core.Invocation, func(core.ObservedEffect) error) (core.ToolResult, error) {
	return func(ctx context.Context, _ core.Invocation, observe func(core.ObservedEffect) error) (core.ToolResult, error) {
		effect := core.ObservedEffect{Class: core.EffectClassRead, Target: "main.go", Observation: core.ObservationObserved}
		result := core.ToolResult{Outcome: core.ToolOutcomeOK, Output: "fixture file read"}
		if mode != "read-pending" {
			// Trusted fixture: fixed argv and script, no model input or ambient env.
			cmd := exec.CommandContext(ctx, "/bin/sh", "-c", "printf '%s\\n' \"$1\" >> main.go", "fixture", fixtureComment)
			cmd.Dir = workspace
			cmd.Env = []string{}
			if err := cmd.Run(); err != nil {
				return core.ToolResult{}, err
			}
			if err := observe(core.ObservedEffect{Class: core.EffectClassProcess, Target: "/bin/sh", Observation: core.ObservationObserved}); err != nil {
				return core.ToolResult{}, err
			}
			effect.Class = core.EffectClassWrite
			result.Output = "fixture file edited"
		} else {
			source, err := os.ReadFile(filepath.Join(workspace, "main.go"))
			if err != nil {
				return core.ToolResult{}, err
			}
			if !strings.HasPrefix(string(source), "package main") {
				return core.ToolResult{}, errors.New("unexpected Go file")
			}
		}
		if err := observe(effect); err != nil {
			return core.ToolResult{}, err
		}
		if barrier != nil {
			return result, barrier()
		}
		return result, nil
	}
}

func TestBoundedSelfEditOutcomes(t *testing.T) {
	if runtime.GOOS != "darwin" && runtime.GOOS != "linux" {
		t.Skip("shell fixture requires macOS or Linux")
	}
	dir := t.TempDir()
	owner, err := OpenToolJournal(filepath.Join(dir, "session.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer owner.Close()

	approve := func(context.Context, DispatchRequest) error { return nil }
	process := func(id, name string) DispatchRequest {
		return DispatchRequest{
			Call: core.ToolCall{ID: id, Name: name, Args: json.RawMessage(`{}`)}, Version: "fixture-v1",
			Declared: core.EffectDeclaration{Processes: []string{"/bin/sleep"}, Observation: core.ObservationObserved},
		}
	}
	timeout, err := Dispatch(t.Context(), owner, process("slow", "fixture_sleep"), approve,
		func(ctx context.Context, _ core.Invocation, observe func(core.ObservedEffect) error) (core.ToolResult, error) {
			deadline, cancel := context.WithTimeout(ctx, 100*time.Millisecond)
			defer cancel()
			cmd := exec.CommandContext(deadline, "/bin/sleep", "30")
			cmd.Env = []string{}
			if err := cmd.Start(); err != nil {
				return core.ToolResult{}, err
			}
			if err := observe(core.ObservedEffect{Class: core.EffectClassProcess, Target: "/bin/sleep", Observation: core.ObservationObserved}); err != nil {
				cancel()
				cmd.Wait()
				return core.ToolResult{}, err
			}
			if err := cmd.Wait(); err == nil || deadline.Err() != context.DeadlineExceeded {
				return core.ToolResult{}, fmt.Errorf("expected the process to be reaped after a timeout: %v", err)
			}
			return core.ToolResult{Outcome: core.ToolOutcomeTimeout}, nil
		})
	if err != nil || timeout.Outcome != core.ToolOutcomeTimeout {
		t.Fatalf("timeout result=%+v err=%v", timeout, err)
	}

	big := []byte(strings.Repeat("fixture output\n", 8192))
	artifactPath := filepath.Join(dir, "output.txt")
	read := DispatchRequest{
		Call: core.ToolCall{ID: "big", Name: "fixture_output", Args: json.RawMessage(`{}`)}, Version: "fixture-v1",
		Declared: core.EffectDeclaration{Writes: []core.PathEffect{{Path: "output.txt"}}, Observation: core.ObservationObserved},
	}
	var executions int
	execute := func(_ context.Context, _ core.Invocation, observe func(core.ObservedEffect) error) (core.ToolResult, error) {
		executions++
		if err := os.WriteFile(artifactPath, big, 0600); err != nil {
			return core.ToolResult{}, err
		}
		if err := observe(core.ObservedEffect{Class: core.EffectClassWrite, Target: "output.txt", Observation: core.ObservationObserved}); err != nil {
			return core.ToolResult{}, err
		}
		return core.ToolResult{
			Outcome: core.ToolOutcomeTruncated, Output: string(big[:64]), TruncatedFields: []string{"output"},
			Artifact: &core.ArtifactHandle{ID: "fixture-artifact", URI: artifactPath, SHA256: fmt.Sprintf("%x", sha256.Sum256(big)), Bytes: int64(len(big))},
		}, nil
	}
	for range 2 {
		result, err := Dispatch(t.Context(), owner, read, approve, execute)
		if err != nil || result.Outcome != core.ToolOutcomeTruncated || len(result.Output) != 64 || result.Artifact == nil {
			t.Fatalf("large output result=%+v err=%v", result, err)
		}
		stored, err := os.ReadFile(result.Artifact.URI)
		if err != nil || int64(len(stored)) != result.Artifact.Bytes || !bytes.Equal(stored, big) ||
			fmt.Sprintf("%x", sha256.Sum256(stored)) != result.Artifact.SHA256 {
			t.Fatalf("artifact omitted or changed: %v", err)
		}
	}
	if executions != 1 {
		t.Fatalf("large output replay executed %d times", executions)
	}
}

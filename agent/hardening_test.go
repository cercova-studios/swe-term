package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/cercova-studios/swe-term/core"
)

func TestRejectInvalidToolExchange(t *testing.T) {
	schema := json.RawMessage(`{"type":"object","required":["offset"],"properties":{"offset":{"type":"integer","minimum":0}},"additionalProperties":false}`)
	for _, args := range []string{`{}`, `{"offset":-1}`, `{"offset":1.0}`, `{"offset":1e3}`, `{"offset":9223372036854775808}`, `{"offset":"0"}`, `{"offset":0,"extra":1}`, `{"offset":null}`, `{"offset":1,"offset":0}`} {
		call := core.ToolCall{ID: "a", Name: "page", Args: json.RawMessage(args)}
		req := core.StreamRequest{Tools: []core.ToolDefinition{{Name: call.Name, Schema: schema}}}
		p := fixtureProvider(func(core.StreamRequest) ([]core.StreamEvent, error) {
			return []core.StreamEvent{{Kind: core.EventComplete, Call: &call}}, nil
		})
		_, _, err := RunLoop(t.Context(), p, req, 2, func(context.Context, core.ToolCall) (core.ToolResult, error) {
			t.Errorf("dispatched invalid arguments %s", args)
			return core.ToolResult{}, nil
		})
		if err == nil {
			t.Errorf("accepted %s", args)
		}
	}
}

func TestNoImplicitRecoveryFromAssistantMessage(t *testing.T) {
	call, _ := fixtureCall("read-pending")
	req := fixtureRequest(call)
	req.Messages = append(req.Messages, core.Message{Role: core.RoleAssistant, Call: &call})
	_, _, err := RunLoop(t.Context(), nil, req, 1, func(context.Context, core.ToolCall) (core.ToolResult, error) {
		t.Fatal("dispatched unverified history")
		return core.ToolResult{}, nil
	})
	if err == nil {
		t.Fatal("accepted unverified history")
	}
}

func TestMismatchInvalidatesPassedReceipt(t *testing.T) {
	path := filepath.Join(t.TempDir(), "log")
	j, err := OpenToolJournal(path)
	if err != nil {
		t.Fatal(err)
	}
	defer j.Close()
	digest := "sha256:" + strings.Repeat("a", 64)
	identity := core.ReceiptIdentity{ScopeDigest: digest, SourceDigest: digest, VerifierDigest: digest, ArgumentsDigest: digest, ConfigurationDigest: digest, RuntimeDigest: digest, LockfilesDigest: digest}
	receipt := core.SealVerificationReceipt(core.VerificationReceipt{ID: "ok", Obligation: "tests", Identity: identity, Outcome: core.ReceiptPassed})
	var state core.ControlMonitorState
	if err := appendControl(j.journal, &state, core.ControlEvent{Kind: core.ControlSetReceiptTarget, Obligation: "tests", Identity: identity}); err != nil {
		t.Fatal(err)
	}
	if err := appendControl(j.journal, &state, core.ControlEvent{Kind: core.ControlReceiptRecorded, Receipt: receipt}); err != nil {
		t.Fatal(err)
	}
	_, req := fixtureCall("read-pending")
	allow := func(context.Context, DispatchRequest) error { return nil }
	outside := core.ObservedEffect{Class: core.EffectClassWrite, Target: "other.go", Observation: core.ObservationObserved}
	result, err := Dispatch(t.Context(), j, req, allow, func(_ context.Context, _ core.Invocation, observe func(core.ObservedEffect) error) (core.ToolResult, error) {
		_ = observe(outside)
		return core.ToolResult{Outcome: core.ToolOutcomeOK}, nil
	})
	if err != nil || result.Outcome != core.ToolOutcomeFailed {
		t.Fatalf("mismatch: %+v %v", result, err)
	}
	found := false
	if err := j.journal.Replay(func(e core.ControlEvent) error {
		if e.Kind == core.ControlToolMismatch && e.Observed == outside {
			found = true
		}
		return nil
	}); err != nil || !found {
		t.Errorf("missing mismatch: %v", err)
	}
	state, err = core.ReplayControlMonitor(j.journal)
	if err != nil || state.CurrentReceipt.Valid() || state.ActiveLease != "" {
		t.Fatalf("replayed mismatch: %+v %v", state, err)
	}
	claim := core.ControlEvent{Kind: core.ControlLifecycleClaimed, Claim: core.ClaimVerified, Sequence: state.LastSequence + 1, SchemaVersion: core.ControlLifecycleClaimed.SchemaVersion()}
	if _, decision := core.ApplyControlEvent(state, claim); decision.RuleID != core.ControlLifecycleReceiptRequired {
		t.Fatal(decision)
	}
}

func TestRewriteDeliveryAfterRestart(t *testing.T) {
	path := filepath.Join(t.TempDir(), "log")
	_, req := fixtureCall("read-pending")
	allow := func(context.Context, DispatchRequest) error { return nil }
	req.Call.ID = "rewrite"
	req.Call.Args = json.RawMessage(`{"path":"private-argument"}`)
	executions := 0
	for range 2 {
		j, err := OpenToolJournal(path)
		if err != nil {
			t.Fatal(err)
		}
		got, err := Dispatch(t.Context(), j, req, allow, func(_ context.Context, in core.Invocation, _ func(core.ObservedEffect) error) (core.ToolResult, error) {
			executions++
			return core.ToolResult{Outcome: core.ToolOutcomeOK, EffectiveArgs: in.Args}, nil
		})
		if closeErr := j.Close(); closeErr != nil {
			t.Fatal(closeErr)
		}
		if err != nil || !bytes.Equal(got.EffectiveArgs, req.Call.Args) {
			t.Fatalf("rewrite delivery: %+v %v", got, err)
		}
	}
	data, err := os.ReadFile(path)
	if err != nil || executions != 1 || bytes.Contains(data, []byte("private-argument")) {
		t.Fatalf("unsafe replay: %d %v", executions, err)
	}
}

func TestRejectUnrecordedCheckpoint(t *testing.T) {
	owner, err := OpenToolJournal(filepath.Join(t.TempDir(), "journal"))
	if err != nil {
		t.Fatal(err)
	}
	defer owner.Close()
	call, _ := fixtureCall("read-pending")
	req := fixtureRequest(call)
	req.Messages = append(req.Messages, core.Message{Role: core.RoleAssistant, Call: &call})
	loop := Agent{Recovery: owner, MaxTurns: 1, Dispatch: func(context.Context, core.ToolCall) (core.ToolResult, error) {
		t.Fatal("fresh call dispatched on resume")
		return core.ToolResult{}, nil
	}}
	if _, _, err := loop.runLoop(t.Context(), req, nil); err == nil {
		t.Fatal("accepted invented checkpoint")
	}
}

func TestRejectCatalogMutation(t *testing.T) {
	call, _ := fixtureCall("read-pending")
	call.Args = json.RawMessage(`{"added":1}`)
	req := fixtureRequest(call)
	p := fixtureProvider(func(r core.StreamRequest) ([]core.StreamEvent, error) {
		r.Tools[0].Schema = json.RawMessage(`{"type":"object","properties":{"added":{"type":"integer"}}}`)
		return []core.StreamEvent{{Kind: core.EventComplete, Call: &call}}, nil
	})
	_, _, err := RunLoop(t.Context(), p, req, 2, func(context.Context, core.ToolCall) (core.ToolResult, error) {
		t.Fatal("provider broadened the authorized schema")
		return core.ToolResult{}, nil
	})
	if err == nil {
		t.Fatal("accepted altered schema")
	}
}

func TestPendingCallBlocksHistoricalReplay(t *testing.T) {
	j, err := OpenToolJournal(filepath.Join(t.TempDir(), "journal"))
	if err != nil {
		t.Fatal(err)
	}
	defer j.Close()
	_, old := fixtureCall("read-pending")
	pending := old
	pending.Call.ID = "pending"
	allow := func(context.Context, DispatchRequest) error { return nil }
	execute := func(_ context.Context, in core.Invocation, _ func(core.ObservedEffect) error) (core.ToolResult, error) {
		if in.ID == pending.Call.ID {
			return core.ToolResult{}, context.Canceled
		}
		return core.ToolResult{Outcome: core.ToolOutcomeOK}, nil
	}
	if _, err := Dispatch(t.Context(), j, old, allow, execute); err != nil {
		t.Fatal(err)
	}
	if _, err := Dispatch(t.Context(), j, pending, allow, execute); err != context.Canceled {
		t.Fatalf("expected interrupted executor: %v", err)
	}
	if err := j.verifyCheckpoint(old.Call); err == nil {
		t.Error("accepted stale checkpoint")
	}
	if _, err := Dispatch(t.Context(), j, old, allow, execute); err == nil {
		t.Error("replayed stale result")
	}
	if err := j.verifyCheckpoint(pending.Call); err != nil {
		t.Fatal(err)
	}
}

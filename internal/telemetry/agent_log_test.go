package telemetry

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/cercova-studios/swe-term/agent"
	"github.com/cercova-studios/swe-term/core"
)

func TestAgentLog(t *testing.T) {
	path := filepath.Join(t.TempDir(), "trace.jsonl")
	log, err := OpenAgentLog(path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := OpenAgentLog(path); !errors.Is(err, os.ErrExist) {
		t.Fatalf("existing path: %v", err)
	}
	price := 0.01
	tool := core.ToolCall{ID: "secret", Name: "shell", Args: json.RawMessage(`{"command":"secret"}`)}
	p := &scriptedProvider{events: []core.StreamEvent{
		{Kind: core.EventText, Text: "secret"},
		{Kind: core.EventComplete, Call: &tool, Usage: core.Usage{InputTokens: 12, CostUSD: &price, Model: "secret"}},
	}}
	agent := agent.Agent{Provider: p, Tools: []core.ToolDefinition{{Name: "shell", Schema: json.RawMessage(`{"type":"object","properties":{"command":{"type":"string"}},"required":["command"],"additionalProperties":false}`)}}, MaxTurns: 2, BeginPrompt: log.BeginPrompt,
		Dispatch: func(context.Context, core.ToolCall) (core.ToolResult, error) {
			p.events = []core.StreamEvent{{Kind: core.EventText, Text: "secret answer"}, {Kind: core.EventComplete}}
			return core.ToolResult{Outcome: core.ToolOutcomeOK, Output: "secret"}, nil
		}}
	req := core.StreamRequest{Model: "gpt-6.3-astra", Reasoning: "high", Messages: []core.Message{{Content: "secret"}}}
	stream, err := agent.Stream(t.Context(), req)
	if err != nil {
		t.Fatal(err)
	}
	reply, err := core.CollectResponse(stream)
	if err != nil || reply.Text != "secret answer" {
		t.Fatalf("reply %+v, %v", reply, err)
	}
	p.initErr = errors.New("secret failure")
	stream, err = agent.Stream(t.Context(), req)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := core.CollectResponse(stream); err != p.initErr {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	stream, err = agent.Stream(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	drain(t, stream)
	if err := log.Close(); err != nil {
		t.Fatal(err)
	}
	start := entry{Prompt: 1, Event: "start", Model: req.Model, Effort: req.Reasoning}
	second, third := start, start
	second.Prompt, third.Prompt = 2, 3
	checkTrace(t, path, []entry{
		start,
		{Prompt: 1, Event: "requested", Tool: "shell", Usage: &counts{Input: 12, Cost: &price}},
		{Prompt: 1, Event: "result", Outcome: "ok"},
		{Prompt: 1, Event: "complete", Usage: &counts{}},
		second, {Prompt: 2, Event: "failed"},
		third, {Prompt: 3, Event: "cancelled"},
	})
}

func checkTrace(t *testing.T, path string, want []entry) {
	t.Helper()
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0600 {
		t.Fatal(info.Mode())
	}
	raw, err := os.ReadFile(path)
	if err != nil || bytes.Contains(raw, []byte("secret")) {
		t.Fatalf("trace leaked content or failed: %v", err)
	}
	lines := bytes.Split(bytes.TrimSpace(raw), []byte("\n"))
	if len(lines) != len(want) {
		t.Fatal(string(raw))
	}
	var prev entry
	for i, line := range lines {
		var got entry
		if err := json.Unmarshal(line, &got); err != nil {
			t.Fatalf("line %s: %v", line, err)
		}
		if got.Prompt == prev.Prompt && got.Elapsed < prev.Elapsed {
			t.Fatalf("elapsed time decreased at %s", line)
		}
		prev = got
		got.Elapsed = 0
		if !reflect.DeepEqual(got, want[i]) {
			t.Fatalf("got %s, want %+v", line, want[i])
		}
	}
}

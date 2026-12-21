package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/cercova-studios/swe-term/core"
)

type fixtureProvider func(core.StreamRequest) ([]core.StreamEvent, error)

func (p fixtureProvider) Stream(_ context.Context, request core.StreamRequest) (<-chan core.StreamEvent, error) {
	events, err := p(request)
	if err != nil {
		return nil, err
	}
	stream := make(chan core.StreamEvent, len(events))
	for _, event := range events {
		stream <- event
	}
	close(stream)
	return stream, nil
}

func (fixtureProvider) Models(context.Context) ([]core.Model, error) { return nil, nil }

func TestLoopSelfEditJourney(t *testing.T) {
	work := t.TempDir()
	path := filepath.Join(work, "default.go")
	before := []byte("package fixture\n\nconst DefaultLimit = 2\n")
	after := []byte("package fixture\n\nconst DefaultLimit = 3\n")
	if err := os.WriteFile(path, before, 0600); err != nil {
		t.Fatal(err)
	}
	call := core.ToolCall{ID: "edit-1", Name: "fixture_edit", Args: json.RawMessage(`{"limit":3}`)}
	turns := 0
	provider := fixtureProvider(func(req core.StreamRequest) ([]core.StreamEvent, error) {
		turns++
		switch turns {
		case 1:
			if len(req.Messages) != 1 || len(req.Tools) != 1 {
				return nil, errors.New("first request did not expose the fixture tool")
			}
			return []core.StreamEvent{{Kind: core.EventComplete, Call: &call, Usage: core.Usage{TotalTokens: 11}}}, nil
		case 2:
			if len(req.Messages) != 3 {
				return nil, errors.New("missing tool exchange")
			}
			request, reply := req.Messages[1], req.Messages[2]
			if request.Role != core.RoleAssistant || request.Call == nil || request.Call.ID != call.ID ||
				reply.Role != core.RoleTool || reply.CallID != call.ID || reply.Result == nil || reply.Result.Outcome != core.ToolOutcomeOK {
				return nil, errors.New("second turn did not receive the matching tool result")
			}
			return []core.StreamEvent{{Kind: core.EventText, Text: "Updated the default limit."}, {Kind: core.EventComplete, Usage: core.Usage{TotalTokens: 17}}}, nil
		}
		return nil, errors.New("unexpected turn")
	})
	request := core.StreamRequest{
		Messages: []core.Message{{Role: core.RoleUser, Content: "Change the default limit to 3."}},
		Tools: []core.ToolDefinition{{
			Name: call.Name, Schema: json.RawMessage(`{"type":"object","properties":{"limit":{"type":"integer"}}}`),
		}},
	}
	response, usage, err := RunLoop(t.Context(), provider, request, 2, func(_ context.Context, request core.ToolCall) (core.ToolResult, error) {
		var args struct{ Limit int }
		if err := json.Unmarshal(request.Args, &args); err != nil {
			return core.ToolResult{}, err
		}
		source, err := os.ReadFile(path)
		if err != nil {
			return core.ToolResult{}, err
		}
		change := strings.Replace(string(source), "DefaultLimit = 2", fmt.Sprintf("DefaultLimit = %d", args.Limit), 1)
		err = os.WriteFile(path, []byte(change), 0600)
		return core.ToolResult{Outcome: core.ToolOutcomeOK, Output: "Edited default.go"}, err
	})
	if err != nil || response.Text != "Updated the default limit." || usage.Turns != 2 || usage.TotalTokens != 28 || usage.CostKnown {
		t.Fatalf("response=%+v usage=%+v error=%v", response, usage, err)
	}
	// Check the file independently of the dispatcher's returned text.
	source, err := os.ReadFile(path)
	if err != nil || string(source) != string(after) {
		t.Fatalf("verification failed: %q, %v", source, err)
	}
}

func TestLoopStopsBeforeUnsafeDispatch(t *testing.T) {
	allowed := core.ToolCall{ID: "a", Name: "inspect", Args: json.RawMessage(`{}`)}
	for _, test := range []struct {
		name     string
		events   []core.StreamEvent
		maxTurns int
		limit    int
		want     string
	}{
		{"missing completion", nil, 2, 0, "without completion"},
		{"duplicate completion", []core.StreamEvent{{Kind: core.EventComplete, Call: &allowed}, {Kind: core.EventComplete}}, 2, 0, "duplicate completion"},
		{"unknown tool", []core.StreamEvent{{Kind: core.EventComplete, Call: &core.ToolCall{ID: "a", Name: "unadvertised", Args: json.RawMessage(`{}`)}}}, 2, 0, "outside the session catalog"},
		{"malformed arguments", []core.StreamEvent{{Kind: core.EventComplete, Call: &core.ToolCall{ID: "a", Name: "inspect", Args: json.RawMessage(`{`)}}}, 2, 0, "invalid tool call"},
		{"repeated call", []core.StreamEvent{{Kind: core.EventComplete, Call: &allowed}}, 3, 1, "repeated a tool call"},
		{"exhausted budget", []core.StreamEvent{{Kind: core.EventComplete, Call: &allowed}}, 1, 0, "turn limit"},
	} {
		t.Run(test.name, func(t *testing.T) {
			calls := 0
			provider := fixtureProvider(func(core.StreamRequest) ([]core.StreamEvent, error) { return test.events, nil })
			request := core.StreamRequest{
				Messages: []core.Message{{Role: core.RoleUser, Content: "inspect"}},
				Tools:    []core.ToolDefinition{{Name: allowed.Name, Schema: json.RawMessage(`{"type":"object","additionalProperties":false}`)}},
			}
			_, _, err := RunLoop(t.Context(), provider, request, test.maxTurns, func(context.Context, core.ToolCall) (core.ToolResult, error) {
				calls++
				return core.ToolResult{Outcome: core.ToolOutcomeOK}, nil
			})
			if err == nil || !strings.Contains(err.Error(), test.want) || calls != test.limit {
				t.Fatalf("dispatches=%d error=%v, want %d dispatches and %q", calls, err, test.limit, test.want)
			}
		})
	}
}

func TestLoopDoesNotDispatchAfterCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	provider := fixtureProvider(func(core.StreamRequest) ([]core.StreamEvent, error) {
		cancel()
		return []core.StreamEvent{{
			Kind: core.EventComplete,
			Call: &core.ToolCall{ID: "a", Name: "inspect", Args: json.RawMessage(`{}`)},
		}}, nil
	})
	request := core.StreamRequest{
		Messages: []core.Message{{Role: core.RoleUser, Content: "inspect"}},
		Tools:    []core.ToolDefinition{{Name: "inspect", Schema: json.RawMessage(`{"type":"object","additionalProperties":false}`)}},
	}
	dispatched := false
	_, _, err := RunLoop(ctx, provider, request, 2, func(context.Context, core.ToolCall) (core.ToolResult, error) {
		dispatched = true
		return core.ToolResult{Outcome: core.ToolOutcomeOK}, nil
	})
	if !errors.Is(err, context.Canceled) || dispatched {
		t.Fatalf("dispatch=%v error=%v, want cancellation before dispatch", dispatched, err)
	}
}

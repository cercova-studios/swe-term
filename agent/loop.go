package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"slices"

	"github.com/cercova-studios/swe-term/core"
)

// RunLoop drives a bounded session. dispatch owns authorization, confinement,
// and journaling. The loop supplies the model request and waits for its result.
func RunLoop(ctx context.Context, provider core.Provider, request core.StreamRequest, maxTurns int, dispatch func(context.Context, core.ToolCall) (core.ToolResult, error)) (core.Response, core.UsageTotals, error) {
	return runLoop(ctx, provider, request, maxTurns, dispatch, nil)
}

// Agent runs a bounded loop per prompt. The inner provider owns per-call telemetry.
type Agent struct {
	core.Provider
	Tools    []core.ToolDefinition
	MaxTurns int
	Dispatch func(context.Context, core.ToolCall) (core.ToolResult, error)
	// BeginPrompt returns a synchronous observer for this prompt's events.
	BeginPrompt func(context.Context, core.StreamRequest) func(core.StreamEvent)
}

func (a Agent) Stream(ctx context.Context, request core.StreamRequest) (<-chan core.StreamEvent, error) {
	request.Tools = a.Tools
	var observe func(core.StreamEvent)
	if a.BeginPrompt != nil {
		observe = a.BeginPrompt(ctx, request)
	}
	out := make(chan core.StreamEvent)
	go func() {
		defer close(out)
		emit := func(event core.StreamEvent) {
			if observe != nil {
				observe(event)
			}
			select {
			case out <- event:
			case <-ctx.Done():
			}
		}
		response, _, err := runLoop(ctx, a.Provider, request, a.MaxTurns, a.Dispatch, emit)
		if err != nil {
			emit(core.StreamEvent{Kind: core.EventError, Err: err})
			return
		}
		emit(core.StreamEvent{Kind: core.EventComplete, Usage: response.Usage})
	}()
	return out, nil
}

func runLoop(ctx context.Context, provider core.Provider, request core.StreamRequest, maxTurns int, dispatch func(context.Context, core.ToolCall) (core.ToolResult, error), emit func(core.StreamEvent)) (core.Response, core.UsageTotals, error) {
	var usage core.UsageTotals
	if maxTurns < 1 || dispatch == nil {
		return core.Response{}, usage, fmt.Errorf("agent loop requires a positive turn limit and a dispatcher")
	}
	request.Messages = slices.Clone(request.Messages)
	seen := make(map[string]struct{})
	if err := resumeTool(ctx, &request, seen, dispatch); err != nil {
		return core.Response{}, usage, err
	}
	for range maxTurns {
		if err := ctx.Err(); err != nil {
			return core.Response{}, usage, err
		}
		stream, err := provider.Stream(ctx, request)
		if err != nil {
			return core.Response{}, usage, err
		}
		if stream == nil {
			return core.Response{}, usage, fmt.Errorf("provider returned no stream")
		}
		response, err := core.ObserveResponse(stream, emit)
		if err != nil {
			return core.Response{}, usage, err
		}
		usage.Add(response.Usage)
		if err := ctx.Err(); err != nil {
			return core.Response{}, usage, err
		}
		if response.Call == nil {
			return response, usage, nil
		}
		call := *response.Call
		if err := checkCall(call, request.Tools, seen); err != nil {
			return core.Response{}, usage, err
		}
		if emit != nil {
			emit(core.StreamEvent{Kind: core.EventStep, Usage: response.Usage, Call: &call})
		}
		// Do not start an action when the budget cannot accommodate its reply.
		if usage.Turns == int64(maxTurns) {
			break
		}
		seen[call.ID] = struct{}{}
		reply, err := toolReply(ctx, call, dispatch)
		if err != nil {
			return core.Response{}, usage, err
		}
		request.Messages = append(request.Messages,
			core.Message{Role: core.RoleAssistant, Content: response.Text, Call: response.Call},
			reply,
		)
		if emit != nil {
			emit(core.StreamEvent{Kind: core.EventProgress, Text: string(reply.Result.Outcome)})
		}
	}
	return core.Response{}, usage, fmt.Errorf("agent loop reached its %d-turn limit", maxTurns)
}

// resumeTool resolves a checkpointed call before asking the provider to continue.
func resumeTool(ctx context.Context, request *core.StreamRequest, seen map[string]struct{},
	dispatch func(context.Context, core.ToolCall) (core.ToolResult, error),
) error {
	if len(request.Messages) == 0 {
		return nil
	}
	last := request.Messages[len(request.Messages)-1]
	if last.Role != core.RoleAssistant || last.Call == nil {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := checkCall(*last.Call, request.Tools, seen); err != nil {
		return err
	}
	reply, err := toolReply(ctx, *last.Call, dispatch)
	if err != nil {
		return err
	}
	request.Messages = append(request.Messages, reply)
	seen[last.Call.ID] = struct{}{}
	return nil
}

// toolReply keeps recovery and first delivery on the same result contract.
func toolReply(ctx context.Context, call core.ToolCall, dispatch func(context.Context, core.ToolCall) (core.ToolResult, error)) (core.Message, error) {
	result, err := dispatch(ctx, call)
	if err != nil {
		return core.Message{}, err
	}
	if !result.Valid() {
		return core.Message{}, fmt.Errorf("dispatcher returned an invalid result")
	}
	return core.Message{Role: core.RoleTool, CallID: call.ID, Result: &result}, nil
}

func checkCall(call core.ToolCall, tools []core.ToolDefinition, seen map[string]struct{}) error {
	args := bytes.TrimSpace(call.Args)
	if call.ID == "" || len(args) == 0 || args[0] != '{' || !json.Valid(args) {
		return fmt.Errorf("provider returned an invalid tool call")
	}
	if _, exists := seen[call.ID]; exists {
		return fmt.Errorf("provider repeated a tool call ID")
	}
	if call.Name == "" || !slices.ContainsFunc(tools, func(tool core.ToolDefinition) bool { return tool.Name == call.Name }) {
		return fmt.Errorf("provider requested a tool outside the session catalog")
	}
	return nil
}

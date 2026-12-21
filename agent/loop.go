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
	return (Agent{Provider: provider, MaxTurns: maxTurns, Dispatch: dispatch}).runLoop(ctx, request, nil)
}

// Agent runs a bounded loop per prompt. The inner provider owns per-call telemetry.
type Agent struct {
	core.Provider
	Tools    []core.ToolDefinition
	MaxTurns int
	Dispatch func(context.Context, core.ToolCall) (core.ToolResult, error)
	// Recovery must be the same journal used by Dispatch. Leave nil for
	// sessions without trusted checkpoints, including disposable shells.
	Recovery *ToolJournal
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
		response, _, err := a.runLoop(ctx, request, emit)
		if err != nil {
			emit(core.StreamEvent{Kind: core.EventError, Err: err})
			return
		}
		emit(core.StreamEvent{Kind: core.EventComplete, Usage: response.Usage})
	}()
	return out, nil
}

func (a Agent) runLoop(ctx context.Context, request core.StreamRequest, emit func(core.StreamEvent)) (core.Response, core.UsageTotals, error) {
	var usage core.UsageTotals
	if a.MaxTurns < 1 || a.Dispatch == nil {
		return core.Response{}, usage, fmt.Errorf("agent loop requires a positive turn limit and a dispatcher")
	}
	request.Messages = slices.Clone(request.Messages)
	catalog, err := compileCatalog(request.Tools)
	if err != nil {
		return core.Response{}, usage, err
	}
	calls := callGuard{catalog: catalog, seen: make(map[string]bool)}
	if err := a.resumeTool(ctx, &request, calls, emit); err != nil {
		return core.Response{}, usage, err
	}
	for range a.MaxTurns {
		if err := ctx.Err(); err != nil {
			return core.Response{}, usage, err
		}
		stream, err := a.Provider.Stream(ctx, request)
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
		call.Args = bytes.Clone(call.Args)
		if err := calls.admit(call); err != nil {
			return core.Response{}, usage, err
		}
		emitRequest(emit, call, response.Usage, false)
		// Do not start an action when the budget cannot accommodate its reply.
		if usage.Turns == int64(a.MaxTurns) {
			break
		}
		reply, err := toolReply(ctx, call, a.Dispatch, emit)
		if err != nil {
			return core.Response{}, usage, err
		}
		request.Messages = append(request.Messages,
			core.Message{Role: core.RoleAssistant, Content: response.Text, Call: response.Call},
			reply,
		)
	}
	return core.Response{}, usage, fmt.Errorf("agent loop reached its %d-turn limit", a.MaxTurns)
}

// Observers must not have a mutable alias to validated arguments.
func emitRequest(emit func(core.StreamEvent), call core.ToolCall, usage core.Usage, recovered bool) {
	if emit != nil {
		call.Args = bytes.Clone(call.Args)
		emit(core.StreamEvent{Kind: core.EventStep, Call: &call, Usage: usage, Recovered: recovered})
	}
}

// resumeTool resolves a checkpointed call before asking the provider to continue.
func (a Agent) resumeTool(ctx context.Context, request *core.StreamRequest, calls callGuard, emit func(core.StreamEvent)) error {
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
	call := *last.Call
	call.Args = bytes.Clone(call.Args)
	if err := calls.admit(call); err != nil {
		return err
	}
	if err := a.Recovery.verifyCheckpoint(call); err != nil {
		return err
	}
	emitRequest(emit, call, core.Usage{}, true)
	reply, err := toolReply(ctx, call, a.Dispatch, emit)
	if err != nil {
		return err
	}
	request.Messages = append(request.Messages, reply)
	return nil
}

// toolReply keeps recovery and first delivery on the same result contract.
func toolReply(ctx context.Context, call core.ToolCall, dispatch func(context.Context, core.ToolCall) (core.ToolResult, error), emit func(core.StreamEvent)) (core.Message, error) {
	result, err := dispatch(ctx, call)
	if err != nil {
		return core.Message{}, err
	}
	if !result.Valid() {
		return core.Message{}, fmt.Errorf("dispatcher returned an invalid result")
	}
	if emit != nil {
		emit(core.StreamEvent{Kind: core.EventProgress, Text: string(result.Outcome)})
	}
	return core.Message{Role: core.RoleTool, CallID: call.ID, Result: &result}, nil
}

type callGuard struct {
	catalog map[string]argumentSchema
	seen    map[string]bool
}

func (g callGuard) admit(call core.ToolCall) error {
	args := bytes.TrimSpace(call.Args)
	if call.ID == "" || len(args) == 0 || args[0] != '{' || !json.Valid(args) {
		return fmt.Errorf("provider returned an invalid tool call")
	}
	if g.seen[call.ID] {
		return fmt.Errorf("provider repeated a tool call ID")
	}
	schema, ok := g.catalog[call.Name]
	if !ok {
		return fmt.Errorf("provider requested a tool outside the session catalog")
	}
	g.seen[call.ID] = true
	return schema.checkArguments(args)
}

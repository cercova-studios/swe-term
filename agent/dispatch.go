package agent

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"

	"github.com/cercova-studios/swe-term/core"
)

// DispatchRequest comes from a trusted adapter. The model supplies the call,
// while the adapter supplies the declaration, tool version and replay policy.
type DispatchRequest struct {
	Call      core.ToolCall
	Version   string
	Declared  core.EffectDeclaration
	RetryRead bool
}

// Dispatch executes one approved call or returns its recovered outcome. The
// caller owns the journal exclusively for the session, including across opens.
// The executor confines and observes effects and returns only sanitized output
// suitable for persistence. Neither callback runs with model-supplied authority.
func Dispatch(
	ctx context.Context, owner *ToolJournal, request DispatchRequest,
	approve func(context.Context, DispatchRequest) error,
	execute func(context.Context, core.Invocation, func(core.ObservedEffect) error) (core.ToolResult, error),
) (core.ToolResult, error) {
	if owner == nil {
		return core.ToolResult{}, fmt.Errorf("tool journal is required")
	}
	owner.mu.Lock()
	defer owner.mu.Unlock()
	journal := owner.journal
	if journal == nil {
		return core.ToolResult{}, fmt.Errorf("tool journal is closed")
	}
	if approve == nil || execute == nil {
		return core.ToolResult{}, fmt.Errorf("approval and execution adapters are required")
	}
	request, intent, err := identifyDispatch(request)
	if err != nil {
		return core.ToolResult{}, err
	}
	state, prior, result, err := loadDispatch(journal, request.Call)
	if err != nil {
		return core.ToolResult{}, err
	}
	if prior.ID != "" && prior.Fingerprint != intent.Fingerprint {
		return core.ToolResult{}, fmt.Errorf("invocation identity changed for an existing call")
	}
	if result != nil {
		return *result, nil
	}
	record := func(event core.ControlEvent) error {
		return appendControl(journal, &state, event)
	}
	if prior.ID != "" {
		if !prior.RetryRead || prior.Attempt > 1 {
			return settleTool(record, request.Call, core.ToolResult{Outcome: core.ToolOutcomeInterrupted})
		}
		intent.Attempt = prior.Attempt + 1
	}
	if err := admitTool(ctx, request, intent, approve, record); err != nil {
		return core.ToolResult{}, err
	}
	return executeTool(ctx, request, execute, record)
}

func identifyDispatch(request DispatchRequest) (DispatchRequest, core.ToolIntent, error) {
	args := bytes.TrimSpace(request.Call.Args)
	if request.Version == "" || request.Call.Name == "" || request.Call.ID == "" ||
		len(args) == 0 || args[0] != '{' || !json.Valid(args) || !request.Declared.Validate() ||
		(request.RetryRead && !request.Declared.CanRetryRead()) {
		return DispatchRequest{}, core.ToolIntent{}, fmt.Errorf("invalid dispatch request")
	}
	request.Call.Args = bytes.Clone(args)
	request.Declared = request.Declared.Clone()
	identity, err := json.Marshal(request)
	if err != nil {
		return DispatchRequest{}, core.ToolIntent{}, err
	}
	return request, core.ToolIntent{
		ID: request.Call.ID, Name: request.Call.Name, Version: request.Version,
		Fingerprint: fmt.Sprintf("%x", sha256.Sum256(identity)), RetryRead: request.RetryRead, Attempt: 1,
	}, nil
}

func admitTool(ctx context.Context, request DispatchRequest, intent core.ToolIntent,
	approve func(context.Context, DispatchRequest) error, record func(core.ControlEvent) error,
) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	approval := request
	approval.Call.Args = bytes.Clone(request.Call.Args)
	approval.Declared = request.Declared.Clone()
	if err := approve(ctx, approval); err != nil {
		return err
	}
	if intent.Attempt == 1 {
		if err := record(core.ControlEvent{Kind: core.ControlApprovalGranted, Action: intent.Fingerprint}); err != nil {
			return err
		}
	}
	return record(core.ControlEvent{Kind: core.ControlToolStarted, Lease: intent.ID, Declared: request.Declared, Tool: &intent})
}

func executeTool(ctx context.Context, request DispatchRequest,
	execute func(context.Context, core.Invocation, func(core.ObservedEffect) error) (core.ToolResult, error), record func(core.ControlEvent) error,
) (core.ToolResult, error) {
	if ctx.Err() != nil {
		return settleTool(record, request.Call, core.ToolResult{Outcome: core.ToolOutcomeCancelled})
	}
	var observationErr error
	var mismatch *core.ToolResult
	var mismatchErr error
	invocation := core.Invocation{ID: request.Call.ID, Args: bytes.Clone(request.Call.Args), Declared: request.Declared.Clone()}
	result, err := execute(ctx, invocation, func(effect core.ObservedEffect) error {
		if observationErr != nil {
			return observationErr
		}
		if !request.Declared.Covers(effect) {
			observationErr = fmt.Errorf("effect outside approved declaration")
			// Record and settle atomically, before returning control to the adapter.
			mismatch = &core.ToolResult{Outcome: core.ToolOutcomeFailed, Output: observationErr.Error()}
			mismatchErr = record(core.ControlEvent{Kind: core.ControlToolMismatch, Lease: invocation.ID, Observed: effect, Result: mismatch})
			return observationErr
		}
		observationErr = record(core.ControlEvent{Kind: core.ControlEffectObserved, Lease: invocation.ID, Observed: effect})
		return observationErr
	})
	if mismatch != nil {
		return *mismatch, mismatchErr
	}
	if observationErr != nil {
		return core.ToolResult{}, observationErr
	}
	if err != nil {
		// Unknown effects require recovery by call ID.
		return core.ToolResult{}, err
	}
	return settleTool(record, request.Call, result)
}

func settleTool(record func(core.ControlEvent) error, call core.ToolCall, result core.ToolResult) (core.ToolResult, error) {
	saved := result
	saved.EffectiveArgs = nil
	rewritten := len(result.EffectiveArgs) > 0 && string(result.EffectiveArgs) != "null"
	if err := record(core.ControlEvent{Kind: core.ControlToolFinished, Lease: call.ID, Result: &saved, Rewritten: rewritten}); err != nil {
		return core.ToolResult{}, err
	}
	if rewritten {
		// Disclose only the arguments that were actually approved.
		result.EffectiveArgs = bytes.Clone(call.Args)
	}
	return result, nil
}

func appendControl(journal core.ControlJournal, state *core.ControlMonitorState, event core.ControlEvent) error {
	event.Sequence = state.LastSequence + 1
	event.SchemaVersion = event.Kind.SchemaVersion()
	next, decision := core.ApplyControlEvent(*state, event)
	if !decision.Accepted {
		return fmt.Errorf("dispatch control rejected: %s", decision.RuleID)
	}
	if _, err := journal.Append(event); err != nil {
		return err
	}
	*state = next
	return nil
}

func loadDispatch(journal core.ControlJournal, call core.ToolCall) (core.ControlMonitorState, core.ToolIntent, *core.ToolResult, error) {
	var state core.ControlMonitorState
	var prior core.ToolIntent
	var result *core.ToolResult
	err := journal.Replay(func(event core.ControlEvent) error {
		next, decision := core.ApplyControlEvent(state, event)
		if !decision.Accepted {
			return fmt.Errorf("invalid journal event %d: %s", event.Sequence, decision.RuleID)
		}
		switch {
		case event.Kind == core.ControlToolStarted && event.Tool.ID == call.ID:
			if result != nil {
				return fmt.Errorf("journal restarted a settled invocation")
			}
			prior = *event.Tool
			_, expected, err := identifyDispatch(DispatchRequest{Call: call, Version: prior.Version, Declared: event.Declared, RetryRead: prior.RetryRead})
			if err != nil || expected.Fingerprint != prior.Fingerprint {
				return fmt.Errorf("call does not match the journaled intent")
			}
		case (event.Kind == core.ControlToolFinished || event.Kind == core.ControlToolMismatch) && event.Lease == call.ID:
			saved := *next.LastEvent.Result
			if event.Rewritten {
				saved.EffectiveArgs = bytes.Clone(call.Args)
			}
			result = &saved
		}
		state = next
		return nil
	})
	// Both checkpoint verification and cached results must respect the
	// active call, even when the requested ID has a valid historical result.
	if err == nil && state.PendingTool.ID != "" && state.PendingTool != prior {
		return state, prior, nil, fmt.Errorf("a different tool call is awaiting recovery")
	}
	return state, prior, result, err
}

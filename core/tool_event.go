package core

import (
	"encoding/json"
	"reflect"
	"slices"
)

// ToolIntent identifies the approved invocation without storing its raw arguments.
type ToolIntent struct {
	ID, Name, Version string
	Fingerprint       string
	RetryRead         bool
	Attempt           int
}

// SchemaVersion returns the journal schema for this event kind.
func (kind ControlEventKind) SchemaVersion() int {
	if kind == ControlToolStarted || kind == ControlToolFinished || kind == ControlToolMismatch {
		return dispatchSchemaVersion
	}
	return controlMonitorSchemaVersion
}

func validControlSchema(event ControlEvent) bool {
	if event.SchemaVersion != event.Kind.SchemaVersion() || (event.Rewritten && event.Kind != ControlToolFinished) {
		return false
	}
	switch event.Kind {
	case ControlToolStarted:
		return event.Tool != nil && event.Result == nil
	case ControlToolFinished, ControlToolMismatch:
		return event.Tool == nil && event.Result != nil
	default:
		return event.Tool == nil && event.Result == nil
	}
}

func conflictsWithPendingTool(kind ControlEventKind) bool {
	switch kind {
	case ControlEffectsDeclared, ControlLifecycleClaimed, ControlLeaseReleased, ControlCancelled:
		return true
	default:
		return false
	}
}

func startTool(state *ControlMonitorState, event ControlEvent) ControlDecision {
	tool := *event.Tool
	if !validToolIntent(state.Cancelled, event, tool) {
		return RejectedControlDecision(ControlEventInvalid)
	}
	if state.ActiveLease != "" {
		return retryTool(state, event, tool)
	}
	if tool.Attempt != 1 || state.ApprovedAction != tool.Fingerprint {
		return RejectedControlDecision(ControlApprovalRequired)
	}
	state.ActiveLease = event.Lease
	state.ApprovedAction = ""
	state.Declared = event.Declared.Clone()
	state.PendingTool = tool
	if event.Declared.HasMutation() || len(event.Declared.Network) != 0 {
		state.CurrentReceipt = VerificationReceipt{}
	}
	return AcceptedControlDecision()
}

func validToolIntent(cancelled bool, event ControlEvent, tool ToolIntent) bool {
	return !cancelled && tool.ID != "" && tool.Name != "" && tool.Version != "" &&
		tool.Fingerprint != "" && event.Lease == tool.ID && event.Declared.Validate() &&
		(!tool.RetryRead || event.Declared.CanRetryRead())
}

func retryTool(state *ControlMonitorState, event ControlEvent, tool ToolIntent) ControlDecision {
	prior := state.PendingTool
	retry := prior
	retry.Attempt++
	if state.ActiveLease != event.Lease || !prior.RetryRead ||
		prior.Attempt != 1 || retry != tool || !state.Declared.Equal(event.Declared) {
		return RejectedControlDecision(ControlLeaseConflict)
	}
	state.PendingTool = tool
	return AcceptedControlDecision()
}

func finishTool(state *ControlMonitorState, event ControlEvent) ControlDecision {
	if state.PendingTool.ID == "" || event.Lease != state.PendingTool.ID ||
		!persistableToolResult(*event.Result) {
		return RejectedControlDecision(ControlEventInvalid)
	}
	if event.Kind == ControlToolMismatch {
		if event.Result.Outcome != ToolOutcomeFailed || !event.Observed.Valid() || state.Declared.Covers(event.Observed) {
			return RejectedControlDecision(ControlEventInvalid)
		}
		state.CurrentReceipt = VerificationReceipt{}
	}
	state.ActiveLease = ""
	state.Declared = EffectDeclaration{}
	state.PendingTool = ToolIntent{}
	return AcceptedControlDecision()
}

func persistableToolResult(result ToolResult) bool {
	if !result.Valid() || (len(result.EffectiveArgs) != 0 && string(result.EffectiveArgs) != "null") {
		return false
	}
	encoded, err := json.Marshal(result)
	return err == nil && len(encoded) <= 64*1024
}

// CanRetryRead checks the effects required for a replayable read.
func (effects EffectDeclaration) CanRetryRead() bool {
	return len(effects.Reads) > 0 && !effects.HasMutation() && len(effects.Network) == 0 &&
		len(effects.Secrets) == 0 && effects.Observation == ObservationObserved
}

func toolEventsEqual(left, right ControlEvent) bool {
	if !reflect.DeepEqual(left.Tool, right.Tool) {
		return false
	}
	if left.Result == nil || right.Result == nil {
		return left.Result == right.Result
	}
	return reflect.DeepEqual(copyToolResult(*left.Result), copyToolResult(*right.Result))
}

func copyToolResult(result ToolResult) ToolResult {
	result.TruncatedFields = slices.Clone(result.TruncatedFields)
	if string(result.EffectiveArgs) == "null" {
		result.EffectiveArgs = nil
	} else {
		result.EffectiveArgs = slices.Clone(result.EffectiveArgs)
	}
	if result.Artifact != nil {
		handle := *result.Artifact
		result.Artifact = &handle
	}
	return result
}

package core

import (
	"context"
	"encoding/json"
	"strconv"
)

type Role string

const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

type Message struct {
	Role    Role
	Content string
	// Call is set on an assistant tool request. CallID and Result identify its reply.
	Call   *ToolCall
	CallID string
	Result *ToolResult
}

// ToolCall is a complete provider request for one tool action.
type ToolCall struct {
	// Continuation is an opaque provider handle for the next tool reply.
	Continuation string
	ID           string
	Name         string
	Args         json.RawMessage
}

// Display escapes terminal control characters while keeping JSON readable.
func (call ToolCall) Display() string {
	return strconv.QuoteToGraphic(call.Name) + " " + strconv.QuoteToGraphic(string(call.Args))
}

// ToolDefinition is the model-facing portion of a tool contract.
type ToolDefinition struct {
	Name        string
	Description string
	Schema      json.RawMessage
}

type StreamRequest struct {
	Messages  []Message
	Model     string
	Reasoning string
	Tools     []ToolDefinition
}

type EventKind string

const (
	EventText     EventKind = "text"
	EventComplete EventKind = "complete"
	EventError    EventKind = "error"
	EventStep     EventKind = "step"
	EventProgress EventKind = "progress"
)

type StreamEvent struct {
	Recovered bool // A replayed step incurs no new provider usage.
	Kind      EventKind
	Text      string
	Err       error
	// Call is set on EventComplete when the provider requests a tool action.
	Call  *ToolCall
	Usage Usage
}

type Model struct {
	ID       string
	Provider string
}

// Provider streams completions. Implementations live in internal/provider/*, not here.
//
// Stream returns a channel that must be drained. Setup failures may return an
// error; failures after the stream starts arrive as EventError. Successful
// streams emit one EventComplete with provider-reported usage before the
// channel closes. The channel is always closed. Providers that do not support
// tools reject requests with a nonempty Tools catalog.
type Provider interface {
	Stream(ctx context.Context, req StreamRequest) (<-chan StreamEvent, error)
	Models(ctx context.Context) ([]Model, error)
}

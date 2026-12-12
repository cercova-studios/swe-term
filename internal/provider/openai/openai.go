package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/cercova-studios/swe-term/core"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/responses"
)

const (
	Name         = "openai"
	DefaultModel = "gpt-5.6-luna"
)

type Provider struct {
	client openai.Client
	model  string
}

// New builds a Provider. Empty model falls back to DefaultModel.
// apiKey is taken from the caller
func New(apiKey, model string) *Provider {
	if model == "" {
		model = DefaultModel
	}
	return &Provider{
		client: openai.NewClient(option.WithAPIKey(apiKey)),
		model:  model,
	}
}

func (p *Provider) Stream(ctx context.Context, req core.StreamRequest) (<-chan core.StreamEvent, error) {
	if len(req.Messages) == 0 {
		return nil, fmt.Errorf("openai: empty StreamRequest.Messages")
	}
	model := req.Model
	if model == "" {
		model = p.model
	}

	params := responses.ResponseNewParams{Model: openai.ChatModel(model)}
	if reasoning, ok := reasoningParam(req.Reasoning); ok {
		params.Reasoning = reasoning
	}
	var options []option.RequestOption
	if len(req.Tools) > 0 {
		options = append(options, option.WithMaxRetries(0))
		if err := configureTools(&params, req); err != nil {
			return nil, err
		}
	} else {
		params.Input.OfString = openai.String(flattenInput(req.Messages))
	}

	ch := make(chan core.StreamEvent, 64)
	go func() {
		defer close(ch)
		stream := p.client.Responses.NewStreaming(ctx, params, options...)
		defer stream.Close()

		send := func(ev core.StreamEvent) bool {
			select {
			case ch <- ev:
				return true
			case <-ctx.Done():
				return false
			}
		}

		for stream.Next() {
			switch v := stream.Current().AsAny().(type) {
			case responses.ResponseTextDeltaEvent:
				if v.Delta == "" {
					continue
				}
				if !send(core.StreamEvent{Kind: core.EventText, Text: v.Delta}) {
					return
				}
			case responses.ResponseRefusalDeltaEvent:
				if v.Delta == "" {
					continue
				}
				if !send(core.StreamEvent{Kind: core.EventText, Text: v.Delta}) {
					return
				}
			case responses.ResponseCompletedEvent:
				call, err := completedCall(v.Response)
				if err != nil {
					send(core.StreamEvent{Kind: core.EventError, Err: err})
					return
				}
				if !send(core.StreamEvent{Kind: core.EventComplete, Call: call, Usage: usageFromResponse(v.Response, model)}) {
					return
				}
			case responses.ResponseIncompleteEvent:
				reason := v.Response.IncompleteDetails.Reason
				if reason == "" {
					reason = "unknown"
				}
				send(core.StreamEvent{Kind: core.EventError, Err: fmt.Errorf("openai: response incomplete (%s)", reason)})
				return
			case responses.ResponseErrorEvent:
				err := fmt.Errorf("openai: %s", v.Message)
				if v.Code != "" {
					err = fmt.Errorf("openai: %s (%s)", v.Message, v.Code)
				}
				send(core.StreamEvent{Kind: core.EventError, Err: err})
				return
			case responses.ResponseFailedEvent:
				send(core.StreamEvent{Kind: core.EventError, Err: fmt.Errorf("openai: response failed")})
				return
			}
		}
		if err := stream.Err(); err != nil {
			send(core.StreamEvent{Kind: core.EventError, Err: err})
		}
	}()
	return ch, nil
}

func configureTools(params *responses.ResponseNewParams, req core.StreamRequest) error {
	params.ParallelToolCalls = openai.Bool(false)
	params.MaxOutputTokens = openai.Int(4096)
	for _, tool := range req.Tools {
		var schema map[string]any
		if err := json.Unmarshal(tool.Schema, &schema); err != nil {
			return err
		}
		def := responses.ToolParamOfFunction(tool.Name, schema, true)
		def.OfFunction.Description = openai.String(tool.Description)
		params.Tools = append(params.Tools, def)
	}
	var items responses.ResponseInputParam
	last := req.Messages[len(req.Messages)-1]
	if last.Role == core.RoleTool {
		if len(req.Messages) < 2 || last.Result == nil {
			return fmt.Errorf("missing tool exchange")
		}
		call := req.Messages[len(req.Messages)-2].Call
		if call == nil || call.ID != last.CallID || call.Continuation == "" {
			return fmt.Errorf("invalid tool continuation")
		}
		params.PreviousResponseID = openai.String(call.Continuation)
		body, err := json.Marshal(last.Result)
		if err != nil {
			return err
		}
		items = append(items, responses.ResponseInputItemParamOfFunctionCallOutput(last.CallID, string(body)))
	} else {
		for _, m := range req.Messages {
			items = append(items, responses.ResponseInputItemParamOfMessage(m.Content, responses.EasyInputMessageRole(m.Role)))
		}
	}
	params.Input = responses.ResponseNewParamsInputUnion{OfInputItemList: items}
	return nil
}

func completedCall(response responses.Response) (*core.ToolCall, error) {
	var call *core.ToolCall
	for _, item := range response.Output {
		if item.Type != "function_call" {
			continue
		}
		if call != nil || response.ID == "" || item.Status != "" && item.Status != "completed" {
			return nil, fmt.Errorf("openai: expected a single complete tool call")
		}
		fn := item.AsFunctionCall()
		call = &core.ToolCall{ID: fn.CallID, Name: fn.Name, Args: json.RawMessage(fn.Arguments), Continuation: response.ID}
	}
	return call, nil
}

func (p *Provider) Models(ctx context.Context) ([]core.Model, error) {
	_ = ctx
	return []core.Model{{ID: p.model, Provider: Name}}, nil
}

func flattenInput(messages []core.Message) string {
	if len(messages) == 1 {
		return messages[0].Content
	}
	var b strings.Builder
	for i, m := range messages {
		if i > 0 {
			b.WriteByte('\n')
		}
		b.WriteString(string(m.Role))
		b.WriteString(": ")
		b.WriteString(m.Content)
	}
	return b.String()
}

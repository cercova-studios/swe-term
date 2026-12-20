package agent

import (
	"bytes"
	"encoding/json"
	"errors"
	"unicode/utf8"

	"github.com/cercova-studios/swe-term/core"
)

// The local catalog uses flat objects of strings and integers. Reject
// unsupported constraints instead of silently accepting a broader call.
type argumentRule struct {
	Type    string `json:"type"`
	Minimum *int64 `json:"minimum"`
}

func (r argumentRule) accepts(v any) bool {
	switch r.Type {
	case "string":
		_, ok := v.(string)
		return ok && r.Minimum == nil
	case "integer":
		n, ok := v.(json.Number)
		if !ok {
			return false
		}
		i, err := n.Int64()
		return err == nil && (r.Minimum == nil || i >= *r.Minimum)
	}
	return false
}

type argumentSchema struct {
	Type       string                  `json:"type"`
	Properties map[string]argumentRule `json:"properties"`
	Required   []string                `json:"required"`
	Additional *bool                   `json:"additionalProperties"`
}

// Pin the model-facing schemas before handing a request to the provider.
func compileCatalog(tools []core.ToolDefinition) (map[string]argumentSchema, error) {
	catalog := make(map[string]argumentSchema, len(tools))
	for _, tool := range tools {
		if _, exists := catalog[tool.Name]; exists || tool.Name == "" {
			return nil, errors.New("invalid or duplicate tool name")
		}
		var spec argumentSchema
		dec := json.NewDecoder(bytes.NewReader(tool.Schema))
		dec.DisallowUnknownFields()
		if !json.Valid(tool.Schema) || dec.Decode(&spec) != nil || spec.Type != "object" || (spec.Additional != nil && *spec.Additional) {
			return nil, errors.New("unsupported tool schema")
		}
		catalog[tool.Name] = spec
	}
	return catalog, nil
}

func (spec argumentSchema) checkArguments(args json.RawMessage) error {
	invalid := errors.New("tool arguments violate the selected schema")
	if !utf8.Valid(args) {
		return invalid
	}
	// The call guard established a single valid JSON object. Decode tokens
	// so a duplicate field cannot overwrite an earlier value before validation.
	d := json.NewDecoder(bytes.NewReader(args))
	d.UseNumber()
	if _, err := d.Token(); err != nil {
		return invalid
	}
	seen := make(map[string]bool)
	for d.More() {
		token, err := d.Token()
		key, ok := token.(string)
		if err != nil || !ok || seen[key] {
			return invalid
		}
		seen[key] = true
		value, err := d.Token()
		if err != nil {
			return invalid
		}
		rule, known := spec.Properties[key]
		if !known || !rule.accepts(value) {
			return invalid
		}
	}
	for _, k := range spec.Required {
		if !seen[k] {
			return invalid
		}
	}
	return nil
}

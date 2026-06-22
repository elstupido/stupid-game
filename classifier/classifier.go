// Package classifier implements cost-efficient AI classification of structured
// data rows using a cheap-model-first escalation ladder.
//
// The core idea: most rows are easy and can be classified by a small, cheap
// model (Haiku). Only the rows where the cheap model is unsure are escalated to
// a larger, more expensive model (Opus). Because the expensive model only sees
// the hard minority of rows, the per-run bill stays dominated by the cheap tier
// while accuracy on the hard rows stays high.
package classifier

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/anthropics/anthropic-sdk-go"
)

// Category is one label the classifier can assign, with a description the model
// uses to decide when it applies.
type Category struct {
	Name        string `json:"name"`
	Description string `json:"description"`
}

// Taxonomy is the full classification scheme: the set of categories plus any
// extra guidance for the model. It is identical for every row, so it lives in
// the (cached) system prompt.
type Taxonomy struct {
	// Instructions is optional extra guidance prepended to the system prompt.
	Instructions string     `json:"instructions"`
	Categories   []Category `json:"categories"`
}

func (t Taxonomy) names() []string {
	out := make([]string, len(t.Categories))
	for i, c := range t.Categories {
		out[i] = c.Name
	}
	return out
}

// Result is the outcome of classifying a single row.
type Result struct {
	Category   string  `json:"category"`
	Confidence float64 `json:"confidence"`
	Reasoning  string  `json:"reasoning"`
	// Model is the model ID that produced the accepted result.
	Model string `json:"model"`
	// Escalated is true when a cheaper tier was tried first and rejected.
	Escalated bool `json:"escalated"`
}

// modelOutput is the strict shape we ask the model to return via the classify tool.
type modelOutput struct {
	Category   string  `json:"category"`
	Confidence float64 `json:"confidence"`
	Reasoning  string  `json:"reasoning"`
}

// Classifier routes rows through an escalation ladder of models.
type Classifier struct {
	client    anthropic.Client
	ladder    []anthropic.Model
	threshold float64
	system    []anthropic.TextBlockParam
	tool      anthropic.ToolUnionParam
	choice    anthropic.ToolChoiceUnionParam

	costs CostTracker
}

// Option configures a Classifier.
type Option func(*Classifier)

// WithLadder sets the escalation ladder, cheapest model first. The final model
// in the ladder is always accepted regardless of confidence (it is the last
// resort). Defaults to Haiku 4.5 -> Opus 4.8.
func WithLadder(models ...anthropic.Model) Option {
	return func(c *Classifier) { c.ladder = models }
}

// WithThreshold sets the confidence threshold below which a non-final tier's
// answer is rejected and the row is escalated. Defaults to 0.80.
func WithThreshold(t float64) Option {
	return func(c *Classifier) { c.threshold = t }
}

// New builds a Classifier for the given taxonomy. It reads the API key from the
// ANTHROPIC_API_KEY environment variable via the default client.
func New(taxonomy Taxonomy, opts ...Option) *Classifier {
	c := &Classifier{
		client:    anthropic.NewClient(),
		ladder:    []anthropic.Model{anthropic.ModelClaudeHaiku4_5, anthropic.ModelClaudeOpus4_8},
		threshold: 0.80,
		costs:     CostTracker{perModel: map[anthropic.Model]Usage{}},
	}
	for _, o := range opts {
		o(c)
	}

	c.system = buildSystem(taxonomy)
	c.tool = buildTool(taxonomy)
	c.choice = anthropic.ToolChoiceUnionParam{
		OfTool: &anthropic.ToolChoiceToolParam{Name: "classify"},
	}
	return c
}

// Classify routes a single row's text through the ladder and returns the first
// result that clears the confidence threshold (or the final tier's result).
func (c *Classifier) Classify(ctx context.Context, rowText string) (Result, error) {
	var last Result
	for i, model := range c.ladder {
		out, usage, err := c.call(ctx, model, rowText)
		if err != nil {
			return Result{}, fmt.Errorf("model %s: %w", model, err)
		}
		c.costs.add(model, usage)

		last = Result{
			Category:   out.Category,
			Confidence: out.Confidence,
			Reasoning:  out.Reasoning,
			Model:      string(model),
			Escalated:  i > 0,
		}
		isFinalTier := i == len(c.ladder)-1
		if out.Confidence >= c.threshold || isFinalTier {
			return last, nil
		}
	}
	return last, nil
}

// Costs returns the accumulated usage and estimated dollar cost so far.
func (c *Classifier) Costs() CostTracker { return c.costs }

func (c *Classifier) call(ctx context.Context, model anthropic.Model, rowText string) (modelOutput, Usage, error) {
	resp, err := c.client.Messages.New(ctx, anthropic.MessageNewParams{
		Model:      model,
		MaxTokens:  512,
		System:     c.system,
		Tools:      []anthropic.ToolUnionParam{c.tool},
		ToolChoice: c.choice,
		Messages: []anthropic.MessageParam{
			anthropic.NewUserMessage(anthropic.NewTextBlock(rowText)),
		},
	})
	if err != nil {
		return modelOutput{}, Usage{}, err
	}

	usage := Usage{
		InputTokens:         resp.Usage.InputTokens,
		OutputTokens:        resp.Usage.OutputTokens,
		CacheReadTokens:     resp.Usage.CacheReadInputTokens,
		CacheCreationTokens: resp.Usage.CacheCreationInputTokens,
	}

	for _, block := range resp.Content {
		if tu, ok := block.AsAny().(anthropic.ToolUseBlock); ok {
			var out modelOutput
			if err := json.Unmarshal([]byte(tu.JSON.Input.Raw()), &out); err != nil {
				return modelOutput{}, usage, fmt.Errorf("parsing tool input: %w", err)
			}
			return out, usage, nil
		}
	}
	return modelOutput{}, usage, fmt.Errorf("model returned no classify tool call")
}

func buildSystem(t Taxonomy) []anthropic.TextBlockParam {
	var b []byte
	b = append(b, "You are a precise data classifier. Assign each input row to exactly one "...)
	b = append(b, "of the categories below, then call the `classify` tool with your answer.\n\n"...)
	if t.Instructions != "" {
		b = append(b, t.Instructions...)
		b = append(b, "\n\n"...)
	}
	b = append(b, "Categories:\n"...)
	for _, cat := range t.Categories {
		b = append(b, fmt.Sprintf("- %s: %s\n", cat.Name, cat.Description)...)
	}
	b = append(b, "\nSet `confidence` to your true calibrated probability (0.0-1.0) that the "...)
	b = append(b, "category is correct. Be honest: a low score on a genuinely ambiguous row "...)
	b = append(b, "is more useful than false certainty."...)

	// One cache breakpoint on the shared taxonomy prefix. It is byte-identical
	// across every row, so after the first call it is served at ~0.1x input cost.
	return []anthropic.TextBlockParam{{
		Text:         string(b),
		CacheControl: anthropic.NewCacheControlEphemeralParam(),
	}}
}

func buildTool(t Taxonomy) anthropic.ToolUnionParam {
	tool := anthropic.ToolParam{
		Name:        "classify",
		Description: anthropic.String("Record the classification decision for the input row."),
		InputSchema: anthropic.ToolInputSchemaParam{
			Properties: map[string]any{
				"category": map[string]any{
					"type":        "string",
					"enum":        t.names(),
					"description": "The single best-fitting category name.",
				},
				"confidence": map[string]any{
					"type":        "number",
					"description": "Calibrated probability (0.0-1.0) that the category is correct.",
				},
				"reasoning": map[string]any{
					"type":        "string",
					"description": "One short sentence justifying the choice.",
				},
			},
			Required: []string{"category", "confidence", "reasoning"},
		},
	}
	return anthropic.ToolUnionParam{OfTool: &tool}
}

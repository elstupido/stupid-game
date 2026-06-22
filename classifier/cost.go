package classifier

import (
	"fmt"
	"sort"
	"strings"

	"github.com/anthropics/anthropic-sdk-go"
)

// Usage is the token usage from a single API call.
type Usage struct {
	InputTokens         int64
	OutputTokens        int64
	CacheReadTokens     int64
	CacheCreationTokens int64
}

// price holds per-million-token rates in USD.
type price struct {
	input  float64
	output float64
}

// prices is the published rate card. Update alongside model releases.
// Cache reads are billed at ~0.1x input; cache writes at ~1.25x input.
var prices = map[anthropic.Model]price{
	anthropic.ModelClaudeHaiku4_5:  {input: 1.00, output: 5.00},
	anthropic.ModelClaudeSonnet4_6: {input: 3.00, output: 15.00},
	anthropic.ModelClaudeOpus4_8:   {input: 5.00, output: 25.00},
	anthropic.ModelClaudeOpus4_7:   {input: 5.00, output: 25.00},
}

// CostTracker accumulates usage per model and estimates dollar cost.
type CostTracker struct {
	perModel map[anthropic.Model]Usage
	calls    map[anthropic.Model]int
}

func (c *CostTracker) add(model anthropic.Model, u Usage) {
	if c.perModel == nil {
		c.perModel = map[anthropic.Model]Usage{}
	}
	if c.calls == nil {
		c.calls = map[anthropic.Model]int{}
	}
	cur := c.perModel[model]
	cur.InputTokens += u.InputTokens
	cur.OutputTokens += u.OutputTokens
	cur.CacheReadTokens += u.CacheReadTokens
	cur.CacheCreationTokens += u.CacheCreationTokens
	c.perModel[model] = cur
	c.calls[model]++
}

// modelCost returns the estimated USD cost for one model's accumulated usage.
func modelCost(model anthropic.Model, u Usage) float64 {
	p, ok := prices[model]
	if !ok {
		return 0
	}
	const perM = 1_000_000.0
	cost := float64(u.InputTokens) * p.input / perM
	cost += float64(u.OutputTokens) * p.output / perM
	cost += float64(u.CacheReadTokens) * (p.input * 0.10) / perM
	cost += float64(u.CacheCreationTokens) * (p.input * 1.25) / perM
	return cost
}

// Total returns the estimated USD cost across all models.
func (c CostTracker) Total() float64 {
	var total float64
	for m, u := range c.perModel {
		total += modelCost(m, u)
	}
	return total
}

// Summary renders a human-readable cost breakdown.
func (c CostTracker) Summary() string {
	models := make([]anthropic.Model, 0, len(c.perModel))
	for m := range c.perModel {
		models = append(models, m)
	}
	sort.Slice(models, func(i, j int) bool { return modelCost(models[i], c.perModel[models[i]]) > modelCost(models[j], c.perModel[models[j]]) })

	var b strings.Builder
	b.WriteString("Cost breakdown\n")
	b.WriteString("──────────────\n")
	for _, m := range models {
		u := c.perModel[m]
		fmt.Fprintf(&b, "%-22s  %5d calls  in=%-8d out=%-7d cache_read=%-8d  $%.4f\n",
			m, c.calls[m], u.InputTokens, u.OutputTokens, u.CacheReadTokens, modelCost(m, u))
	}
	fmt.Fprintf(&b, "──────────────\nTotal estimated: $%.4f\n", c.Total())
	return b.String()
}

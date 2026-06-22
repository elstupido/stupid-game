// Command stupid-game classifies structured CSV rows with a cheap-model-first
// AI escalation ladder, writing an annotated CSV and a cost report.
//
// Usage:
//
//	export ANTHROPIC_API_KEY=sk-ant-...
//	go run . -in data/sample.csv -taxonomy taxonomy.json -out out.csv
//
// Each input row is rendered as "column: value" lines and classified. The cheap
// model (Haiku) handles confident rows; only low-confidence rows escalate to
// Opus. Output columns added: ai_category, ai_confidence, ai_model, ai_reasoning.
package main

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"strconv"
	"strings"

	"github.com/elstupido/stupid-game/classifier"
)

func main() {
	var (
		inPath       = flag.String("in", "data/sample.csv", "input CSV path")
		outPath      = flag.String("out", "out.csv", "output CSV path")
		taxonomyPath = flag.String("taxonomy", "taxonomy.json", "taxonomy JSON path")
		threshold    = flag.Float64("threshold", 0.80, "confidence below which a row escalates to the next model")
		cols         = flag.String("cols", "", "comma-separated columns to feed the model (default: all)")
	)
	flag.Parse()

	if os.Getenv("ANTHROPIC_API_KEY") == "" {
		log.Fatal("ANTHROPIC_API_KEY is not set")
	}

	taxonomy, err := loadTaxonomy(*taxonomyPath)
	if err != nil {
		log.Fatalf("loading taxonomy: %v", err)
	}

	header, rows, err := readCSV(*inPath)
	if err != nil {
		log.Fatalf("reading input: %v", err)
	}
	if len(rows) == 0 {
		log.Fatal("input has no data rows")
	}

	selected := selectColumns(header, *cols)
	clf := classifier.New(taxonomy, classifier.WithThreshold(*threshold))

	ctx := context.Background()
	out := make([][]string, 0, len(rows)+1)
	out = append(out, append(append([]string{}, header...), "ai_category", "ai_confidence", "ai_model", "ai_reasoning"))

	var escalated int
	for i, row := range rows {
		text := renderRow(header, row, selected)
		res, err := clf.Classify(ctx, text)
		if err != nil {
			log.Fatalf("classifying row %d: %v", i+1, err)
		}
		if res.Escalated {
			escalated++
		}
		out = append(out, append(append([]string{}, row...),
			res.Category,
			strconv.FormatFloat(res.Confidence, 'f', 2, 64),
			res.Model,
			res.Reasoning,
		))
		fmt.Printf("row %d/%d  ->  %-16s  conf=%.2f  via=%s%s\n",
			i+1, len(rows), res.Category, res.Confidence, res.Model, escalatedTag(res.Escalated))
	}

	if err := writeCSV(*outPath, out); err != nil {
		log.Fatalf("writing output: %v", err)
	}

	fmt.Printf("\nWrote %d classified rows to %s\n", len(rows), *outPath)
	fmt.Printf("Escalated to a higher tier: %d/%d rows (%.0f%%)\n\n",
		escalated, len(rows), 100*float64(escalated)/float64(len(rows)))
	fmt.Print(clf.Costs().Summary())
}

func escalatedTag(b bool) string {
	if b {
		return "  [escalated]"
	}
	return ""
}

func loadTaxonomy(path string) (classifier.Taxonomy, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return classifier.Taxonomy{}, err
	}
	var t classifier.Taxonomy
	if err := json.Unmarshal(data, &t); err != nil {
		return classifier.Taxonomy{}, err
	}
	if len(t.Categories) == 0 {
		return classifier.Taxonomy{}, fmt.Errorf("taxonomy has no categories")
	}
	return t, nil
}

func readCSV(path string) (header []string, rows [][]string, err error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()

	r := csv.NewReader(f)
	records, err := r.ReadAll()
	if err != nil {
		return nil, nil, err
	}
	if len(records) == 0 {
		return nil, nil, fmt.Errorf("empty CSV")
	}
	return records[0], records[1:], nil
}

func writeCSV(path string, rows [][]string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()

	w := csv.NewWriter(f)
	if err := w.WriteAll(rows); err != nil {
		return err
	}
	w.Flush()
	return w.Error()
}

// selectColumns returns the indices of header columns to feed the model. An
// empty spec selects all columns.
func selectColumns(header []string, spec string) []int {
	if strings.TrimSpace(spec) == "" {
		idx := make([]int, len(header))
		for i := range header {
			idx[i] = i
		}
		return idx
	}
	want := map[string]bool{}
	for _, name := range strings.Split(spec, ",") {
		want[strings.TrimSpace(name)] = true
	}
	var idx []int
	for i, name := range header {
		if want[name] {
			idx = append(idx, i)
		}
	}
	return idx
}

// renderRow formats the selected columns of a row as "column: value" lines.
func renderRow(header, row []string, selected []int) string {
	var b strings.Builder
	for _, i := range selected {
		if i >= len(row) {
			continue
		}
		fmt.Fprintf(&b, "%s: %s\n", header[i], row[i])
	}
	return strings.TrimRight(b.String(), "\n")
}

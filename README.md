# stupid-game — cost-efficient AI data classification

Classifies structured CSV rows into a taxonomy using Claude, with a
**cheap-model-first escalation ladder** so the bill stays small: the cheap model
(Haiku 4.5) handles the confident majority of rows, and only low-confidence rows
escalate to the expensive model (Opus 4.8). Every run prints an estimated cost
breakdown so spend is measurable, not hoped-for.

## How the cost control works

For each row:

1. Classify with the **cheapest** model in the ladder. The model returns a
   category **and a calibrated confidence**.
2. If `confidence >= threshold` (default `0.80`), accept it — done. Most rows
   stop here, billed at the cheap rate.
3. Otherwise **escalate** to the next model up and try again. The final tier in
   the ladder is always accepted (last resort).

Because Opus only ever sees the hard, ambiguous minority, the run is dominated
by Haiku-priced calls. Concretely, Haiku 4.5 is **$1/$5** per 1M tokens vs Opus
4.8 at **$5/$25** — a 5× swing — so keeping Opus to, say, 15% of rows is roughly
a 4× cost reduction versus sending everything to Opus, with comparable accuracy
on the rows that matter.

Two more savings are baked in:

- **Prompt caching** on the shared taxonomy/system prompt — it's byte-identical
  across every row, so after the first call it's served at ~0.1× input cost.
- **Strict structured output** via a forced `classify` tool — no fragile
  free-text parsing, and `max_tokens` is capped at 512 so output tokens stay
  cheap.

## Usage

```sh
export ANTHROPIC_API_KEY=sk-ant-...
go run . -in data/sample.csv -taxonomy taxonomy.json -out out.csv
```

Flags:

| Flag         | Default          | Meaning                                                  |
| ------------ | ---------------- | -------------------------------------------------------- |
| `-in`        | `data/sample.csv`| Input CSV (first row is the header).                     |
| `-out`       | `out.csv`        | Output CSV (original columns + 4 `ai_*` columns).        |
| `-taxonomy`  | `taxonomy.json`  | Category scheme — see `taxonomy.json`.                   |
| `-threshold` | `0.80`           | Confidence below which a row escalates to the next tier. |
| `-cols`      | all columns      | Comma-separated subset of columns to feed the model.     |

Output adds `ai_category`, `ai_confidence`, `ai_model`, `ai_reasoning`. Tune
`-threshold` to trade cost against accuracy: higher → more escalations, higher
bill, fewer cheap-tier mistakes.

## Defining a taxonomy

`taxonomy.json` lists categories (name + description) and optional global
`instructions`. Descriptions are what the model reasons over, so make them
discriminating — especially for categories that are easy to confuse.

## Customizing the ladder

The escalation ladder and threshold are set in code via options:

```go
clf := classifier.New(taxonomy,
    classifier.WithLadder(anthropic.ModelClaudeHaiku4_5, anthropic.ModelClaudeSonnet4_6, anthropic.ModelClaudeOpus4_8),
    classifier.WithThreshold(0.85),
)
```

Models are tried cheapest-first; add or remove tiers freely.

## Layout

| Path                      | Purpose                                            |
| ------------------------- | -------------------------------------------------- |
| `main.go`                 | CLI: CSV in/out, renders rows, prints cost report. |
| `classifier/classifier.go`| Escalation ladder, prompt + tool construction.     |
| `classifier/cost.go`      | Token accounting and USD cost estimation.          |
| `taxonomy.json`           | Example taxonomy (expense categorization).         |
| `data/sample.csv`         | Example input rows.                                |

## Notes on scaling to real batch volume

Data arrives as **batch jobs**, so the natural next step for large backfills is
to route non-urgent volume through the [Message Batches API](https://platform.claude.com/docs/en/build-with-claude/batch-processing)
for an additional **50% off** — submit the cheap-tier pass as a batch, then
escalate only the low-confidence rows. The current implementation classifies
rows sequentially via the live Messages API, which is the right shape for
moderate volume and for the escalation logic; the batch path is a documented
extension, not yet wired in.

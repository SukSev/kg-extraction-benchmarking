# Chapter 5 — canonical prediction directories

Snapshot of the nine result directories that underlie Chapter 5 of the
thesis. Each subdirectory is an exact copy of `results/<timestamp>/` at
the time the chapter's analyses were finalised. The original directories
under `results/` are unchanged.

Inputs to every cell: `data/docred_10_subsample.jsonl` (10 documents,
DocRED revised clean), schema files under `schema/`, and the
configuration recorded in each cell's `config.yaml`. Reasoning mode is
held fixed at `none` except for Gemini 3.1 Pro Preview, where the
OpenRouter endpoint mandates `low`.

## Four-model benchmark (§5.3–§5.7)

Configuration: two-step extraction + constrained decoding for three of
four models; Gemini ran two-step + unconstrained (provider does not
expose strict JSON-schema mode for this model).

| Directory          | Model                     | reasoning | constrained | two-step |
|--------------------|---------------------------|-----------|-------------|----------|
| `20260506-213614/` | Gemini 3.1 Pro Preview    | low       | no          | yes      |
| `20260505-224958/` | GPT-5.5                   | none      | yes         | yes      |
| `20260506-160057/` | Claude Opus 4.7           | none      | yes         | yes      |
| `20260505-225718/` | Qwen 3.5 9B               | none      | yes         | yes      |

## Configuration ablation (§5.2)

2×2 design on Claude Opus 4.7 and Qwen 3.5 9B. Seven supported cells;
the Claude single-step + constrained cell is unsupported on the
OpenRouter Bedrock endpoint (provider rejects the schema body).

| Directory          | Model           | two-step | constrained | Notes                       |
|--------------------|-----------------|----------|-------------|-----------------------------|
| `20260506-160057/` | Claude Opus 4.7 | yes      | yes         | shared with main benchmark  |
| `20260506-155309/` | Claude Opus 4.7 | yes      | no          |                             |
| `20260506-144813/` | Claude Opus 4.7 | no       | no          |                             |
| `20260505-225718/` | Qwen 3.5 9B     | yes      | yes         | shared with main benchmark  |
| `20260506-220827/` | Qwen 3.5 9B     | no       | yes         |                             |
| `20260506-155030/` | Qwen 3.5 9B     | yes      | no          |                             |
| `20260506-150734/` | Qwen 3.5 9B     | no       | no          |                             |

## What was excluded

The original `results/20260505-224958/` contained a stray Claude
prediction file (`stray_claude_iter1.jsonl`) left over from an earlier
run that wrote into the GPT-5.5 directory by mistake; it is excluded
here. The 0-document failed/aborted runs from May 6 are also excluded,
as they carry no data.

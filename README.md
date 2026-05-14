# Knowledge Graph Extraction Pipeline

A system for extracting structured knowledge graphs from text using LLMs with guaranteed schema compliance via Outlines and Pydantic.

## Features

-  **Type-Safe Extraction**: Pydantic models ensure valid JSON output
-  **Schema-Driven**: Configurable entity and relation ontologies
-  **Constrained Generation**: Optional Enum-constraining of relation predicates during generation. The LLM can only output predicates defined in the schema, eliminating out-of-schema relations at decode time (not just post-hoc)
-  **Two-Step Process**: Entities → Relations for better accuracy
-  **Cache**: Persists extraction results for later evaluation and avoids redundant API calls
-  **Relation Discovery**: Proposes new relations not in schema (when `constrain_relations` is disabled)
-  **Validation**: Automatic validation against schemas
-  **Logging**: Comprehensive logging for debugging
-  **Multiple Models**: Compare different models side-by-side
-  **Resumable**: Continue from cache if interrupted

## Installation

```bash
# Clone repository
git clone https://github.com/SukSev/kg-extraction-benchmarking
cd kg-extraction-benchmarking

# Install dependencies
pip install -r requirements.txt

# Set API key
export OPENROUTER_API_KEY="your-key-here"
```

## Quick Start

1. **Prepare your data (DocRED JSONL format)**:
```json
# data/docred_10_subsample.jsonl
{"id": "Zhuge_Shang", "text": "...", "entities": [...], "gold_triples": [...]}
{"id": "Paul_Kocher", "text": "...", "entities": [...], "gold_triples": [...]}
...
```

Each line is a document with:
- **id**: unique document identifier
- **text**: raw document text used for extraction
- **entities**: gold entities (used as reference for evaluation)
- **gold_triples**: gold knowledge graph triples

2. **Configure extraction** (see `config.yaml`):
```yaml
defaults:
  model: "qwen/qwen3.5-9b"
  temperature: 0.0
  truncate_chars: 1000000
  constrain_relations: false  # Set to true to Enum-constrain predicates during generation
  cache_path: "cache/kg_cache.json"
  results_dir: "results"

dataset:
  path: "data/docred_10_subsample.jsonl"
  id_col: "id"
  text_col: "text"
  limit: 10
```

3. **Run extraction**:
```bash
python main.py
```

4. **Check results**:
```bash
ls results/YYYYMMDD-HHMMSS/
# config.yaml          # Run configuration
# summary.json         # Statistics
# results_*.jsonl      # Extracted knowledge graphs
```

## Configuration

### Entity Schema (`entity_schema.yaml`)

Defines the **DocRED-style entity types** that can be extracted:

```yaml
schema_version: "2.0"

entity_types:
  PER:  "Person"
  ORG:  "Organization"
  LOC:  "Location"
  TIME: "Time expression"
  NUM:  "Number"
  MISC: "Miscellaneous"
```

These short type codes (e.g. `PER`, `ORG`, `LOC`) are used in the DocRED gold entities (`entities[*].type`) and in the model outputs, and are what the evaluator uses when matching entities.

### Relation Schema (`relation_schema.yaml`)

DocRED-style relations are defined using **Wikidata property IDs** with human-readable labels and descriptions:

```yaml
schema_version: "2.0"

relations:
  P27:
    label: country of citizenship
    description: the object is a country that recognizes the subject as its citizen
  P22:
    label: father
    description: male parent of the subject
  P40:
    label: child
    description: subject has object as child
  P69:
    label: educated at
    description: educational institution attended by subject
  P108:
    label: employer
    description: person or organization for which the subject works or worked
  P131:
    label: located in the administrative territorial entity
    description: the item is located on the territory of the following administrative entity
  P150:
    label: contains the administrative territorial entity
    description: direct subdivisions of an administrative territorial entity
  P361:
    label: part of
    description: object of which the subject is a part
  P527:
    label: has part(s)
    description: part of this subject (inverse of "part of")
  # ...many more P* relations used in DocRED (see full file)
```

Each triple in the data uses these `relation_id` codes (e.g. `P27`, `P69`), and the evaluator can use this schema for validation and error analysis.

### Prompts

Prompts use template variables that are auto-filled from schemas:

```yaml
# prompts/02_entity_extraction_v2.yaml
prompt_template: |
  Extract entities from the text.
  
  ALLOWED TYPES:
  {{allowed_types}}
  
  COLLECTIONS:
  {{collection_mappings}}
```

### Schema Enforcement

The pipeline enforces the ontology at two levels:

**Entity types** are always Enum-constrained during generation — the LLM can only produce types defined in `entity_schema.yaml` (e.g., `PER`, `ORG`, `LOC`).

**Relation predicates** can optionally be Enum-constrained during generation by setting `constrain_relations: true` in `config.yaml`. When enabled:
- A Pydantic Enum is dynamically built from all relation labels in `relation_schema.yaml`
- The structured generation (Outlines) restricts the LLM to only output predicates that exist in the schema
- Out-of-schema predicates are impossible at decode time, not just flagged post-hoc
- New relation discovery (`is_new_relation`) is disabled since all predicates must match the schema

When `constrain_relations: false` (default), the LLM can freely generate any predicate string. Predicates are validated post-hoc against the schema and mismatches are flagged in the `_errors` field of each triple. This mode allows discovery of new relations not in the schema.

## Usage Examples

### Basic Extraction

```bash
python main.py --config config.yaml
```

### Multiple Iterations (Test Consistency)

```bash
# Run 3 times, using cache after first run
python main.py --iterations 3

# Run 3 times, fresh each time (test non-determinism)
python main.py --iterations 3 --fresh-each-iteration
```

### Verbose Logging

```bash
python main.py --verbose
```

### Bypass Cache

```bash
python main.py --bypass-cache
```

## DocRED Benchmarking & Evaluation

This repository includes utilities to **evaluate extracted knowledge graphs against DocRED gold labels** and to **compare multiple LLMs**.

### 1. Run extraction for one or more models

Configure the `models` list in `config.yaml`, then run:

```bash
python main.py --config config.yaml --iterations 1
```

This will create timestamped run directories under `results/`, for example:

```text
results/20260506-160057/
  results_anthropic_claude-opus-4.7_iter1.jsonl
results/20260506-213614/
  results_google_gemini-3.1-pro-preview_iter1.jsonl
results/20260505-224958/
  results_openai_gpt-5.5_iter1.jsonl
results/20260505-225718/
  results_qwen_qwen3.5-9b_iter1.jsonl
```

### 2. Evaluate predictions against DocRED gold data

Use `evaluation/kg_evaluator.py` to compute entity/triple precision, recall, F1, and error breakdowns:

```bash
python evaluation/kg_evaluator.py \
  --predictions results/20260506-213614/results_google_gemini-3.1-pro-preview_iter1.jsonl \
                results/20260505-224958/results_openai_gpt-5.5_iter1.jsonl \
                results/20260506-160057/results_anthropic_claude-opus-4.7_iter1.jsonl \
                results/20260505-225718/results_qwen_qwen3.5-9b_iter1.jsonl \
  --gold data/docred_10_subsample.jsonl \
  --output comparison_results.json \
  --manual-review manual_review.txt \
  --detailed-errors
```

Pass `--allow-partial-match` if you want substring entity matches recorded as boundary errors (still not counted as TPs).

This produces `comparison_results.json` with aggregated metrics for each model/run and optional per-document error details.

## Output Format

### Results File (`results_*.jsonl`)

Each line is a JSON object:

```json
{
  "doc_id": "1",
  "doc_index": 0,
  "model": "gpt-4o-mini",
  "iteration": 1,
  "entities": [
    {
      "name": "john smith",
      "type": "PERSONS",
      "collection": "People",
      "description": "Founder of Acme Corp",
      "properties": {},
      "source": [{"start": 0, "end": 10}]
    },
    {
      "name": "acme corp",
      "type": "ORGANIZATIONS",
      "collection": "Organizations"
    }
  ],
  "triples": [
    {
      "subject": "john smith",
      "predicate": "founded",
      "object": "acme corp",
      "is_new_relation": false
    }
  ],
  "new_relations_proposed": [],
  "num_triples": 1,
  "num_entities": 2,
  "cache_status": "miss",
  "timestamp": "2025-01-13T10:30:00"
}
```

### Summary File (`summary.json`)

Run-level statistics:

```json
{
  "run_id": "20250113-103000",
  "total_documents": 100,
  "models": {
    "gpt-4o-mini": {
      "iterations": {
        "1": {
          "documents_processed": 100,
          "total_triples": 250,
          "total_entities": 180,
          "avg_triples_per_doc": 2.5,
          "cache_hits": 20,
          "cache_misses": 80,
          "new_relations_count": 5
        }
      }
    }
  }
}
```


Then increment `schema_version` to invalidate cache.

## Architecture

### Data Flow

```
2-stage extraction:

Input Text
    ↓
[Entity Extraction]
    ↓
Entity List + Types
    ↓
[Relation Extraction]
    ↓
Validated Triples
    ↓
JSON Output

Single step extracts both entities and relations in a single pass.
```

### Component Structure

```
src/
├── models/         # Pydantic models for data
├── schema/         # Schema loading & validation
├── extraction/     # Core extraction logic
├── pipeline/       # Orchestration & I/O
└── utils/          # Helper functions
```
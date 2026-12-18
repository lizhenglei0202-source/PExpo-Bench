# PExpo-Bench

Benchmark software and data for comparing software configurations of large language models
in personal exposure assessment. The same base model is run in five configurations, and each
configuration is tested on a 1,027-item evaluation set with four base models (GPT-5.4,
GPT-5.4-mini, GPT-5.4-nano and DeepSeek-V4).

| Configuration | Reference information | Execution |
|---|---|---|
| A0 | Base prompt | Direct response |
| A1 | Static reference context | Direct response |
| A2 | Static context and five retrieved passages, with evidence-use rules | Direct response |
| A3 | Tool instructions and reference lookups | 17 callable functions, eight rounds |
| A4 | Retrieval and tools, with evidence-use rules | 18 callable functions, ten rounds |

The full prompts are in `code/pexpo_bench/architectures/prompts.py`, and the tool definitions
are in `code/pexpo_bench/architectures/orchestrator.py` and `code/pexpo_bench/tools/`.

## Contents

- `code/pexpo_bench/` holds the configurations, prompts, tools, retrieval, model clients, the
  experiment runner, the open-ended answer judge and the scorer.
- `data/bank/bank_evaluation_set.yaml` holds the 1,027 items with their gold answers, units,
  tolerances and reference passages. `item_family` separates the 927 LLM-guided items from the
  100 programmatic items.
- `data/scored/results_main.csv` holds the per-item scores of the main experiment
  (4 base models × 5 configurations × 1,027 items = 20,540 rows, scores from 0 to 1).
- `figures/` holds the figures of the paper as SVG files.
- `summarize_results.py` recomputes the cell accuracies of Figure 2a from the per-item scores.

## Recompute the cell accuracies

```bash
python3 summarize_results.py
```

This needs Python 3.9 or later and no other packages or API calls.

## Run the configurations

```bash
pip install -r requirements.txt
cp .env.example .env        # add your own OPENAI_API_KEY and DEEPSEEK_API_KEY
export PYTHONPATH=code
python -m pexpo_bench.runners.run_experiment --bank data/bank/bank_evaluation_set.yaml \
    --out data/trajectories/main --models gpt-5.4-mini --archs A0 A1 A3
python -m pexpo_bench.runners.run_open_judge --runs data/trajectories/main \
    --out data/judges/open_ended_judgments.jsonl
python -m pexpo_bench.analysis.build_scored_dataset
```

The last command scores true/false and calculation answers, combines them with the open-ended
judge scores, and writes `analysis_outputs/results_main_recomputed.csv`. Decoding settings,
step budgets and token limits follow the defaults in the code.

A2 and A4 also need a search index of the reference documents. Set `PEXPO_INDEX_DIR` to a folder
that holds `faiss.index` and `chunks.parquet` built from the documents listed in the paper, with
embeddings from all-MiniLM-L6-v2. The corpus and index are not included.

## Licence

MIT, see `LICENSE`.

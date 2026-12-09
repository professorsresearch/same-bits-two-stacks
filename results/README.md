# results/

One folder per run: `results/<stack>-<gpu>/<run_id>/` containing
`env.json`, `results.jsonl`, `raw/` and a `COMPLETE` marker written last.
Runs without `COMPLETE`, and quick/smoke/debug runs, are excluded from the
tables by the report step and listed as excluded. See METHODOLOGY.md §8.

# EM and token F1 on 128 frozen real QA predictions

Python 3.12; install `python -m pip install -r requirements.txt`.
Minimal offline reproduction: `python analyze.py && python verify_metrics.py`.
Outputs: metric_rows.json (128 paired records), metric_results.json, metric_audit.json.
Expected raw exact103, official EM107/128, F1 91.01039661931206, gap7.41664661931206 percentage points.
`python plot_metrics.py` plots only these measured results into ../images/metric_results.png.

Frozen baseline input and helpers are copied byte-for-byte from publicly released baseline commit c26b27fda1a724cf03cd3fe3f209f278e8c08a2e, cycle08/142-qa-baseline. Baseline documentation, execution and source map are preserved as baseline_README.md, baseline_execution.json, baseline_SOURCE_MAP.md. formal.json SHA88c423a8ab6003ea20bb424dc453f1182c7f8ec948e49bbb45a1d8c9bee26a65. protocol143.json froze comparisons before running analyze.py. No exclusion, tuning, semantic annotation or confirmation-pool inference. Historical baseline outputs are not new inference. execution143.json identifies new commands. Same original 128-model predictions, all official references retained; maximum per-reference EM/F1 unchanged. Token counts are whitespace tokens after official normalization, not model WordPieces.

Full inference reproduction and resource fetch commands remain in baseline_README.md. `python run.py fetch`, `python run.py smoke`, `python run.py formal` use verified resources; optional --cache and --data point to hash-checked shared resources. Model approximately140MB, RAM2GB, disk1GB. No hidden author paths needed. run.py register verifies frozen pools; do not modify pools.json/selected.json. No confirmation execution provided.

New analyzer uses official_evaluate.py. verify_metrics.py independently uses list multiset matching and checks every row. audit.py additionally rechecks span logits. No statistical confidence interval: these are descriptive scores on21article groups, not independent128 draws. No semantic correctness inferred from partial overlap. Source and dataset license details: SOURCE_MAP.md, DATA_LICENSE.md, LICENSE-SQuAD-code and LICENSE. No weights, full dataset, cache or credentials bundled.

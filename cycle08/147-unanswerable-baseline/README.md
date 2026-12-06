# Official unanswerable development baseline (147)
Python3.12: `python -m pip install -r requirements.txt`.
Minimal offline run: `python analyze.py` then `python verify.py`.
Expected results.json: answerable128 EM83.59375/F191.0103966193; unanswerable128 nonempty128, EM/F1zero; balanced256 EM41.796875/F145.5051983097. metric_rows.json and independent_audit.json contain detailed checks. No threshold tuning, no new human labels, no confirmation inference.

Real model reproduction:
```
python run.py fetch
python run.py smoke
python run.py formal
python official_evaluate.py formal_eval_input.json formal_predictions.json --out-file official_results.json
python analyze.py
python verify.py
python audit_data.py dev-v2.0.json
```
External cache supported: add `--cache PATH --data PATH/dev-v2.0.json` to run.py; pass dataset explicitly to audit_data.py. Resource fetch validates exact SHA; ~140MB downloads, allow2GB RAM and1GB disk beyond environment. Never register new pools: pools.json inherited unchanged from142, selected.json frozen before147 inference. Source answerable_formal.json inherited from142 fixed public commit c26b27fda1a724cf03cd3fe3f209f278e8c08a2e/cycle08/142-qa-baseline; same baseline in current distribution, no hidden modules.

Protocol147 fixes128 official unanswerable development IDs in original hash order. Existing answerable128 outputs reused. CPUfloat32/eager,batch8,threads4,seed142,first384,question64,span30,forced extraction unchanged. Actual fresh8smoke0.181882833s and128formal4.177345958s tokenization+forward+decode excluding load. Formal process RSS1219198976B; all16 input/output shapes in formal_env.json; OS/Python/framework recorded, complete dependency environment.lock.txt. execution147.json includes original commands (WORKSPACE and RUNTIME are anonymized local root/runtime placeholders), exit codes and timings. Scripts accept portable paths above.

Only published model/data; original complete dataset and weights excluded. Official labels are not freshly human-reviewed. Independent verify.py checks256 metric rows and128 exhaustive span maxima; audit_data.py verifies original label/offset identities. Empty reference list scored as empty string. Raw and normalized nonempty tracked separately. Comparison is descriptive, not paired causal contrast or full benchmark; no CI. Upstream model may have used validation during development. Confirmation sealed until171.

Source map gives immutable upstream files and licenses. Official scorer MIT copied verbatim with LICENSE-SQuAD-code; independent local scripts MIT. Limited answer/prediction excerpts under CC BY-SA4.0, DATA_LICENSE.md attribution retained; model CC BY4.0, no weights included. source_verification.json inherited142 evidence, sources reopened147 date2026-12-06.

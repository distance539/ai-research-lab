# Null score versus best-span margin (148)
Python3.12; install `python -m pip install -r requirements.txt`. Full actual environment in environment148.lock.txt.
Minimal offline entry: `python null_analysis.py` then `python verify_null.py`.
Produces null_rows.json, null_results.json and null_audit.json. Expected n256, AUC null0.92645263671875 / margin0.94378662109375; zero-threshold rejects10answerable/101unanswerable; shift error0.

## Real model execution
```
python run.py fetch
python run.py smoke
python run.py formal
python analyze.py
python verify.py
python audit_data.py dev-v2.0.json
python null_analysis.py
python verify_null.py
```
run.py supports `--cache PATH --data PATH/dev-v2.0.json`; downloads are hash checked, model revision fixed. Allow2GBRAM/1GBdisk, approximately140MB resource download. Full data/model excluded; DATA_LICENSE.md records excerpt attribution. No API key required. All local modules included.

## Actual scope and provenance
148 reuses256 frozen development outputs from142/147; fresh8smoke only. Formal files are inherited, not newly inferred148. run.py formal reproduces147unanswerable128; answerable_formal.json and answerable_selected.json retain142 evidence. To rerun answerable128, use a separate copy and replace selected.json with answerable_selected.json, never alter frozen source records. Pools remain unchanged; no confirmation inference before171. Actual commands, stdout, stderr, exit status and timings in execution148.json; initial missing-torch failure followed by successful restoration. smoke_env.json has measured resource values. Original formal env and execution147.json are historical provenance.

CPUfloat32/eager,batch8,threads4,seed142,first384window,question64,span30. protocol148.json frozen before analysis. Checks input identities; cache includes model,tokenizer,data,decode config,pools,selection,protocol and run.py. Extractive model has no generation prompt; question/context template is implemented in run.py.

## Evidence boundaries
No threshold fitting, no new labels, no training, no semantic review claimed. AUC is descriptive development statistic, no independence or CI claimed. +5 per start/end vector is arithmetic intervention on saved real logits, not new model forward. Null/margin are not calibrated probabilities. Original official evaluation and independent audit retained. SOURCE_MAP.md maps formulas to fixed official commits and distinguishes independent exhaustive first-window decoder from upstream top-n/multiwindow processing. Limited public answer excerpts CC BY-SA4.0, scorer MIT, model CC BY4.0, self-authored scripts MIT. Public records use WORKSPACE/RUNTIME placeholders solely to anonymize execution provenance; executable entry uses explicit portable paths.

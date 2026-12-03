#142 Answerable-only extractive QA baseline

Install Python3.12 and `python -m pip install -r requirements.txt`.
Offline minimal run:
```
python official_evaluate.py formal_eval_input.json formal_predictions.json --out-file official_results.json
python audit.py
```
Expected:128questions,107exact hits,83.59375EM,91.0103966F1. audit_result.json and scores.json are recreated from real archived logits. No toy model. `python plot.py` creates ../images/baseline_results.png.

Full real-model reproduction:
```
python run.py fetch
python run.py register
python run.py smoke
python run.py formal
python official_evaluate.py formal_eval_input.json formal_predictions.json --out-file official_results.json
python audit.py
python audit_data.py dev-v2.0.json
```
Optional `--cache PATH --data PATH` permits hash-verified external resources. ~140MB download,2GB RAM and1GB disk. CPU only. Runtime measured on original host:smoke.273s/formal4.302s (tokenization+forward+decode; model loading/download excluded). Peak formal RSS1028849664bytes. Exact runtime environment in formal_env.json; framework versions pinned. Fresh machines may differ in floating point; compare final metrics and logits with declared1e-5 absolute tolerance, report deviations rather than tuning.

Model/tokenizer revision934656cdda79824eabf503ed56e15c01ddbdbe3f. Config values mirror the explicit constants in run.py; changes require editing both and a new cache key. First384-token window,question64wordpieces,answer1–30tokens,context-only span maximizing start+end,earliest ties. No abstention or training. Seeds142,batch8,4threads,float32/eager.

pools.json registered BEFORE inference, by article hash and normalized-context duplicate components. development7973,selection1865,confirmation2035. selected.json fixes128answerabledevelopment questions. Confirmation is never selected by inference entry; sealed until171. Public dev already used for upstream evaluation; do not call it unseen/contamination-free. This is not the fullSQuAD2benchmark. No new semantic annotation or human review claimed.

No model weights/full paragraphs/credentials/cache bundled. Short predictions and published gold answer strings are included for deterministic offline reproduction, with dataset attribution in DATA_LICENSE.md; datasetCC BY-SA4.0, modelCC BY4.0, official scorerMIT, self-authored codeMIT. See SOURCE_MAP.md. run.py fetch checks every required file hash. Official scorer copied verbatim with its license.

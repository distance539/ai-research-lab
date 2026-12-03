#144 Frozen span-decoding experiment

Python3.12; install `python -m pip install -r requirements.txt`.
Download hash-locked resources with `python run.py fetch` (about140MB, allow2GB RAM/1GB disk).
Minimal analysis:
```
python decode.py --data dev-v2.0.json
python verify_decode.py
```
Produces decode_rows.json, decode_results.json, decode_audit.json. Expected: all-position independent decoding10invalid/78.125EM/84.7603966F1; remaining3policies0invalid/83.59375EM/91.0103966F1. 512independent checks. Invalid intervals return empty strings; no repair and no abstention calibration.

Fresh real-model smoke: `python run.py smoke --cache cache --data dev-v2.0.json`.
Full baseline inference and registration: see baseline_README.md. All required custom modules are included. Never infer confirmation before171. Explicit --cache/--data supports verified external caches. `python audit_data.py dev-v2.0.json` checks original labels and slices. `python plot_decode.py` writes ../images/decode_results.png from saved results.

Frozen128answerabledevelopment predictions were produced in142, not rerun formally today. New144 analysis changes decoding only; protocol144.json registered before analysis, original logits already observed. Fresh8smoke executed0.249102s (tokenization+forward+decode, excluding loading),738230272B peak RSS,8x270 logits. Analysis0.395951s,93929472B process RSS on macOS; not a speed comparison. No training or semantic labels. Padding, question truncation64,firstwindow384,batch8,threads4,seed142,float32/eager fixed. Tolerance1e-5 for cross-platform logits; current smoke is byte-identical142. Source data/model versions and hashes:resources.json; pools.json unchanged.

Candidate counts are not comparable to independent position scans or model FLOPs. Full constrained enumeration differs from upstream top20approximation, null handling and multiwindow logic; no benchmark-equivalence claim. Ordering/length constraints made no additional difference in this subset. Published short gold/prediction excerpts retain dataset attribution and CC BY-SA4.0; no full contexts, weights, credentials or private input included. Self-authored code MIT; official scorer MIT retained; source map details upstream Apache2.0/CC BY4.0. Historical execution/environment records are explicitly inherited from142.

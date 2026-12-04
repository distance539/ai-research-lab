#145 Multiple-reference scoring (128 frozen development questions)

Python3.12. Install `python -m pip install -r requirements.txt`.
Minimal offline reproduction: `python analyze.py` then `python verify_references.py`.
Outputs: reference_rows.json, reference_results.json, reference_audit.json. Expected max EM83.59375/F191.0103966; first EM67.96875/F184.3756245;422 reference pairs and1024 aggregation cells audited.

All necessary custom modules and frozen real128 predictions are bundled. `python run.py fetch` downloads hash-locked public SQuAD2 data and fixed model/tokenizer (~140MB; allow2GB RAM/1GB disk). `python run.py smoke --cache cache --data dev-v2.0.json` executes real8 CPU samples. Explicit external verified cache paths supported. `python audit_data.py dev-v2.0.json` validates labels and exact slices. baseline_README.md documents original128 inference; do not infer confirmation before171.

New experiment only changes reference aggregation. protocol145.json registered before analysis, after original predictions were already observed. No training or new semantic labels. Frozen model/data/config/pools identities retained. Actual8smoke .246449s tokenization+forward+decode excluding load,740818944B peak process RSS,shape8x270; byte identity checked against original142. formal_env.json and environment.lock.txt are inherited142 records; current environment145.lock.txt and smoke_env.json document today. Initial independent-audit dict/string bug and failure retained; retry passed after correct text-field access. No confirmation access.

Source licensing and attribution: SOURCE_MAP.md, DATA_LICENSE.md, LICENSE-SQuAD-code. Only short published answer excerpts and derived predictions/logits included, not full contexts, weights, private inputs or credentials. Self-authored implementation MIT. Official scorer verbatim MIT. Model CC BY4.0; dataset CC BY-SA4.0. No benchmark-equivalence claim.

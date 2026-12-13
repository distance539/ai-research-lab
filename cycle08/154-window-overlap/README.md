# Window overlap cost on frozen 128 SQuAD2 development questions

Python3.12, `python -m pip install -r requirements.txt`.
Minimum offline audit: `python check_overlap.py` (2628 checks).
Full: `python run.py fetch`, `python run.py smoke`, `python overlap.py`, `python check_overlap.py`.
The first three commands accept `--cache PATH --data PATH`; defaults cache/ and dev-v2.0.json. Download approximately140MB; disk1GB, measured peak RSS1.11GB, budget6GB/30min. All input hashes verified. No implicit author paths.

overlap.py runs fixed128 questions × overlaps0/64/128/256 × three ordered repetitions. 130 windows/condition, batch8, CPU float32/eager, threads4, seed142. Only overlap changes. Prepared inputs precede timing; model forward only is timed. One batch warmup excluded. All repeated logits identical. No cross-window answer merging/quality claims, no threshold selection, confirmation sealed until171.

protocol154.json frozen before run. overlap_features.json preserves all input IDs/offsets and identities; overlap_logits.json first pass complete start/end logits; overlap_summary.json contains counts, shapes and three timings. overlap_env.json actual environment/cache key; execution154.json commands/exit codes/stdout/stderr. environment154.lock.txt measured package versions. run.py complete baseline fetch/register/infer; original128 outputs and audit modules retained for independent comparisons. No external own modules required.

Fresh8 smoke0.252084s; formal four groups three passes each completed. Count summaries:130features each; tokens23546/23674/23802/24058; padded35930 each; visible128questions/422references each. Timing medians3.4644/3.7562/3.6942/3.4065 seconds. Descriptive repeated process timings, no inference of speedup. Independent check and original data/metric audit passed. Fixed128 answerable slice, not full benchmark or contamination-free evaluation.

Data derivatives CC BY-SA4.0, model CC BY4.0, official scorer MIT; own code MIT. See SOURCE_MAP.md and DATA_LICENSE.md. Weights/full data/private configs excluded. Historical source-map notes describe prior modules; current package lists above define required modules.

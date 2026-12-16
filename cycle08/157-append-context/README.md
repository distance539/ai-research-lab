# Sensitivity to appended context

Python 3.12.12, macOS arm64, 4 CPU threads, allow 6 GB RAM, 1 GB disk and 30 minutes. Work in a copy, without -O. For minimum saved-log replay, supply official dev-v2.0.json and run python check.py --data PATH (stdlib). Full regeneration with curl:

    python -m pip install -r environment.lock.txt
    python run.py fetch
    python run.py register
    python run.py smoke
    python append.py
    python check.py

Use --cache DIR --data PATH for fetch/smoke/append when reusing resources (DIR contains revision directory), --data PATH for register/check. resources.json pins original downloads. execution.json uses CACHE as a portable alias. Outputs overwritten. config.json applies to 8-item smoke. protocol.json overrides window and metric for paired run. No prompt, seed 142, FP32 eager, batch 8 padded to 384. Same 128 answerable development IDs, 256 original tokens max, next different title up to 96 tokens, no separator between passages. Decode within each passage only, up to 30 tokens, highest start+end then earliest endpoints. No abstention. No confirmation inference or training.

rows.json stores prefixes, offsets, full logits, winners and donor IDs. summary.json and checks.json expect 11 literal changes, 11 restricted changes, zero donor wins, 9 overlapping changes. env.json records forward seconds and process peak RSS. Other hardware may differ. No claim of irrelevance or preserved labels. MIT code, official MIT scorer included, excerpts and tokenized data CC BY-SA 4.0, model CC BY 4.0 excluded. See DATA_LICENSE.md and SOURCE_MAP.md.

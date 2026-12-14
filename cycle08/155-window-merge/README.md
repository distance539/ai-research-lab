# Selecting one span across windows

Python 3.12.16 on macOS arm64. From this directory install with python -m pip install -r requirements.txt. environment155.lock.txt records the actual environment. Use a fresh working copy for regenerating outputs.

Minimum replay with official dev-v2.0.json next to the script (SHA checked):

    python merge.py
    python verify_merge.py

Pass --data PATH to both for an existing file. To obtain data and weights run python run.py fetch first (curl, about 140 MB). Optional full regeneration before replay:

    python run.py smoke
    python overlap.py
    python check_overlap.py

Use --cache DIR --data FILE for smoke/overlap with external resources. Default cache/ and dev-v2.0.json. Allow 1 GB disk, 6 GB RAM and 30 minutes on CPU. Float32 eager, threads 4, seed 142. Rebuilding all four overlap settings replaces the frozen logs. Hardware differences can affect logits. Only overlap 128 is evaluated here.

Frozen upstream experiment at https://github.com/distance539/ai-research-lab/tree/54f3a327ef28950d90cfd4cdc4b9f02964f7514b/cycle08/154-window-overlap . protocol154, overlap_* and execution154 describe that run. Legacy formal and audit records are first-window provenance. No new full inference. execution155.json records fresh smoke (CACHE means the verified resource directory), merge and independent replay. smoke_env.json records shapes, system, RSS and forward time. protocol155.json fixes policies and metric before decoding. checks155.json records hashes, including tokenizer/model manifest, data, decoder and prompt specification.

merged.json contains every local winner and each policy's prediction, summary155.json contains paired gains/losses and official scores. 128 answerable development questions, 130 windows, 23802 nonpadding tokens. Both cross-window methods select later windows twice, with no text changes. All methods 107 exact, F1 91.0104 on a 100 point scale. No rejection, training, semantic edits or confirmation data inference. Independent verify_merge.py uses only standard library and original data, checks 130 local winners, 384 question outputs and 21 summary fields. Do not disable assertions.

MIT own code, MIT upstream evaluation script, CC BY-SA 4.0 data excerpts including merged predictions and features, CC BY 4.0 model (weights excluded). See DATA_LICENSE.md and SOURCE_MAP.md.

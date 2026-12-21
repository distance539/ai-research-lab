# One annotated deletion on 128 SQuAD2 development questions
Python 3.12, CPU, curl, 6 GB RAM budget. From a fresh writable copy in an isolated environment run

    python -m pip install -r requirements.txt
    python -B execute.py cache fetch register smoke formal check

Use a directory containing dev-v2.0.json and the model revision subdirectory instead of cache for offline replay. fetch checks hashes and downloads missing resources. No prompt, no training, no confirmation inference. Registration checks immutable pools and IDs. Smoke runs first eight in both conditions. Formal overwrites formal.json and formal_env.json. Each half follows selected.json. Original annotation offsets apply only to original. Read checks.json for literal matches anywhere in edited passage, prediction changes and 256 maxima. execution.json records commands (DATA_DIR is the cache argument), outputs and exits. Keep a copy before rerunning. Timings and floating point may differ on other platforms. environment.lock.txt records original versions.
 
Primary measure fixed in config.json before inference. Delete answers[0] by Python character interval once, preserve whitespace. Forced extraction, fixed shapes, variable valid token counts. No new labels or answerability inference. See SOURCE_MAP.md and DATA_LICENSE.md. Code MIT.

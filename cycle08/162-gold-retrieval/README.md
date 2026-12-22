# Gold vs lexical top one on 128 SQuAD2 development questions
Python 3.12, CPU, curl, 6 GB RAM budget. From a fresh writable copy in an isolated environment run

    python -m pip install -r requirements.txt
    python -B execute.py cache fetch register smoke formal check

Run from this folder. Replace cache by a directory with dev-v2.0.json and the model revision subfolder for offline use. fetch checks hashes or downloads missing assets. register checks pools and selected IDs. Smoke tests first eight, then formal.json records original followed by retrieved in selected order. Reruns overwrite outputs. No training, prompt or confirmation inference. Versions in environment.lock.txt. Timings and floating point can vary.
 
See config.json for frozen rules. Rank unique development passages with questions, no title, by distinct word overlap, SHA ascending ties. One padded 384 window per arm, forced span. Original offsets in gold_answers refer only to original text. checks.json contains sums (divide EM/F1 by 128), hit/miss followed by original and retrieved EM bits, and number of top ties. EM is reference agreement only. execution.json gives commands (DATA_DIR means cache argument), outputs and exits. See SOURCE_MAP.md and DATA_LICENSE.md. Code MIT.

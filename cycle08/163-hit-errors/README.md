# First matching span on passage hits — 128 SQuAD2 development questions
Python 3.12, CPU, curl, 6 GB RAM budget. From a fresh writable copy in an isolated environment run

    python -m pip install -r requirements.txt
    python -B execute.py cache fetch register smoke formal ranks check

Run from this folder. Replace cache by a directory with dev-v2.0.json and the model revision subfolder for offline use. fetch checks hashes or downloads missing assets. register checks pools and selected IDs. Smoke tests first eight, then formal.json records original followed by retrieved in selected order. Reruns overwrite outputs. No training, prompt or confirmation inference. Versions in environment.lock.txt. Timings and floating point can vary.
 
See config.json for frozen rules. Rank unique development passages with questions, no title, by distinct word overlap, SHA ascending ties. One padded 384 window per arm, forced span. Original offsets in gold_answers refer only to original text. checks.json contains sums (divide EM/F1 by 128), hit/miss followed by original and retrieved EM bits, and number of top ties. EM is reference agreement only. execution.json gives commands (DATA_DIR means cache argument), outputs and exits. See SOURCE_MAP.md and DATA_LICENSE.md. Code MIT.

ranks.py reads original scores only on exact passage hits (identical to retrieved scores), enumerates all legal spans including repeats, and saves ranks.json. first.rank is 1-based normalized EM, gap is best minus matching score. aligned means at least one official character interval is legal. shared tests either same-side endpoint of the winning span against any official interval. checks.json oracle counts are cumulative extra matches among hit EM failures, not achievable gains. check.py independently counts higher ranked spans. Use environment.lock.txt for full tested pins. Do not use Python -O.

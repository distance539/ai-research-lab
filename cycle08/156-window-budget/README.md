# Matched encoder matrix MACs for extractive QA

Python 3.12.16, CPU, tested on Apple Silicon. Allow 6 GB RAM, 1 GB disk and 30 minutes. From a clean copy in this directory, run without -O. curl is needed for fresh downloads.

    python -m pip install -r requirements.txt
    python run.py fetch
    python run.py register
    python run.py smoke
    python budget.py
    python check.py

For minimum replay of saved predictions with only Python and the official dev-v2.0.json use python check.py --data PATH. The file SHA is verified. For external verified resources pass --cache DIR --data PATH to smoke and budget.py. DIR contains the model revision subdirectory. Fetch defaults to cache/ and dev-v2.0.json. register verifies split identity. Use a working copy as regenerated results replace logs. Hardware may affect logits. environment.lock.txt records installed versions.

protocol.json freezes the comparison. config.json is only for the earlier first-window smoke. resources.json records original fetch identities. The present run reused local verified files. No training or confirmation inference. execution.json records smoke, full paired evaluation and independent audit, CACHE denotes the external resource directory. smoke_env.json and env.json contain measured times and process peak RSS. Timings are single sequential runs, model call only for budget.py. rows.json contains IDs, question and context token IDs, original offsets, unpadded input and full padded logits. summary.json and checks.json record scores and independent checks. No hidden imports. Keep all files together.

128 answerable SQuAD2 development questions. Seed 142, CPU eager FP32, 4 threads, batches of 8. One slot of 326 vs two of 160 and 186, identical context prefix. Both short slots always computed, including 59 empty tails excluded from decoding. Per question 7901614080 encoder dense matrix MAC each, excluding QA head and nonmatrix work. Long 106 exact, split 103. Compare raw start+end scores on spans up to 30 within a slot. No abstention. Descriptive findings only.

Own code MIT. Original official scorer retained with MIT notice. Data excerpts and derived token sequences in rows.json under CC BY-SA 4.0, preserve attribution. Model CC BY 4.0 excluded. See DATA_LICENSE.md and SOURCE_MAP.md.

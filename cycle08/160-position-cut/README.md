# Position and right truncation
Python 3.12.12 macOS arm64, CPU 4 threads, budget 6 GB RAM, 1 GB disk and 30 min. Use an expendable copy without -O. Minimal stdlib replay with official SQuAD2 dev file: python check.py --data dev-v2.0.json . Full run (curl installed):

    python -m pip install -r environment.lock.txt
    python run.py fetch
    python run.py register
    python run.py smoke
    python append.py
    python check.py

Use --cache DIR --data PATH for smoke and append with a verified model revision directory under DIR, --data PATH for register/check. CACHE in execution.json is an alias. resources.json pins downloads. config.json controls 8-item smoke. protocol.json selects the formal design. Same 128 development IDs in all conditions, 64 question cap, original first 256 max, extra exactly 96 in AB and BA, then BC with C = first 96 or fewer tokens of A, no prompt or internal separator. Seed 142, CPU eager FP32 batch 8 width 384. No training, abstention or confirmation inference. Distinct token ID intersection includes punctuation and function words. Tie by selected order. Decode spans within segments up to 30 tokens. Repeated donors permitted.
rows.json saves inputs, offsets, scores, logits and predictions. summary.json expects 19 order changes, 41 cut changes including 5 retained, 53 endpoint changes. ab, ba, bc count B wins. checks.json verifies 768 segment maxima. Run python analysis.py for token totals, returns and retained cases [id, AB, BA, BC, old indices, new indices, old minus new before and after, prefix length, A length]. env.json records time and RSS. No semantic labels. See DATA_LICENSE.md and SOURCE_MAP.md.

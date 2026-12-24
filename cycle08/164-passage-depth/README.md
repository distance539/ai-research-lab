# Passage depth on 128 answerable SQuAD 2 development questions

Use an isolated Python 3.12 environment with curl on PATH, CPU, 6 GB available. From this writable folder run

    python -m pip install -r requirements.txt
    python -B execute.py cache fetch register smoke formal ranks check

For the tested pins see environment.lock.txt. Replace cache with a folder containing dev-v2.0.json and the revision subdirectory for offline use. Fetch verifies hashes and downloads missing resources. Registration verifies split and selected IDs. Only development questions and documents enter retrieval or inference. The first eight questions are smoke cases. No training, prompt, tuning or abstention. Reruns overwrite results. Do not disable assertions. Floating point and timing can vary.

config.json defines the protocol. Use full question distinct lexical overlap then ascending passage SHA, no titles. Each passage gets one independently padded first window. formal.json is rank-major in selected.json order, arm is one-based passage rank, retrieval.rank is the original passage rank, overlap describes rank one. gold_answers offsets belong to the original, char_span to the scored passage. ranks.json is question-major then depth, ties keep earlier rank. checks.json stores sums by depth (divide f11/f12/f13 and EM by 128); old/new/miss indicate original passage at rank one, newly included or still absent. Bits are EM at one and at depth. oracle counts any matching per-passage winner; gold_em and gold_wins count matching original predictions and original selections within new hits. tokens excludes question, padding and specials. EM is string agreement only. execution.json records exits, stdout and stderr (DATA_DIR denotes the supplied cache); forward_seconds includes tokenization and decoding. See SOURCE_MAP.md, MIT LICENSE and DATA_LICENSE.md.

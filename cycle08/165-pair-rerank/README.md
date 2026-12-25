# Adjacent pair reranking on 128 answerable SQuAD 2 development questions

Use an isolated Python 3.12 environment with curl on PATH, CPU, 6 GB available. From this writable folder run

    python -m pip install -r requirements.txt
    python -B execute.py cache fetch register smoke formal ranks check

For the tested pins see environment.lock.txt. Replace cache with a folder containing dev-v2.0.json and the revision subdirectory for offline use. Fetch verifies hashes and downloads missing resources. Registration verifies split and selected IDs. Only development questions and documents enter retrieval or inference. The first eight questions are smoke cases. No training, prompt, tuning or abstention. Reruns overwrite results. Do not disable assertions. Floating point and timing can vary.

Protocol in config.json. Full lowercased question and development passage split on non ASCII alphanumerics. Stage one uses distinct unigram intersection, ties ascending raw passage SHA256. Stage two stably sorts the same three by distinct ordered adjacent pair intersection. No label or reader score in selection. Compare first vs reranked first. For audit we actually evaluate all three independently, fixed padded first window per passage. formal.json is rank-major then selected.json order, arm one-based, retrieval.rank is original context rank in corpus, gold offsets refer to original, char_span to current passage.
ranks.json lists pair counts and permutation in original indices (1-based); rank, em and f1 are before/after. checks.json sums have suffix 0/1 before/after; divide EM, F1 and reciprocal rank rr (zero outside three) by 128. tokens counts passage subwords only. hitXY_emUV encodes original paragraph first before/after and exact match before/after. No claims of semantic equivalence. execution.json uses DATA_DIR for cache; forward_seconds includes encoding and decoding. See SOURCE_MAP.md, MIT LICENSE and DATA_LICENSE.md.

"""Deterministic synthetic retrieval fixture (offline, torch-free).

Builds a tiny corpus of topic-clustered docs + queries whose relevant docs share
vocabulary, so retrieval is non-trivial yet fully reproducible. Used by both the
offline `--fixture` experiment run and the end-to-end pytest.
"""

from __future__ import annotations

TOPICS = {
    "cardiology": "heart cardiac artery blood pressure valve myocardial",
    "immunology": "antibody antigen immune lymphocyte vaccine cytokine",
    "geology": "mineral tectonic sediment volcanic erosion basalt",
    "astronomy": "galaxy nebula stellar orbit telescope cosmic redshift",
    "linguistics": "syntax phoneme morpheme grammar semantics corpus",
}


def build_fixture() -> tuple[list[str], list[str], list[str], list[str], dict[str, dict[str, int]]]:
    """Returns (corpus_ids, corpus_texts, query_ids, query_texts, qrels)."""
    corpus_ids, corpus_txt = [], []
    query_ids, query_txt = [], []
    qrels: dict[str, dict[str, int]] = {}

    for ti, (topic, vocab) in enumerate(TOPICS.items()):
        words = vocab.split()
        # 6 docs per topic, each a rotation of the topic vocabulary
        for d in range(6):
            did = f"d{ti}_{d}"
            rot = words[d % len(words):] + words[: d % len(words)]
            corpus_ids.append(did)
            corpus_txt.append(f"{topic} study on " + " ".join(rot))
        # 2 queries per topic, relevant to that topic's docs
        for qn in range(2):
            qid = f"q{ti}_{qn}"
            query_ids.append(qid)
            query_txt.append(f"{topic} {words[qn]} {words[(qn + 2) % len(words)]}")
            qrels[qid] = {f"d{ti}_{d}": 1 for d in range(6)}
    return corpus_ids, corpus_txt, query_ids, query_txt, qrels

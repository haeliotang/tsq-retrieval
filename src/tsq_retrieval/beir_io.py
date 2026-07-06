"""Raw BEIR dataset I/O — stdlib only, no `beir` package (avoids torch deps).

BEIR layout after unzip:
  <root>/corpus.jsonl    {"_id","title","text",...}
  <root>/queries.jsonl   {"_id","text",...}
  <root>/qrels/test.tsv  query-id \t corpus-id \t score   (header row)
"""

from __future__ import annotations

import csv
import json
import os
import urllib.request
import zipfile

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


def download_beir(name: str, data_dir: str) -> str:
    """Download+unzip a BEIR dataset if not cached. Returns dataset root dir."""
    root = os.path.join(data_dir, name)
    if os.path.isfile(os.path.join(root, "corpus.jsonl")):
        return root
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, f"{name}.zip")
    if not os.path.isfile(zip_path):
        url = BEIR_URL.format(name=name)
        urllib.request.urlretrieve(url, zip_path)  # noqa: S310 (trusted BEIR host)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)
    return root


def load_corpus(root: str) -> tuple[list[str], list[str]]:
    """Returns (ids, texts) with title+text concatenated, in file order."""
    ids, texts = [], []
    with open(os.path.join(root, "corpus.jsonl"), encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            ids.append(str(obj["_id"]))
            title = obj.get("title", "") or ""
            text = obj.get("text", "") or ""
            texts.append((title + " " + text).strip())
    return ids, texts


def load_queries(root: str) -> tuple[list[str], list[str]]:
    ids, texts = [], []
    with open(os.path.join(root, "queries.jsonl"), encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            ids.append(str(obj["_id"]))
            texts.append((obj.get("text", "") or "").strip())
    return ids, texts


def load_qrels(root: str, split: str = "test") -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    path = os.path.join(root, "qrels", f"{split}.tsv")
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)  # qid, docid, score
        assert header[0].lower() in ("query-id", "qid"), f"unexpected qrels header {header}"
        for row in reader:
            if len(row) < 3:
                continue
            qid, did, score = str(row[0]), str(row[1]), int(row[2])
            qrels.setdefault(qid, {})[did] = score
    return qrels

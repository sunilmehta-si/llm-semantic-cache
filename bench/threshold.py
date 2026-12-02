"""How often does a threshold serve the wrong answer?

Takes question pairs labelled by people (1 = same meaning, 0 = different meaning), embeds both sides with the
model the cache would use, and for each threshold reports:

  hit rate    share of same-meaning pairs at or above the threshold: paraphrases the cache answers
  false hits  share of different-meaning pairs at or above it: questions the cache answers with someone else's answer
  precision   of all pairs at or above it, the share that really were the same question

usage: python bench/threshold.py --pairs pairs.jsonl --embed-url http://localhost:11434 --model all-minilm \
           --out results/minilm-paws.json
pairs.jsonl: one {"q1": ..., "q2": ..., "label": 0 or 1} per line.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np

THRESHOLDS = [round(0.80 + 0.01 * i, 2) for i in range(20)]


def sweep(sims, labels, thresholds=THRESHOLDS) -> list[dict]:
    sims, labels = np.asarray(sims, dtype=np.float64), np.asarray(labels, dtype=bool)
    pos, neg = int(labels.sum()), int((~labels).sum())
    rows = []
    for t in thresholds:
        above = sims >= t
        tp, fp = int((above & labels).sum()), int((above & ~labels).sum())
        rows.append({"threshold": t, "hit_rate": tp / pos if pos else 0.0, "false_hit_rate": fp / neg if neg else 0.0,
                     "precision": tp / (tp + fp) if tp + fp else 1.0, "hits": tp, "false_hits": fp})
    return rows


def embed_all(client: httpx.Client, model: str, texts: list[str], batch: int = 64) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        r = client.post("/v1/embeddings", json={"model": model, "input": texts[i:i + batch]})
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        out.extend(d["embedding"] for d in data)
    v = np.asarray(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def load_pairs(path: Path, limit: int | None) -> list[dict]:
    pairs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return pairs[:limit] if limit else pairs


def table(rows: list[dict]) -> str:
    lines = ["| threshold | hit rate | false hits | precision |", "|---:|---:|---:|---:|"]
    for r in rows:
        t, hit, false, prec = r["threshold"], r["hit_rate"], r["false_hit_rate"], r["precision"]
        lines.append(f"| {t:.2f} | {hit:.1%} | {false:.1%} | {prec:.1%} |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--embed-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    pairs = load_pairs(a.pairs, a.limit)
    texts = sorted({x for pr in pairs for x in (pr["q1"], pr["q2"])})
    start = time.perf_counter()
    with httpx.Client(base_url=a.embed_url, timeout=120) as c:
        vecs = embed_all(c, a.model, texts)
    index = {t: i for i, t in enumerate(texts)}
    # Rounded before the sweep, so the stored similarities reproduce the stored rows exactly.
    sims = [round(float(vecs[index[pr["q1"]]] @ vecs[index[pr["q2"]]]), 4) for pr in pairs]
    labels = [int(pr["label"]) for pr in pairs]
    rows = sweep(sims, labels)
    result = {"pairs_file": a.pairs.name, "model": a.model, "pairs": len(pairs), "same_meaning": sum(labels),
              "texts_embedded": len(texts), "embed_seconds": round(time.perf_counter() - start, 1), "rows": rows,
              "similarities": sims, "labels": labels}
    print(f"{a.model} on {a.pairs.name}: {len(pairs)} pairs, {sum(labels)} same meaning", file=sys.stderr)
    print(table(rows))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()

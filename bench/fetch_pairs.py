"""Download the labelled pair sets the threshold benchmark uses and write them as pairs.jsonl files.

  qqp   Quora Question Pairs, GLUE validation split: 40,430 real user questions, labelled duplicate or not.
        The closest public stand-in for what a cache sees: people asking the same thing in their own words.
  paws  PAWS labeled_final test split: 8,000 sentence pairs built from the same words, often with a different
        meaning ("flights from New York to Florida" / "flights from Florida to New York"). The hard case.

usage: python bench/fetch_pairs.py OUTDIR      (needs pyarrow; files go to OUTDIR/qqp.jsonl and OUTDIR/paws.jsonl)
"""
import io
import json
import sys
import urllib.request
from pathlib import Path

SETS = {
    "qqp": ("https://huggingface.co/datasets/nyu-mll/glue/resolve/refs%2Fconvert%2Fparquet/qqp/validation/0000.parquet",
            "question1", "question2"),
    "paws": ("https://huggingface.co/datasets/google-research-datasets/paws/resolve/refs%2Fconvert%2Fparquet/"
             "labeled_final/test/0000.parquet", "sentence1", "sentence2"),
}


def main():
    import pyarrow.parquet as pq

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, (url, a, b) in SETS.items():
        with urllib.request.urlopen(url, timeout=120) as r:
            table = pq.read_table(io.BytesIO(r.read())).to_pylist()
        with open(out / f"{name}.jsonl", "w") as f:
            for row in table:
                f.write(json.dumps({"q1": row[a], "q2": row[b], "label": int(row["label"])}) + "\n")
        print(f"{name}: {len(table)} pairs, {sum(r['label'] for r in table)} same meaning -> {out / name}.jsonl")


if __name__ == "__main__":
    main()

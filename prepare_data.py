"""Build offline document features for the frozen MaliciousSkillBench splits."""

import argparse
import csv
import hashlib
import json
import re
import shutil
import string
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import duckdb
import joblib
import numpy as np
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

DATASET = "ProtectSkills/MaliciousSkillBench"
DATASET_REVISION = "d4b42ce5766a6e0359c987cf59c1007cb3795a90"
SPLIT_REVISION = "893afd609be22a2dfac5a2b94bbebb4eeb99515e"
CHECKSUMS = {
    "primary.parquet": "1d6382017f259bde0b699d402318f3c03f16b2e8ed2363a346b77a5465f06a06",
    "random.csv": "a118d93b5083f443f0ce2cc40b0b29e05e3dd6760a6a6a93a7f644486c031bd7",
    "m_structural_disjoint.csv": "8254007b5bd17e0ee8eed8cf0b6ac89eee7a31b1b6dfde6e7098f98f45230afb",
    "source_disjoint.csv": "b39846be5adde9b5a9d79019833b2990a3cc71965f5229e5789c6a1da6a20b43",
}
PARTITIONS = ("train", "validation", "test")
PROTOCOL_SIZES = {
    "random": (6818, 974, 1948, 0),
    "m_structural_disjoint": (6818, 974, 1948, 0),
    "source_disjoint": (7513, 835, 1384, 8),
}
HELD_OUT_SOURCES = {"SRC009", "SRC011", "SRC012"}
MAX_CHARS = 100_000
MAX_FEATURES = 30_000
STAT_COLUMNS = (
    "log_chars", "log_words", "log_lines", "log_headings", "log_code_fence_lines",
    "digit_fraction", "punctuation_fraction", "whitespace_fraction",
)
HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]", re.MULTILINE)
FENCE = re.compile(r"^ {0,3}(?:`{3,}|~{3,})", re.MULTILINE)


@dataclass(frozen=True)
class Skill:
    benchmark_id: str
    label: int
    source_id: str
    source_ids: list[str]
    structural_family_id: str | None
    normalized_hash: str
    text: str
    text_redacted: bool
    used_public_fallback: bool
    text_truncated: bool


def verify_checksum(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != CHECKSUMS[path.name]:
        raise ValueError(f"SHA-256 mismatch for {path.name}: {digest}")


def fetch_inputs(raw_dir, hf_endpoint):
    raw_dir.mkdir(parents=True, exist_ok=True)
    split_root = (
        "https://raw.githubusercontent.com/protectskills/MaliciousSkillBench/"
        f"{SPLIT_REVISION}/metadata/splits"
    )
    with tempfile.TemporaryDirectory(dir=raw_dir, prefix=".download-") as temp:
        for name in CHECKSUMS:
            destination = raw_dir / name
            if destination.exists():
                verify_checksum(destination)
                continue
            url = f"{split_root}/{name}"
            if name == "primary.parquet":
                url = f"{hf_endpoint.rstrip('/')}/datasets/{DATASET}/resolve/{DATASET_REVISION}/{name}"
            temporary = Path(temp) / name
            subprocess.run(
                ["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
                 "--connect-timeout", "15", "--max-time", "600", "--output", temporary, url],
                check=True,
            )
            verify_checksum(temporary)
            temporary.replace(destination)
            print(f"Verified {name}", flush=True)


def load_skills(path):
    # Bound the text supplied to both representations and report each affected row.
    with duckdb.connect(config={"threads": 2}) as connection:
        rows = connection.execute(
            """
            SELECT benchmark_id, CAST(label AS INTEGER), source_id, source_ids,
                   structural_family_id, normalized_hash,
                   LEFT(COALESCE(skill_text, public_skill_text), ?) AS text,
                   text_redacted, skill_text IS NULL,
                   LENGTH(COALESCE(skill_text, public_skill_text)) > ?
            FROM read_parquet(?)
            ORDER BY benchmark_id
            """,
            [MAX_CHARS, MAX_CHARS, str(path)],
        ).fetchall()
    skills = {row[0]: Skill(*row) for row in rows}
    counts = Counter(skill.label for skill in skills.values())
    if len(rows) != len(skills) or counts != {0: 2235, 1: 7505}:
        raise ValueError("Unexpected primary benchmark IDs or label counts")
    if len({skill.normalized_hash for skill in skills.values()}) != len(skills):
        raise ValueError("Primary benchmark contains duplicated normalized hashes")
    if any(not skill.text or not skill.source_ids or skill.source_id not in skill.source_ids
           for skill in skills.values()):
        raise ValueError("Missing text or inconsistent source provenance")
    return skills


def load_protocol(path, skills):
    partitions = {name: [] for name in (*PARTITIONS, "excluded")}
    seen = set()
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["benchmark_id"]
            split = row["split"]
            if key in seen or key not in skills or split not in partitions:
                raise ValueError(f"Unexpected benchmark identity or split in {path.name}")
            skill = skills[key]
            if (int(row["label"]), row["source_id"]) != (skill.label, skill.source_id):
                raise ValueError(f"Split metadata differs from primary data in {path.name}")
            seen.add(key)
            partitions[split].append(skill)
    if seen != skills.keys() or tuple(map(len, partitions.values())) != PROTOCOL_SIZES[path.stem]:
        raise ValueError(f"Incomplete split membership in {path.name}")
    return partitions


def audit_protocol(protocol, partitions):
    sources = {
        split: {source for skill in partitions[split] for source in skill.source_ids}
        for split in PARTITIONS
    }
    families = {
        split: {skill.structural_family_id for skill in partitions[split]
                if skill.label == 1 and skill.structural_family_id}
        for split in PARTITIONS
    }
    if protocol == "source_disjoint":
        if sources["test"] != HELD_OUT_SOURCES or (
            (sources["train"] | sources["validation"]) & sources["test"]
        ):
            raise ValueError("Source-disjoint protocol has unexpected source overlap")
    family_overlap = {
        f"{left}_vs_{right}": len(families[left] & families[right])
        for left, right in combinations(PARTITIONS, 2)
    }
    if protocol == "m_structural_disjoint" and any(family_overlap.values()):
        raise ValueError("Structural-disjoint protocol has malicious family overlap")
    return {
        "source_ids": {split: sorted(ids) for split, ids in sources.items()},
        "malicious_family_overlap": family_overlap,
    }


def document_stats(text):
    counts = np.log1p([
        len(text), len(text.split()), text.count("\n") + 1,
        len(HEADING.findall(text)), len(FENCE.findall(text)),
    ])
    fractions = [
        sum(char.isdigit() for char in text) / len(text),
        sum(char in string.punctuation for char in text) / len(text),
        sum(char.isspace() for char in text) / len(text),
    ]
    return np.concatenate((counts, fractions))


def write_protocol(path, partitions, stats):
    path.mkdir()
    summary = audit_protocol(path.name, partitions)
    training = partitions["train"]
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=MAX_FEATURES,
        sublinear_tf=True, dtype=np.float32,
    )
    training_matrix = vectorizer.fit_transform(skill.text for skill in training)
    scaler = StandardScaler().fit(np.stack([stats[skill.benchmark_id] for skill in training]))
    joblib.dump({"tfidf": vectorizer, "statistics_scaler": scaler, "stat_columns": STAT_COLUMNS},
                path / "transformers.joblib", compress=3)
    summary["splits"] = {}
    for split in PARTITIONS:
        rows = partitions[split]
        folder = path / split
        folder.mkdir()
        tfidf = training_matrix if split == "train" else vectorizer.transform(s.text for s in rows)
        numeric = scaler.transform(np.stack([stats[s.benchmark_id] for s in rows])).astype(np.float32)
        labels = np.fromiter((s.label for s in rows), dtype=np.int8, count=len(rows))
        save_npz(folder / "tfidf.npz", tfidf)
        np.save(folder / "statistics.npy", numeric, allow_pickle=False)
        np.save(folder / "labels.npy", labels, allow_pickle=False)
        with (folder / "rows.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("row_index", "benchmark_id", "label", "source_id", "structural_family_id",
                             "text_redacted", "used_public_fallback", "text_truncated"))
            for index, s in enumerate(rows):
                writer.writerow((index, s.benchmark_id, s.label, s.source_id, s.structural_family_id,
                                 int(s.text_redacted), int(s.used_public_fallback),
                                 int(s.text_truncated)))
        summary["splits"][split] = {
            "rows": len(rows), "malicious": int(labels.sum()), "benign": len(rows) - int(labels.sum()),
            "tfidf_columns": tfidf.shape[1], "tfidf_nonzero": tfidf.nnz,
            "upstream_redacted_rows": sum(s.text_redacted for s in rows),
            "public_fallback_rows": sum(s.used_public_fallback for s in rows),
            "truncated_rows": sum(s.text_truncated for s in rows),
        }
    summary["excluded_rows"] = len(partitions["excluded"])
    return summary


def build(raw_dir, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"Output directory exists. Choose a new --output-dir: {output_dir}")
    for name in CHECKSUMS:
        verify_checksum(raw_dir / name)
    skills = load_skills(raw_dir / "primary.parquet")
    stats = {key: document_stats(skill.text) for key, skill in skills.items()}
    summary = {
        "dataset": DATASET, "dataset_revision": DATASET_REVISION, "split_revision": SPLIT_REVISION,
        "benchmark_rows": len(skills),
        "upstream_redacted_rows": sum(s.text_redacted for s in skills.values()),
        "public_fallback_rows": sum(s.used_public_fallback for s in skills.values()),
        "truncated_rows": sum(s.text_truncated for s in skills.values()),
        "max_document_characters": MAX_CHARS, "statistics_columns": STAT_COLUMNS, "protocols": {},
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".feature-build-", dir=output_dir.parent))
    try:
        for protocol in PROTOCOL_SIZES:
            partitions = load_protocol(raw_dir / f"{protocol}.csv", skills)
            summary["protocols"][protocol] = write_protocol(staging / protocol, partitions, stats)
            print(f"Built {protocol}", flush=True)
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(output_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "build"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/features"))
    parser.add_argument("--hf-endpoint", default="https://huggingface.co", help="HTTPS dataset host for fetch")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_inputs(args.raw_dir, args.hf_endpoint)
    else:
        build(args.raw_dir, args.output_dir)


if __name__ == "__main__":
    main()

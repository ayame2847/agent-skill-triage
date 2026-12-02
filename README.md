# Budget-Constrained Triage of Malicious Agent Skills

A CS5487 course-project repository for studying how well static text features prioritize Agent Skills for review when the review budget is fixed. The planned comparison is between random ranking, logistic regression, and a linear SVM on the same benchmark partitions. This repository currently covers data validation and feature preparation.

## Data

[MaliciousSkillBench](https://protectskills.github.io/MaliciousSkillBench/) contains 9,740 labeled Skill records, including 7,505 malicious and 2,235 benign. The pipeline downloads the frozen primary Parquet and joins it by benchmark ID to the authors’ [split manifests](https://github.com/protectskills/MaliciousSkillBench/blob/893afd609be22a2dfac5a2b94bbebb4eeb99515e/benchmark/protocols.md). Downloads are revision-pinned and checked against SHA-256 before use.

| Official protocol | Train | Validation | Test | Excluded |
| --- | ---: | ---: | ---: | ---: |
| Random | 6,818 | 974 | 1,948 | 0 |
| Malicious structural-family disjoint | 6,818 | 974 | 1,948 | 0 |
| Source disjoint | 7,513 | 835 | 1,384 | 8 |

The source-disjoint test holds out `SRC009`, `SRC011`, and `SRC012`. The test contains 839 malicious and 545 benign samples and shares 30 malicious structural families with training. The random split may share related Skills across partitions. The structural-family split isolates the benchmark’s malicious families. See [the generated audit](data-summary.json) for per-split counts and overlap checks.

The pipeline reads static text as data. It uses the publisher’s sanitized fallback text for five records with withheld originals. A further 537 records carry the upstream redaction flag and provide primary text. The pipeline uses the first 100,000 characters in both feature views, affecting one record. The public repository contains the scripts and aggregate audit. The raw data, row-level outputs, and fitted vocabulary are generated locally and ignored by Git. Consult the [dataset card](https://huggingface.co/datasets/ProtectSkills/MaliciousSkillBench) for attribution and upstream terms before redistributing records.

## Reproduce the feature matrices

Use Python 3.12 and `curl`. Run these commands from the repository root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python prepare_data.py fetch
python prepare_data.py build
```

`fetch` reuses locally cached inputs after verifying their checksums. If the official Hugging Face endpoint is unreachable, `fetch --hf-endpoint https://hf-mirror.com` retrieves the same pinned Parquet and enforces the same hash. Use `build --output-dir artifacts/rebuild` to create a separate build for comparison.

Each protocol has independent preprocessing and stores its own fitted transformers. TF-IDF uses word unigrams and bigrams, a minimum document frequency of 2, and at most 30,000 columns. The numeric view uses eight document statistics covering length, Markdown structure, and character composition. Both TF-IDF and numeric scaling are fit on the training partition and reused to transform validation and test.

```text
artifacts/features/
  summary.json
  source_disjoint/   # random/ and m_structural_disjoint/ have the same layout
    transformers.joblib
    train/           # validation/ and test/ have the same files
      tfidf.npz      # float32 SciPy CSR matrix
      statistics.npy # float32 array, column order in summary.json
      labels.npy     # int8 array, 1 = malicious and 0 = benign
      rows.csv       # zero-based row index and benchmark metadata
```

The following example loads a matrix with its labels.

```python
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

partition = Path("artifacts/features/source_disjoint/train")
X = load_npz(partition / "tfidf.npz")
y = np.load(partition / "labels.npy", allow_pickle=False)
```

For the triage experiment, the primary outcome will be recall among the top 10%, 20%, and 30% ranked for review. Report both the number of labeled positives found and the total number of labeled positives. Interpret the source-disjoint experiment in the context of its three held-out sources and the benchmark’s class mix.

## References

- Wang et al., *MaliciousSkillBench: A Comprehensive Benchmark for Malicious Agent Skill Detection*. [arXiv:2608.19901](https://arxiv.org/abs/2608.19901)
- Liu et al., *“Do Not Mention This to the User”: Detecting and Understanding Malicious Agent Skills in the Wild*. [USENIX Security 2026](https://www.usenix.org/conference/usenixsecurity26/presentation/liu-yi)

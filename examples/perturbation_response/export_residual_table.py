"""Export the residual table every round uses, as one small CSV with a column per quantity.

The rounds never store their training data: each script rebuilds the table from the
processed Norman (2019) cache when it starts (``tabicllab.residual_table``), because the
rows depend on cell-level averages and standard errors and because each round slices
the pairs differently. That keeps every round in step with the cache, but it leaves
nothing to open and look at. This script writes the full table once, so that a person
or another program can see exactly what the learners were given and what they were
asked to predict.

One row is one gene ``g`` in one two-gene combination ``A+B``. For a perturbation ``p``,
``Delta_g(p)`` is the change in mean log1p-CP10K expression of ``g`` between the cells
carrying ``p`` and the control cells. The file holds, per row:

- the pair, its side of ssl-lab's combination split and its number of cells;
- the scored gene ``g`` (one of the pair's 20 most strongly changed genes);
- the seven features the learners see, built from single and control cells only
  (``delta_big``, ``delta_small``, ``se_big``, ``se_small``, ``control_mean``,
  ``control_sd``, ``is_target``);
- the provenance of the label, which no learner sees: which single is A and which is B,
  ``Delta_g(A)``, ``Delta_g(B)``, the additive prediction ``Delta_g(A) + Delta_g(B)`` and
  the measured pair change ``Delta_g(AB)``;
- the label, the residual ``Delta_g(AB) - Delta_g(A) - Delta_g(B)``.

The columns are described in full in ``docs/results/data/README.md``.

Usage
-----
    python examples/perturbation_response/export_residual_table.py

Output: ``examples/perturbation_response/docs/results/data/residual-table-131-pairs.csv``.
Needs the Norman cache linked at ``data/norman2019`` (memory-mapped; about 3 GB peak).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tabicllab.norman import load_norman, pair_genes  # noqa: E402
from tabicllab.residual_table import FEATURES, ResidualData  # noqa: E402

OUT = ROOT / "examples" / "perturbation_response" / "docs" / "results" / "data" / "residual-table-131-pairs.csv"
COLUMNS = ["pair", "split", "pair_cells", "gene", *FEATURES,
           "single_a", "delta_a", "single_b", "delta_b",
           "additive_prediction", "measured_pair_change", "residual"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir", default=str(ROOT / "data" / "norman2019"))
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--top-k", type=int, default=20)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cache = load_norman(args.data_dir)
    data = ResidualData(cache, top_k=args.top_k)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for split in ("train", "val", "test"):
            for name in cache.pairs(split):
                b = data.pair_rows(name)
                a, bb = pair_genes(name)
                da, db = data.delta(a)[b.genes], data.delta(bb)[b.genes]
                for k, gi in enumerate(b.genes):
                    feats = [f"{v:.6f}" for v in b.X[k, :6]] + [str(int(b.X[k, 6]))]
                    w.writerow([name, split, b.n_cells, str(cache.gene_ids[gi]), *feats,
                                a, f"{da[k]:.6f}", bb, f"{db[k]:.6f}",
                                f"{b.additive[k]:.6f}", f"{b.true_delta[k]:.6f}", f"{b.eps[k]:.6f}"])
                    n += 1
    digest = hashlib.md5(out.read_bytes()).hexdigest()
    print(f"wrote {n} rows to {out} (md5 {digest})")


if __name__ == "__main__":
    main()

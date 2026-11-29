# The residual table

*The table every round of [the results ledger](../index.md) gives its learners, exported as one CSV: [`residual-table-131-pairs.csv`](residual-table-131-pairs.csv), 2,592 rows, 376 KB.*

## What one row is

The data are the two-gene combinations of the Norman et al. (2019) Perturb-seq screen. In it, CRISPR activation switched on one gene or two genes in human K562 cells, and the expression of thousands of genes was measured in every cell. For a perturbation $p$ and a measured gene $g$, write $\Delta_g(p)$ for the change in mean expression of $g$, in log1p of counts per 10,000, between the cells carrying $p$ and the unperturbed control cells.

A row is one measured gene $g$ in one combination $A{+}B$. The question a learner answers for that row is how far the combination's effect on $g$ departs from the sum of the two single effects:

$$
\varepsilon_g(AB) = \Delta_g(AB) - \Delta_g(A) - \Delta_g(B).
$$

That departure, the residual, is the label. A model that predicts it well predicts the pair's effect better than adding the singles, the reference no learned model in the sibling project [ssl-lab](https://github.com/pleiadian53/ssl-lab) has beaten. Each pair contributes one row for each of its 20 most strongly changed genes, the genes every score is computed on; a few training pairs have fewer genes that pass the selection criteria.

## The columns

**Which row this is.**

| Column | Meaning |
|---|---|
| `pair` | the combination, written `A+B` |
| `split` | its side of ssl-lab's combination split: `train` (91 pairs), `val` (20) or `test` (20) |
| `pair_cells` | how many cells carry the pair; the pair's measured change is their average |
| `gene` | the measured gene $g$ |

**The seven features a learner sees.** All come from single-perturbation and control cells. None uses the pair's own cells, so a held-out pair's features are available exactly as the additive prediction's inputs are. Nothing in them names a gene.

| Column | Meaning |
|---|---|
| `delta_big` | the larger in magnitude of $\Delta_g(A)$ and $\Delta_g(B)$ |
| `delta_small` | the other one; ordering by magnitude makes the row the same whichever gene of the pair is named first |
| `se_big`, `se_small` | the standard error of each, $\sqrt{s^2_{p,g}/n_p + s^2_{c,g}/n_c}$, where $s^2_{p,g}$ is the variance of $g$ across the $n_p$ cells of single $p$ and $c$ is the control group |
| `control_mean` | the mean of $g$ in control cells |
| `control_sd` | the standard deviation of $g$ across control cells |
| `is_target` | 1 if $g$ is $A$ or $B$ itself, whose expression the activation drives directly; else 0 |

**Where the label comes from.** These columns are not given to any learner. They are here so that every label can be checked by hand.

| Column | Meaning |
|---|---|
| `single_a`, `single_b` | the two genes of the pair, in the order the pair's name gives them |
| `delta_a`, `delta_b` | $\Delta_g(A)$ and $\Delta_g(B)$, each single's change, from that single's cells on the training side of the split |
| `additive_prediction` | $\Delta_g(A) + \Delta_g(B)$ |
| `measured_pair_change` | $\Delta_g(AB)$, from all of the pair's cells |

**The label.**

| Column | Meaning |
|---|---|
| `residual` | `measured_pair_change` minus `additive_prediction`: what a learner predicts |

## Two pairs, read row by row

In CEBPE+RUNX1T1, a test pair with 1,198 cells, activating CEBPE alone raises LST1 by 1.891 and RUNX1T1 alone raises it by 0.011, so adding them predicts 1.902. The pair raises it by 1.151, so the row's residual is −0.751. Genes the singles push up rise less than the sum and genes they push down fall less, so across the pair the combination's effect is damped toward zero: buffering. In AHR+FEV, a training pair with 273 cells, each single lowers MT-ND2 by about 0.22 and the sum predicts −0.446, but the pair lowers it by 1.008, a residual of −0.562: the combination does more than the sum, which is synergy.

## How the rounds use the rows

Every round splits the pairs into a *context* and *held-out* pairs. The context pairs' rows go to the learner with their labels, as examples of how features map to the residual. The held-out pair's rows go with features only, its labels hidden. TabPFN-3.5 reads the context and predicts the held-out residuals in one pass, with no training; ridge and LightGBM are trained and tuned on the context rows first. A predicted residual added to `additive_prediction` gives a predicted pair change, and its distance from `measured_pair_change` over the pair's genes, relative to the size of the measured change, is the size-aware error each round reports. Round 1 used the 91 training pairs as context and the test pairs as held out; round 2 rotated every pair through held-out folds; round 3 held each pair out with every pair sharing a gene removed from its context.

## Checks and provenance

- Built from the processed Norman cache that ssl-lab produces (`de_genes.json` md5 `9844c2c25d2903872e1c0a92c722f105`, `splits.json` md5 `82f1f43952731c64551629701c5dc041`), by the same code every round uses ([`src/tabicllab/residual_table.py`](https://github.com/pleiadian53/tabular-icl-lab/blob/main/src/tabicllab/residual_table.py)).
- Regenerate with [`export_residual_table.py`](../../../export_residual_table.py); the file written on 2026-11-29 has md5 `7811e1ef74a10ed587625ed572a7cc24`.
- Values are rounded to six decimals. Computed from this file alone, the additive prediction's mean size-aware error over the twenty test pairs is 0.289096, ssl-lab's published value.
- The underlying screen is public: Norman et al., "Exploring genetic interaction manifolds constructed from rich single-cell phenotypes", *Science* 365 (2019), GEO accession GSE133344.

# Ensembles: CF-ensemble and an in-context learner on the same prediction table

**Question.** An ensemble's base classifiers leave behind a table of predicted probabilities, one row per instance and one column per classifier, with the labels of some instances known and the rest to be predicted. Two very different methods can read that table. [CF-ensemble](https://github.com/pleiadian53/cf-ensemble) factorizes it with collaborative filtering, the matrix factorization behind recommender systems, and combines the cleaned-up predictions. A tabular in-context learner such as TabPFN takes the labeled instances as context and predicts the rest in one forward pass, with no training on the table. Which reads the table better, and why?

**Why it matters.** Combining base models is one of the most common ways a tabular problem ends: stacking a meta-classifier on the base models' predictions, or greedy ensemble selection, is what practitioners reach for. A pretrained in-context learner used as the meta-classifier is a training-free stacker with calibrated probabilities, and CF-ensemble is a method built for exactly this table. The two differ on the points this lab cares about: whether test instances take part in the computation (CF-ensemble is transductive by design, TabPFN as used here is inductive), whether an instance's representation is fitted or computed, and where the model's assumptions come from (a reconstruction function fitted to one table, so far a low-rank dot product, against a prior learned from many synthetic datasets).

**How the work is split between the two projects.** CF-ensemble is developed in its own repository, which holds the method, its realistic benchmark on two real, highly imbalanced datasets, and the [results ledger](https://github.com/pleiadian53/cf-ensemble/blob/main/examples/real_world/docs/results/index.md) of every round. The first comparison with TabPFN runs there, as an arm of that benchmark, so that both methods see the same tables, splits and label budgets. This folder holds the analysis of how the two methods relate, and is where the comparison will continue once CF-ensemble's strongest version is settled: CF-ensemble will be installed here as a library, pinned to a commit, and compared with TabPFN on tables built by this lab.

## Documents

| Document | What it covers |
|---|---|
| [CF-ensemble and nanoTabPFN: two ways to read a table with masked labels](docs/01-cf-ensemble-and-tabpfn.md) | CF-ensemble's formulation, in its general form with a learned reconstruction function and in the dot-product form implemented so far; the same table as an in-context learner reads it; fitted against computed instance vectors and why the in-context learner has no cold start; the one line that makes the in-context learner transductive; how CF-ensemble's known labels should enter its fit (fold-in, the label-blind rule, the label row, episode training) and the linearity limit every option shares; what has been built and how it will be tested |

The figures are drawn by [`docs/figures/make_figures.py`](docs/figures/make_figures.py).

## Status

Analysis written; the comparison has not run yet. CF-ensemble's confirmed method beats ensemble selection on the raw predictions by small margins (+0.003 and +0.005 PR-AUC on its two datasets), and its label-supervised and inductive variants, with every setting chosen on the labeled set by cross-validation, are built and waiting for a pre-registered round that adds TabPFN on the transposed table. Results will be linked here when that round is scored.

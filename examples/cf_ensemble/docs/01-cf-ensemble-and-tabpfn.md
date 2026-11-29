# CF-ensemble and nanoTabPFN: two ways to read a table with masked labels

[CF-ensemble](https://github.com/pleiadian53/cf-ensemble) is a sibling research project on ensemble learning: it combines the predictions of several base classifiers by first transforming them with collaborative filtering. It turns out to work on the same kind of object as a tabular in-context learner such as TabPFN: a grid of numbers, one row per data point, with the labels of some data points masked and to be predicted. The two methods read that grid in very different ways, and comparing them clarifies what each one buys.

The in-context learner used for the comparison here is the miniature TabPFN that this lab pretrains from scratch in [`notebooks/pfn_pretraining/`](../../../notebooks/pfn_pretraining/README.md), whose model and training loop follow [nanoTabPFN](https://github.com/automl/nanoTabPFN); it is called nanoTabPFN below. It is small enough that every line of it can be read, and the full TabPFN works the same way at a much larger scale.

This note first describes CF-ensemble on its own terms, then shows the same data as nanoTabPFN would see it, and then compares the two. The point where they differ most is whether the test points take part in the computation: CF-ensemble is **transductive**, nanoTabPFN as pretrained here is **inductive**, and one line of nanoTabPFN decides which. Section 7 turns to CF-ensemble's own objective and asks how its known labels should enter the fit, borrowing nanoTabPFN's way of training; section 8 turns the inductive-or-transductive line into an experiment. Experiments on CF-ensemble itself are recorded in its [results ledger](https://github.com/pleiadian53/cf-ensemble/blob/main/examples/real_world/docs/results/index.md).

The figures are drawn by [figures/make_figures.py](figures/make_figures.py), from a made-up prediction matrix of four classifiers and eight instances.

---

## 1. Words used here

| Word | What it means |
|---|---|
| **instance** | one data point, for example one patient |
| **base classifier** | one of the $m$ trained models in an ensemble; each predicts a probability for every instance |
| **labeled instance** | an instance whose true label is known and used for training |
| **test instance** | an instance whose label is masked and must be predicted |
| **inductive** | the method learns a rule that predicts each test instance on its own; the other test instances do not affect its prediction, and a new instance can be scored later |
| **transductive** | the method uses the test instances, without their labels, while it learns, so each prediction can depend on the whole test set; a new instance means running again |
| **cold start** | the problem of predicting for an instance the method has never seen, when the method represents instances by vectors it fitted to the instances it saw |

In nanoTabPFN's terms, a labeled instance is a **context row** and a test instance is a **target row**.

---

## 2. CF-ensemble in brief

### The idea

An ensemble combines the predictions of several base classifiers. Most ensembles combine them directly, for example by averaging or by stacking a meta-classifier on top. CF-ensemble adds a step before the combination: it **transforms** the matrix of predictions with collaborative filtering, the matrix-factorization technique behind recommender systems.

The analogy is direct. In a recommender, users rate items and most ratings are missing; factorization learns a short vector for every user and every item, and a rating is predicted by the dot product of the two vectors. In CF-ensemble, the base classifiers play the users, the instances play the items, and a classifier's predicted probability for an instance plays the rating.

![CF-ensemble's matrix R: four classifiers by eight instances of predicted probabilities, with a label row whose last three entries are masked; R is approximated by X transposed times Y, one vector per classifier and one per instance, with the test instances' vectors fitted too](figures/fig1_cf_matrix.svg)

### The formulation

The data is a matrix $R$ of size $m \times n$: entry $r_{ui}$ is the probability that base classifier $u$ assigns to class 1 for instance $i$. Every base classifier has predicted on every instance, the test instances included, so $R$ is complete. What is missing are the labels of the test instances. Write $\mathcal{L}$ for the set of labeled instances and $\mathcal{U}$ for the test instances.

CF-ensemble learns a vector $x_u$ of length $k$ for each classifier, the columns of a $k \times m$ matrix $X$, and a vector $y_i$ of length $k$ for each instance, the columns of a $k \times n$ matrix $Y$. Here $k$ is a small number chosen in advance, the latent dimension. In its general form, CF-ensemble approximates every entry by a learned function of the two vectors,

$$
\hat{r}_{ui} = f_\phi(x_u, y_i),
$$

where $f_\phi$, with parameters $\phi$, maps a classifier vector and an instance vector to that classifier's predicted probability for that instance. Nothing requires $f_\phi$ to be bilinear: it can be a small neural network that reads both vectors, as in neural collaborative filtering, and so represent interactions between classifiers and instances that no low-rank linear structure captures.

The version implemented and benchmarked so far uses the simplest choice, the dot product $f(x_u, y_i) = x_u^\top y_i$, which makes the reconstruction bilinear. Its logistic-link variant, $\sigma(x_u^\top y_i + b_u + b_i)$, where $\sigma$ is the logistic sigmoid and $b_u$ and $b_i$ are a bias for classifier $u$ and one for instance $i$, is the same dot product passed through a fixed nonlinearity. This page writes the objective with the dot product, because the structure shows most plainly there and its fold-in has a closed form (section 7.1), and it says where a learned $f_\phi$ would change a conclusion. With the dot product, CF-ensemble minimizes

$$
\rho \sum_{u, i} c_{ui} \left( r_{ui} - x_u^\top y_i \right)^2 + (1 - \rho) \sum_{i \in \mathcal{L}} \mathrm{CE}\left( \mathrm{label}_i, g_\theta(\hat{r}_{\cdot i}) \right) + \lambda \left( \lVert X \rVert^2 + \lVert Y \rVert^2 \right).
$$

- The **first term** is the reconstruction: the factors must reproduce the predictions. It sums over **every** cell of $R$, labeled and test instances alike. The weight $c_{ui}$ says how much to trust each prediction, and can itself be learned from the labeled cells.
- The **second term** is the supervision. $\hat{r}_{\cdot i}$ is instance $i$'s reconstructed column, the $m$ cleaned-up predictions, and $g_\theta$ is the aggregator that turns it into a probability; in the code it is a weighted sum passed through a sigmoid, a logistic regression on the cleaned predictions. $\mathrm{CE}$ is the cross-entropy against the true label, and it sums over the **labeled instances only**.
- The **third term** keeps the factors small. The weight $\rho$, between 0 and 1, sets the balance between reconstruction and supervision, and $\lambda$ the strength of the penalty.

The factors are fitted by alternating least squares or by gradient descent, separately for every dataset. A test instance's prediction is $g_\theta$ applied to its reconstructed column.

This is the objective in its simplest form, and sections 2 to 6 use it for that reason. The version CF-ensemble's benchmark has confirmed differs in three ways, described in section 7.2: it reconstructs through a logistic link with a bias for every classifier and every instance, it sets $\rho = 1$ so that the labels enter only through the confidence weights $c_{ui}$, and it combines the reconstructed predictions by greedy ensemble selection instead of a logistic regression.

### Why it is transductive

The test instances are in the reconstruction term, so their vectors $y_i$ are fitted together with everything else, and they help shape the classifier vectors $x_u$. The labels of the test instances are never used. This is the setting the method was designed for: the base classifiers have already predicted on the test instances, so throwing those predictions away would waste information.

An inductive version runs into the **cold start**. Each instance's vector $y_i$ is a free parameter, found by optimization, and it exists only for the instances that were present when the optimization ran. A new instance has no vector. The usual remedy, called fold-in, fits one by least squares from the classifier vectors alone,

$$
y_{\mathrm{new}} = \left( X X^\top + \lambda I \right)^{-1} X r_{\mathrm{new}},
$$

where $r_{\mathrm{new}}$ is the new instance's column of $m$ predictions and $I$ is the $k \times k$ identity. Section 7.1 derives this formula, in its general form with confidence weights. That vector never takes part in the joint fit, and in CF-ensemble's early experiments the inductive formulation built this way performed poorly. That made transduction the natural choice for CF-ensemble, not a shortcut. Section 7.5 argues that the poor number measured a mismatch between training and prediction rather than a limit of induction, and section 7.6 describes how the inductive form is now being tested again.

---

## 3. The same data, read by nanoTabPFN

Transpose $R$ and add the labels as a last column, and the result is exactly the kind of table nanoTabPFN reads: one row per instance, one feature column per base classifier, and a label column in which the test labels are masked.

![R transposed: eight rows, one per instance; four feature columns, one per base classifier; a label column with +1 and -1 for the five labeled instances and 0 for the three test instances](figures/fig3_same_table.svg)

| | CF-ensemble | nanoTabPFN |
|---|---|---|
| a row of the table | an instance | a data point, a row |
| a feature column | one base classifier's predictions | one feature |
| masked entries | test labels, stored as NaN | target labels, entered as 0, "unknown" |
| how information crosses the grid | a learned function of a classifier vector and an instance vector, so far a dot product | two attention steps, across each row and down each column |
| what is fitted to this dataset | all the vectors $X$ and $Y$, and the aggregator $g_\theta$ | nothing: one forward pass |
| where the assumptions come from | the form of the model: the reconstruction function (so far a dot product), the latent dimension $k$, the penalty $\lambda$ | the synthetic datasets it was pretrained on |
| test instances during the computation | present, in the reconstruction | absent: they are never sources |

There is even a loose likeness in how both cross the grid. Alternating least squares alternates between updating the classifier vectors with the instance vectors fixed and the reverse; the transformer alternates between mixing across a row and mixing down a column. The difference is that ALS alternates steps of an optimization run on each dataset, while the transformer's steps are a fixed forward pass whose weights were learned once, across many datasets.

---

## 4. Three differences that matter

### Fitted vectors versus computed vectors: why nanoTabPFN has no cold start

![Left: in CF-ensemble, each instance's vector is a fitted parameter, and a new instance has none. Right: in nanoTabPFN, the same pretrained network computes a vector for any row from its entries, including a new row](figures/fig2_fitted_vs_computed.svg)

In CF-ensemble an instance's vector is a parameter: it is whatever the optimization settled on, and only instances present during the optimization have one. In nanoTabPFN an instance's representation is **computed**: the same network, with the same weights, maps any row's entries and the context to a vector. A new row is handled exactly like the rows it was pretrained on, so the cold start does not arise. In the language of latent-variable models, CF-ensemble does per-instance inference by optimization, and nanoTabPFN does **amortized** inference: the work of inferring a representation was done once, during pretraining, and is reused for every row.

### A reconstruction function fitted to one table versus a network fitted to many

As implemented so far, CF-ensemble's reconstruction is bilinear: every cell is a dot product of two vectors, and the aggregator is a logistic regression on the result, or ensemble selection. That version can only express interactions between classifiers and instances that a low-rank, linear structure captures. Its learned reliability weights $c_{ui}$, which can come from a gradient-boosted model, add some nonlinearity, but only in how much each cell is trusted. nanoTabPFN's attention and MLP layers can represent nonlinear relations between features and between rows, and what they represent is shaped by the prior.

The bilinear form is a choice, not a limit of the method. With a learned reconstruction function $f_\phi(x_u, y_i)$, CF-ensemble can express nonlinear interactions too, and the difference from the in-context learner moves from what each can express to where each learns it. CF-ensemble fits $f_\phi$ to the cells of one table: on the protein homology benchmark that is 11 classifiers by about 73,000 instances, about 800,000 cells, enough to support a modest network, but only 11 points on the classifier side. nanoTabPFN's network was fitted once across many synthetic tables, and applies what it learned there to a table it has never seen. A flexible $f_\phi$ also brings a risk the dot product does not have: it can fit the noise in the predictions rather than the structure, so the latent dimension and the penalty matter more, and that is a question to measure.

### Optimization per dataset versus a forward pass

CF-ensemble fits from scratch on every dataset, so its only prior knowledge is in the form of the model: the reconstruction function, so far a dot product of low rank, and small vectors. nanoTabPFN fits nothing at prediction time. Its prior knowledge is everything it learned from its synthetic datasets, which can be far richer than a rank constraint, and which is only as good as the match between those datasets and the real one. This lab's [pretraining measurements](../../../notebooks/pfn_pretraining/docs/results/01-pretraining-from-scratch.md) show how much the prior decides: on curved boundaries, changing the prior moved accuracy about three times as much as making the model larger.

---

## 5. One line decides: inductive or transductive

The rows step of nanoTabPFN, as written in the pretraining notebook, is

```python
labeled = h[:, :n_train]
h = self.norm2(h + self.attn_datapoints(h, labeled, labeled)[0])
```

and replacing `labeled` with `h` would make the model transductive:

```python
h = self.norm2(h + self.attn_datapoints(h, h, h)[0])
```

![Two reader-by-source grids for the rows step. Inductive: every reader reads the four context rows, the two target columns are blocked. Transductive: every reader reads all six rows, the target rows included](figures/fig4_inductive_vs_transductive.svg)

With the change, target rows become sources. Three things follow.

1. **No label leaks.** The target rows' label cells still start as 0, "unknown". What a target row offers as a source is its features, which reached its label cell in the features step. The test inputs are used, the test labels are not, exactly as in CF-ensemble.
2. **Every prediction depends on the whole test set.** Target 1 now reads from target 2. The context rows read from the targets too, so even their representations shift with the test set. The run that showed target 1's scores unchanged, to the last digit, when the other targets changed would now show them moving.
3. **It only helps if pretraining uses it.** Changing the attention pattern on the pretrained weights would show the model a situation it never saw. Pretrained with full attention, the model could learn to use the unlabeled points, for example the cluster structure or the density of the inputs, which is the reason semi-supervised and transductive methods use them.

What each choice gives up:

| | Inductive (as written) | Transductive (`h, h, h`) |
|---|---|---|
| a prediction depends on | the context and its own row | the context and every target row |
| can use structure among the unlabeled points | no | yes, if pretrained this way |
| scoring one new point | possible, on its own | needs the whole test set, and changes it |
| predictions stable when the test set changes | yes | no |
| attention cost per column | $R \times n_{\mathrm{train}}$ | $R \times R$ |
| sensitive to the order of the test rows | no | no |

Neither is better in general. CF-ensemble's experience suggests transduction pays when the test set is available up front and carries structure the labeled set lacks; the inductive form pays when points arrive one at a time and must be scored the same way regardless of what else is in the batch.

---

## 6. Where CF-ensemble stands, and where it could go

**What has been measured.** CF-ensemble's realistic benchmark scores combiners on two real, highly imbalanced datasets: protein homology from KDD Cup 2004, about 0.9% positive, and COFFIN splice sites, about 0.35% positive. The endpoint is PR-AUC, the area under the precision-recall curve, which suits rare positives. The comparison is against the combiners a practitioner would otherwise use: the plain average, the best single model, stacking and greedy ensemble selection. Under a rule fixed in advance and on fresh seeds, the confirmed two-stage method beat ensemble selection on the raw predictions on both datasets, by small margins: +0.003 PR-AUC on protein homology and +0.005 on COFFIN ([round 4](https://github.com/pleiadian53/cf-ensemble/blob/main/examples/real_world/docs/results/round-04-confirmation.md)). Every variant that let the labels steer the factorization lost to it. The [ledger's front page](https://github.com/pleiadian53/cf-ensemble/blob/main/examples/real_world/docs/results/index.md) lists every round and the limits that travel with the result.

**What to expect against an in-context learner.** As implemented so far, CF-ensemble seems unlikely to beat a pretrained tabular transformer used as the meta-learner on the same table: dot products between fitted vectors and a simple combiner are a much smaller family than what attention layers trained on many datasets can express. That is an expectation, not a measurement, and the comparison points at concrete ways CF-ensemble could grow, each worth testing rather than assuming:

- **A learned reconstruction function.** Replace the dot product by the general form, $\hat{r}_{ui} = f_\phi(x_u, y_i)$, for example a small network that reads both vectors, as neural collaborative filtering does. This is the most direct way to give the factorization itself the nonlinearity that the dot product lacks. Fold-in then has no closed form, but it remains a small problem in $k$ numbers per instance, solved by a few gradient or Newton steps and differentiated at the solution, as the logistic link's fold-in already is (section 7.4). Unlike the dot product's, that problem need not be convex, so it can have more than one solution.
- **Computed instance vectors.** Replace the free vector $y_i$ with a function of the instance's predictions, $y_i = h_\psi(r_{\cdot i})$, a small network with parameters $\psi$ shared by all instances, the way autoencoder-based collaborative filtering does. This removes the cold start, so the inductive formulation becomes viable, and it adds nonlinearity on the instance side, while keeping the reconstruction term that lets test instances shape the fit. Combined with a learned $f_\phi$, CF-ensemble becomes an autoencoder over each instance's column of predictions, with a decoder conditioned on the classifier vectors.
- **A nonlinear aggregator.** Replace the logistic regression $g_\theta$ by a model that can capture interactions between classifiers.
- **TabPFN as a baseline on the transposed table.** Feeding TabPFN the table of section 3, with the labeled instances as context, gives a training-free, inductive stacking baseline to measure CF-ensemble against on the same data. It is the next arm of CF-ensemble's benchmark. It reads two versions of the table: the raw predictions $R$, and the reconstruction $\hat{R}$. COFFIN has about 300,000 instances, so there the context is subsampled, with every positive instance kept and the context size stated with the result. Since TabPFN as used here does not see the test instances' predictions, CF-ensemble is reported both ways, transductively as designed and inductively, so that one of the two comparisons is made on equal terms.
- **What CF-ensemble keeps.** Interpretable vectors for every classifier; a cost per iteration that grows in proportion to the number of cells of $R$, where attention over rows grows with the number of rows times the number of context rows, and with the square of all rows in the transductive form; and a design that uses every test instance by construction.

---

## 7. Using the known labels in CF-ensemble's objective

The objective of section 2 already uses the known labels, through the cross-entropy term. The question here is how the labels should flow through the fit so that what the model learns from them carries over to the test instances. This section first derives fold-in, the computation every option below relies on, then states one rule that sorts the options, then goes through five options, the third in detail. It ends with a limit they all share and an order in which to test them.

Two words are used throughout:

| Word | What it means |
|---|---|
| **instance vector** | $y_i$, the $k$ numbers that stand for instance $i$ in the factorization |
| **label-blind** | an instance vector computed without looking at that instance's label; every test instance's vector is label-blind, because its label is masked |

### 7.1 Fold-in: an instance's vector from its predictions alone

![One test instance, i7, as a small regression problem: four rows, one per classifier, each with the classifier's fixed vector, its prediction for i7 and a confidence weight; the two numbers of y_i are found by weighted ridge regression, with the closed-form solution shown](figures/fig5_fold_in.svg)

This section uses the dot product, the reconstruction implemented so far; with a learned reconstruction function the same problem has no closed form, as noted in section 6.

**The problem.** Hold the classifier vectors $X$ fixed and look at one instance $i$ whose label is not used. Of the whole objective, only the terms that contain $y_i$ matter for choosing $y_i$: its $m$ reconstruction terms and its penalty,

$$
J(y_i) = \rho \sum_{u=1}^{m} c_{ui} \left( r_{ui} - x_u^\top y_i \right)^2 + \lambda \lVert y_i \rVert^2 .
$$

Here $r_{ui}$ is classifier $u$'s predicted probability for instance $i$, $x_u$ is classifier $u$'s vector of length $k$, $c_{ui} \ge 0$ is the confidence weight of that cell, $\rho$ is the weight of the reconstruction term and $\lambda > 0$ the strength of the penalty, all as in section 2.

**Matrix form.** Collect instance $i$'s predictions in the column $r_i = (r_{1i}, \dots, r_{mi})^\top$, of length $m$, and its weights in the diagonal matrix $C_i = \mathrm{diag}(c_{1i}, \dots, c_{mi})$, of size $m \times m$. $X$ is $k \times m$, with $x_u$ as its $u$-th column, so $X^\top y_i$ is the column of the $m$ reconstructed predictions $x_u^\top y_i$. Then

$$
J(y_i) = \rho \left( r_i - X^\top y_i \right)^\top C_i \left( r_i - X^\top y_i \right) + \lambda y_i^\top y_i .
$$

**Setting the gradient to zero.** The gradient with respect to $y_i$ is

$$
\nabla J(y_i) = -2 \rho X C_i \left( r_i - X^\top y_i \right) + 2 \lambda y_i ,
$$

and it vanishes when $\left( \rho X C_i X^\top + \lambda I \right) y_i = \rho X C_i r_i$, where $I$ is the $k \times k$ identity. Dividing by $\rho$ and solving,

$$
y_i = \left( X C_i X^\top + \tfrac{\lambda}{\rho} I \right)^{-1} X C_i r_i .
$$

The matrix $2 \left( \rho X C_i X^\top + \lambda I \right)$ is the second derivative of $J$. It is positive definite whenever $\lambda > 0$ and the weights are nonnegative, so $J$ is a convex bowl and this $y_i$ is its unique minimum. The formula in section 2 is the special case $C_i = I$, with $\lambda/\rho$ written as $\lambda$. In cf-ensemble's PyTorch trainer the penalty sits inside the $\rho$-weighted term, $\rho (\text{reconstruction} + \text{penalty})$, so $\rho$ cancels and the fold-in uses $\lambda$ itself; the ALS trainer also uses $\lambda$.

**Sizes.** $X C_i X^\top$ is $(k \times m)(m \times m)(m \times k) = k \times k$, so each fold-in solves one small $k \times k$ linear system. $X C_i r_i$ is $(k \times m)(m \times m)(m \times 1) = k \times 1$, and the result $y_i$ has length $k$.

**A reading that helps.** Fold-in is a weighted ridge regression in which every classifier is one data point: its input is the classifier's vector $x_u$, its target is its prediction $r_{ui}$ and its weight is $c_{ui}$. The unknown regression coefficients are the instance vector $y_i$. Instance $i$'s vector is whatever best explains, through the classifier vectors, what the classifiers said about it.

**Where it already is in the code.** This is exactly the instance update of alternating least squares: `update_instance_factors` in [`optimization/als.py`](https://github.com/pleiadian53/cf-ensemble/blob/main/src/cfensemble/optimization/als.py) solves this system for every instance at every sweep. Two consequences follow.

- In the ALS trainer, which updates $X$ and $Y$ by reconstruction only, a test instance's converged vector **is** its fold-in with the final $X$. Transduction changes the test vectors only through $X$: the test columns took part in fitting $X$.
- `predict(R_new=..., C_new=...)`, the inductive path of both trainers, [`optimization/trainer.py`](https://github.com/pleiadian53/cf-ensemble/blob/main/src/cfensemble/optimization/trainer.py) and [`optimization/trainer_pytorch.py`](https://github.com/pleiadian53/cf-ensemble/blob/main/src/cfensemble/optimization/trainer_pytorch.py), folds in new instances with the weights `C_new`, which the caller computes the same way as the weights used in training. Without them it falls back to **uniform** weights, $C_i = I$, which matches training only if training used uniform weights too. Folding in with weights unlike the training weights is one of the train/test mismatches the next section is about.

### 7.2 The rule: label-blind vectors on both sides

At prediction time, a test instance's vector is label-blind by necessity. The aggregator $g_\theta$, or whatever reads a vector out into a probability, is trained on the labeled instances. If the labeled instances' vectors were allowed to see their own labels, the read-out is trained on one kind of vector and applied to another. The rule that sorts the options is therefore:

> **The labels may shape everything the labeled and test instances share, the classifier vectors $X$, the read-out and the confidence model, but a vector that is graded against a label must be label-blind, computed the way a test vector is.**

Measured against the rule, the two trainers in cf-ensemble today sit at the two extremes:

- **The ALS trainer** updates $X$ and $Y$ by reconstruction only and then takes gradient steps on $g_\theta$. By default (`use_label_aware_confidence=True`), though, the labels enter the reconstruction through the weights: a labeled cell's weight rewards agreement with that cell's own label, $c_{ui} \propto r_{ui}$ for a positive and $1 - r_{ui}$ for a negative, while a test cell gets the certainty $\lvert r_{ui} - 0.5 \rvert$. That is the label-aware weighting option 4 below warns about: labeled vectors are fitted under weights test vectors cannot have. With it switched off, the labels never shape $X$ or $Y$, and the method amounts to stacking a logistic regression on the reconstructed matrix $\hat{R}$, which obeys the rule but leaves most of the label signal unused.
- **The PyTorch trainer** fits everything jointly, and by default (`sup_updates_instances=True`) the cross-entropy gradient also moves the labeled instances' own vectors. The easiest way to lower the training loss is then to write each label into its own vector, which says nothing about the test instances. It uses the label signal fully but breaks the rule.

The method the realistic benchmark confirmed sits at the first extreme. It is two-stage, with $\rho = 1$: the factorization uses a logit link with classifier and instance biases, the labels enter only through the confidence matrix $C$, and Caruana's ensemble selection is then run on $\hat{R}$ as a separate combiner. Caruana's ensemble selection adds base models one at a time, with replacement, choosing at each step the one that most improves the average's score on the labeled set, so the result is a sparse average with nonnegative weights. Every joint variant tried so far lost to the two-stage method ([the rounds](https://github.com/pleiadian53/cf-ensemble/blob/main/examples/real_world/docs/results/index.md#the-rounds)). The options below are ways to let the labels shape the factorization without paying the price the joint variants paid.

### 7.3 Five options

1. **The matched joint objective.** Keep the objective as written but stop the gradient of the cross-entropy at $y_i$: the label term moves $X$ and $\theta$, never an instance vector. Every instance vector, labeled or test, is then fitted by reconstruction only, so at convergence each is its own fold-in and label-blind. In the PyTorch trainer this is one flag, `sup_updates_instances=False`. The realistic benchmark already ran it, finding that it removes the distortion of the labeled vectors without, so far, a gain in average precision ([round 2](https://github.com/pleiadian53/cf-ensemble/blob/main/examples/real_world/docs/results/round-02-coffin-splice.md)). Its limit: the labels shape $X$ only through the explicit product $X^\top y_i$, with $y_i$ held fixed; they never see how a change of $X$ would change the instance vectors.

2. **The label as one more classifier.** Add the labels to $R$ as an extra row, a "classifier" that is always right. Its entries are known (1 or 0) for labeled instances and missing for test instances. The row gets its own vector $x_{\mathrm{label}}$, and a test label is predicted as the missing entry, $P(\mathrm{label}_i = 1) = \sigma(x_{\mathrm{label}}^\top y_i + b)$, where $\sigma$ is the logistic sigmoid and $b$ a bias. The aggregator $g_\theta$ disappears: the whole objective is one matrix completion, with $\rho$ setting the weight of the label row against the classifier rows and cross-entropy as the label row's loss.

   ![R with a fifth row, the label row: known labels for the five labeled instances, question marks for the three test instances; the label row gets its own vector and a test label is read off the fit as sigmoid of x_label dot y_i](figures/fig6_label_row.svg)

   This is the most direct answer to the concern that a separate aggregator is stacking again, and it mirrors nanoTabPFN, where the label is likewise one more column with the test entries masked. It does break the rule, though: a labeled instance's vector is fitted with its label row entry visible, a test instance's is not. The effect is diluted, since the label is one observation among $m + 1$ and the rank $k$ and the penalty limit how far a vector bends toward one entry, but it is not zero. Option 3 removes it.

3. **Train the way you test.** At every step, hide the labels of a random subset of the labeled instances, compute those instances' vectors label-blind by fold-in, and apply the label loss to that subset only. Section 7.4 explains it in detail.

4. **The labels through the confidence weights.** cf-ensemble's learned reliability model already obeys the rule: it learns from the labeled cells how far to trust a prediction, then predicts a weight for every cell from inputs that do not include the label (the cell's probability, the agreement among classifiers on that instance, the classifier's quality), so labeled and test cells get weights of the same kind. In the realistic benchmark it is also cross-fitted on the labeled set ([`examples/real_world/confidence.py`](https://github.com/pleiadian53/cf-ensemble/blob/main/examples/real_world/confidence.py)), so no labeled cell's weight is learned from that cell's own label. A weight computed from each labeled cell's own correctness would break the rule, giving labeled vectors a fit that test vectors cannot have.

5. **What not to do.** Do not let the label term move the labeled instances' own free vectors, the current PyTorch default described in 7.2.

The options combine. Option 2's label row, trained with option 3's episodes and option 4's learned weights, is a single matrix-completion objective with no separate aggregator, trained under the same conditions it is used in.

### 7.4 Option 3 in detail: train the way you test

**The idea, borrowed from nanoTabPFN's pretraining.** nanoTabPFN is trained on episodes: each synthetic table is split into context rows, whose labels are shown, and target rows, whose labels are hidden (entered as 0), and the loss is computed on the target rows only. The model is therefore trained in exactly the condition it is used in. Option 3 does the same inside one dataset: the labeled set is split afresh at every step into instances whose labels are **kept** and instances whose labels are **hidden**, and the hidden ones play the part of test instances.

![Left, one training episode: no vector sees its own label; labeled instances i2 and i4 are hidden, their vectors come from fold-in like the test instances', and their label loss trains the read-out and X; the kept instances' label loss trains the read-out only. Right, prediction: labeled vectors are free and label-blind, the test instances' vectors come from fold-in and give the output; the episode mirrors this](figures/fig7_episode.svg)

**One step, in the label-row form of option 2.**

1. Draw the hidden subset $H$ at random from the labeled instances, for example 20% of them. The others are kept, $K = \mathcal{L} \setminus H$.
2. Kept instances behave as labeled instances will at prediction time: their vectors are free parameters, fitted by reconstruction alone. Their label terms train the read-out, $x_{\mathrm{label}}$ and $b$, but with a stop-gradient on their vectors, so no vector ever bends toward its own label.
3. Hidden and test instances behave as test instances will: their vectors are the fold-in of section 7.1, computed from their classifier column alone with the current $X$. The label row is left out of the fold-in, so these vectors are label-blind.
4. The loss is the reconstruction of every column, plus the label cross-entropy on the kept instances through their detached vectors, plus **the label loss on the hidden instances, through their folded-in vectors**: $\sum_{i \in H} \mathrm{CE}\left(\mathrm{label}_i, \sigma(x_{\mathrm{label}}^\top y_i(X) + b)\right)$, plus the penalty.
5. Take a gradient step on $X$, the free vectors, $x_{\mathrm{label}}$ and $b$. The free vectors receive only reconstruction gradients; $X$ receives the label signal only through the hidden instances' fold-ins. A new hidden subset is drawn at the next step, so over many steps every labeled instance is graded through a fold-in many times.

At prediction time all labeled instances are kept, and a test instance's probability is $\sigma(x_{\mathrm{label}}^\top y_i + b)$ with $y_i$ its fold-in. The hidden instances were graded under exactly this computation, and the kept ones through vectors that never saw their labels, so every vector the read-out is trained on is label-blind. With an aggregator $g_\theta$ instead of the label row, the steps are the same, with $g_\theta(X^\top y_i(X))$ in place of $\sigma(x_{\mathrm{label}}^\top y_i + b)$ and no label term on the kept instances.

**Why the kept vectors must be label-blind too.** It is tempting to let the kept instances' vectors see their labels, as option 2 does, on the reasoning that this mirrors prediction time, when every labeled instance is kept and its label is known. But what the read-out is trained on is the vectors, and at prediction time it is applied to test vectors, which never see a label. If the kept vectors see their labels, the read-out learns mostly from memorized vectors. A check on protein homology shows the size of the effect: with 5% of the instances labeled, 32 of them positive, and one seed, the read-out reached a PR-AUC of 1.0 on the labeled set and about 0.8 on the test set. In the inductive form the damage spreads to $X$, which bends to accommodate the label-aware vectors until folding in a test instance reconstructs its predictions several times worse than before the label-supervised training began. The read-out must be trained on vectors of the kind it will be applied to.

**What the gradient sees.** Write $y_i(X)$ for the fold-in, to stress that it is a function of $X$. The hidden label loss reaches $X$ along two paths: directly, through the product $X^\top y_i$ or the label row, and **through the fold-in**, because changing $X$ changes $y_i(X)$. Since the fold-in is a closed-form linear solve, `torch.linalg.solve` differentiates through it with no extra work. In optimization terms this is a **bilevel** problem: the inner problem fits each blind instance's vector to its predictions, the outer problem chooses $X$ and the read-out so that those fitted vectors predict the labels well. Option 1 is the first-order shortcut of the same problem: it treats the instance vectors as fixed when updating $X$, dropping the path through the fold-in, much as first-order meta-learning drops the derivative through the inner loop. So with an aggregator $g_\theta$ and the transductive setting, option 3 is a refinement of option 1; with the label row, option 3 is what makes the method obey the rule at all.

**A familiar relative: cross-fitting.** Hiding labels and grading on the hidden ones is the same idea as the cross-fitting cf-ensemble already uses for its reliability model, and as stacking's out-of-fold predictions. The difference is that here it is applied to the factorization itself, at every gradient step, rather than to a model fitted afterwards.

**Two variants, matched to two ways of being used.**

| | Transductive episodes | Inductive episodes |
|---|---|---|
| test instances during training | present, in the reconstruction | absent |
| hidden instances' columns | in the reconstruction that fits $X$ | folded in, but left out of the reconstruction that fits $X$ |
| matches prediction for | the test instances given up front | a new instance that arrives later |
| what it trains | the label signal, without the mismatch | the fold-in itself as a predictor |

The inductive variant bears directly on the cold start. The fold-in that performed poorly in cf-ensemble's inductive experiment was never trained for: $X$ was fitted for the joint solution, and the fold-in was applied afterwards, to a read-out trained on vectors made differently. Here the fold-in path is exactly what the hidden label loss optimizes, so $X$ is pushed toward a latent space in which folding in an unseen instance gives a good prediction. That could make an inductive CF-ensemble viable; it is a hypothesis to test, not a result.

**Costs and choices.**

- **Compute.** With uniform weights, every blind instance shares the matrix $X X^\top + \frac{\lambda}{\rho} I$, so one step needs one $k \times k$ solve with $|H| + |\mathcal{U}|$ right-hand sides. With per-cell weights, each blind instance has its own $k \times k$ system, about $m k^2 + k^3$ operations each. For $k \le 16$ and $m$ in the tens this is small.
- **The hidden fraction.** A larger fraction grades more instances per step but leaves fewer kept labels to shape the fit, which makes an episode look less like prediction time, when every label is kept. Something like 10–30%, or a rotation through $K$ folds, is a reasonable range to compare; it is a choice to measure, not one with a known answer.
- **The logit link.** The PyTorch trainer's logit link reconstructs $\sigma(x_u^\top y_i + b_u + b_i)$ with cross-entropy. Its fold-in has no closed form, but it is still a small convex problem, a logistic regression with $m$ data points and the instance bias as intercept, which a few Newton steps solve. Plain Newton steps from zero can diverge when the factors or classifier biases are large, so each step needs a line search. Gradients are best taken by one differentiable Newton step at the solution, which gives the implicit-function derivative exactly and stores no iterations. Implemented in cf-ensemble as [`examples/real_world/fold_in.py`](https://github.com/pleiadian53/cf-ensemble/blob/main/examples/real_world/fold_in.py), tested against direct minimization and with a finite-difference check of its gradient; the library's `predict(R_new=...)` still refuses the logit link.

**A sketch in PyTorch.** The label-row form with transductive episodes and uniform weights, for reading. The tested implementation, with the logit link and confidence weights, is `label_row` in cf-ensemble's [`examples/real_world/label_supervision.py`](https://github.com/pleiadian53/cf-ensemble/blob/main/examples/real_world/label_supervision.py).

```python
import torch
import torch.nn.functional as F


def fold_in(X, R_cols, lam):
    """Vectors of the instances in R_cols from their predictions alone (uniform weights)."""
    k = X.shape[0]
    A = X @ X.T + lam * torch.eye(k)
    return torch.linalg.solve(A, X @ R_cols)  # (k, n_cols), differentiable in X


def episode_loss(X, Y, xl, bl, R, labels, lab_idx, test_idx, frac=0.2, rho=0.5, lam=0.1):
    # X: (k, m) classifier vectors; Y: (k, n) free instance vectors, used for kept instances only
    # xl: (k,) the label row's vector; bl: its bias; R: (m, n); labels: (n,) 0/1, used on lab_idx only
    hide_mask = torch.rand(len(lab_idx)) < frac
    hide, keep = lab_idx[hide_mask], lab_idx[~hide_mask]
    blind = torch.cat([hide, test_idx])                       # vectors from predictions alone
    Yb = fold_in(X, R[:, blind], lam / rho)
    rec = ((R[:, keep] - X.T @ Y[:, keep]) ** 2).sum() + ((R[:, blind] - X.T @ Yb) ** 2).sum()
    lab_keep = F.binary_cross_entropy_with_logits(xl @ Y[:, keep].detach() + bl, labels[keep],
                                                  reduction="sum")   # label-blind: trains xl, bl only
    lab_hide = F.binary_cross_entropy_with_logits(xl @ Yb[:, :len(hide)] + bl, labels[hide], reduction="sum")
    reg = lam * (X.pow(2).sum() + Y[:, keep].pow(2).sum())
    return rho * rec + (1 - rho) * (lab_keep + lab_hide) + reg


# prediction: every labeled instance kept, test vectors by fold-in
# p_test = torch.sigmoid(xl @ fold_in(X, R[:, test_idx], lam / rho) + bl)
```

### 7.5 A limit every option shares

This limit belongs to the dot-product reconstruction that has been implemented, not to CF-ensemble in general. With the dot product, fold-in is linear in the predictions when the weights do not depend on them. With uniform weights, a test instance's reconstructed column is

$$
\hat{r}_i = X^\top y_i = X^\top \left( X X^\top + \tfrac{\lambda}{\rho} I \right)^{-1} X r_i = P r_i ,
$$

where $P$ is an $m \times m$ matrix of rank at most $k$ that shrinks $r_i$ toward a $k$-dimensional subspace. A logistic aggregator then computes $w^\top \hat{r}_i + b = (P^\top w)^\top r_i + b$, and the label row computes $x_{\mathrm{label}}^\top y_i + b$, which is likewise a fixed linear function of $r_i$. Either way, **the prediction is a logistic regression on the raw predictions**, with a weight vector constrained by the factorization. A numerical check confirms the identity to machine precision. This fits the realistic benchmark, where two-stage CF landed next to stacking on COFFIN, a PR-AUC of 0.261 against 0.265.

So whichever way the labels enter, the factorization can only beat stacking through what makes the map from $r_i$ to the prediction something other than one fixed linear function:

- **weights that depend on the predictions**, such as the learned reliability model, whose inputs include $r_{ui}$, which make $C_i$, and so the map, different for every instance. Per-classifier weights, $c_{ui} = q_u$ for every instance, do not: $C_i$ is then the same matrix for all instances and the map stays linear;
- **the logit link**, which makes the fold-in nonlinear;
- **a nonlinear read-out**;
- **a learned reconstruction function** $f_\phi$ in place of the dot product, which makes both the fold-in and the reconstructed column nonlinear in $r_i$;
- **transduction**, which does not change the form of the map but chooses $P$ using the unlabeled instances.

This sharpens what to expect from the options: they decide how well the label signal is used, while these five decide how much there is to gain over stacking at all. The logistic link is already in the confirmed method; a learned reconstruction function is the general form of the method and has not been built yet.

It also suggests a reading of the poor inductive number in cf-ensemble's experiments. A fold-in with a matched read-out is a shrunk linear stacker, so it should land near stacking, not below simple averaging. The low number more likely measures a mismatch than a limit of induction: the read-out trained on vectors fitted one way and applied to vectors fitted another, the fold-in's uniform weights against the training weights, and the non-convergence that experiment reports. Rerunning it matched, with the training weights in the fold-in and a read-out trained on label-blind vectors, would tell; the inductive arms of section 7.6 are that rerun.

### 7.6 What has been built, and how it will be tested

All three options now exist as arms of CF-ensemble's realistic benchmark, in [`examples/real_world/06_label_supervision.py`](https://github.com/pleiadian53/cf-ensemble/blob/main/examples/real_world/06_label_supervision.py), next to the confirmed method:

| Arm | What it is | Settings | Inductive form |
|---|---|---|---|
| confirmed two-stage | the method of section 7.2: logit link, labels only through $C$, ensemble selection on $\hat{R}$ | confidence type, $k$ | yes |
| option 1, matched joint | the joint objective with the stop-gradient at every instance vector, logit link, the read-out with its own optimizer and a final convex refit | $\rho$ | no |
| option 2, label row | the labels as an extra row, read off as $\sigma(x_{\mathrm{label}}^\top y_i + b)$; labeled vectors see their labels | $\rho$ | yes |
| option 2, label-blind | the same label row, with every vector graded against a label kept label-blind, and no episodes | $\rho$ | yes |
| option 3, episodes | the label row trained on episodes as in section 7.4 | $\rho$, hidden fraction | yes |

The label-aware label row is kept on purpose: it breaks the rule of section 7.2, and measuring it says how much the rule matters. The label-blind label row isolates the label row from the episodes, so the two can be credited separately. Every label-row arm is also read a second way, by ensemble selection on its reconstruction $\hat{R}$, which separates what the labels did to the factorization from how well the label row reads it out.

**Settings are chosen on the labeled set.** None of the settings in the table is chosen by looking at test scores. Each is chosen by stratified cross-validation inside the labeled set, in [`examples/real_world/selection.py`](https://github.com/pleiadian53/cf-ensemble/blob/main/examples/real_world/selection.py). The labeled set is split into three folds that each hold both classes. For each candidate setting, the arm is refitted as if two folds were the whole labeled set, the third fold is scored, and the scores of all three folds are pooled into one PR-AUC. The candidate with the best pooled score is used, and ties go to the first candidate in the grid. Pooling matters at small label budgets: at 2% of COFFIN's instances the labeled set holds about 10 positives, so a single fold holds about 3, and a PR-AUC computed on 3 positives is mostly noise. The confidence type and $k$ are chosen once, with the confirmed method, and shared by every arm; each label-supervised arm then chooses its own $\rho$ and, for the episodes, the hidden fraction.

The cross-validation is also a check on the rule. An arm that lets labeled vectors see their labels fits the labeled set well and scores badly on the held-out fold, so its pooled score falls below its fit score. For the label-aware label row, a one-seed check on protein homology shows exactly this: a pooled score far below its 1.0 on the labeled set.

**What will be reported.** Each arm's test PR-AUC, paired with the confirmed method and with ensemble selection on the raw predictions on the same splits, and its PR-AUC on the labeled set next to the test PR-AUC, since the gap between the two is the direct symptom of a train/test mismatch. The inductive episodes against the inductive confirmed method is the comparison that says whether training the fold-in path makes CF-ensemble work inductively. TabPFN on the transposed table joins as an arm of the same round. The round is pre-registered before it runs, on base classifiers retrained from new seeds, so that the gain of round 4 is also tested on base models it was not tuned on.

---

## 8. A measurement: the transductive switch

The cleanest way to learn what transduction is worth is to measure it in the setting the pretraining notebook already built, where every model sees exactly the same points and the best achievable accuracy is known.

- **Arms.** Two models, identical except for the rows step: the inductive `attn_datapoints(h, labeled, labeled)` and the transductive `attn_datapoints(h, h, h)`, each **pretrained** with its own pattern on the same prior, steps and seeds.
- **Priors.** The existing priors, where the unlabeled points say nothing about the boundary beyond what the labeled points do, and a prior where they do say something, for example classes that form clusters, so that the density of unlabeled points helps locate the boundary. The first should show little or no gain; the second is where transduction should help if it helps anywhere.
- **What to vary.** The number of target rows per table at evaluation time, since a transductive model has more to use as the test set grows, and also more ways to be thrown off when it is small or unrepresentative.
- **What to report.** Accuracy against the ceiling, paired over evaluation draws with the same max-t intervals as the pretraining results, and the sensitivity of a target's prediction to the rest of the test set, which is exactly zero for the inductive arm by construction.

It has not been run yet; it is a candidate next experiment for the pretraining notebooks.

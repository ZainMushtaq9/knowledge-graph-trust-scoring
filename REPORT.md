# Knowledge-Graph Trust Scoring — TransE Link Prediction on Crop Conditions

## 1. Title

Knowledge-Graph Trust Scoring: TransE Link Prediction on a Crop-Condition Graph Built from the Data, with MRR 0.4485 — and Trust Shown Not to Predict Rank

## 2. Abstract

This project builds a knowledge graph from crop growing-condition data and tests whether the graph's trust scores predict link-prediction rank. The data are 2,200 rows (22 crops × 100 rows) with 7 growing-condition features (N, P, K, temperature, humidity, pH, rainfall). The graph is built by the notebook, not downloaded: each crop's mean of each feature is binned into quintiles across the 22 crop means, giving (crop, `needs_<feature>`, level) triples, and each crop's 2 nearest neighbours by cosine similarity give (crop, `similar_to`, crop) triples — 198 triples, 27 entities, 8 relations in total. Each triple carries a trust score: for a `needs_*` triple, the share of that crop's 100 rows whose feature value falls in the binned level (data support); for a `similar_to` triple, the cosine similarity. Mean trust over all triples is 0.5613. A TransE-style embedding (numpy, dim 32, margin 1.0, SGD lr 0.05, 300 epochs) is trained on 161 triples and evaluated on 37 held-out test triples by filtered tail ranking.

TransE scores test **MRR 0.4485**, Hits@1 0.1351, Hits@3 0.7297, Hits@5 0.973 and Hits@10 1.0, against a random-ranking baseline of MRR 0.1442 and Hits@10 0.3704. The 3-fold cross-validation MRR is **0.3913** (std 0.0228). The finding that matters is the trust check: Spearman correlation between trust score and rank is **−0.0158** — trust does not predict rank. A triple with trust 1.0 (jute needs_rainfall very-high) ranks 3rd, and a triple with trust 0.09 (mango needs_ph very-low) ranks 2nd. Trust is a measure of data support, not a confidence score for predictions, and this run proves it on its own numbers. This is a ranking task: there is no accuracy target, and the final demo's 0/3 is expected — the verdict is rank-1, and all three sampled triples ranked 2–3.

## 3. Gap

Trust scores are routinely treated as prediction confidence: a triple with high data support is assumed to be one the model will rank highly. Nobody checks the assumption. On a 27-entity graph there is a second trap: Hits@10 is nearly meaningless, because a random ranker already scores Hits@10 0.3704 — with only 27 entities to rank, getting the true tail into the top 10 is easy by chance.

What was missing was a run that tests the trust assumption directly on the same triples the model is evaluated on: train the embedding, rank the held-out triples, and correlate the trust score with the rank — instead of assuming the relationship.

## 4. Innovation

The fix is a **trust-vs-rank test on a graph built from the data**:

- **The graph is built, not downloaded.** Quintile bins of per-crop feature means give 154 `needs_*` triples; cosine-similarity nearest neighbours give 44 `similar_to` triples. The construction is fully stated (bin edges printed by the notebook), so the graph can be rebuilt exactly.
- **Trust is data support, defined per triple.** For `needs_*` triples, trust is the share of the crop's 100 rows whose value falls in the binned level (mean 0.4879); for `similar_to` triples, trust is the cosine similarity (mean 0.8183). The definition is in the notebook, not assumed.
- **The assumption is tested, not asserted.** Spearman trust vs rank is −0.0158 and Pearson trust vs reciprocal rank is −0.0128 — both effectively zero. The report states the consequence plainly: do not use the trust score as a confidence score for predictions.
- **MRR is the number to quote, not Hits@10.** MRR 0.4485 vs random 0.1442 is the real signal; Hits@10 1.0 vs random 0.3704 flatters the model on a 27-entity graph. Both are reported, and the report says which one to read.
- **Filtered ranking with a random baseline.** Evaluation ranks all 27 entities with known true triples filtered out, and a 10,000-simulation random baseline (MRR 0.1442) is computed on the same task, so the model's edge over chance is measured, not assumed.

## 5. Methodology

1. **Load** the local file `data_Crop_recommendation.csv` (2,200 rows, 8 columns).
2. **Explore** the raw data: shape, columns, dtypes, missing values (0), exact-duplicate rows (0), descriptives, per-crop means, quintile edges for each feature.
3. **Build the graph**: for each of the 22 crops, the mean of each of the 7 features is binned into quintiles across the 22 crop means, giving (crop, `needs_<feature>`, level) triples with levels very-low / low / medium / high / very-high; each crop's 2 nearest neighbours by cosine similarity of the standardised per-crop mean vector give (crop, `similar_to`, crop) triples. Total: 198 triples, 27 entities (22 crops + 5 levels), 8 relations.
4. **Score trust**: for `needs_*` triples, the share of the crop's 100 rows whose feature value falls in the binned level; for `similar_to` triples, the cosine similarity. Trust range 0.01–1.0, mean 0.5613.
5. **Split** the triples 80/20, stratified by relation, seed 42: train 161, test 37 (each `needs_*` relation contributes 4 test triples; `similar_to` contributes 9).
6. **Train TransE** in numpy: entity vectors dim 32, margin ranking loss (margin 1.0), SGD lr 0.05, 300 epochs, 1 negative sample per positive (corrupted head or tail, filtered against true triples), entity vectors renormalised to unit norm each epoch. Loss falls from 1.1484 (first epoch) to 0.3406 (final).
7. **Evaluate** by filtered tail ranking on the 37 test triples: MRR, Hits@1/3/5/10, MRR by relation, and a random-ranking baseline from 10,000 simulations.
8. **Validate** with 3-fold cross-validation of MRR (150 epochs per fold) and a train-vs-test MRR comparison.
9. **Test the trust assumption**: Spearman correlation between trust score and rank, Pearson correlation between trust and reciprocal rank, mean trust of top-10 ranked triples. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are crop recommendation records — 2,200 rows, 22 crops, 100 rows per crop — in the local file `data_Crop_recommendation.csv`. The knowledge graph is built by the notebook from this data; it is not a downloaded graph. **The data file is not shipped in the repository** — place `data_Crop_recommendation.csv` in the same folder as the notebook to rerun it.

| Item | Value |
|---|---|
| File | `data_Crop_recommendation.csv` (not shipped in the repository) |
| Rows | 2,200 (100 per crop) |
| Columns | 8 — N, P, K, temperature, humidity, ph, rainfall, label |
| Crops | 22 — apple, banana, blackgram, chickpea, coconut, coffee, cotton, grapes, jute, kidneybeans, lentil, maize, mango, mothbeans, mungbean, muskmelon, orange, papaya, pigeonpeas, pomegranate, rice, watermelon |
| Missing values | 0 |
| Exact-duplicate rows | 0 |
| Graph | 198 triples, 27 entities, 8 relations; density 198 / (27 × 8 × 27) = 0.0340 |
| Triples by relation | `needs_*` 154 (22 per feature × 7 features); `similar_to` 44 |
| Trust score | Range 0.01–1.0, mean 0.5613 (needs_* mean 0.4879, similar_to mean 0.8183) |
| Trust by relation | needs_humidity 0.685, needs_rainfall 0.655, needs_K 0.603, needs_P 0.433, needs_temperature 0.402, needs_N 0.389, needs_ph 0.249, similar_to 0.818 |
| Train / test triples | 161 / 37, stratified by relation, seed 42 |

Per-crop means differ sharply: apple averages N 20.80, P 134.22, K 199.89; cotton averages N 117.77; muskmelon averages N 100.32 with rainfall 24.69; coconut averages humidity 94.84. The most variable feature across crops is K (mean coefficient of variation 1.074); the least is pH (0.074). The pH trust is the weakest (mean support 0.249) — pH levels are the least supported claims in the graph.

![Feature correlation matrix](figures/correlation-matrix.png)

![Standardised per-crop mean profile](figures/per-crop-profile.png)

![Per-crop temperature vs rainfall; pH distribution](figures/temperature-rainfall-ph.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Link-prediction results (test triples, n = 37)

| Metric | TransE | Random baseline |
|---|---|---|
| MRR | **0.4485** | 0.1442 |
| Hits@1 | 0.1351 | — |
| Hits@3 | 0.7297 | — |
| Hits@5 | 0.973 | — |
| Hits@10 | 1.0 | 0.3704 |

The model ranks the true tail first for 5 of 37 test triples (Hits@1 0.1351), in the top 3 for 27 of 37 (Hits@3 0.7297), and in the top 10 for all 37. The random baseline (10,000 simulations) scores MRR 0.1442 and Hits@10 0.3704, so the model's MRR is 3.1× chance — but Hits@10 1.0 against a 0.3704 chance baseline is mostly the small entity set (27), not model skill. MRR is the number to quote.

### MRR by relation (test triples)

| Relation | n | MRR | Hits@10 |
|---|---|---|---|
| needs_N | 4 | 0.675 | 1.0 |
| needs_ph | 4 | 0.5833 | 1.0 |
| needs_P | 4 | 0.5417 | 1.0 |
| needs_humidity | 4 | 0.5083 | 1.0 |
| similar_to | 9 | 0.414 | 1.0 |
| needs_K | 4 | 0.3833 | 1.0 |
| needs_rainfall | 4 | 0.2792 | 1.0 |
| needs_temperature | 4 | 0.2458 | 1.0 |

### Cross-validation folds (TransE, 3-fold, MRR)

| CV MRR per fold | CV mean | CV std |
|---|---|---|
| 0.3881, 0.4207, 0.3650 | 0.3913 | 0.0228 |

### Training

Loss falls from 1.1484 (first epoch) through 0.4471 (epoch 100) and 0.3563 (epoch 200) to 0.3406 (final, epoch 300). Train MRR is 0.5464 with Hits@10 0.9938; test MRR is 0.4485. The learned embeddings recover the graph structure: all 44 `similar_to` triples appear in the embedding top-2 neighbours, and the first two PCA components explain 0.4135 and 0.2865 of the variance.

![TransE training loss](figures/training-loss.png)

![Crop embedding PCA (TransE)](figures/embedding-pca.png)

## 8. Validation

- **Cross-validation:** 3-fold CV of MRR (150 epochs per fold): 0.3881, 0.4207, 0.3650 (mean 0.3913, std 0.0228). Test MRR 0.4485 sits 0.0572 above the CV mean — the test set is slightly easier than the average fold, which is expected at n = 37 (one triple moving rank changes MRR by up to 0.03).
- **Train/test gap:** train MRR 0.5464, test MRR 0.4485, gap 0.0979. Some memorisation of the 161 training triples, but the test result stays well above the random baseline (0.1442).
- **Overfit / underfit verdict:** mild train memorisation, neither over- nor underfit in a way that changes the conclusion: test MRR beats CV MRR and is 3.1× the random baseline. The binding limit is the graph's size: 198 triples, 27 entities, 37 test triples — nothing here is a precise measurement.
- **Trust does not predict rank:** Spearman trust vs rank −0.0158; Pearson trust vs reciprocal rank −0.0128; mean trust of top-10 ranked triples 0.5918 (and no test triple falls outside the top 10, so there is no comparison group). The trust score (data support) has no useful relationship with link-prediction rank in this run. Do not use it as a confidence score for predictions.
- **Honest reading of MRR 0.4485:** the score is real on 37 test triples and its limits are that size's limits. Hits@10 1.0 must not be quoted alone — a random ranker already scores 0.3704 on 27 entities. The graph is derived, not observed: the triples are quintile bins of crop means, not facts from an agricultural knowledge base, and a crop's level can flip if the bin edges move. Only tail prediction is evaluated; head prediction is not measured. This notebook must not be used to choose what to plant.

## 9. Final prediction demo

The last notebook cell runs the trained TransE model live on 3 randomly sampled test triples (seed 7), reporting each triple's rank, trust score and verdict — where the verdict is rank-1 (CORRECT only if the true tail ranks 1st):

| Sample | Triple | Rank | Trust | Verdict |
|---|---|---|---|---|
| 1 | coconut — needs_temperature — high | 3 | 0.38 | WRONG |
| 2 | jute — needs_rainfall — very-high | 3 | 1.00 | WRONG |
| 3 | mango — needs_ph — very-low | 2 | 0.09 | WRONG |

**Correct: 0 / 3.** This is the expected outcome, not a failure: the verdict is rank-1, and all three sampled triples ranked 2–3 — inside the top 3, where 72.97% of test triples land (Hits@3 0.7297). The demo also shows the trust finding in miniature: the highest-trust triple (jute, trust 1.00) ranks 3rd, and the lowest-trust triple (mango, trust 0.09) ranks 2nd — trust does not order the ranks.

## 10. Future plan

1. **Bigger graph, more test triples.** 37 test triples is too few for precise measurement; more crops, more relations and more triples would tighten every number, especially Hits@1.
2. **Head prediction.** Only tail prediction is measured; head prediction (given relation + tail, find the head) should be evaluated the same way.
3. **More embedding models.** Compare TransE against DistMult, ComplEx and RotatE on the same split, keeping the filtered-ranking protocol so the comparison is fair.
4. **Trust as a feature, not a score.** Test whether adding the trust score as an input feature (rather than reading it as confidence) improves ranking — the current result says it carries no ranking signal on its own.
5. **Bin sensitivity.** Rebuild the graph with quartile and sextile bins and check whether MRR and the trust-vs-rank correlation move — the quintile edges are a modelling choice, not a fact.
6. **External validation.** Test the embeddings against an observed agricultural knowledge base instead of a derived one before any claim about real crop conditions.

## 11. References

- Crop Recommendation Dataset — 2,200 rows, 22 crops, 100 rows per crop, 7 growing-condition features; file `data_Crop_recommendation.csv`. (Data provenance; the file is not shipped in this repository.)
- TransE (Bordes et al. 2013) — translating embeddings for modelling multi-relational data; implemented here in numpy (dim 32, margin 1.0, SGD lr 0.05, 300 epochs).
- Scikit-learn — pairwise distances; SciPy — Spearman and Pearson correlation.
- NumPy / pandas / Matplotlib — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `49-knowledge-graph-trust-scoring-github.ipynb` — 34 code cells, all executed with stored outputs (execution counts 1–34, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the data file.
- **File needed in the same folder:** `data_Crop_recommendation.csv` (2,200 rows, 8 columns). The notebook loads this local file only — no download step and no external data path. The file is not shipped in the repository.
- **Environment:** Python 3.12; NumPy, pandas, Matplotlib, scikit-learn, SciPy. Random seeds are fixed (`random_state=42` for the split and training, `random_state=7` for the demo sample), so a rerun gives the same numbers.
- **Split rule (exact):** graph built from per-crop feature means (quintile bins; 2 nearest neighbours by cosine similarity); 198 triples; 80/20 stratified split by relation (seed 42) → train 161, test 37.
- **Expected outputs:** TransE test MRR 0.4485, Hits@1 0.1351, Hits@3 0.7297, Hits@10 1.0; CV MRR 0.3913; random baseline MRR 0.1442; Spearman trust vs rank −0.0158; final demo 0/3 CORRECT (ranks 2–3, expected under a rank-1 verdict).
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.

# Knowledge-Graph Trust Scoring — TransE Link Prediction on Crop Conditions

Build a knowledge graph from crop growing-condition data, train TransE link prediction on it, and test whether the graph's trust scores predict rank. (They do not.)

## Results

| Metric | TransE | Random baseline |
|---|---|---|
| MRR | **0.4485** | 0.1442 |
| Hits@1 | 0.1351 | — |
| Hits@3 | 0.7297 | — |
| Hits@5 | 0.973 | — |
| Hits@10 | 1.0 | 0.3704 |

- Test set: **37 held-out triples** (161 train); MRR 0.4485 is 3.1× the random baseline.
- Cross-validation MRR (3-fold): **0.3913**; train MRR 0.5464.
- **Trust does not predict rank:** Spearman trust vs rank **−0.0158** — a triple with trust 1.00 ranks 3rd, one with trust 0.09 ranks 2nd. Do not use the trust score as a confidence score.
- Hits@10 1.0 must not be quoted alone: a random ranker already scores 0.3704 on 27 entities. MRR is the number to read.
- Final live demo in the notebook: **0/3 CORRECT** — expected, because the verdict is rank-1 and all three sampled triples ranked 2–3 (inside the top 3, where 72.97% of test triples land).
- This is a ranking task: there is no accuracy target. Full discussion in `REPORT.md`.

## Data

2,200 crop rows (22 crops × 100 rows) with 7 growing-condition features (N, P, K, temperature, humidity, pH, rainfall) in `data_Crop_recommendation.csv`. The graph is built by the notebook: per-crop feature means binned into quintiles give 154 `needs_*` triples; cosine-similarity nearest neighbours give 44 `similar_to` triples — **198 triples, 27 entities, 8 relations**. Trust scores: data support for `needs_*` triples (mean 0.4879), cosine similarity for `similar_to` (mean 0.8183); overall mean 0.5613. Split is 80/20, stratified by relation, seed 42 (train 161 / test 37). **The data file is not shipped in the repository** — place `data_Crop_recommendation.csv` in the same folder as the notebook to rerun it.

The learned embeddings recover the graph structure: all 44 `similar_to` triples appear in the embedding top-2 neighbours, and the first two PCA components explain 0.4135 and 0.2865 of the variance.

![TransE training loss](figures/training-loss.png)

![Crop embedding PCA (TransE)](figures/embedding-pca.png)

![Standardised per-crop mean profile](figures/per-crop-profile.png)

## Files

- `49-knowledge-graph-trust-scoring-github.ipynb` — the full analysis, 34 code cells, executed with stored outputs (0 errors). Loads the local `data_Crop_recommendation.csv`, builds the graph and trust scores, trains TransE, validates and evaluates.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: training loss, embedding PCA, correlation matrix, per-crop profile, temperature vs rainfall / pH.

## Rerunning

Python 3.12 with NumPy, pandas, Matplotlib, scikit-learn and SciPy. Place `data_Crop_recommendation.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. Random seeds are fixed (`random_state=42` for the split and training, `random_state=7` for the demo sample), so a rerun gives the same numbers.

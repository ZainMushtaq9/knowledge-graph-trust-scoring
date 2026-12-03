# Knowledge-Graph Trust Scoring — Agricultural Crop Conditions
An ML notebook, with a full 30-cell EDA, that builds a small knowledge
graph from crop growing-condition data, scores every triple with a trust
value, and learns TransE-style embeddings to predict missing links.
Training and results are identical to the checked baseline (same crop
dataset, same quintile binning of per-crop means, same 80/20 stratified
split of triples with seed 42, same TransE settings). Only the variable
names were renamed consistently throughout the notebook, and 30 EDA cells
(EDA 1–30) were added. No new models were added and nothing in the
training pipeline was changed.
- **Dataset:** Crop recommendation data — 2,200 rows, 22 crops, 100 rows per crop (N, P, K, temperature, humidity, pH, rainfall)
- **Knowledge graph (built by the notebook):** 198 triples, 27 entities (22 crops + 5 level values), 8 relations (7 `needs_<feature>` + `similar_to`)
- **Trust score:** for a `needs_*` triple, the share of that crop's 100 rows whose value falls in the binned level; for a `similar_to` triple, the cosine similarity of the two crops
- **Notebook:** `knowledge-graph-trust-scoring.ipynb` (39 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test triples n=37, seed 42)
| Model | MRR | Hits@1 | Hits@3 | Hits@10 |
|---|---|---|---|---|
| TransE-style embedding (numpy, dim 32) | **0.4384** | 0.1622 | 0.5405 | 0.9730 |
| Random-ranking baseline | 0.1441 | 0.0370 | 0.1111 | 0.3708 |
3-fold CV (150 epochs per fold): mean MRR **0.4212**; fold scores 0.4324, 0.3920, 0.4392.
**Trust finding, stated plainly:** the trust score does NOT predict ranking quality here — Spearman correlation between trust and rank is +0.172 (higher trust goes with slightly worse rank), and the 36 test triples ranked in the top 10 average 0.4809 trust against 0.5187 for the single triple outside the top 10. Trust measures data support, not link-prediction confidence — see `REPORT.md` §5 and §8.
## Graphs
![Crop counts](outputs/figures/eda05_crop_counts.png)
![Crop-mean profile](outputs/figures/eda25_crop_mean_profile.png)
![TransE loss](outputs/figures/transe_loss.png)
![MRR by relation](outputs/figures/mrr_by_relation.png)
![Trust vs rank](outputs/figures/trust_vs_rank.png)
![Embedding map](outputs/figures/embedding_pca.png)
## What's inside
- `knowledge-graph-trust-scoring.ipynb` — clean notebook: 39 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
knowledge-graph construction, TransE-style training, link-prediction evaluation, CV, trust analysis
- `data/Crop_recommendation.csv` — dataset (2,200 rows, 8 columns)
- `outputs/figures/` — 19 PNG charts
- `outputs/tables/` — 20 CSV tables (triples, link-prediction results, CV, trust analysis, …)
## How to run
```bash
cd 49-knowledge-graph-trust-scoring
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
knowledge-graph-trust-scoring.ipynb \
--output knowledge-graph-trust-scoring.ipynb \
--ExecutePreprocessor.timeout=1200
```
Runs in about a minute and regenerates `outputs/figures/` and `outputs/tables/`.

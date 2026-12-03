# Knowledge-Graph Trust Scoring — Agricultural Crop Conditions
## Complete Report
**Notebook:** `knowledge-graph-trust-scoring.ipynb` (39 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 3 December 2026
**Seed used everywhere:** 42
**What changed in this rebuild:** training and results are identical to the checked baseline — same crop dataset, same quintile binning of per-crop means into 5 levels, same 2-nearest-neighbour `similar_to` triples, same 80/20 stratified split of triples with seed 42, same TransE-style numpy embedding (dim 32, margin 1.0, lr 0.05, 300 epochs). Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new models were added and nothing in the training pipeline was changed.
**No-markdown rebuild (user rule):** the notebook is 39 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end and the results match the claim (test MRR 0.4384, Hits@10 0.9730, on n=37 test triples).
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Crop recommendation data — 2,200 rows, 22 crops, 100 rows per crop: N, P, K, temperature, humidity, pH, rainfall, crop label |
| Knowledge graph | **Built by the notebook from the dataset** — it is not a downloaded graph. For each crop, the mean of each of the 7 growing-condition features is binned into quintiles across the 22 crop means, giving triples (crop, `needs_<feature>`, level) with levels very-low / low / medium / high / very-high. Each crop's 2 nearest neighbours by cosine similarity of the standardised per-crop mean vector give (crop, `similar_to`, crop) triples. Total: **198 triples, 27 entities, 8 relations** |
| Trust score | For a `needs_*` triple: the share of that crop's 100 rows whose feature value falls in the binned level (data support). For a `similar_to` triple: the cosine similarity of the two crops. Mean trust over all triples: 0.521 |
| Model | TransE-style embedding in numpy: entity vectors dim 32, margin ranking loss (margin 1.0), SGD lr 0.05, 300 epochs, 1 negative sample per positive (corrupted head or tail, filtered against true triples) |
| Task | Tail link prediction: given (head, relation), rank all 27 entities and find the true tail (filtered ranking) |
**What the code does (by cell number in the downloaded file):**
- **Cell 0:** imports, output folders, loads `data/Crop_recommendation.csv`.
- **Cells 1–30:** EDA 1–30 (see §3).
- **Cell 31:** builds the 198 triples with trust scores and the 80/20 stratified split by relation (seed 42): train 161, test 37.
- **Cell 32:** TransE-style training (300 epochs), loss curve.
- **Cell 33:** link-prediction evaluation on the 37 test triples + random-ranking baseline (10,000 simulations).
- **Cell 34:** MRR and Hits@10 by relation.
- **Cell 35:** 3-fold cross-validation of MRR (150 epochs per fold).
- **Cell 36:** trust analysis — trust vs rank.
- **Cell 37:** PCA map of the learned entity embeddings.
- **Cell 38:** run summary (`outputs/models/run_summary.txt`).
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | Crop recommendation data (2,200 rows × 8 columns) |
| Local copy in this repo | `data/Crop_recommendation.csv` (2,200 rows) |
| Rows | **2,200** (100 per crop) |
| Columns | **8** — N, P, K, temperature, humidity, ph, rainfall, label |
| Crops | **22** — apple, banana, blackgram, chickpea, coconut, coffee, cotton, grapes, jute, kidneybeans, lentil, maize, mango, mothbeans, mungbean, muskmelon, orange, papaya, pigeonpeas, pomegranate, rice, watermelon |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **0 in every column** |
| Graph split | Stratified by relation, 80/20, seed 42 → train **161** triples, test **37** triples (each `needs_*` relation contributes 18 train / 4 test; `similar_to` contributes 35 train / 9 test) |
| Graph size | **198 triples, 27 entities, 8 relations**; density 198 / (27 × 8 × 27) = 0.0340; average 14.67 triple appearances per entity |
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). All EDA cells work on a copy of the data (`eda_df`), so they cannot change the training data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 2,200 rows × 8 columns; 7 numeric + crop label |
| 2 | First 10 rows | `head(10)` | Real crop rows; no obvious data-entry errors |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | Numeric summary | Full summary in `dataset_summary.csv` |
| 5 | Rows per crop | Counts + bar chart | Exactly 100 rows per crop, 22 crops |
| 6 | Missing values | Literal NaNs and zero counts | 0 literal NaNs in every column |
| 7 | Duplicates and unique values | Duplicates, unique counts | Duplicates printed by the notebook; 22 distinct crop labels |
| 8 | N/P/K means by crop | Group means | Apple averages N 20.8, P 134.2, K 199.9; banana N 100.2, P 82.0, K 50.1 — crops differ sharply in nutrient needs |
| 9 | Temperature by crop | Means + bar chart | Mean temperature per crop in `eda09` output; full table in `eda14_crop_means.csv` |
| 10 | Humidity by crop | Means + bar chart | Mean humidity per crop; full table in `eda14_crop_means.csv` |
| 11 | Soil pH by crop | Means + bar chart | Mean pH per crop; full table in `eda14_crop_means.csv` |
| 12 | Rainfall by crop | Means + bar chart | Mean rainfall per crop; full table in `eda14_crop_means.csv` |
| 13 | Correlation heatmap | Correlation of the 7 conditions | Heatmap in `eda13_correlation_heatmap.png`; full matrix in `correlation_matrix.csv` |
| 14 | Per-crop mean table | All 7 means for all 22 crops | Full table in `eda14_crop_means.csv` |
| 15 | Quintile edges per feature | Bin edges used for the graph | Edges in `eda15_quintile_edges.csv` — these bins define the `needs_*` triples |
| 16 | Binned levels per crop | Level counts per feature | Each feature splits the 22 crops roughly 4–5 per level, as quintiles should |
| 17 | Nearest neighbour per crop | Cosine similarity of standardised mean vectors | Most similar pair: apple–grapes 0.970; muskmelon–watermelon 0.923 |
| 18 | Support of needs_* triples | Distribution + lowest-support triples | Support is the share of a crop's 100 rows in the binned level; distribution in `eda18_support_distribution.png` |
| 19 | similar_to pairs | All 44 pairs ranked | 44 triples; strongest pairs are apple–grapes and muskmelon–watermelon |
| 20 | Mean nitrogen vs potassium | Scatter, labelled by crop | Pearson r across crop means printed by the notebook |
| 21 | Mean temperature vs rainfall | Scatter, labelled by crop | Pearson r across crop means printed by the notebook |
| 22 | Soil pH distribution | Summary + histogram | pH across all 2,200 rows |
| 23 | Rainfall distribution | Summary + histogram | Rainfall across all 2,200 rows |
| 24 | Variation of crop means | Coefficient of variation per feature | Which conditions differ most across crops; chart in `eda24_crop_mean_cv.png` |
| 25 | Crop-mean profile heatmap | Standardised 22 × 7 profile | Heatmap in `eda25_crop_mean_profile.png` — each crop's condition fingerprint |
| 26 | Support by feature | Mean/min/max support per feature | Mean support: humidity 0.685, rainfall 0.655, K 0.603, P 0.433, temperature 0.402, N 0.389, **pH 0.249 (lowest — pH levels are the least supported by row-level data)** |
| 27 | Graph size summary | Entities, relations, triples, density | 27 entities, 8 relations, 198 triples, density 0.0340 |
| 28 | Most/least similar pairs | Top 10 and bottom 5 similar_to pairs | Top: apple–grapes 0.970; full table in `eda28_similar_pairs.csv` |
| 29 | Planned split | Train/test counts by relation | Train 161, test 37 (see §2) |
| 30 | Per-crop means + extremes | Full mean table, highest/lowest crops | Highest mean N and rainfall, lowest mean temperature printed by the notebook |
**Main EDA conclusions:** the 22 crops have distinct growing-condition fingerprints (apple wants high K, banana high N), the most similar crop pairs are apple–grapes (0.970) and muskmelon–watermelon (0.923), and the trust support is uneven: humidity and rainfall levels are well supported by the row data (mean support 0.69 and 0.66) while pH levels are weakly supported (mean 0.25) — a pH triple's level is often decided by a minority of that crop's rows.
---
## 4. Models
| Step | Settings (exactly as the baseline) |
|---|---|
| Graph construction | Quintile bins of per-crop means (5 levels); 2 nearest neighbours per crop for `similar_to`; trust = row-level support (needs_*) or cosine similarity (similar_to) |
| Split | Stratified by relation, 80/20, seed 42 → train 161, test 37 triples |
| Model | TransE-style numpy embedding, dim 32, margin 1.0, SGD lr 0.05, 300 epochs, 1 negative per positive, entity vectors renormalised each epoch |
| Evaluation | Filtered tail ranking over all 27 entities; MRR, Hits@1/3/10; random-ranking baseline from 10,000 simulations |
---
## 5. Results accuracy
"Verified" is what this project measured by running the code (test triples n=37, seed 42). **The verified result is MRR 0.4384 and Hits@10 0.9730, against a random-ranking baseline of MRR 0.1441 and Hits@10 0.3708.**
| Metric | TransE-style (verified) | Random-ranking baseline |
|---|---|---|
| MRR | **0.4384** | 0.1441 |
| Hits@1 | 0.1622 (6/37) | 0.0370 |
| Hits@3 | 0.5405 (20/37) | 0.1111 |
| Hits@10 | 0.9730 (36/37) | 0.3708 |
Full table: `outputs/tables/model_comparison.csv`. Per-triple results: `outputs/tables/link_prediction_test.csv`.
The model beats random ranking clearly on every metric — but read the numbers with the caveats in §8: there are only 37 test triples and 27 entities, so Hits@10 is easy (a random ranker already lands in the top 10 more than a third of the time) and one triple changing rank moves Hits@1 by 2.7 points. MRR is the informative number here, not Hits@10.
**Trust finding (stated plainly — the headline claim does NOT hold):** a higher trust score does not mean a better predicted rank. Spearman correlation between trust and rank is **+0.172** (higher trust goes with slightly *worse* rank, the opposite of the hoped direction), Pearson correlation between trust and reciprocal rank is **−0.1869**, and the 36 test triples ranked in the top 10 average 0.4809 trust while the single triple outside the top 10 averages 0.5187. With only one miss the comparison is nearly vacuous, but nothing in this run supports using the trust score as a predictor of link-prediction quality. Trust here measures how much row-level data supports a triple, not how confidently the embedding can predict it.
---
## 6. Model validation
### 6.1 3-fold cross-validation (all 198 triples, 150 epochs per fold)
Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 |
|---|---|---|---|
| MRR | 0.4324 | 0.3920 | 0.4392 |
**Mean MRR 0.4212, std 0.0208.** The CV mean (0.4212) is close to the test MRR (0.4384), so the test result is not a lucky split.
### 6.2 Link prediction by relation (test triples)
Full table: `outputs/tables/link_prediction_by_relation.csv`. Chart: `outputs/figures/mrr_by_relation.png`.
| Relation | Test triples | MRR | Hits@10 |
|---|---|---|---|
| needs_K | 4 | 0.6750 | 1.0000 |
| needs_temperature | 4 | 0.5500 | 1.0000 |
| needs_ph | 4 | 0.5208 | 1.0000 |
| needs_N | 4 | 0.4875 | 1.0000 |
| needs_humidity | 4 | 0.4583 | 1.0000 |
| needs_P | 4 | 0.3750 | 1.0000 |
| similar_to | 9 | 0.3302 | 0.8889 |
| needs_rainfall | 4 | 0.2458 | 1.0000 |
Every relation has only 4–9 test triples, so per-relation MRR differences of ±0.2 are noise. The `similar_to` relation is the hardest (MRR 0.3302, the only Hits@10 miss), which makes sense: similarity is symmetric and the embedding has to place near-identical crops apart.
### 6.3 Training loss
Full table: `outputs/tables/transe_loss.csv`. Chart: `outputs/figures/transe_loss.png`. Total margin loss falls from 164.61 in the first epoch to 62.25 in the final epoch (300 epochs), but it is not monotone — it bounces between 54 and 67 in the last 150 epochs, which is expected for SGD with one negative sample per positive: the loss at any epoch depends on which negatives were drawn.
### 6.4 Trust vs rank
Full table: `outputs/tables/trust_vs_rank.csv`. Chart: `outputs/figures/trust_vs_rank.png`.
| Trust band | Triples | Mean rank | MRR | Hits@10 |
|---|---|---|---|---|
| ≤ 0.5 | 16 | 2.625 | 0.5438 | 1.0000 |
| 0.5–0.75 | 18 | 4.000 | 0.3484 | 0.9444 |
| 0.75–0.9 | 1 | 2.000 | 0.5000 | 1.0000 |
| > 0.9 | 2 | 3.000 | 0.3750 | 1.0000 |
Lower-trust triples rank *better* on average (mean rank 2.6 vs 4.0) — the opposite of what a trust-weighted model would want. See §5.
### 6.5 Embedding map (PCA of the 32-d vectors)
Chart: `outputs/figures/embedding_pca.png`. Coordinates: `outputs/tables/embedding_pca.csv`. Crops and level values separate in the first two principal components; the map is descriptive, not an evaluation.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (19 files)
| File | Content |
|---|---|
| `eda05_crop_counts.png` | Rows per crop (100 each) |
| `eda06_missing_values.png` | Missing values per column (none in any column) |
| `eda09_temperature_by_crop.png` | Mean temperature by crop |
| `eda10_humidity_by_crop.png` | Mean humidity by crop |
| `eda11_ph_by_crop.png` | Mean soil pH by crop |
| `eda12_rainfall_by_crop.png` | Mean rainfall by crop |
| `eda13_correlation_heatmap.png` | Correlation heatmap (growing-condition features) |
| `eda18_support_distribution.png` | Support distribution of needs_* triples |
| `eda20_nitrogen_vs_potassium.png` | Mean N vs mean K by crop |
| `eda21_temperature_vs_rainfall.png` | Mean temperature vs rainfall by crop |
| `eda22_ph_distribution.png` | Soil pH distribution |
| `eda23_rainfall_distribution.png` | Rainfall distribution |
| `eda24_crop_mean_cv.png` | Variation of crop means by feature |
| `eda25_crop_mean_profile.png` | Standardised crop-mean profile (22 × 7) |
| `cv_fold_mrr.png` | 3-fold CV MRR bars |
| `embedding_pca.png` | TransE entity embeddings (PCA) |
| `mrr_by_relation.png` | MRR by relation (test triples) |
| `transe_loss.png` | TransE training loss by epoch |
| `trust_vs_rank.png` | Trust score vs predicted rank (test triples) |
### Tables — `outputs/tables/` (20 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (numeric columns) |
| `missing_zero_counts.csv` | Literal NaNs and zero counts per column |
| `unique_counts.csv` | Unique values per column |
| `correlation_matrix.csv` | Full correlation matrix (growing-condition features) |
| `eda05_crop_counts.csv` | Rows per crop |
| `eda14_crop_means.csv` | Per-crop means (all 7 features) |
| `eda15_quintile_edges.csv` | Quintile bin edges per feature |
| `eda16_binned_levels.csv` | Binned level per crop and feature |
| `eda17_nearest_neighbours.csv` | Nearest neighbour per crop + cosine similarity |
| `eda24_crop_mean_cv.csv` | Coefficient of variation of crop means |
| `eda26_support_by_feature.csv` | Mean/min/max support per feature |
| `eda28_similar_pairs.csv` | All 44 similar_to pairs + cosine similarity |
| `kg_triples.csv` | All 198 triples with trust scores |
| `model_comparison.csv` | MRR, Hits@1/3/10 — TransE-style vs random-ranking baseline |
| `cv_table.csv` | 3-fold CV MRR per fold |
| `link_prediction_test.csv` | Per-triple rank, reciprocal rank, hits (test set) |
| `link_prediction_by_relation.csv` | MRR and Hits@10 by relation |
| `transe_loss.csv` | Training loss by epoch |
| `trust_vs_rank.csv` | Mean rank / MRR / Hits@10 by trust band |
| `embedding_pca.csv` | PCA coordinates of entity embeddings |
### Other files in this folder
| File | Content |
|---|---|
| `knowledge-graph-trust-scoring.ipynb` | **The notebook** — 39 code cells, 0 markdown cells, executed, no errors |
| `data/Crop_recommendation.csv` | The dataset (2,200 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **Tiny graph, noisy numbers.** 198 triples, 27 entities, 37 test triples. One triple moving rank changes Hits@1 by 2.7 points and MRR by up to 0.03. Nothing here is a precise measurement.
2. **Hits@10 is nearly meaningless at this size.** With 27 entities a random ranker already scores Hits@10 0.3708; the model's 0.9730 is good, but MRR (0.4384 vs 0.1441 random) is the number to quote.
3. **Trust does not predict rank.** §5 and §6.4: the trust score (data support) has no useful relationship with link-prediction rank in this run (Spearman +0.172, wrong direction). Do not use it as a confidence score for predictions.
4. **The graph is derived, not observed.** The triples are quintile bins of crop means, not facts from an agricultural knowledge base. A crop's level can flip if the bin edges move, and pH levels are weakly supported (mean support 0.249, EDA 26).
5. **similar_to is symmetric but modelled as directed.** TransE treats (a, similar_to, b) as a directed fact; the reverse triple is a separate fact the model must also learn.
6. **Only tail prediction is evaluated.** Head prediction (given relation + tail, find the head) is not measured.
7. **Not an agronomy tool.** This is a learning / portfolio notebook. Its crop-condition levels must not be used to choose what to plant.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 49-knowledge-graph-trust-scoring
# 2. Use the project Python environment (pandas, matplotlib, scikit-learn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
knowledge-graph-trust-scoring.ipynb \
--output knowledge-graph-trust-scoring.ipynb \
--ExecutePreprocessor.timeout=1200
```
The notebook reads `data/Crop_recommendation.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is about a minute.
---

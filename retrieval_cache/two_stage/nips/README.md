# NeurIPS two-stage retrieval evaluation

This supplementary GPT-6.2-Sol experiment covers 292 drug and cell-type queries across three random drug splits. The [two-stage prompts](../../../prompts/two_stage/README.md) accompany these results.

| Retrieval | Top-50 DEG R² | PrΔ | Direction accuracy |
|---|---:|---:|---:|
| Single | 0.7711 | 0.4822 | 66.95% |
| Verified | 0.7728 | 0.4863 | 66.84% |

[Three-split means](three_split_means.csv) give equal weight to each split. [Split scores](by_split.csv) include paired valid counts for each metric. R² was available for 87, 92 and 89 conditions respectively. The other metrics cover 94, 100 and 98 conditions. CSV accuracy values are fractions. Differences are verified minus single.

Two independent retrievals A and B used the same query and up to three candidates each. The verifier scored the union. Single uses A's confidence scores. Verified multiplies each A score by its consistency score (0, 0.5 or 1). B-only candidates are recorded but receive no prediction weight. Both runs normalized usable scores over training candidates and used the default prior when no usable score remained. The request specified temperature 0 and 4,096 output tokens. The API reported temperature 1, so the effective temperature is uncertain.

[Candidate scores](candidate_scores.csv) include both retrievals and consistency scores. [Query audit](paired_audit.csv) records changes in weights and metrics. [Paired conditions](paired_conditions.csv) contains both scores for each valid pair.

Each fold contains single and verified directories with predictor-ready similars_map.json, normalized candidate_weights.csv, query_status.csv, metadata and evaluation tables. Follow the [replay instructions](../../../README.md#neurips-retrieval-cache) using the selected map, the corresponding validation-best checkpoint, training library sizes and generation seed 2025.

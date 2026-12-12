# Two-stage retrieval

The [retrieval prompt](retrieval.txt) is sent twice for each query. Each request appends the drug name, cell type, canonical SMILES and a JSON list of allowed training drugs in that cell type. The [verification prompt](verification.txt) appends the same query followed by both complete replies. The default selector makes three calls per eligible query before retries. A custom batch template uses the single-pass parser.

The verifier assigns each selected candidate a consistency score of 0, 0.5 or 1. The predictor map retains candidates from the first retrieval with a positive product of confidence and consistency. The second retrieval supplies independent evidence. Its additional candidates appear in the [candidate table](../../retrieval_cache/two_stage/nips/candidate_scores.csv).

The archived NeurIPS evaluation used GPT-6.2-Sol, K = 3, a requested temperature of 0 and a 4,096-token output limit. The provider reported temperature 1. The templates and scoring procedure are shared with the selector. Provider settings and fresh replies can vary. Use the [archived maps](../../retrieval_cache/two_stage/nips/README.md) for replay without API calls.

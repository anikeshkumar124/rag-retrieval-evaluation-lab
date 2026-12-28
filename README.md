# RAG Retrieval Evaluation Lab

A reproducible offline benchmark isolating the **retrieval** stage of retrieval-augmented generation (RAG). It compares three sparse retrieval configurations on an original, hand-authored computer-science corpus and explicit graded relevance judgments. No LLM, external service, API key, or private document is needed.

## Research question

How much does lexical retrieval deteriorate when query wording changes, and does reciprocal rank fusion improve robustness compared with a single ranker?

## Benchmark design

- 24 passages covering distributed systems, operating systems, privacy, ML evaluation, databases, and retrieval.
- 14 information needs, each with a literal query and a paraphrase.
- Explicit relevance labels: 3 = directly relevant, 1 = tangentially relevant, 0 = unjudged/non-relevant.
- Three methods: BM25 (k1=1.2, b=0.75), smoothed TF-IDF cosine, reciprocal rank fusion of the two (rank constant 60).
- Case-insensitive alphanumeric tokenization; no stemming, stop-word filtering, or synonym expansion.
- Evaluation: precision, recall, MRR and graded nDCG at a configurable cutoff.
- 2,000 seeded paired query-bootstrap draws for descriptive intervals on differences in nDCG against BM25.

The ranking drops zero-score documents and breaks score ties by document ID. Precision uses a fixed denominator k even if fewer than k documents are retrieved. Recall counts all positive relevance judgments; graded DCG uses gain 2^grade - 1 and logarithmic rank discount.

## Reproduce

Python 3.10 or newer. No pip packages required.

```sh
python -m unittest discover -s tests -v
python evaluate.py --k 5
```

The second command reads `data/benchmark.json` and writes the full measured report to `results/evaluation.json`, including per-query rankings, metrics, macro averages, and paired intervals. A different corpus can be supplied with `--dataset` using the same JSON schema.

## Default experiment results

Measured macro means on 14 information needs per query variant:

| Query variant | Ranker | nDCG@5 | MRR@5 | Recall@5 |
|---|---|---:|---:|---:|
| Literal | BM25 | .968 | 1.000 | .810 |
| Literal | TF-IDF | .968 | 1.000 | .810 |
| Literal | RRF | .968 | 1.000 | .810 |
| Paraphrase | BM25 | .633 | .696 | .631 |
| Paraphrase | TF-IDF | .638 | .702 | .631 |
| Paraphrase | RRF | .633 | .696 | .631 |

Lexical paraphrases reduced retrieval scores substantially. RRF did not improve the macro nDCG over BM25 in this controlled dataset; combining two similarly lexical rankers may offer limited complementarity. These results do not establish general performance on real user questions.

## Limitations and extensions

This is a small synthetic corpus with manually assigned judgments, not an established public retrieval benchmark. Query variants were authored along with the corpus, so they are not independent real-user samples. Ranker hyperparameters were not tuned, and document passages are short. Bootstrap intervals describe variability among this small query set rather than population-wide confidence. The lab evaluates retrieval only: it does not measure generated-answer faithfulness, unsupported claims, or end-to-end RAG accuracy.

Research extensions: independently annotate more diverse passages; add dense retrieval and query expansion; evaluate on a licensed public benchmark; report lexical overlap and hard negatives; compare latency-quality tradeoffs and generation faithfulness.

## Files

- `evaluate.py`: indexing, ranking, metrics and paired evaluation
- `data/benchmark.json`: original corpus, queries, relevance labels
- `tests/test_evaluate.py`: seven deterministic tests
- `results/evaluation.json`: actual benchmark output

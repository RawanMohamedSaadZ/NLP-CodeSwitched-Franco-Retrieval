# Retrieval for Code-Switched and Franco Queries

Natural Language Processing | Milestone 1 | German International University

**Author:** Rawan Zaghloul

## Research question
How does Arabic passage retrieval performance change when a question is written in Arabic script, Franco, or Arabic–English code-switching? Can contrastive fine-tuning on synthetic queries improve retrieval of Franco queries without harming the other forms?

## Dataset
- Source: [ARCD on Hugging Face](https://huggingface.co/datasets/hsseinmz/arcd), [original paper](https://aclanthology.org/W19-4612/). The Hugging Face dataset card lists the MIT licence. Upstream attribution and applicable licence notices apply to redistribution.
- Original splits: 693 training records and 702 validation records. The evaluation sample contains 60 records (59 distinct original question strings), each with three query forms, yielding 180 query instances. The search corpus contains 234 distinct validation passages.
- Sampling: remove missing and duplicate question–context pairs, select distinct contexts using seed 42, and merge reviewed variants using their original IDs.
- AI-assisted query drafts were edited by the student. Independent second-annotator validation and agreement have not been documented in the available results.
- For training, remove normalized validation questions and contexts from the original training split, select up to 100 distinct training contexts, and generate synthetic variants via character transliteration and lexical substitution. Training and evaluation use separate records. Exact-match filtering does not rule out near-duplicate leakage.

## Baselines
| Type | Model / Hugging Face ID |
|---|---|
| Lexical reference | BM25 (rank_bm25) |
| Text embedding | `intfloat/multilingual-e5-small` |
| Text embedding | `BAAI/bge-m3` |
| Contextual encoder reranker | `BAAI/bge-reranker-v2-m3` |
| Contextual encoder reranker | `Alibaba-NLP/gte-multilingual-reranker-base` |
| LLM reranker | `Qwen/Qwen3-Reranker-0.6B` (updated model-specific evaluation) |
| LLM relevance scorer | `Qwen/Qwen2.5-1.5B-Instruct` (custom yes/no prompt) |

Dense retrieval uses normalized embeddings and cosine similarity over 234 documents. All reranking runs use the same top-10 candidates from the original E5 model. The gold target is the original annotated passage; other valid passages may be counted as errors. The BM25 and other exact-score tie cases use the implementation's ranking order.

## Proposed method
Multilingual E5-small is fine-tuned on separate synthetic Arabic, Franco and code-switched query–passage pairs. The objective is cross-entropy over cosine scores (scaled by 20) with in-batch passages as negatives. Query variants for the same passage share its target. Pilot settings: seed 42, AdamW, learning rate 2e-5, two epochs, eight passages per batch, maximum sequence length 256.

## Run the project
1. Download `train-00000-of-00001.parquet` and `validation-00000-of-00001.parquet` from the [ARCD files directory](https://huggingface.co/datasets/hsseinmz/arcd/tree/main/plain_text).
2. Open `NLP_Retrieval_Project.ipynb` in Google Colab and select a T4 GPU (Runtime > Change runtime type). The implementation assumes a single Colab runtime and no paid API access.
3. Upload the two original Parquet files and `questions_reviewed.csv` when prompted. The reviewed CSV uses semicolon separation and UTF-8 in the student's run.
4. Install the runtime dependencies from `requirements.txt`. In a new Colab code cell after uploading the requirements file:
   ```python
   %pip install -r requirements.txt
   ```
   If dependency installation requires a runtime restart, restart before loading data.
5. Run cells in order. The step labels below refer to the implementation sequence, not fixed notebook cell numbers.

| Output | Notebook section / execution |
|---|---|
| `final_dataset.csv` | Dataset load, cleaning, sampling, reviewed CSV merge and save (Part 1) |
| `all_baselines.csv`, `all_baselines.png` | Run BM25, E5, BGE-M3, both encoder rerankers, both LLM scorers and the final graph (Part 2, Steps 4–20); rerun updated Qwen3 and graph in Step 35 |
| `synthetic_training.csv` | Steps 22–23: separate training data and synthetic variants |
| `before_finetuning.csv` | Step 24: `before_results = evaluate_e5(model)` before updating weights |
| `fine_tuned_e5/`, `training_loss.png` | Step 25: contrastive fine-tuning, save model and loss plot |
| `after_finetuning.csv`, `fine_tuning_comparison.csv`, `fine_tuning_comparison.png` | Steps 26–28: evaluate updated model and compare |
| `embedding_distance.csv`, `embedding_distance.png` | Step 30: fresh original E5 versus fine-tuned E5 |
| `final_evaluation_metrics.csv` | Step 31: combined E5 metrics |
| `error_analysis.csv` | Step 32: incorrect retrieval examples |
| `dataset_statistics.csv` | Step 33: statistics |
| `annotation_review.csv` | Step 34: annotation template; independent ratings and agreement are not documented in the available results |
| `requirements.txt` | Step 36: exact package versions from runtime |

## Initial experimental results
Recall@1 (%) from the experimental comparison table and final baseline graph:

| Model | Arabic | Franco | Code-switched |
|---|---:|---:|---:|
| BM25 | 55.00 | 5.00 | 31.67 |
| E5 | 75.00 | 15.00 | 70.00 |
| BGE-M3 | 83.33 | 16.67 | 78.33 |
| BGE reranker | 85.00 | 23.33 | 80.00 |
| GTE reranker | 80.00 | 21.67 | 68.33 |
| Updated Qwen3 (graph estimate) | ~86.67 | ~23.33 | ~78.33 |
| Qwen2.5 (graph estimate) | ~56.67 | ~10.00 | ~53.33 |

The Qwen values marked with `~` are estimates from the final plotted results. Exact values are recorded in the experimental CSV; that CSV was not available for independent verification during preparation of this documentation.

| Form | E5 Recall@1 before → after (%) | Recall@5 before → after (%) | MRR before → after |
|---|---|---|---|
| Arabic | 75.00 → 70.00 | 98.33 → 98.33 | 0.867391 → 0.823283 |
| Franco | 15.00 → 28.33 | 30.00 → 51.67 | 0.232973 → 0.386301 |
| Code-switched | 70.00 → 63.33 | 96.67 → 98.33 | 0.824101 → 0.785741 |

Franco Recall@1 improved by 13.33 percentage points (9 to 17 of 60 correct). Arabic and code-switched Recall@1 decreased. The mean cosine distances between equivalent query variants increased after training. The pilot therefore shows a targeted retrieval improvement, not a general improvement in semantic alignment or robustness.

## Limitations and future work
Small evaluation sample; one duplicated question; possible alternative relevant documents; approximate synthetic transliteration and lexical replacement; no confirmed independent annotation agreement yet; reranking restricted to top-10 candidates. Future work: natural Franco variants, multiple relevance labels, separate development tuning and repeated seeds.

## Related work
See `ACL_Report.pdf` and `references.md` for the five cited research papers.

## AI assistance and reproducibility
AI assistance (ChatGPT) was used for code generation and guidance, initial query variants, and drafting/editing the documentation and report. The experimental results were produced in the student's Google Colab runs. The documentation is based on the displayed outputs; the complete notebook and exported result files were not independently audited.

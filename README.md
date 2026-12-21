# Field Quality & Early-Warning Assistant

A RAG + ML system for automotive quality and after-sales engineers. It answers questions over vehicle complaint records with **citations**, **refuses when evidence is missing**, and **flags emerging defects** from complaint trends.

Designed around what German premium OEMs (BMW, Audi, Porsche) care about: runs **fully local** (no cloud APIs), has a **GDPR-friendly on-prem design**, and treats grounded answers and refusals as first-class behavior.

## Features
| Module | What it does | File |
|---|---|---|
| Ingestion | Loads NHTSA complaint flat files or a normalized CSV | `src/fqa/data.py` |
| Hybrid retrieval | BM25 + dense (LSA offline, or `bge-m3` via sentence-transformers), fused with Reciprocal Rank Fusion, metadata filters | `src/fqa/retrieval.py` |
| Grounded answers | Cited, extractive by default; local LLM via Ollama optional; refuses on weak evidence | `src/fqa/generate.py` |
| Component classifier | TF-IDF + logistic regression, with **per-make F1 comparison** (fairness-style check) | `src/fqa/classify.py` |
| Emerging-issue detection | Growth of complaints per make/model/component vs baseline, plus text themes | `src/fqa/emerging.py` |
| API / UI | FastAPI (`/ask`, `/emerging`) and Streamlit app | `src/fqa/api.py`, `app.py` |
| Evaluation | hit@k, precision@k, MRR, refusal rates, classifier gap | `src/fqa/evaluate.py` |

## Architecture
```
complaints (NHTSA / CSV) -> clean + normalize -> BM25 index + dense index
                                   |                      |
                          classifier / emerging     hybrid search (RRF) + filters
                                   |                      |
                                   +----> support check -> refuse OR cited answer (extractive / Ollama)
                                                          |
                                               FastAPI + Streamlit UI
```

## Quick start
```bash
pip install -r requirements.txt
export PYTHONPATH=src
python scripts/make_sample_data.py      # synthetic demo data
streamlit run app.py                    # UI
uvicorn fqa.api:app --reload            # API: /ask?q=...  /emerging
pytest -q                               # tests
python -m fqa.evaluate                  # evaluation report -> results/eval.json
```
Docker: `docker build -t fqa . && docker run -p 8501:8501 fqa`

## Using real NHTSA data
1. Download the complaints flat file from NHTSA's data page (https://www.nhtsa.gov/nhtsa-datasets-and-apis) and unzip the `.txt`.
2. Check column positions against NHTSA's definition document and adjust `NHTSA_COLS` in `data.py` if needed. The loader was written from the documented layout but **has not been tested against the real file**.
3. Run `FQA_DATA=data/raw/FLAT_CMPL.txt streamlit run app.py`. To focus on premium brands, filter makes in `load_dataset(path, makes=["BMW","AUDI","PORSCHE"])`.

Optional upgrades:
- Multilingual dense embeddings: `pip install sentence-transformers` and set `FQA_DENSE=st`.
- Local LLM answers: run Ollama and set `FQA_LLM=llama3.1` (answers are still built only from retrieved records).

## Honest evaluation notes
The bundled dataset is **synthetic** (`src/fqa/synthetic.py`) so the project runs offline. Its text is templated, so retrieval and classification scores are all ~1.0 and **do not say anything about real-world performance**. They only confirm the pipeline works. The one meaningful synthetic check is that the planted Audi E-TRON battery-drain surge is detected as the top emerging issue.

Known limitations:
- The emerging-issue detector is a simple rate-ratio heuristic. On the synthetic data it also flags a few low-count groups that are random noise. A real version needs a proper statistical test (e.g., Poisson), normalization by sales volume, and seasonality handling.
- NHTSA complaints are self-reported US data, so they are biased and not a measure of true failure rates.
- Real evaluation still needs a **hand-labeled query set on real data**. This is the main to-do (see roadmap).

## Roadmap
- [ ] Run on real NHTSA data and build a hand-labeled test set of 50-100 questions
- [ ] Report real recall@k / faithfulness (e.g., RAGAS) and BM25 vs dense vs hybrid ablation
- [ ] German query set (30-50) comparing `bge-m3` vs `multilingual-e5`
- [ ] Per-make classifier fairness analysis on real data
- [ ] Poisson-based emerging-issue test, plus recalls/TSB linkage
- [ ] Aviation module: FAA/EASA Airworthiness Directives as a second knowledge base

## License
MIT

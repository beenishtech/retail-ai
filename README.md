# Retail Multi-Agent AI System

## Architecture
![architecture](architecture.png)

## Setup (Python 3.10+)
    pip install -r requirements.txt
    cp .env.example .env        # Windows: copy .env.example .env
Put **one** key in `.env`: `GEMINI_API_KEY` or `GROQ_API_KEY` (if both, the other is the fallback).
Run all commands from this folder.

    python analysis.py          # Task 1: cleaning, metrics, classification, charts
    python agents.py --demo     # all example queries
    python agents.py            # interactive chat
    streamlit run app.py        # live demo UI

## Structure
| File | Contents |
|---|---|
| analysis.py | Cleaning, EDA, revenue, rule-based classification, defect rates, charts |
| rag.py | Chunking, embeddings, ChromaDB, retrieval, cited answers |
| agents.py | Manager, Data Analyst, Classification, Knowledge, Recommendation agents |
| llm.py | Gemini / Groq REST client with automatic model selection and fallback |
| app.py | Streamlit demo |
| outputs/ | predictions.csv, classified_reviews.csv, metrics CSVs, charts |

## Design
- Numbers always come from pandas, never from the LLM.
- The LLM is used only for policy answers, recommendations and unclear queries, and repeated
  questions are cached, so free-tier usage stays low.
- Classification is keyword rules: the 1,200 reviews contain only 25 distinct sentences.
- Embeddings are local (all-MiniLM-L6-v2, downloaded on first run; TF-IDF if the download fails).
- Without a key or internet for the LLM, policy questions return the retrieved passages with citations.
- Unsupported questions are answered with "not enough information".

## Assumptions
- Revenue = units x price x (1 - discount), Completed orders only.
- Defect complaint rate = defect reviews / non-cancelled orders of that product.
- Investigation priority = 50% defect rate + 20% return rate + 30% revenue (scaled).

## Results (Jan-Jun 2026)
- 15 duplicates removed; 5,000 orders; net revenue PKR 96,508,360.
- Top revenue: Cooler (PKR 24,508,150). Best month: June.
- Most defect complaints and highest rate: Earbuds (37; 8.79%).

## Classification check
The rules were written with `data/examples.csv` as a guide, so matching those 25 rows is a sanity
check and not an independent accuracy score. The examples are not part of `predictions.csv`.

## Live demo order
1. Dashboard tab. 2. Highest revenue. 3. Most defects. 4. Refund policy.
5. Defective earbuds after five days. 6. Which to investigate first. 7. Dubai shipping (insufficient information).

# Hybrid Search Proof of Concept

This project is a small Proof of Concept (PoC) that demonstrates a **hybrid search approach** combining keyword-based search and semantic search for construction-related documents.

The goal is to support both:
- Exact technical queries (e.g. regulation codes, material specifications)
- Natural language, intent-based queries from field users

---

## Problem Statement

In real-world construction environments, users search documents in two ways:

1. **Exact queries**
   - Examples: "ASTM C150 cement", "OSHA 1926.501"
   - Require precise keyword matching

2. **Natural language queries**
   - Examples: "what do we do if concrete freezes?"
   - Require understanding the intent, not just matching words

Using only keyword search or only semantic search is insufficient.  
This PoC demonstrates how combining both methods improves search relevance.

---

## Approach

The solution uses three steps:

### 1. Keyword Search
- Implemented using **TF-IDF + cosine similarity**
- Effective for exact terms, acronyms, and numeric identifiers

### 2. Semantic Search
- Implemented using **sentence-transformers** embeddings
- Captures meaning-based similarity between queries and documents

### 3. Hybrid Search (Reciprocal Rank Fusion)
- Results from keyword and semantic search are combined using **Reciprocal Rank Fusion (RRF)**
- RRF merges ranked results without relying on raw score normalization
- Documents that rank well in both methods are prioritized

---

## Dataset

The PoC uses a small sample dataset (`documents.json`) containing construction-related documents such as:
- Safety regulations
- Incident reports
- Material specifications
- Procedure manuals
- Technical bulletins

Each document includes an `id`, `type`, and `content`.

---

## Test Scenarios

The script demonstrates hybrid search using two example queries:

1. **Keyword-heavy query**
   - Query: `specs for ASTM C150 cement`
   - Expected top result: Material specification document

2. **Semantic intent query**
   - Query: `what do we do if pouring concrete when it's freezing outside?`
   - Expected top result: Cold weather concreting procedure

---

## How to Run

```bash
pip install sentence-transformers scikit-learn numpy
python search_poc.py

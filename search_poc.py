import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


# -----------------------------
# Load Documents
# -----------------------------
def load_documents(path="documents.json"):
    with open(path, "r") as f:
        return json.load(f)


# -----------------------------
# Keyword Search (TF-IDF)
# -----------------------------
def keyword_search(query, documents, k=3):
    corpus = [doc["content"] for doc in documents]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus + [query])

    query_vector = tfidf_matrix[-1]
    doc_vectors = tfidf_matrix[:-1]

    scores = cosine_similarity(query_vector, doc_vectors)[0]
    ranked_indices = np.argsort(scores)[::-1][:k]

    return [(documents[i]["id"], scores[i]) for i in ranked_indices]


# -----------------------------
# Semantic Search (Embeddings)
# -----------------------------
def semantic_search(query, documents, model, doc_embeddings, k=3):
    query_embedding = model.encode([query])
    scores = cosine_similarity(query_embedding, doc_embeddings)[0]

    ranked_indices = np.argsort(scores)[::-1][:k]
    return [(documents[i]["id"], scores[i]) for i in ranked_indices]


# -----------------------------
# Reciprocal Rank Fusion (RRF)
# -----------------------------
def hybrid_search(query, documents, model, doc_embeddings, k=3, rrf_k=60):
    keyword_results = keyword_search(query, documents, k)
    semantic_results = semantic_search(query, documents, model, doc_embeddings, k)

    fusion_scores = {}

    for rank, (doc_id, _) in enumerate(keyword_results, start=1):
        fusion_scores[doc_id] = fusion_scores.get(doc_id, 0) + 1 / (rrf_k + rank)

    for rank, (doc_id, _) in enumerate(semantic_results, start=1):
        fusion_scores[doc_id] = fusion_scores.get(doc_id, 0) + 1 / (rrf_k + rank)

    ranked_docs = sorted(fusion_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked_docs[:k]


# -----------------------------
# Main Execution
# -----------------------------
if __name__ == "__main__":
    documents = load_documents()

    model = SentenceTransformer("all-MiniLM-L6-v2")
    doc_texts = [doc["content"] for doc in documents]
    doc_embeddings = model.encode(doc_texts)

    queries = [
        "specs for ASTM C150 cement",
        "what do we do if pouring concrete when it's freezing outside?"
    ]

    for query in queries:
        print("\nQuery:", query)
        results = hybrid_search(query, documents, model, doc_embeddings)
        for doc_id, score in results:
            print(f"  {doc_id} | Score: {score:.4f}")

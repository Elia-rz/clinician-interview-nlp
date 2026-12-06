"""KeyBERT extraction followed by per-question semantic K-means clustering."""

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .preprocessing import clean_for_keywords


def cluster_keywords(keywords: list[str], embeddings, n_clusters: int = 3, random_state: int = 42) -> list[dict]:
    """Preserve repeated phrase occurrences, cap k at distinct embeddings."""
    if n_clusters < 1:
        raise ValueError("n_clusters must be positive.")
    if not keywords:
        return []
    embeddings = np.asarray(embeddings, dtype=float)
    if embeddings.ndim != 2 or len(embeddings) != len(keywords):
        raise ValueError("One embedding vector is required per keyword occurrence.")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding vectors must be finite.")
    k = min(n_clusters, len(np.unique(embeddings, axis=0)))
    labels = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit_predict(embeddings)
    return [
        {"cluster_id": label, "suggested_theme_label": "", "keywords": [
            {"phrase": phrase, "count": count}
            for phrase, count in Counter(
                phrase for phrase, cluster in zip(keywords, labels) if int(cluster) == label
            ).most_common()
        ]}
        for label in range(k)
    ]


def run_keybert(data: pd.DataFrame, model_name: str = "all-MiniLM-L6-v2",
                top_n: int = 5, n_clusters: int = 3, random_state: int = 42) -> dict:
    if top_n < 1 or n_clusters < 1:
        raise ValueError("top_n and n_clusters must be positive.")
    from keybert import KeyBERT
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(model_name)
    extractor = KeyBERT(model=encoder)
    result = {"config": {"model": model_name, "top_n": top_n, "n_clusters": n_clusters,
                         "random_state": random_state, "ngram_range": [1, 3]}, "questions": {}}
    for question_id, group in data.groupby("Question_ID", sort=True):
        responses, pooled = [], []
        for row in group.itertuples(index=False):
            cleaned = clean_for_keywords(row.Response_Text)
            # KeyBERT returns [] for input with no eligible candidates.
            terms = extractor.extract_keywords(
                cleaned, keyphrase_ngram_range=(1, 3), stop_words="english", top_n=top_n
            ) if cleaned else []
            responses.append({"source_row": int(row.source_row), "keywords": [
                {"phrase": phrase, "similarity": float(score)} for phrase, score in terms
            ]})
            pooled.extend(phrase for phrase, _ in terms)
        clusters = cluster_keywords(pooled, encoder.encode(pooled), n_clusters, random_state) if pooled else []
        result["questions"][str(question_id)] = {
            "responses": responses, "n_keyword_occurrences": len(pooled),
            "n_clusters_actual": len(clusters), "clusters": clusters,
        }
    return result

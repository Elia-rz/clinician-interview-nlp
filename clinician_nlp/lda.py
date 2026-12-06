"""Per-question LDA with aligned coherence inputs and serializable results."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .preprocessing import merge_phrases, tokenize


@dataclass(frozen=True)
class LDAConfig:
    tokenizer: str = "simple"
    lemmatize: bool = False
    vectorizer: str = "count"
    ngram: str = "unigram"
    learning_method: str = "batch"
    learning_decay: float = 0.7
    n_topics: int = 3
    top_n: int = 15
    min_df: int = 1
    max_df: float = 1.0
    max_iter: int = 10
    random_state: int = 42

    def __post_init__(self):
        if self.tokenizer not in {"simple", "nltk", "spacy"}:
            raise ValueError("Unknown tokenizer.")
        if self.tokenizer == "simple" and self.lemmatize:
            raise ValueError("Simple tokenization cannot lemmatize.")
        if self.vectorizer not in {"count", "tfidf"}:
            raise ValueError("Vectorizer must be count or tfidf.")
        if self.ngram not in {"unigram", "bigram", "trigram"}:
            raise ValueError("Unknown ngram setting.")
        if self.learning_method not in {"batch", "online"}:
            raise ValueError("Learning method must be batch or online.")
        if min(self.n_topics, self.top_n, self.min_df, self.max_iter) < 1:
            raise ValueError("Topic, word, document, and iteration counts must be positive.")
        if not 0 < self.max_df <= 1 or not 0.5 <= self.learning_decay <= 1:
            raise ValueError("max_df must be in (0,1]; learning_decay in [0.5,1].")


def original_grid(learning_method: str = "batch") -> list[LDAConfig]:
    """The original 72 labels; decay is redundant with batch learning."""
    return [
        LDAConfig(tokenizer=t, lemmatize=l, vectorizer=v, ngram=n,
                  learning_decay=d, learning_method=learning_method,
                  min_df=2, max_df=0.95)
        for t, l, v, n, d in product(
            ["nltk", "spacy"], [False, True], ["count", "tfidf"],
            ["unigram", "bigram", "trigram"], [0.5, 0.7, 0.9]
        )
    ]


def _coherence(topics: list[dict], documents: list[list[str]]) -> float | None:
    from gensim.corpora import Dictionary
    from gensim.models import CoherenceModel
    dictionary = Dictionary(documents)
    value = float(CoherenceModel(
        topics=[[entry["term"] for entry in topic["terms"]] for topic in topics],
        texts=documents, dictionary=dictionary, coherence="c_v", processes=1,
    ).get_coherence())
    return value if np.isfinite(value) else None


def run_lda(data: pd.DataFrame, config: LDAConfig, coherence: bool = False) -> dict:
    result = {"config": asdict(config), "questions": {}, "skipped": {}}
    for question_id, group in data.groupby("Question_ID", sort=True):
        question_id = str(question_id)
        pairs = [(int(row.source_row), tokenize(row.Response_Text, config.tokenizer, config.lemmatize))
                 for row in group.itertuples(index=False)]
        pairs = [(row, tokens) for row, tokens in pairs if tokens]
        if len(pairs) < 2:
            result["skipped"][question_id] = "Fewer than two usable responses."
            continue
        documents = merge_phrases([tokens for _, tokens in pairs], config.ngram)
        vectorizer_cls = CountVectorizer if config.vectorizer == "count" else TfidfVectorizer
        vectorizer = vectorizer_cls(
            tokenizer=str.split, token_pattern=None, lowercase=False,
            min_df=config.min_df, max_df=config.max_df,
        )
        try:
            matrix = vectorizer.fit_transform([" ".join(tokens) for tokens in documents])
        except ValueError as error:
            if any(marker in str(error) for marker in ["empty vocabulary", "After pruning", "max_df corresponds"]):
                result["skipped"][question_id] = "No vocabulary remains under the document-frequency filters."
                continue
            raise
        model = LatentDirichletAllocation(
            n_components=config.n_topics, learning_method=config.learning_method,
            learning_decay=config.learning_decay, random_state=config.random_state,
            max_iter=config.max_iter,
        )
        distribution = model.fit_transform(matrix)
        names = vectorizer.get_feature_names_out()
        topics = []
        for topic_id, weights in enumerate(model.components_):
            indices = weights.argsort()[::-1][:config.top_n]
            normalized = weights / weights.sum()
            topics.append({"topic_id": topic_id, "terms": [
                {"term": str(names[index]), "weight": float(normalized[index])}
                for index in indices
            ]})
        result["questions"][question_id] = {
            "n_responses": len(documents), "vocabulary_size": len(names), "topics": topics,
            "document_topics": [
                {"source_row": row, "probabilities": [float(p) for p in probs]}
                for (row, _), probs in zip(pairs, distribution)
            ],
            "average_topic_distribution": distribution.mean(axis=0).tolist(),
            "coherence_cv": _coherence(topics, documents) if coherence else None,
        }
    return result


def rank_runs(runs: dict[str, dict]) -> list[dict]:
    """Rank on the same finite-scored questions; report coverage explicitly."""
    if not runs:
        return []
    common = set.intersection(*[
        {qid for qid, question in run["questions"].items()
         if question["coherence_cv"] is not None and np.isfinite(question["coherence_cv"])}
        for run in runs.values()
    ])
    if not common:
        return []
    ranking = [{"run": name, "mean_coherence_cv": float(np.mean([
        run["questions"][qid]["coherence_cv"] for qid in sorted(common)
    ])), "common_question_ids": sorted(common), "n_questions_modeled": len(run["questions"])}
        for name, run in runs.items()]
    return sorted(ranking, key=lambda item: item["mean_coherence_cv"], reverse=True)

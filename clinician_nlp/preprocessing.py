"""Separate LDA tokenization from KeyBERT's phrase-preserving cleaning."""

import re
import string
from functools import lru_cache

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

FILLERS = {
    "want", "think", "thing", "like", "guess", "know", "actually", "got",
    "mean", "gon", "come", "say", "na", "yeah", "going", "really", "ve", "ll",
}


@lru_cache(maxsize=1)
def _spacy_model():
    import spacy
    return spacy.load("en_core_web_sm", disable=["parser", "ner"])


def tokenize(text: str, tokenizer: str = "simple", lemmatize: bool = False) -> list[str]:
    """Use a no-download demo tokenizer, or the project's NLTK/spaCy paths.

    Only alphabetic tokens are retained. NLTK lemmatization uses WordNet's noun
    default, as in the submitted notebook. No resources download on import.
    """
    text = text.lower().strip()
    if tokenizer == "simple":
        if lemmatize:
            raise ValueError("The simple tokenizer does not support lemmatization.")
        tokens = re.findall(r"[a-z]+", text)
        stops = set(ENGLISH_STOP_WORDS) | FILLERS
    elif tokenizer == "nltk":
        from nltk import word_tokenize
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        stops = set(stopwords.words("english")) | FILLERS
        tokens = [token for token in word_tokenize(text) if token.isalpha() and token not in stops]
        if lemmatize:
            wordnet = WordNetLemmatizer()
            tokens = [wordnet.lemmatize(token) for token in tokens]
    elif tokenizer == "spacy":
        from nltk.corpus import stopwords
        stops = set(stopwords.words("english")) | FILLERS
        tokens = [
            token.lemma_ if lemmatize else token.text
            for token in _spacy_model()(text)
            if token.is_alpha and token.text not in stops
        ]
    else:
        raise ValueError("Tokenizer must be simple, nltk, or spacy.")
    return [token for token in tokens if len(token) > 1 and token not in stops]


def merge_phrases(documents: list[list[str]], ngram: str) -> list[list[str]]:
    """Learn Gensim phrase joins within a question's responses."""
    if ngram == "unigram":
        return documents
    if ngram not in {"bigram", "trigram"}:
        raise ValueError("Ngram must be unigram, bigram, or trigram.")
    from gensim.models.phrases import Phrases, Phraser
    bigram = Phraser(Phrases(documents, min_count=2, threshold=10))
    documents = [list(bigram[doc]) for doc in documents]
    if ngram == "trigram":
        trigram = Phraser(Phrases(documents, min_count=2, threshold=10))
        documents = [list(trigram[doc]) for doc in documents]
    return documents


def clean_for_keywords(text: str) -> str:
    import contractions
    text = contractions.fix(text.lower())
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|https?://\S+|www\.\S+", " ", text)
    text = text.translate(str.maketrans({char: " " for char in string.punctuation}))
    return re.sub(r"\s+", " ", text).strip()

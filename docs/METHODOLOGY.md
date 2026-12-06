# Methods and refactoring notes

## Original analysis

The CS 584 project compared LDA with KeyBERT plus semantic K-means clustering on interviews with 11 clinicians about an explainable AI decision support system. The notebooks analyze responses grouped by interview question and request three topics or clusters per question. KeyBERT extracts up to five unigram/bigram/trigram phrases per response. Cluster interpretation and descriptive theme names are human tasks.

The LDA grid contains 2 tokenizers × 2 lemmatization choices × 2 vectorizers × 3 phrase settings × 3 learning-decay values = **72 labeled runs**. The original selected setting uses spaCy, lemmatization, TF-IDF, learned trigrams, and decay 0.5.

## What this repository changes

| Area | Supplied implementation | Repository implementation |
| --- | --- | --- |
| Saved notebook content | Participant rows, excerpts, keyword outputs, images | All outputs cleared; new walkthroughs default to invented data |
| Code organization | Modeling and setup embedded in notebook cells | Shared importable modules, CLI, and notebook walkthroughs |
| Unused BERT tokenization | Tokenized responses but did not feed those tensors into KeyBERT | Removed; KeyBERT and clustering share an explicit sentence-transformer model |
| Question labels | Keyword loop labeled groups with enumeration positions | Uses the real `Question_ID` throughout |
| Few keywords | Fixed three-cluster request | Caps cluster count at distinct embedding vectors; empty groups get no clusters |
| Phrase fitting | Gensim collocations learned across all questions | Learned separately within each question's responses |
| Coherence corpus | Raw whitespace-split corpus reused for differently preprocessed runs | Uses the exact tokenized, lemmatized, phrase-merged responses for that question and run |
| Coherence ranking | Averages whatever questions survived each run | Uses only questions with finite scores shared by all compared runs; records coverage |
| LDA plotting | Selected top word labels but unrelated trailing component weights | Uses matching sorted indices and normalized term weights |
| Top terms | Ascending within the selected top words | Descending by normalized topic-term weight |
| Preprocessing | Some punctuation could survive; broad errors printed raw responses | Alphabetic LDA tokens; errors do not print response text; keyword cleaner removes full emails |
| Downloads | Resource downloads and pip installation mixed into execution | Optional installation and explicit resource commands; no downloads on module import |
| Storage | Results written to the working directory | Explicit output directory, ignored by Git, with run settings and package versions |

This is an adaptation, not a byte-for-byte archive or exact reproduction. Changing preprocessing, phrase-fitting scope, coherence inputs, K-means initialization, or package versions can change results. The original private-study results are not bundled.

## LDA details

The default synthetic example uses a simple regex tokenizer, scikit-learn stopwords plus the original filler list, count vectors, batch LDA, three topics, and seed 42. It uses `min_df=1` and `max_df=1.0` so the tiny example can run without optional downloads. Research settings use NLTK or spaCy with the original filler list. The original grid uses `min_df=2`, `max_df=0.95`, three topics, and 15 top terms as implemented in the supplied notebook.

Gensim learns phrase joins using `min_count=2` and `threshold=10`. Tokens are joined with underscores and kept intact by the vectorizer. A trigram setting may produce no joined trigrams if the evidence is weak. NLTK WordNet lemmatization keeps the original noun-default behavior; it is not POS-aware lemmatization.

Batch learning ignores `learning_decay`, so the original 72-label grid has only 24 effective settings. Online learning is exposed as an explicit alternative, not silently substituted. See the [official LDA parameter documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.LatentDirichletAllocation.html).

Count vectors provide the natural word-count input for LDA. TF-IDF is retained as an experimental comparison to the course implementation; its nonnegative weights are not literal counts under the generative model. There is no held-out prediction evaluation here. `c_v` is an in-sample descriptive coherence measure, computed with Gensim from the same processed question corpus. Small corpora can yield unstable or nonfinite scores; nonfinite values are written as null and excluded from ranking. Rankings report the intersection of scorable question IDs; if this intersection is empty, there is no ranking. Compare coverage as well as scores.

## KeyBERT details

Responses are lowercased, contractions expanded, URLs/emails removed, punctuation replaced with spaces, and whitespace normalized. KeyBERT extracts up to five phrases of one to three words. `all-MiniLM-L6-v2` is explicitly loaded for both extraction and clustering. Keyword cosine similarity is retained; it is not a calibrated probability.

Phrase occurrences are pooled by actual question ID, embedded, and clustered with K-means (`n_init=10`, seed 42). Repeated phrases remain repeated observations, preserving their influence on clustering. Cluster output summarizes phrase counts and leaves `suggested_theme_label` empty for human interpretation. Cluster numbers are arbitrary and should not be compared across runs as stable theme identifiers.

## Boundaries

- The supplied code implements topic modeling and keyword clustering, not a trained sentiment classifier, despite broader ideas mentioned in the report.
- Neither approach produces validated qualitative themes without researcher review.
- Three topics/clusters was an analysis choice, not an empirically established optimum.
- Keyword similarity, coherence, and clinical trust are different quantities.
- The report's small-sample qualitative preference for KeyBERT does not establish general superiority.
- The fictional data test software behavior only; they cannot substantiate study conclusions.
- Default model names are not pinned model revisions. Preserve downloaded model revisions and an environment lock for archival study reproduction.

References: [KeyBERT API](https://maartengr.github.io/KeyBERT/api/keybert.html), [Gensim coherence](https://radimrehurek.com/gensim/models/coherencemodel.html).

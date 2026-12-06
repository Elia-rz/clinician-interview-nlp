# NLP-Assisted Analysis of Clinician Interviews

Explore interview responses about trust, explainability, and clinical AI using **Latent Dirichlet Allocation (LDA)** and **KeyBERT keyword extraction with semantic K-means clustering**.

This repository adapts a **CS 584 Natural Language Processing final project** by **Elia Rezaeian and Ehsan Ghorbani**. The original work analyzed interviews with 11 clinicians who interacted with an AI-based clinical decision support system for breast cancer diagnosis. The public example here is entirely synthetic.

## What the project does

| Approach | Workflow | Output |
| --- | --- | --- |
| LDA | Tokenize responses, optionally lemmatize and learn phrases, vectorize, fit topics per question | Ranked topic terms, response-topic probabilities, optional c_v coherence and plots |
| KeyBERT + K-means | Extract up to five 1–3 word phrases per response, embed phrases, cluster within each question | Keyword similarity scores, phrase clusters, optional word clouds |
| LDA experiment sweep | Compare tokenizers, lemmatization, vectorization, phrase settings, and learning decay | Per-run results and optional rankings on a shared set of questions |

These are exploratory aids to qualitative analysis. Researchers interpret the outputs and assign theme names. The code does not automatically validate themes or provide clinical recommendations.

## Quick start on macOS or Linux

Use Python 3.10 or newer. Open Terminal in the extracted repository folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m clinician_nlp lda --plots
```

The default command uses `data/example/synthetic_interviews.csv`. It runs a lightweight count-based LDA example without transformer downloads or NLTK/spaCy resources. Results appear in `outputs/lda_topics.json` and figures in `outputs/lda_figures/`.

On Windows, activate with `.venv\Scripts\activate` instead. All subsequent commands are the same.

## Run the semantic approach

```bash
python -m pip install -e ".[semantic]"
python -m clinician_nlp keybert --plots
```

The first run downloads the `all-MiniLM-L6-v2` model and requires internet access. Inference uses a locally loaded sentence transformer; this code does not call a hosted text-generation API. A GPU is optional. Run the synthetic demo before using any private data.

## Run the research variants

```bash
python -m pip install -e ".[research]"
python -m nltk.downloader punkt punkt_tab stopwords wordnet
python -m spacy download en_core_web_sm
```

One setting similar to the report's selected configuration:

```bash
python -m clinician_nlp lda --tokenizer spacy --lemmatize --vectorizer tfidf --ngram trigram --min-df 2 --max-df 0.95 --learning-decay 0.5 --coherence --plots
```

The original 72-label experimental grid:

```bash
python -m clinician_nlp sweep --coherence
```

**Learning decay has no effect in batch LDA.** The original grid therefore has 24 distinct effective settings across 72 labels. To run an explicitly different experiment where decay is active:

```bash
python -m clinician_nlp sweep --learning-method online --coherence --output outputs/online_sweep
```

The sweep uses its own fixed grid; `--tokenizer`, `--topics`, `--min-df`, and other single-LDA settings do not change it. `--input`, `--output`, `--seed`, `--learning-method`, and `--coherence` do apply. Phrase merging uses Gensim's learned collocations, so selecting trigram does not guarantee that a three-word phrase will be learned from a small corpus.

## Use your own data locally

The minimum CSV schema is:

| Column | Meaning |
| --- | --- |
| `Question_ID` | Question identifier; IDs need not be consecutive or numeric |
| `Response_Text` | One response to that question |

Extra columns are ignored. Blank IDs and responses are dropped. Outputs identify responses by their original data-row position, excluding the CSV header.

```bash
mkdir -p data/private
# Place your approved, de-identified CSV in data/private/ using Finder.
python -m clinician_nlp lda --input data/private/interviews.csv --plots
```

The original transcripts, names, participant attributes, report, and saved notebook outputs are not distributed. Real data and generated results are ignored by Git. Review outputs before sharing: extracted phrases and word clouds can still reveal source content. See [data guidance](data/README.md).

## Notebooks

```bash
python -m pip install -e ".[notebooks]"
python -m jupyter lab
```

- [LDA_models.ipynb](notebooks/LDA_models.ipynb): executable synthetic LDA demo and optional research settings.
- [KeyBERT_model.ipynb](notebooks/KeyBERT_model.ipynb): keyword extraction, clustering, and word clouds; requires semantic extras.

Both are cleaned, reorganized adaptations of the supplied notebooks. They import the shared Python code, contain no saved outputs, and locate the repository from either its root or `notebooks/`.

## Repository structure

```text
clinician_nlp/       Reusable loading, preprocessing, modeling, plotting, and CLI code
notebooks/          Clean analysis walkthroughs
data/example/       Fictional demonstration responses only
docs/               Methods, changes, verification, and upload instructions
tests/              Data handling, modeling, clustering, and ranking checks
.github/workflows/  Core checks for GitHub Actions
pyproject.toml      Package metadata and dependency groups
requirements.txt    Minimal installation shortcut
```

## Interpretation and reproducibility

The report qualitatively favored KeyBERT's phrase outputs for interpretation in this small dataset. This is not a benchmark demonstrating general superiority. There are no validated theme labels or classification-accuracy claims here. LDA coherence and human judgments of keyword clusters answer different questions.

The public demo cannot reproduce private-study findings. The refactor also corrects several implementation issues, so historical coherence scores should not be treated as directly comparable. See [methodology and changes](docs/METHODOLOGY.md) for the exact scope and [verification](docs/VERIFICATION.md) for what was run.

```bash
python -m unittest discover -s tests -v
```

A fixed random seed is used, and each CLI run records installed package versions. Dependency ranges are not a lockfile. For a study run, use a separate output directory and preserve its metadata, model revision, input version, and environment:

```bash
python -m pip freeze > outputs/environment.txt
```

## Credits and reuse

Original course project: Elia Rezaeian and Ehsan Ghorbani, Stevens Institute of Technology, CS 584. This distribution packages and refactors the supplied project code. No license is selected on behalf of the authors; agree on a license and confirm permission for all materials before granting reuse rights.

Official method references: [scikit-learn LDA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.LatentDirichletAllocation.html), [KeyBERT](https://maartengr.github.io/KeyBERT/), [Gensim coherence](https://radimrehurek.com/gensim/models/coherencemodel.html).

See [GitHub upload instructions](docs/GITHUB_UPLOAD.md) to publish the folder.

# Verification and remaining limits

## Completed locally

- Built and installed the package in editable mode with `--no-deps --no-build-isolation`, using the environment's existing core libraries.
- Passed all **14 unittest checks** in `tests/test_pipeline.py`.
- Executed all LDA notebook code cells from the `notebooks/` working directory, using the synthetic CSV. This was source-cell execution, not a Jupyter kernel run.
- Generated per-question LDA JSON, six figures, and run metadata through the CLI integration check.
- Visually inspected a generated topic-term figure for matched labels, weights, and legible layout.
- Checked CLI help, clean notebook output fields, and the release archive contents.

The tests cover missing/blank input, ignoring extra identifier columns, real question-ID preservation, topic probability normalization, descending term weights, insufficient vocabulary, short groups, experimental grid size, common-question ranking, coherence-input alignment, duplicate phrase handling, small/degenerate clusters, and JSON/plot generation.

## Not completed in this environment

- Actual KeyBERT/sentence-transformer model download and inference. Its grouping/control-flow test uses fake extractor and encoder classes; it does not validate learned keyword quality.
- NLTK/spaCy language-resource downloads, Gensim phrase learning, actual Gensim c_v calculation, and the full 72-label sweep. The coherence-alignment test replaces the scorer to inspect its inputs.
- A full clean-environment installation of all optional dependency groups.
- Reproduction of the original study's results, which requires the private dataset and a documented original environment.
- Remote GitHub publication or a run of GitHub Actions. The workflow is supplied for execution after upload.

These limits are separate from the successful core demo. Run the optional methods first on the included synthetic data in your own environment before using them for a study.

## Core environment used

Python 3.12; NumPy 2.3.5; pandas 2.2.3; SciPy 1.17.0; scikit-learn 1.8.0. Dependency ranges in `pyproject.toml` permit other versions; they are not an exact environment lock.

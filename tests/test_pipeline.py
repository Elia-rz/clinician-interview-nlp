"""Core behavior checks with synthetic input and no network calls."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from clinician_nlp.cli import main
from clinician_nlp.data import load_interviews
from clinician_nlp.keywords import cluster_keywords, run_keybert
from clinician_nlp.lda import LDAConfig, original_grid, rank_runs, run_lda

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/example/synthetic_interviews.csv"


class DataTests(unittest.TestCase):
    def test_blank_rows_and_extra_identifiers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text('Question_ID,Response_Text,Dr_Names\n9,clear explanation,excluded\n,missing question,excluded\n9,  ,excluded\n2,another response,excluded\n')
            frame = load_interviews(path)
        self.assertEqual(frame["source_row"].tolist(), [1, 4])
        self.assertEqual(frame["Question_ID"].tolist(), ["9", "2"])
        self.assertNotIn("Dr_Names", frame.columns)

    def test_missing_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text("wrong\nvalue\n")
            with self.assertRaisesRegex(ValueError, "Missing required"):
                load_interviews(path)


class LDATests(unittest.TestCase):
    def test_real_ids_distributions_and_sorted_weights(self):
        result = run_lda(load_interviews(SAMPLE), LDAConfig())
        self.assertEqual(set(result["questions"]), {"Q2", "Q5", "Q9"})
        self.assertFalse(result["skipped"])
        for question in result["questions"].values():
            self.assertEqual(question["n_responses"], 6)
            for row in question["document_topics"]:
                self.assertAlmostEqual(sum(row["probabilities"]), 1.0)
            for topic in question["topics"]:
                weights = [term["weight"] for term in topic["terms"]]
                self.assertEqual(weights, sorted(weights, reverse=True))
                self.assertTrue(all(0 <= weight <= 1 for weight in weights))

    def test_empty_vocabulary_is_reported(self):
        from dataclasses import replace
        result = run_lda(load_interviews(SAMPLE), replace(LDAConfig(), min_df=100))
        self.assertFalse(result["questions"])
        self.assertEqual(len(result["skipped"]), 3)

    def test_short_question_is_skipped(self):
        frame = load_interviews(SAMPLE).iloc[:1]
        result = run_lda(frame, LDAConfig())
        self.assertIn("Q2", result["skipped"])

    def test_original_grid_size_and_settings(self):
        grid = original_grid()
        self.assertEqual(len(grid), 72)
        self.assertEqual({c.min_df for c in grid}, {2})
        self.assertEqual({c.learning_method for c in grid}, {"batch"})
        self.assertEqual(len({(c.tokenizer, c.lemmatize, c.vectorizer, c.ngram) for c in grid}), 24)

    def test_rankings_use_identical_question_coverage(self):
        runs = {
            "a": {"questions": {"2": {"coherence_cv": 0.2}, "9": {"coherence_cv": 0.99}}},
            "b": {"questions": {"2": {"coherence_cv": 0.4}}},
        }
        ranked = rank_runs(runs)
        self.assertEqual([row["run"] for row in ranked], ["b", "a"])
        self.assertTrue(all(row["common_question_ids"] == ["2"] for row in ranked))
        runs["b"]["questions"]["2"]["coherence_cv"] = float("nan")
        self.assertEqual(rank_runs(runs), [])

    def test_coherence_receives_processed_question_tokens(self):
        seen = []
        def score(topics, documents):
            seen.append(documents)
            vocabulary = set(token for document in documents for token in document)
            self.assertTrue(all(term["term"] in vocabulary for topic in topics for term in topic["terms"]))
            return 0.5
        with patch("clinician_nlp.lda._coherence", side_effect=score):
            result = run_lda(load_interviews(SAMPLE), LDAConfig(), coherence=True)
        self.assertEqual(len(seen), 3)
        self.assertTrue(all(len(documents) == 6 for documents in seen))
        self.assertTrue(all(q["coherence_cv"] == 0.5 for q in result["questions"].values()))


class ClusterTests(unittest.TestCase):
    def test_caps_cluster_count_and_preserves_duplicates(self):
        result = cluster_keywords(["image", "image", "workflow"], [[0, 1], [0, 1], [1, 0]], 3)
        self.assertEqual(len(result), 2)
        counts = {entry["phrase"]: entry["count"] for cluster in result for entry in cluster["keywords"]}
        self.assertEqual(counts, {"image": 2, "workflow": 1})
        self.assertEqual(cluster_keywords([], [], 3), [])

    def test_all_identical_embeddings(self):
        result = cluster_keywords(["same", "same"], [[1, 2], [1, 2]], 3)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["keywords"][0]["count"], 2)

    def test_invalid_embeddings(self):
        with self.assertRaises(ValueError):
            cluster_keywords(["phrase"], [[float("nan"), 0]])

    def test_keybert_control_flow_without_model_download(self):
        # This checks grouping and result handling, NOT actual model inference.
        from types import SimpleNamespace
        class Encoder:
            def __init__(self, model):
                pass
            def encode(self, phrases):
                return np.tile([1., 0.], (len(phrases), 1))
        class Extractor:
            def __init__(self, model):
                pass
            def extract_keywords(self, text, **kwargs):
                return [("invented phrase", 0.6)]
        with patch.dict("sys.modules", {
            "keybert": SimpleNamespace(KeyBERT=Extractor),
            "sentence_transformers": SimpleNamespace(SentenceTransformer=Encoder),
        }), patch("clinician_nlp.keywords.clean_for_keywords", side_effect=lambda text: text.lower()):
            result = run_keybert(load_interviews(SAMPLE))
        self.assertEqual(set(result["questions"]), {"Q2", "Q5", "Q9"})
        self.assertTrue(all(q["n_clusters_actual"] == 1 for q in result["questions"].values()))


class CLITests(unittest.TestCase):
    def test_demo_writes_json_metadata_and_plots(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            main(["lda", "--input", str(SAMPLE), "--output", str(output), "--plots"])
            topics = json.loads((output / "lda_topics.json").read_text())
            self.assertEqual(len(topics["questions"]), 3)
            self.assertEqual(len(list((output / "lda_figures").glob("*.png"))), 6)
            metadata = json.loads((output / "lda_run_metadata.json").read_text())
            self.assertEqual(metadata["rows_loaded"], 18)
            self.assertIn("scikit-learn", metadata["package_versions"])

    def test_notebooks_contain_no_executed_output(self):
        for path in (ROOT / "notebooks").glob("*.ipynb"):
            notebook = json.loads(path.read_text())
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    self.assertEqual(cell["outputs"], [])
                    self.assertIsNone(cell["execution_count"])


if __name__ == "__main__":
    unittest.main()

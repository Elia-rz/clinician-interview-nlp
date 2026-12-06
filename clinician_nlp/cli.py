"""Small command-line interface; run from the repository root."""

import argparse
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .data import load_interviews
from .lda import LDAConfig, original_grid, rank_runs, run_lda


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["lda", "keybert", "sweep"])
    parser.add_argument("--input", type=Path, default=Path("data/example/synthetic_interviews.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--tokenizer", choices=["simple", "nltk", "spacy"], default="simple")
    parser.add_argument("--lemmatize", action="store_true")
    parser.add_argument("--vectorizer", choices=["count", "tfidf"], default="count")
    parser.add_argument("--ngram", choices=["unigram", "bigram", "trigram"], default="unigram")
    parser.add_argument("--learning-method", choices=["batch", "online"], default="batch")
    parser.add_argument("--learning-decay", type=float, default=0.7)
    parser.add_argument("--topics", type=int, default=3)
    parser.add_argument("--min-df", type=int, default=1)
    parser.add_argument("--max-df", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--coherence", action="store_true", help="Calculate c_v (requires research extras).")
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--keywords", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        data = load_interviews(args.input)
        if args.method == "lda":
            config = LDAConfig(
                tokenizer=args.tokenizer, lemmatize=args.lemmatize, vectorizer=args.vectorizer,
                ngram=args.ngram, learning_method=args.learning_method, learning_decay=args.learning_decay,
                n_topics=args.topics, min_df=args.min_df, max_df=args.max_df, random_state=args.seed,
            )
            result = run_lda(data, config, coherence=args.coherence)
            write_json(args.output / "lda_topics.json", result)
            if args.plots:
                from .plots import plot_lda
                plot_lda(result, args.output / "lda_figures")
            print(f"Modeled {len(result['questions'])} questions; skipped {len(result['skipped'])}.")
        elif args.method == "keybert":
            from .keywords import run_keybert
            result = run_keybert(data, args.model, args.keywords, args.topics, args.seed)
            write_json(args.output / "keybert_clusters.json", result)
            if args.plots:
                from .plots import plot_wordclouds
                plot_wordclouds(result, args.output / "keybert_figures")
        else:
            # The sweep defines its own original grid; single-LDA knobs do not apply.
            if args.learning_method == "batch":
                print("Batch learning ignores decay; the 72 labels contain 24 distinct settings.")
            runs = {}
            for index, config in enumerate(original_grid(args.learning_method), 1):
                from dataclasses import replace
                config = replace(config, random_state=args.seed)
                run_name = f"run_{index:03d}"
                runs[run_name] = run_lda(data, config, coherence=args.coherence)
                write_json(args.output / "sweep" / f"{run_name}.json", runs[run_name])
                print(f"Completed {index}/72 settings.")
            ranking = rank_runs(runs)
            write_json(args.output / "sweep_ranking.json", ranking)
            result = {"runs": {name: run["config"] for name, run in runs.items()}}
            if args.coherence and not ranking:
                print("No common finite-scored questions; no ranking was produced.")
        packages = {}
        for name in ["numpy", "pandas", "scikit-learn", "gensim", "nltk", "spacy", "keybert", "sentence-transformers"]:
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                pass
        write_json(args.output / f"{args.method}_run_metadata.json", {
            "method": args.method, "input_filename": args.input.name,
            "rows_loaded": len(data), "package_versions": packages,
            "settings": result.get("config", result.get("runs", {})),
        })
        print(f"Saved results under {args.output}. Results may contain sensitive derived phrases.")
    except (ImportError, OSError, LookupError, ValueError) as error:
        # Avoid printing exception messages that may contain participant text.
        parser.exit(2, f"Analysis could not complete ({type(error).__name__}). Check the CSV schema, settings, optional dependencies, and downloaded resources.\n")


if __name__ == "__main__":
    main()

"""Save labeled figures without writing raw interview excerpts."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_lda(result: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, (question_id, question) in enumerate(result["questions"].items(), 1):
        fig, axes = plt.subplots(len(question["topics"]), 1,
                                 figsize=(9, 3 * len(question["topics"])), squeeze=False)
        for ax, topic in zip(axes[:, 0], question["topics"]):
            terms = list(reversed(topic["terms"][:10]))
            ax.barh([term["term"] for term in terms], [term["weight"] for term in terms])
            ax.set_title(f"Question {question_id} | Topic {topic['topic_id']}")
            ax.set_xlabel("Normalized topic-term weight")
        fig.tight_layout()
        fig.savefig(output_dir / f"question_{index:02d}_terms.png", dpi=150)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(6, 4))
        values = question["average_topic_distribution"]
        ax.bar(range(len(values)), values)
        ax.set(xticks=range(len(values)), xlabel="Topic", ylabel="Mean response-topic probability",
               title=f"Question {question_id}", ylim=(0, 1))
        fig.tight_layout()
        fig.savefig(output_dir / f"question_{index:02d}_distribution.png", dpi=150)
        plt.close(fig)


def plot_wordclouds(result: dict, output_dir: Path) -> None:
    from wordcloud import WordCloud
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, (question_id, question) in enumerate(result["questions"].items(), 1):
        frequencies = {}
        for cluster in question["clusters"]:
            for keyword in cluster["keywords"]:
                frequencies[keyword["phrase"]] = keyword["count"]
        if not frequencies:
            continue
        cloud = WordCloud(width=1000, height=500, background_color="white", random_state=42)
        cloud.generate_from_frequencies(frequencies)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(cloud, interpolation="bilinear")
        ax.set_title(f"Question {question_id} | Extracted phrase frequencies")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(output_dir / f"question_{index:02d}_wordcloud.png", dpi=150)
        plt.close(fig)

"""Read only the columns needed for analysis; never log response text."""

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["Question_ID", "Response_Text"]


def load_interviews(path: str | Path) -> pd.DataFrame:
    """Drop missing/blank responses and retain stable CSV row references.

    `source_row` is the one-based data-row position (header excluded), not a
    physical line number: quoted CSV responses may span multiple lines.
    Identifiers are strings so nonconsecutive and nonnumeric question IDs work.
    """
    frame = pd.read_csv(path, dtype="string", keep_default_na=False)
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    frame = frame[REQUIRED_COLUMNS].copy()
    frame.insert(0, "source_row", range(1, len(frame) + 1))
    for column in REQUIRED_COLUMNS:
        frame[column] = frame[column].str.strip()
    frame = frame.loc[
        frame["Question_ID"].ne("") & frame["Response_Text"].ne("")
    ].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No rows with both a question ID and a nonempty response.")
    return frame

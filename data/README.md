# Data

`example/synthetic_interviews.csv` contains invented responses created for a runnable public demonstration. None of its responses are copied or paraphrased from participant excerpts. It is not evidence for the original study's findings.

The supplied notebooks contain interview excerpts and a names column in saved outputs. All outputs were removed from the public notebook adaptations. The project report is excluded too.

## Private data

You do not need to distribute the original dataset to share the code. Keep it in `data/private/` or outside the repository. Only `Question_ID` and `Response_Text` are read by the pipelines.

Before sharing any real interview data, check the study's consent, IRB terms, and collaborator permissions. Removing names alone may not be enough: specialties, career history, locations, institutions, and distinctive passages can identify participants. Use an approved de-identified copy if further development requires real examples.

Outputs can contain extracted interview phrases. Treat JSON results, plots, executed notebooks, and word clouds as derived research data requiring review. Do not commit them automatically.

`.gitignore` prevents common accidental additions but cannot protect a file already tracked by Git, a forced add, or text pasted into a notebook. Inspect staged changes before publishing.

## Schema

Required header:

```csv
Question_ID,Response_Text
```

Each row is a response. Quote fields containing commas or newlines using normal CSV quoting. IDs are read as strings. Extra fields are ignored, and rows with empty IDs or responses are dropped. `source_row` in an output is the one-based row position in the input, excluding the header; it is not a participant ID.

# Upload to GitHub

Suggested repository name: **clinician-interview-nlp**

Suggested description:

> NLP-assisted analysis of clinician interviews about trust and explainability in healthcare AI using LDA, KeyBERT, and semantic clustering.

Suggested topics: `nlp`, `topic-modeling`, `lda`, `keybert`, `sentence-transformers`, `qualitative-research`, `explainable-ai`, `healthcare-ai`.

## Browser upload

1. Unzip the download and open the `clinician-interview-nlp` folder.
2. Create an empty repository on GitHub using the suggested name. Do not initialize a README, since this folder includes one.
3. On the empty repository page, choose **uploading an existing file**; for a populated repository use **Add file → Upload files**.
4. Drag the **contents** of `clinician-interview-nlp` into GitHub, not the ZIP and not its outer folder.
5. Check that `README.md`, `pyproject.toml`, `clinician_nlp/`, and `notebooks/` appear at the repository root.
6. Review the upload, then commit it.

Finder may hide `.gitignore` and `.github/`. Press **Command + Shift + .** (the period key) to show hidden items. Include both. If your browser omits them, the Terminal method below preserves the full structure.

## Terminal upload

Open Terminal in the extracted folder. Replace the example remote with your actual GitHub repository URL.

```bash
git init
git add README.md pyproject.toml requirements.txt .gitignore .github clinician_nlp notebooks docs data/README.md data/example/synthetic_interviews.csv tests
git status --short
git diff --cached --stat
git commit -m "Add clinician interview NLP project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/clinician-interview-nlp.git
git push -u origin main
```

Authenticate with your own GitHub account when prompted. Confirm there are no real responses, participant details, report pages, or generated private results in the staged files. No open-source license is included; coordinate that choice with the other project author.

The supplied download is a repository folder, not an already published GitHub repository.

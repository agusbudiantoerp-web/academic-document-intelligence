# Academic Document Intelligence

Standalone Streamlit application built around the supplied `doc_checker_engine.py`.

## Features
- PDF, DOCX and TXT upload
- Local corpus similarity analysis
- Optional OpenAlex/Crossref candidate corpus search
- Optional multilingual semantic embeddings
- AI-style heuristic indicators
- Author-year and numeric citation audit
- Optional DOI existence validation via Crossref
- JSON and HTML report downloads

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this repository to GitHub.
2. In Streamlit Community Cloud, choose **New app**.
3. Select this repository, branch `main`, and file `app.py`.
4. Deploy. No secrets are required for core features.
5. The optional OpenAlex/Crossref lookup uses public APIs.\n6. Semantic embeddings are optional and are disabled unless `sentence-transformers` is installed (`pip install sentence-transformers`). This package is intentionally excluded from the base requirements because it is comparatively large.

## Important limitations
- This is not Turnitin and does not search a comprehensive proprietary corpus.
- AI-style scores are heuristic indicators, not probabilities or proof of AI authorship.
- Similarity findings are limited to the corpus supplied and optional open scholarly metadata.
- Scanned/image-only PDFs are not OCR processed.
- Citation parsing is heuristic and needs human verification.
- Do not use the output as the sole basis for academic misconduct decisions.

## Privacy and operations
Uploaded documents are processed by the Streamlit app in session memory; avoid uploading confidential or restricted materials unless you are authorized and have assessed hosting/data-handling requirements. This app does not include user accounts, persistent document storage, or institutional access controls.

## Original engine
`doc_checker_engine.py` is copied unchanged from the user-provided source. UI code is separate so the engine can be independently versioned and tested.

# Academic Document Intelligence

Standalone Streamlit application built around the supplied original engine.

## Features
- PDF, DOCX and TXT upload; local corpus similarity analysis
- Optional OpenAlex/Crossref candidate discovery
- AI-style heuristic indicators and citation audit
- Optional DOI existence validation via Crossref
- JSON and HTML report downloads
- Advanced Intelligence multipage workspace: bibliography heading aliases, reference-entry extraction, conservative citation evidence, duplicate-reference flags, academic section map, OpenAlex metadata candidates, SHA-256 evidence record and expanded exports
- Optional scanned-PDF OCR using Tesseract (English and Indonesian language packs), with native-text-first extraction and a page cap
- Optional DOI registration metadata verification through Crossref

## Run locally
    python -m venv .venv
    pip install -r requirements.txt
    streamlit run app.py

## Deploy
Select this repository, branch main, and file app.py in Streamlit Community Cloud. Open Advanced Academic Intelligence in Streamlit's multipage navigation. No secrets are required for core features.

## Important limitations
- Not Turnitin; no comprehensive proprietary corpus.
- Without a comparison corpus, similarity is NOT ASSESSED, not 0%.
- AI-style scores are heuristic indicators, not probabilities or proof of authorship.
- Citation parsing is conservative and not a complete CSL implementation for every style.
- Scanned PDF OCR is optional and depends on image quality and the Tesseract language packs; table layout may not be retained.
- OpenAlex candidates are metadata discovery results, not confirmed similarity/plagiarism matches.
- Governance evidence is session-level only; no persistent audit trail, user roles or institutional access controls.

## Privacy
Uploaded documents are processed in the Streamlit app session. Do not upload confidential or restricted materials unless authorized and hosting/data-handling requirements have been assessed.

## Original engine
doc_checker_engine.py and the original app page are not overwritten. Advanced page and helpers are additive.

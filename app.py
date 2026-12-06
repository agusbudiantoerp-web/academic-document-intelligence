from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from html import escape

import pandas as pd
import streamlit as st

from doc_checker_engine import DocumentChecker, extract_text
from report_exports import build_report_files, report_filename

st.set_page_config(
    page_title="Academic Document Intelligence",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {max-width: 1440px; padding-top: 1.8rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.22); padding: 14px; border-radius: 12px;}
.ad-muted {color: #8792a2; font-size: .88rem;}
.ad-panel {border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: 1rem;}
</style>
""", unsafe_allow_html=True)

st.title("📚 Academic Document Intelligence")
st.caption("Academic document verification · Similarity analysis · AI-style assessment · Citation audit")
st.info(
    "Decision-support tool only. Similarity results depend on the corpus supplied; "
    "AI-style indicators are not proof of AI authorship and must not be used as the sole basis for disciplinary decisions."
)

with st.sidebar:
    st.header("Workspace")
    st.write("**Analysis profile**")
    use_similarity = st.checkbox("Similarity analysis", value=True)
    use_ai = st.checkbox("AI-style assessment", value=True)
    use_citations = st.checkbox("Citation audit", value=True)
    semantic_available = importlib.util.find_spec("sentence_transformers") is not None
    use_semantic = st.checkbox("Optional semantic embeddings", value=False, disabled=not semantic_available)
    if not semantic_available:
        st.caption("To enable semantic embeddings, install the optional package: pip install sentence-transformers")
    validate_doi = st.checkbox("Validate DOI through Crossref", value=False)
    add_open_sources = st.checkbox("Search OpenAlex + Crossref for corpus candidates", value=False)
    st.divider()
    st.caption("Uploaded files are processed in this Streamlit session. This app does not intentionally persist document contents.")

tab_analyze, tab_method, tab_limits = st.tabs(["Document analysis", "Methodology", "Limitations"])

with tab_analyze:
    left, right = st.columns([1.05, 1.0], gap="large")
    with left:
        st.subheader("1. Upload document")
        target = st.file_uploader(
            "Choose the document to analyze",
            type=["pdf", "docx", "txt"],
            key="target_document",
        )
        st.subheader("2. Comparison corpus")
        corpus_files = st.file_uploader(
            "Upload reference documents (optional, multiple allowed)",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            key="corpus_documents",
            help="Similarity checks only compare against these files and any open scholarly metadata retrieved below.",
        )
        min_words = st.slider("Minimum words per sentence for similarity matching", 4, 20, 7)
        st.caption("For a meaningful similarity scan, supply a relevant comparison corpus.")
        run = st.button("Run document assessment", type="primary", use_container_width=True, disabled=target is None)

    with right:
        st.subheader("What will be checked")
        st.markdown("""
        - **Similarity:** exact word-shingle overlap and character n-gram TF-IDF paraphrase indicators.
        - **AI writing style:** sentence-length variation, lexical diversity, repetition and transition density.
        - **Citation audit:** author-year or numeric citation matching against the detected reference list.
        - **DOI verification:** optional DOI lookup against Crossref.
        """)
        st.warning("This is not Turnitin and does not search a comprehensive proprietary publication database.")

    if run and target is not None:
        try:
            target_bytes = target.getvalue()
            target_text = extract_text(target_bytes, target.name)
            if len(target_text.strip()) < 40:
                st.error("Very little text was extracted. The file may be scanned/image-only or unsupported. Open the Advanced Academic Intelligence page to try optional OCR for scanned PDFs.")
                st.stop()

            checker = DocumentChecker(
                min_words=min_words,
                use_semantic=use_semantic,
            )

            corpus_loaded = 0
            for f in corpus_files or []:
                try:
                    corpus_text = extract_text(f.getvalue(), f.name)
                    if corpus_text.strip():
                        checker.add_corpus_document(f.name, corpus_text)
                        corpus_loaded += 1
                except Exception as exc:
                    st.warning(f"Could not read corpus file {f.name}: {type(exc).__name__}: {exc}")

            open_source_count = 0
            if add_open_sources:
                with st.spinner("Searching OpenAlex and Crossref for candidate scholarly records..."):
                    open_source_count = checker.add_open_sources(target_text, max_results=8)

            with st.spinner("Analyzing document..."):
                report = checker.run(
                    target_text,
                    check_similarity=use_similarity,
                    check_ai=use_ai,
                    check_citations=use_citations,
                    validate_doi=validate_doi,
                )

            st.session_state["adi_report"] = report
            st.session_state["adi_filename"] = target.name
            st.session_state["adi_corpus_count"] = corpus_loaded
            st.session_state["adi_open_source_count"] = open_source_count
            st.session_state["adi_use_similarity"] = use_similarity
            st.session_state["adi_use_ai"] = use_ai
            st.session_state["adi_use_citations"] = use_citations
            st.session_state["adi_timestamp"] = datetime.now(timezone.utc).isoformat()
            st.success("Assessment completed.")

        except Exception as exc:
            st.exception(exc)

    report = st.session_state.get("adi_report")
    if report is not None:
        sim, ai, cit = report.similarity, report.ai_style, report.citations
        st.divider()
        st.subheader("Assessment results")
        st.caption(
            f"File: {st.session_state.get('adi_filename', 'Unknown')} · "
            f"Corpus files: {st.session_state.get('adi_corpus_count', 0)} · "
            f"Open-source records: {st.session_state.get('adi_open_source_count', 0)}"
        )
        m1, m2, m3, m4 = st.columns(4)
        assessed_similarity = bool(st.session_state.get("adi_use_similarity", use_similarity))
        assessed_ai = bool(st.session_state.get("adi_use_ai", use_ai))
        assessed_citations = bool(st.session_state.get("adi_use_citations", use_citations))
        comparison_count = st.session_state.get("adi_corpus_count", 0) + st.session_state.get("adi_open_source_count", 0)
        m1.metric("Similarity flagged", f"{sim.overall_pct:.1f}%" if assessed_similarity and comparison_count else ("Not assessed" if assessed_similarity else "Not run"))
        m2.metric("Exact overlap", f"{sim.exact_pct:.1f}%" if assessed_similarity and comparison_count else ("Not assessed" if assessed_similarity else "Not run"))
        m3.metric("AI-style indicator", f"{ai.score * 100:.0f}/100 · {ai.label}" if assessed_ai else "Not run")
        m4.metric("References detected", cit.n_references if assessed_citations else "Not run")

        if assessed_similarity:
            st.markdown("#### Similarity findings")
            st.caption(f"Words checked: {sim.words_checked}. Document-level cosine scores are relative similarity indicators, not plagiarism percentages.")
            if comparison_count == 0:
                st.warning("Similarity NOT ASSESSED: no comparison corpus or open-source candidate records were available. A 0% score must not be interpreted as proof of originality.")
            if sim.doc_cosine:
                st.dataframe(
                    pd.DataFrame([{"Source": k, "TF-IDF cosine": v} for k, v in sim.doc_cosine.items()]),
                    use_container_width=True,
                    hide_index=True,
                )
            if sim.matches:
                match_rows = [{
                    "Type": m.kind,
                    "Score": m.score,
                    "Source": m.source,
                    "Matched sentence": m.sentence,
                    "Source sentence": m.source_sentence,
                } for m in sim.matches]
                st.dataframe(pd.DataFrame(match_rows), use_container_width=True, hide_index=True)
                st.markdown("#### Highlighted text")
                st.markdown(report.highlighted_html(), unsafe_allow_html=True)
            elif comparison_count > 0:
                st.success("No sentence-level matches were found in the available comparison sources. This does not establish originality against sources outside that corpus.")

        if assessed_ai:
            st.markdown("#### AI-style indicators")
            st.caption(ai.note)
            st.caption("Skor ditampilkan dengan presisi dua desimal. Ini indeks sinyal heuristik, bukan probabilitas atau persentase kepastian bahwa dokumen dibuat AI.")
            st.markdown("**Kontribusi setiap sinyal (poin dari 100)**")
            st.dataframe(
                pd.DataFrame([{"Signal": k, "Contribution": v} for k, v in ai.components.items()]),
                use_container_width=True,
                hide_index=True,
            )
            st.markdown("**Nilai fitur teks yang mendasari analisis**")
            st.dataframe(
                pd.DataFrame([{"Feature": k, "Value": v} for k, v in ai.features.items()]),
                use_container_width=True,
                hide_index=True,
            )
            if ai.paragraphs:
                st.markdown("Paragraph-level indicators")
                st.dataframe(pd.DataFrame(ai.paragraphs), use_container_width=True, hide_index=True)
            if ai.perplexity is not None:
                st.metric("Perplexity", ai.perplexity)

        if assessed_citations:
            st.markdown("#### Citation audit")
            c1, c2, c3 = st.columns(3)
            c1.metric("In-text citations", cit.n_in_text)
            c2.metric("References", cit.n_references)
            c3.metric("DOIs detected", len(cit.dois))
            st.write(f"Detected citation style: **{cit.style or 'Not determined'}**")
            for heading, items in [
                ("In-text citations missing from references", cit.uncited_in_text),
                ("References not cited in text", cit.unused_references),
                ("References without year", cit.refs_without_year),
                ("DOI validation", [f"{k}: {v}" for k, v in cit.doi_status.items()]),
                ("Audit notes", cit.issues),
            ]:
                if items:
                    with st.expander(f"{heading} ({len(items)})", expanded=heading == "Audit notes"):
                        for item in items:
                            st.write(f"- {item}")
            if not cit.issues and not cit.uncited_in_text and not cit.unused_references:
                st.success("No citation consistency issues were detected by the current rule-based checker.")

        payload = {
            "filename": st.session_state.get("adi_filename"),
            "timestamp_utc": st.session_state.get("adi_timestamp"),
            "corpus_files": st.session_state.get("adi_corpus_count", 0),
            "open_source_records": st.session_state.get("adi_open_source_count", 0),
            **report.to_dict(),
        }
        st.divider()
        st.subheader("Export report")
        e1, e2 = st.columns(2)
        with e1:
            st.download_button(
                "Download JSON report",
                data=json.dumps(payload, ensure_ascii=False, indent=2),
                file_name="academic_document_assessment.json",
                mime="application/json",
                use_container_width=True,
            )
        with e2:
            summary_html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Academic Document Assessment</title>
            <style>body{{font-family:Arial,sans-serif;max-width:1000px;margin:40px auto;line-height:1.6;color:#182230}}
            table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:8px;text-align:left}}
            .note{{background:#fff4d6;padding:14px;border-radius:8px}}</style></head><body>
            <h1>Academic Document Intelligence</h1><p><b>Document:</b> {escape(str(payload['filename']))}</p>
            <p><b>Generated (UTC):</b> {escape(str(payload['timestamp_utc']))}</p>
            <div class="note">Decision-support report only. Similarity is limited to the supplied corpus. AI-style indicators are not proof of AI authorship.</div>
            <h2>Summary</h2><pre>{escape(report.summary())}</pre>
            <h2>Similarity matches</h2><table><tr><th>Type</th><th>Score</th><th>Source</th><th>Sentence</th></tr>
            {''.join(f"<tr><td>{escape(m.kind)}</td><td>{m.score:.3f}</td><td>{escape(m.source)}</td><td>{escape(m.sentence)}</td></tr>" for m in sim.matches)}</table>
            <h2>Citation issues</h2><ul>{''.join(f"<li>{escape(x)}</li>" for x in cit.issues + cit.uncited_in_text + cit.unused_references)}</ul>
            </body></html>"""
            st.download_button(
                "Download HTML report",
                data=summary_html,
                file_name="academic_document_assessment.html",
                mime="text/html",
                use_container_width=True,
            )

        st.markdown("#### Download individual assessment reports")
        st.caption("AI-style is a heuristic indicator. Similarity is limited to the comparison corpus and is not an official Turnitin result.")
        export_cols = st.columns(4)
        timestamp = st.session_state.get("adi_timestamp", datetime.now(timezone.utc).isoformat())
        ai_data = ai.__dict__ if assessed_ai else {}
        sim_data = payload.get("similarity", {}) if assessed_similarity else {}
        ai_docx, ai_pdf = build_report_files(
            "ai", st.session_state.get("adi_filename", "document"),
            timestamp, ai_style=ai_data,
        ) if assessed_ai else (None, None)
        sim_docx, sim_pdf = build_report_files(
            "similarity", st.session_state.get("adi_filename", "document"),
            timestamp, similarity=sim_data,
            corpus_count=comparison_count,
            similarity_scope="Supplied corpus and retrieved candidate records" if comparison_count else "Not assessed: no comparison corpus",
        ) if assessed_similarity else (None, None)
        with export_cols[0]:
            st.download_button("AI Detector · Word", ai_docx or b"", report_filename(st.session_state.get("adi_filename", "document"), "ai", "docx"), "application/vnd.openxmlformats-officedocument.wordprocessingml.document", disabled=not assessed_ai, use_container_width=True)
        with export_cols[1]:
            st.download_button("AI Detector · PDF", ai_pdf or b"", report_filename(st.session_state.get("adi_filename", "document"), "ai", "pdf"), "application/pdf", disabled=not assessed_ai, use_container_width=True)
        with export_cols[2]:
            st.download_button("Similarity · Word", sim_docx or b"", report_filename(st.session_state.get("adi_filename", "document"), "similarity", "docx"), "application/vnd.openxmlformats-officedocument.wordprocessingml.document", disabled=not assessed_similarity, use_container_width=True)
        with export_cols[3]:
            st.download_button("Similarity · PDF", sim_pdf or b"", report_filename(st.session_state.get("adi_filename", "document"), "similarity", "pdf"), "application/pdf", disabled=not assessed_similarity, use_container_width=True)

with tab_method:
    st.subheader("Engine methodology")
    st.markdown("""
    **Similarity Engine**
    - Word shingles (default 5-token windows) for exact-overlap candidates.
    - Character n-gram TF-IDF cosine similarity for lightweight paraphrase indicators.
    - Optional multilingual Sentence Transformers embeddings for semantic similarity.
    - Document-level TF-IDF cosine scores are shown separately and are not added to the sentence-match percentage.

    **AI Style Analyzer**
    - Sentence-length coefficient of variation, MATTR lexical diversity, repeated trigrams,
      transition density, repeated sentence starters, average word length and comma density.
    - The displayed score is a heuristic style indicator, not a calibrated probability.
    - Optional perplexity and a separately trained classifier are not enabled by default.

    **Citation Checker**
    - Heuristic parsing for author-year (APA/Harvard-like) and bracketed numeric styles.
    - DOI extraction and optional Crossref existence lookup.
    """)
    st.caption("Implementation details are defined by doc_checker_engine.py. The UI does not silently replace the engine algorithms.")

with tab_limits:
    st.subheader("Known limitations and responsible use")
    st.markdown("""
    1. **Not Turnitin:** there is no access to Turnitin's proprietary corpus or scoring system.
    2. **Corpus coverage:** similarity detection is only as comprehensive as the supplied corpus and retrieved OpenAlex/Crossref records.
    3. **AI detection uncertainty:** formal human writing can be flagged; AI-generated writing can evade heuristic indicators.
    4. **Citation parsing:** complex citation styles, multiple authors, edited volumes, legal sources and malformed references can be misread.
    5. **Scanned PDFs:** the main analysis page does not run OCR. The Advanced Academic Intelligence page offers optional Tesseract OCR for scanned PDFs; quality depends on scan clarity and language packs.
    6. **Privacy:** do not upload confidential, personal, unpublished or restricted documents unless you are authorized and have assessed the hosting provider's data handling.
    7. **Human review:** findings require review by a qualified person and should not be used as sole evidence for academic misconduct.
    """)
    st.warning("The application is an analytical aid, not a plagiarism verdict, AI authorship detector, or academic disciplinary authority.")

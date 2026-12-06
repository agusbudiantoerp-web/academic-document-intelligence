from __future__ import annotations
import json
import re
from collections import Counter
from datetime import datetime, timezone
import pandas as pd
import streamlit as st
from doc_checker_engine import DocumentChecker, extract_text
from report_exports import build_report_files, report_filename
from academic_intelligence import citation_evidence, detect_sections, document_fingerprint, parse_reference_entries, search_scholarly_sources, split_reference_section, extract_text_with_ocr, verify_dois_crossref

st.set_page_config(page_title="Advanced Academic Intelligence", page_icon="🧠", layout="wide")
st.title("🧠 Advanced Academic Intelligence")
st.caption("Research integrity · Evidence-led similarity · Citation intelligence · Document structure · Governance")
st.info("Decision-support only. Candidate sources are not plagiarism findings; AI-style indicators are not authorship proof. Every flagged item requires human verification.")
with st.sidebar:
 st.subheader("Assessment controls")
 run_similarity=st.checkbox("Similarity analysis",True)
 run_style=st.checkbox("AI-style profile",True)
 run_citations=st.checkbox("Citation and reference audit",True)
 search_sources=st.checkbox("Search OpenAlex candidate sources",False)
 use_ocr=st.checkbox("Enable OCR for scanned PDF (slower)",False)
 verify_dois=st.checkbox("Verify detected DOIs with Crossref",False)
 st.caption("Source search sends a short keyword query to OpenAlex, not the uploaded document file.")
 st.divider()
 st.caption("Documents are processed for this Streamlit session. No persistent document archive is provided.")
uploaded=st.file_uploader("Upload PDF, DOCX, or TXT",type=["pdf","docx","txt"],key="advanced_target")
corpus=st.file_uploader("Optional comparison corpus (multiple files)",type=["pdf","docx","txt"],accept_multiple_files=True,key="advanced_corpus")
min_words=st.slider("Minimum sentence words for similarity matching",4,20,7)
analyze=st.button("Run advanced assessment",type="primary",disabled=uploaded is None)

if analyze and uploaded is not None:
 try:
  raw=uploaded.getvalue()
  extraction=extract_text_with_ocr(raw,uploaded.name,enabled=use_ocr)
  extracted=extraction["text"]
  if extraction["warning"]: st.warning(extraction["warning"])
  if len(extracted.strip())<40:
   st.error("Text extraction returned too little content. This may be a scanned PDF; enable the OCR option and confirm the server has the required OCR components.")
   st.stop()
  body,refs_text,ref_heading=split_reference_section(extracted)
  reference_entries=parse_reference_entries(refs_text)
  structure=detect_sections(extracted)
  evidence=citation_evidence(extracted,reference_entries)
  doi_values=sorted(set(e["doi"] for e in reference_entries if e.get("doi")))
  doi_results=verify_dois_crossref(doi_values) if verify_dois and doi_values else []
  checker=DocumentChecker(min_words=min_words)
  corpus_count=0
  for file in corpus or []:
   try:
    content=extract_text(file.getvalue(),file.name)
    if content.strip(): checker.add_corpus_document(file.name,content); corpus_count+=1
   except Exception as exc: st.warning(f"Corpus file {file.name} could not be read: {type(exc).__name__}")
  report=checker.run(extracted,check_similarity=run_similarity,check_ai=run_style,check_citations=run_citations)
  source_rows=[]
  if search_sources:
   terms=re.findall(r"[A-Za-zÀ-ÿ]{6,}", body.lower())
   query=" ".join(w for w,_ in Counter(terms).most_common(20))
   with st.spinner("Searching scholarly metadata candidates..."): source_rows=search_scholarly_sources(query,limit=8)
  result={"filename":uploaded.name,"sha256":document_fingerprint(raw),"timestamp_utc":datetime.now(timezone.utc).isoformat(),"corpus_files":corpus_count,"openalex_candidates":source_rows,"reference_heading":ref_heading,"references":reference_entries,"citation_evidence":evidence,"doi_verification":doi_results,"extraction_method":extraction["method"],"ocr_pages":extraction["ocr_pages"],"structure":structure,"engine_report":report.to_dict(),"similarity_scope":"Supplied corpus only" if corpus_count else "Not assessed: no comparison corpus","run_style":run_style,"run_similarity":run_similarity,"run_citations":run_citations,"doi_detected_count":len(doi_values)}
  st.session_state["adi_advanced_result"]=result
  st.success("Advanced assessment completed.")
 except Exception as exc: st.error(f"Assessment failed: {type(exc).__name__}: {exc}")

result=st.session_state.get("adi_advanced_result")
if result:
 st.divider(); st.subheader("Assessment overview")
 a,b,c,d=st.columns(4)
 sim=result["engine_report"]["similarity"]; ai=result["engine_report"]["ai_style"]
 a.metric("Similarity flagged",f'{sim.get("overall_pct",0):.1f}%' if result.get("run_similarity",True) and result["corpus_files"] else ("Not assessed" if result.get("run_similarity",True) else "Not run"))
 a.caption(result["similarity_scope"])
 b.metric("AI-style signal index",f'{ai.get("score",0)*100:.2f}/100' if result.get("run_style",True) else "Not run")
 c.metric("Reference entries",len(result["references"]))
 d.metric("OpenAlex candidates",len(result["openalex_candidates"]))
 t1,t2,t3,t4,t5,t6=st.tabs(["Similarity","Citation intelligence","AI-style profile","Research sources","Document structure","Governance & export"])
 with t1:
  st.markdown("#### Similarity and source evidence")
  if not result.get("run_similarity",True): st.info("Similarity analysis was not run.")
  elif not result["corpus_files"]: st.warning("No comparison corpus supplied. Similarity is explicitly marked NOT ASSESSED.")
  elif sim.get("matches"): st.dataframe(pd.DataFrame(sim["matches"]),use_container_width=True,hide_index=True)
  else: st.success("No sentence-level matches found in the supplied corpus. This is not a global originality certificate.")
  if sim.get("doc_cosine"): st.dataframe(pd.DataFrame([{"Source":k,"Relative cosine":v} for k,v in sim["doc_cosine"].items()]),hide_index=True)
 with t2:
  st.markdown("#### Reference heading and extraction")
  st.write(f"Detected heading: **{result['reference_heading'] or 'Not detected'}**")
  if result["references"]:
   ref_df=pd.DataFrame(result["references"])
   st.dataframe(ref_df[["number","lead_author","year","doi","reference"]],use_container_width=True,hide_index=True)
   if result["citation_evidence"]["duplicate_reference_keys"]: st.warning(f"Potential duplicate reference groups: {len(result['citation_evidence']['duplicate_reference_keys'])}")
   st.markdown("#### In-text author-year evidence")
   citations=result["citation_evidence"]["citations"]
   if citations: st.dataframe(pd.DataFrame(citations),use_container_width=True,hide_index=True)
   else: st.caption("No author-year patterns extracted. Numeric styles need manual review.")
   st.write("References without detected year:",result["citation_evidence"]["references_without_year"])
   st.write("References containing DOI:",result["citation_evidence"]["doi_count"])
   st.write("Detected citation pattern:",result["citation_evidence"].get("style_guess","Not determined"))
   numeric=result["citation_evidence"].get("numeric_citations",[])
   if numeric:
    st.write("Numeric citation markers:",numeric)
    if result["citation_evidence"].get("numeric_unresolved"):
     st.warning("Numeric citation numbers exceeding detected reference count: "+str(result["citation_evidence"]["numeric_unresolved"]))
   if result.get("doi_verification"):
    st.markdown("#### Crossref DOI verification")
    st.dataframe(pd.DataFrame(result["doi_verification"]),use_container_width=True,hide_index=True)
   elif verify_dois and not result.get("doi_detected_count",0):
    st.info("No DOI strings were detected in the extracted reference entries.")
  else: st.warning("No reference entries extracted. Check alternate headings or scanned/image-only reference section.")
  st.caption("Matching is conservative and intended for triage, not final bibliographic validation.")
 with t3:
  st.markdown("#### Writing-style indicators")
  if result.get("run_style",True):
   st.caption(ai.get("note","Heuristic indicators only; not calibrated probabilities."))
   st.caption("Presisi dua desimal. Ini indeks sinyal heuristik, bukan probabilitas atau bukti kepengarangan AI.")
   st.markdown("**Kontribusi sinyal (poin dari 100)**")
   st.dataframe(pd.DataFrame([{"Signal":k,"Contribution":v} for k,v in ai.get("components",{}).items()]),hide_index=True)
   st.markdown("**Nilai fitur teks**")
   st.dataframe(pd.DataFrame([{"Feature":k,"Value":v} for k,v in ai.get("features",{}).items()]),hide_index=True)
   if ai.get("paragraphs"): st.dataframe(pd.DataFrame(ai["paragraphs"]),use_container_width=True,hide_index=True)
  else: st.info("AI-style analysis was not run.")
 with t4:
  st.markdown("#### OpenAlex candidate records")
  if result["openalex_candidates"]:
   st.caption("Discovery candidates, not confirmed matches or plagiarism evidence.")
   st.dataframe(pd.DataFrame(result["openalex_candidates"]),use_container_width=True,hide_index=True)
  else: st.info("No candidate search was run or no records were returned.")
 with t5:
  structure=result["structure"]; st.markdown("#### Academic document structure")
  rows=[{"Section":section.title(),"Detected":bool(matches),"Heading(s)":"; ".join(x["heading"] for x in matches)} for section,matches in structure["sections"].items()]
  st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
  if structure["missing_core"]: st.warning("Core sections not detected: "+", ".join(structure["missing_core"]))
  else: st.success("All configured core section headings detected.")
  st.caption("Heading recognition is heuristic. Missing heading does not prove a section is absent.")
 with t6:
  st.markdown("#### Institutional review record")
  st.write("Status: **REVIEW REQUIRED**")
  st.write("Assessment timestamp (UTC):",result["timestamp_utc"])
  st.write("Document SHA-256:",result["sha256"])
  st.write("Corpus files:",result["corpus_files"])
  st.write("Text extraction:",result.get("extraction_method","native"),"· OCR pages:",result.get("ocr_pages",0))
  st.write("Human reviewer approval: **Not recorded**")
  st.caption("Session-level record only, not a durable institutional audit log or access-controlled archive.")
  st.download_button("Download complete JSON evidence",json.dumps(result,ensure_ascii=False,indent=2),"academic_intelligence_evidence.json","application/json")
  html_report="<!doctype html><html><head><meta charset='utf-8'><title>Academic Intelligence Report</title><style>body{font:15px/1.6 Arial;max-width:980px;margin:36px auto;padding:0 20px;color:#17212b}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f7;padding:16px;border-radius:8px}</style></head><body><h1>Academic Document Intelligence</h1><p><b>Document:</b> "+result["filename"].replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")+"</p><p><b>Status:</b> REVIEW REQUIRED</p><pre>"+json.dumps(result,ensure_ascii=False,indent=2).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")+"</pre></body></html>"
  st.download_button("Download HTML report",html_report,"academic_intelligence_report.html","text/html")
  st.markdown("#### Download individual assessment reports")
  st.caption("AI-style is a heuristic indicator. Similarity is limited to the supplied corpus and is not an official Turnitin result.")
  export_cols=st.columns(4)
  ai_docx,ai_pdf=build_report_files(
   "ai",result["filename"],result["timestamp_utc"],ai_style=ai,
  ) if result.get("run_style",True) else (None,None)
  sim_docx,sim_pdf=build_report_files(
   "similarity",result["filename"],result["timestamp_utc"],similarity=sim,
   corpus_count=result["corpus_files"],similarity_scope=result["similarity_scope"],
  ) if result.get("run_similarity",True) else (None,None)
  with export_cols[0]:
   st.download_button("AI Detector · Word",ai_docx or b"",report_filename(result["filename"],"ai","docx"),"application/vnd.openxmlformats-officedocument.wordprocessingml.document",disabled=not result.get("run_style",True),use_container_width=True)
  with export_cols[1]:
   st.download_button("AI Detector · PDF",ai_pdf or b"",report_filename(result["filename"],"ai","pdf"),"application/pdf",disabled=not result.get("run_style",True),use_container_width=True)
  with export_cols[2]:
   st.download_button("Similarity · Word",sim_docx or b"",report_filename(result["filename"],"similarity","docx"),"application/vnd.openxmlformats-officedocument.wordprocessingml.document",disabled=not result.get("run_similarity",True),use_container_width=True)
  with export_cols[3]:
   st.download_button("Similarity · PDF",sim_pdf or b"",report_filename(result["filename"],"similarity","pdf"),"application/pdf",disabled=not result.get("run_similarity",True),use_container_width=True)

with st.expander("Methodology, dependencies and limitations"):
 st.markdown("""
 - Similarity reuses the original shingle/TF-IDF engine. It is limited to the supplied corpus; without a corpus the status is NOT ASSESSED.
 - Citation intelligence recognizes additional bibliography heading aliases and exposes parsed entries, years, DOI strings and conservative author-year evidence. It is not a complete CSL parser.
 - AI-style uses the existing heuristic feature set. No authorship probability is produced.
 - Research sources are OpenAlex metadata candidates only; no full-text matching or claim verification is implied.
 - Document processing extracts PDF/DOCX/TXT text and heuristically identifies sections. Optional PDF OCR requires Tesseract with English and Indonesian language packs; OCR quality depends on scan quality. Table reconstruction is not guaranteed.
 - Optional DOI checks query Crossref. A not-found result is not conclusive proof that a DOI is invalid or fabricated.
 - Governance exports a document hash and session record. Persistent audit logs, authentication and role permissions require a secured backend.
 """)

"""Additive academic-document intelligence helpers; original engine remains untouched."""
from __future__ import annotations
import re
from typing import Any

REFERENCE_HEADINGS = ("daftar pustaka", "daftar referensi", "referensi", "references", "reference list", "bibliography", "works cited", "literature cited", "sources", "rujukan")
SECTION_ALIASES = {
 "abstract": ("abstract", "abstrak", "ringkasan"),
 "introduction": ("introduction", "pendahuluan", "latar belakang"),
 "methodology": ("methodology", "methods", "metode", "metodologi"),
 "results": ("results", "hasil", "findings", "temuan"),
 "discussion": ("discussion", "pembahasan", "analisis"),
 "conclusion": ("conclusion", "conclusions", "kesimpulan", "penutup"),
 "references": REFERENCE_HEADINGS,
}
YEAR_RE = re.compile(r"\b(?:18|19|20)\d{2}[a-z]?\b", re.I)
DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", re.I)

def _heading_key(line: str) -> str:
 value = re.sub(r"^\s*(?:\d+(?:\.\d+)*[.)]?\s+|[IVXLC]+\.\s+)", "", line.strip())
 value = re.sub(r"[\s:.\-–—]+$", "", value).strip().lower()
 return re.sub(r"\s+", " ", value)

def detect_sections(text: str) -> dict[str, Any]:
 lines = text.replace("\r", "\n").splitlines()
 found = {key: [] for key in SECTION_ALIASES}
 for idx, line in enumerate(lines):
  key = _heading_key(line)
  if not key or len(key) > 100: continue
  for section, aliases in SECTION_ALIASES.items():
   if key in aliases: found[section].append({"line": idx + 1, "heading": line.strip()})
 return {"sections": found, "missing_core": [k for k in ("introduction","methodology","results","conclusion") if not found[k]], "reference_heading_found": bool(found["references"]), "line_count": len(lines)}

def split_reference_section(text: str) -> tuple[str, str, str | None]:
 lines = text.replace("\r", "\n").splitlines()
 candidates = [(i, line.strip()) for i,line in enumerate(lines) if _heading_key(line) in REFERENCE_HEADINGS]
 if not candidates: return text, "", None
 idx, heading = candidates[-1]
 return "\n".join(lines[:idx]).strip(), "\n".join(lines[idx+1:]).strip(), heading

def parse_reference_entries(reference_text: str) -> list[dict[str, Any]]:
 text = reference_text.strip()
 if not text: return []
 blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
 if len(blocks) == 1:
  entries = []
  for raw in text.splitlines():
   line = raw.strip()
   if not line: continue
   starts = bool(re.match(r"^(?:\[\d+\]|\d+[.)]\s|[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÿ'’\-]+,\s)", line))
   if starts or not entries: entries.append(line)
   else: entries[-1] += " " + line
  blocks = entries
 out = []
 for number,item in enumerate(blocks,1):
  dois = sorted(set(DOI_RE.findall(item)))
  years = sorted(set(YEAR_RE.findall(item)))
  author = re.match(r"^\s*(?:\[\d+\]\s*)?([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÿ'’\-]+)",item)
  out.append({"number":number,"reference":re.sub(r"\s+"," ",item),"lead_author":author.group(1) if author else "","year":years[0] if years else "","doi":dois[0] if dois else "","duplicate_key":re.sub(r"[^a-z0-9]","",item.lower())[:180]})
 return out

def citation_evidence(text: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
 body,_,_ = split_reference_section(text)
 pattern = re.compile(r"\b([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÿ'’\-]+)(?:\s+et\s+al\.?)?\s*[\(,]\s*((?:18|19|20)\d{2}[a-z]?)\s*\)?",re.I)
 citations=[]
 for match in pattern.finditer(body):
  author,year=match.group(1),match.group(2)
  matches=[e for e in entries if e.get("lead_author","").casefold()==author.casefold() and e.get("year","")[:4]==year[:4]]
  citations.append({"citation":match.group(0),"author":author,"year":year,"matched_reference_numbers":[e["number"] for e in matches],"status":"matched" if matches else "review"})
 numeric_pattern = re.compile(r"\[([\d\s,;–-]+)\]")
 numeric_values = set()
 for match in numeric_pattern.finditer(body):
  for token in re.split(r"[,;\s]+", match.group(1).strip()):
   if not token:
    continue
   if re.fullmatch(r"\d{1,3}", token):
    numeric_values.add(int(token))
   elif re.fullmatch(r"\d{1,3}[–-]\d{1,3}", token):
    start, end = map(int, re.split(r"[–-]", token))
    if end >= start and end - start <= 50:
     numeric_values.update(range(start, end + 1))
 numeric_citations = sorted(numeric_values)
 numeric_unresolved = [n for n in numeric_citations if n > len(entries)]
 normalized=[e["duplicate_key"] for e in entries]
 duplicates=sorted({key for key in normalized if key and normalized.count(key)>1})
 if numeric_citations and citations:
  style_guess = "Mixed / requires review"
 elif numeric_citations:
  style_guess = "Numeric (IEEE/Vancouver-like)"
 elif citations:
  style_guess = "Author-year (APA/Harvard-like)"
 else:
  style_guess = "Not determined"
 return {"citations":citations,"numeric_citations":numeric_citations,"numeric_unresolved":numeric_unresolved,"style_guess":style_guess,"duplicate_reference_keys":duplicates,"doi_count":sum(bool(e.get("doi")) for e in entries),"references_without_year":[e["number"] for e in entries if not e.get("year")]}

def document_fingerprint(data: bytes) -> str:
 import hashlib
 return hashlib.sha256(data).hexdigest()

def search_scholarly_sources(query: str, limit: int = 8, timeout: int = 12) -> list[dict[str, Any]]:
 import requests
 response=requests.get("https://api.openalex.org/works",params={"search":query[:300],"per-page":max(1,min(limit,20))},timeout=timeout)
 response.raise_for_status()
 rows=[]
 for item in response.json().get("results",[]):
  title=item.get("title") or "Untitled"
  authors=[(a.get("author") or {}).get("display_name") for a in (item.get("authorships") or [])[:4]]
  rows.append({"title":title,"year":item.get("publication_year"),"authors":", ".join(x for x in authors if x),"doi":item.get("doi") or "","url":item.get("id") or "","type":item.get("type") or "","cited_by":item.get("cited_by_count",0),"source":"OpenAlex"})
 return rows


def extract_text_with_ocr(data: bytes, filename: str, enabled: bool = False, max_pages: int = 20) -> dict[str, Any]:
    """Extract native text first; optionally OCR image-based PDF pages with Tesseract."""
    from doc_checker_engine import extract_text
    native = extract_text(data, filename)
    if not enabled or not filename.lower().endswith(".pdf"):
        return {"text": native, "method": "native", "ocr_pages": 0, "warning": ""}
    if len(re.sub(r"\\s+", "", native)) >= 120:
        return {"text": native, "method": "native", "ocr_pages": 0, "warning": "Native text extraction was sufficient; OCR was skipped."}
    try:
        import fitz
        import pytesseract
        from PIL import Image
        import io
        pdf = fitz.open(stream=data, filetype="pdf")
        chunks = []
        ocr_pages = 0
        for page_index, page in enumerate(pdf):
            if page_index >= max_pages:
                break
            page_text = (page.get_text("text") or "").strip()
            if len(re.sub(r"\\s+", "", page_text)) >= 40:
                chunks.append(page_text)
                continue
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            image_obj = Image.open(io.BytesIO(pix.tobytes("png")))
            page_text = pytesseract.image_to_string(image_obj, lang="eng+ind").strip()
            chunks.append(page_text)
            if page_text:
                ocr_pages += 1
        combined = "\\n\\n".join(chunks).strip()
        if len(re.sub(r"\\s+", "", combined)) > len(re.sub(r"\\s+", "", native)):
            return {"text": combined, "method": "native+ocr", "ocr_pages": ocr_pages, "warning": ""}
        return {"text": native, "method": "native", "ocr_pages": 0, "warning": "OCR did not improve extracted text; native extraction retained."}
    except Exception as exc:
        return {"text": native, "method": "native", "ocr_pages": 0, "warning": f"OCR unavailable: {type(exc).__name__}. Check Tesseract and language packs."}


def verify_dois_crossref(dois: list[str], timeout: int = 10) -> list[dict[str, Any]]:
    """Verify DOI registration metadata through Crossref; failed lookups remain unverified."""
    import requests
    results = []
    for raw_doi in sorted(set(dois)):
        doi = raw_doi.strip().rstrip(".,;)")
        if not doi:
            continue
        try:
            response = requests.get(
                "https://api.crossref.org/works/" + requests.utils.quote(doi, safe="/"),
                headers={"User-Agent": "AcademicDocumentIntelligence/1.0"},
                timeout=timeout,
            )
            if response.status_code == 200:
                item = response.json().get("message", {})
                title = (item.get("title") or [""])[0]
                authors = item.get("author") or []
                author_names = [(" ".join(x for x in [a.get("given"), a.get("family")] if x)) for a in authors[:5]]
                results.append({
                    "doi": doi, "status": "registered", "title": title,
                    "authors": ", ".join(author_names),
                    "year": ((item.get("published-print") or item.get("published-online") or {}).get("date-parts") or [[""]])[0][0],
                    "publisher": item.get("publisher", ""),
                    "type": item.get("type", ""),
                    "url": item.get("URL", ""),
                })
            elif response.status_code == 404:
                results.append({"doi": doi, "status": "not found", "title": "", "authors": "", "year": "", "publisher": "", "type": "", "url": ""})
            else:
                results.append({"doi": doi, "status": f"unverified (HTTP {response.status_code})", "title": "", "authors": "", "year": "", "publisher": "", "type": "", "url": ""})
        except requests.RequestException as exc:
            results.append({"doi": doi, "status": f"unverified ({type(exc).__name__})", "title": "", "authors": "", "year": "", "publisher": "", "type": "", "url": ""})
    return results

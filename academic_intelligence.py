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
 normalized=[e["duplicate_key"] for e in entries]
 duplicates=sorted({key for key in normalized if key and normalized.count(key)>1})
 return {"citations":citations,"duplicate_reference_keys":duplicates,"doi_count":sum(bool(e.get("doi")) for e in entries),"references_without_year":[e["number"] for e in entries if not e.get("year")]}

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

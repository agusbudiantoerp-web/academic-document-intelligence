from academic_intelligence import citation_evidence, detect_sections, parse_reference_entries, split_reference_section, extract_text_with_ocr, document_fingerprint, verify_dois_crossref

def test_reference_heading_alias_and_entries():
 text="Introduction\nA study (Smith, 2020) supports this.\n\nBibliography\nSmith, John. (2020). Mining systems. https://doi.org/10.1234/example\nJones, A. (2019). Research methods."
 body,refs,heading=split_reference_section(text)
 assert heading=="Bibliography" and "Introduction" in body
 entries=parse_reference_entries(refs)
 assert len(entries)==2 and entries[0]["year"]=="2020"
 assert entries[0]["doi"].startswith("10.1234")

def test_section_detection_and_citation_evidence():
 text="Abstrak\nRingkasan.\n\n1. Pendahuluan\nKlaim (Smith, 2020).\n\nMetodologi\nMetode.\n\nHasil\nHasil.\n\nKesimpulan\nSelesai.\n\nDaftar Pustaka\nSmith, John. (2020). Judul."
 structure=detect_sections(text)
 assert structure["reference_heading_found"] and "introduction" not in structure["missing_core"]
 entries=parse_reference_entries(split_reference_section(text)[1])
 evidence=citation_evidence(text,entries)
 assert evidence["citations"] and evidence["citations"][0]["status"]=="matched"


def test_fingerprint_is_stable_and_ocr_is_optional_for_text():
    result = extract_text_with_ocr(b"Simple academic text content.", "sample.txt", enabled=True)
    assert result["method"] == "native"
    assert result["ocr_pages"] == 0
    assert document_fingerprint(b"abc") == document_fingerprint(b"abc")
    assert len(document_fingerprint(b"abc")) == 64


def test_crossref_doi_verification_reports_not_found(monkeypatch):
    class Response:
        status_code = 404

    def fake_get(*args, **kwargs):
        return Response()

    import requests
    monkeypatch.setattr(requests, "get", fake_get)
    result = verify_dois_crossref(["10.1234/example"])
    assert result[0]["status"] == "not found"
    assert result[0]["doi"] == "10.1234/example"


def test_numeric_citation_style_and_unresolved_reference():
    text = "The method is established [1] and expanded [4].\n\nReferences\n[1] Smith, J. (2020). Example."
    entries = parse_reference_entries(split_reference_section(text)[1])
    evidence = citation_evidence(text, entries)
    assert evidence["style_guess"] == "Numeric (IEEE/Vancouver-like)"
    assert evidence["numeric_citations"] == [1, 4]
    assert evidence["numeric_unresolved"] == [4]


def test_numeric_citation_lists_and_ranges_are_expanded():
    text = "Prior work [1, 3-5] and later findings [2; 6].\n\nReferences\n" + "\n".join(
        f"[{n}] Author, A. ({2020+n}). Example {n}." for n in range(1, 7)
    )
    entries = parse_reference_entries(split_reference_section(text)[1])
    evidence = citation_evidence(text, entries)
    assert evidence["numeric_citations"] == [1, 2, 3, 4, 5, 6]
    assert evidence["numeric_unresolved"] == []

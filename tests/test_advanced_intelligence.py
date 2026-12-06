from academic_intelligence import citation_evidence, detect_sections, parse_reference_entries, split_reference_section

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

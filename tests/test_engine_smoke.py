from doc_checker_engine import DocumentChecker

def test_document_checker_smoke():
    checker = DocumentChecker()
    source = "Mining haul road design affects truck productivity and operational efficiency."
    checker.add_corpus_document("source", source)
    text = (
        "Mining haul road design affects truck productivity and operational efficiency.\n\n"
        "This is another sentence with different content for a basic engine smoke test.\n\n"
        "Daftar Pustaka\n\n"
        "Santoso, B. (2020). Mining operations. Jakarta: Publisher."
    )
    report = checker.run(text)
    assert report.similarity is not None
    assert report.ai_style is not None
    assert report.citations is not None

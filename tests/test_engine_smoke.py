from doc_checker_engine import AIStyleAnalyzer, DocumentChecker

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


def test_ai_style_score_preserves_precision_and_exposes_components():
    from doc_checker_engine import AIStyleAnalyzer

    analyzer = AIStyleAnalyzer()
    human_style = (
        "Short sentences vary. This paragraph includes a longer explanation with "
        "several clauses, examples, and a different structure. Another short line follows. "
        "Researchers compare operational records, field observations, and measured outcomes. "
    ) * 18
    regular_style = (
        "Furthermore, this study is important. Furthermore, this study is important. "
        "Furthermore, this study is important. Therefore, this study is important. "
    ) * 45

    first = analyzer.analyze(human_style)
    second = analyzer.analyze(regular_style)

    assert set(first.components) == {
        "Sentence-length uniformity",
        "Repeated trigrams",
        "Transition density",
        "Repeated sentence starters",
        "Low lexical diversity",
    }
    assert abs(sum(first.components.values()) / 100 - first.score) < 0.00001
    assert abs(sum(second.components.values()) / 100 - second.score) < 0.00001
    assert first.score != second.score


def test_transition_density_matches_complete_phrases_only():
    analyzer = AIStyleAnalyzer()
    false_substring = analyzer.features("The system displays a crucial role in the process.")
    exact_phrase = analyzer.features("The system plays a crucial role in the process.")
    assert false_substring["transition_density"] == 0.0
    assert exact_phrase["transition_density"] > 0.0

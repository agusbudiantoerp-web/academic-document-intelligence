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


def test_trigram_repeat_ignores_sentence_boundary_and_function_word_phrases():
    analyzer = AIStyleAnalyzer()
    boundary_only = analyzer.features(
        "The company reported strong financial. Performance improved during the year."
    )
    repeated_common_phrase = analyzer.features(
        ("The results of the study were reported. " * 8)
    )
    assert boundary_only["trigram_repeat"] == 0.0
    assert repeated_common_phrase["trigram_repeat"] == 0.0


def test_trigram_repeat_counts_repeated_content_phrases_inside_prose():
    analyzer = AIStyleAnalyzer()
    text = (
        "Operational efficiency improved across the mining operations. "
        "Operational efficiency improved after the revised maintenance program. "
        "Operational efficiency improved following equipment replacement. "
        "Operational efficiency improved during the final evaluation."
    )
    features = analyzer.features(text)
    assert features["trigram_repeat"] > 0.0


def test_trigram_repeat_ignores_numeric_table_fragments():
    analyzer = AIStyleAnalyzer()
    text = (
        "Model R R Square Adjusted R Square Std Error Estimate "
        "1 0.6394 0.4087 0.3806 0.9543 "
        "Model R R Square Adjusted R Square Std Error Estimate "
        "2 0.4405 0.1940 0.1350 340.7781"
    )
    assert analyzer.features(text)["trigram_repeat"] == 0.0

def test_transition_phrase_does_not_cross_sentence_boundaries():
    analyzer = AIStyleAnalyzer()
    text = (
        "The analysis is complete in. "
        "Addition of further samples may improve the estimate."
    )
    assert analyzer.features(text)["transition_density"] == 0.0

def test_trigram_component_does_not_saturate_at_fixed_20_points():
    analyzer = AIStyleAnalyzer()
    base = {
        "cv_sentence_len": 0.8,
        "transition_density": 0.0,
        "top_starter_share": 0.0,
        "mattr": 0.8,
    }
    moderate = analyzer.score_components({**base, "trigram_repeat": 0.08})["Repeated trigrams"]
    elevated = analyzer.score_components({**base, "trigram_repeat": 0.20})["Repeated trigrams"]
    very_high = analyzer.score_components({**base, "trigram_repeat": 0.50})["Repeated trigrams"]

    assert 0.0 < moderate < elevated < very_high < 20.0
    assert len({moderate, elevated, very_high}) == 3

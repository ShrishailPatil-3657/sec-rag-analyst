from sec_rag_analyst.hybrid import rrf, tokenize, tokenize_v1


def test_tokenize_v1():
    assert tokenize_v1("Purchases of property, plant & equipment (1,577)") == [
        "purchases",
        "property",
        "plant",
        "equipment",
        "1",
        "577",
    ]


def test_tokenize_stems_words_and_keeps_numbers_whole():
    assert tokenize("Purchases of property, plant & equipment (1,577)") == [
        "purchas",
        "properti",
        "plant",
        "equip",
        "1577",
    ]


def test_tokenize_word_forms_match():
    # the question and the filing use different forms of the same word
    assert tokenize("purchased") == tokenize("purchases") == tokenize("purchasing")


def test_tokenize_numbers():
    assert tokenize("fiscal 2022. Revenue $3.5 billion, up 12%") == [
        "fiscal",
        "2022",
        "revenu",
        "3.5",
        "billion",
        "up",
        "12",
    ]


def test_rrf_chunk_in_both_lists_beats_chunk_first_in_only_one():
    # chunk 7 is first in one list and missing from the other; chunk 3 is second in both
    assert rrf([[7, 3, 1], [3, 4, 5]])[0] == 3


def test_rrf_keeps_chunks_that_appear_in_only_one_list():
    fused = rrf([[1, 2], [3]])
    assert set(fused) == {1, 2, 3}


def test_rrf_scores():
    # with k=60: chunk 1 gets 1/61 from both lists = 0.03279, chunk 2 gets 1/62 + 1/63 = 0.03200
    assert rrf([[1, 2], [1, 2]], k=60) == [1, 2]
    assert rrf([[1, 2], [2, 1]], k=60)[0] in (1, 2)  # a tie: either order is fine
    assert rrf([[5, 6, 7], [7, 5, 6]], k=60)[0] == 5  # 1/61+1/62 beats 1/63+1/61 beats 1/62+1/63


def test_rrf_empty():
    assert rrf([]) == []
    assert rrf([[], []]) == []


def test_rrf_weights():
    # chunks 7 and 3 swap places between the lists, so unweighted they tie; the heavier list decides
    assert rrf([[7, 3], [3, 7]], weights=[2, 1])[0] == 7
    assert rrf([[7, 3], [3, 7]], weights=[1, 2])[0] == 3
    assert rrf([[1, 2], [2, 1]], weights=[1, 1]) == rrf([[1, 2], [2, 1]])

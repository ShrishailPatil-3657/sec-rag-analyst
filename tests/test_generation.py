from sec_rag_analyst.generation import build_prompt


def test_prompt_labels_each_excerpt_with_its_page_and_ends_with_the_question():
    hits = [
        {"page_number": 60, "text": "Purchases of property,\n\n plant and equipment (1,577)"},
        {"page_number": 58, "text": "Total assets 36,500"},
    ]
    prompt = build_prompt("What was capex?", hits)

    assert "[page 60]\nPurchases of property, plant and equipment (1,577)" in prompt
    assert "[page 58]\nTotal assets 36,500" in prompt
    assert prompt.endswith("Question: What was capex?")
    assert "not found" in prompt


def test_filing_label_names_company_form_and_period():
    from sec_rag_analyst.generation import filing_label

    assert filing_label({"doc_name": "3M_2022_10K", "company": "3M", "doc_type": "10k"}) == "3M 10-K, fiscal 2022"
    assert (
        filing_label({"doc_name": "PEPSICO_2023Q1_EARNINGS", "company": "PepsiCo", "doc_type": "Earnings"})
        == "PepsiCo earnings release, Q1 2023"
    )
    assert (
        filing_label({"doc_name": "AMCOR_2023Q2_10Q", "company": "Amcor", "doc_type": "10q"}) == "Amcor 10-Q, Q2 2023"
    )
    assert (
        filing_label(
            {"doc_name": "JOHNSON_JOHNSON_2023_8K_dated-2023-08-30", "company": "Johnson & Johnson", "doc_type": "8k"}
        )
        == "Johnson & Johnson 8-K, dated 2023-08-30"
    )


def test_labelled_prompt_names_the_filing_and_drops_the_one_filing_claim():
    hits = [
        {"doc_name": "3M_2022_10K", "page_number": 42, "text": "Net sales 34,229"},
        {"doc_name": "3M_2018_10K", "page_number": 42, "text": "Net sales 32,765"},
    ]
    labels = {"3M_2022_10K": "3M 10-K, fiscal 2022", "3M_2018_10K": "3M 10-K, fiscal 2018"}
    prompt = build_prompt("What were 3M's FY2022 net sales?", hits, labels)

    assert "[3M 10-K, fiscal 2022, page 42]\nNet sales 34,229" in prompt
    assert "[3M 10-K, fiscal 2018, page 42]\nNet sales 32,765" in prompt
    assert "come from one SEC filing" not in prompt
    assert "several SEC filings" in prompt


def test_unlabelled_prompt_is_unchanged():
    # option A runs must stay reproducible: no labels, same rules as before
    prompt = build_prompt("Q?", [{"page_number": 1, "text": "x"}])
    assert "which come from one SEC filing" in prompt
    assert "[page 1]\nx" in prompt

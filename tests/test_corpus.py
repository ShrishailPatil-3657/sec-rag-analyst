"""Tests for the metadata filter in corpus.py."""

from sec_rag_analyst.corpus import detect_form_type, form_bonus, form_choice, narrow_by_form, pick_filings

FILINGS = [
    {"doc_name": "3M_2018_10K", "company": "3M", "doc_period": 2018, "doc_type": "10k"},
    {"doc_name": "3M_2022_10K", "company": "3M", "doc_period": 2022, "doc_type": "10k"},
    {"doc_name": "COCACOLA_2017_10K", "company": "Coca-Cola", "doc_period": 2017, "doc_type": "10k"},
    {"doc_name": "JPMORGAN_2021Q1_10Q", "company": "JPMorgan", "doc_period": 2021, "doc_type": "10q"},
    {"doc_name": "AES_2022_10K", "company": "AES Corporation", "doc_period": 2022, "doc_type": "10k"},
]
ALL = [f["doc_name"] for f in FILINGS]


def test_company_and_year_pick_one_filing():
    assert pick_filings("What is the FY2018 capital expenditure for 3M?", FILINGS) == ["3M_2018_10K"]


def test_without_year_rule_every_filing_of_the_company_is_kept():
    q = "What is the FY2018 capital expenditure for 3M?"
    assert pick_filings(q, FILINGS, use_year=False) == ["3M_2018_10K", "3M_2022_10K"]


def test_company_match_ignores_case():
    assert pick_filings("What industry does 3m operate in?", FILINGS) == ["3M_2018_10K", "3M_2022_10K"]


def test_aliases_are_used():
    assert pick_filings("What is Coca Cola's FY2017 ROA?", FILINGS) == ["COCACOLA_2017_10K"]
    assert pick_filings("Which of JPM's segments had the lowest revenue in 2021 Q1?", FILINGS) == [
        "JPMORGAN_2021Q1_10Q"
    ]


def test_names_match_whole_words_only():
    # "aes" is inside "sales": that must not select AES Corporation
    assert pick_filings("Which company had the best sales growth?", FILINGS) == ALL


def test_no_company_means_no_company_filter():
    assert pick_filings("What was total revenue in 2022?", FILINGS) == ["3M_2022_10K", "AES_2022_10K"]


def test_latest_year_mentioned_wins():
    assert pick_filings("How did 3M's capex change from 2018 to 2022?", FILINGS) == ["3M_2022_10K"]


def test_year_with_no_matching_filing_is_ignored():
    assert pick_filings("What was 3M's revenue in 2015?", FILINGS) == ["3M_2018_10K", "3M_2022_10K"]


def test_latest_year_without_a_filing_falls_back_to_an_earlier_mentioned_year():
    # 2024 is a forecast year with no filing; the filing is about 2018
    assert pick_filings("As of FY2018, what did 3M expect to pay in 2024?", FILINGS) == ["3M_2018_10K"]


def test_short_fiscal_year_counts():
    # "FY22" means fiscal 2022 (7 FinanceBench questions write it this way)
    assert pick_filings("What drove 3M's operating margin in FY22?", FILINGS) == ["3M_2022_10K"]
    assert pick_filings("What was 3M's FY 18 revenue?", FILINGS) == ["3M_2018_10K"]


def test_two_digit_number_without_fy_is_not_a_year():
    # "18%" is a percentage, not 2018
    assert pick_filings("Did 3M's revenue grow 18% in 2022?", FILINGS) == ["3M_2022_10K"]
    assert pick_filings("Did 3M's margin reach 18%?", FILINGS) == ["3M_2018_10K", "3M_2022_10K"]


def test_short_and_full_years_mix():
    assert pick_filings("How did 3M's capex change from FY18 to 2022?", FILINGS) == ["3M_2022_10K"]


def test_no_company_and_no_year_keeps_everything():
    assert pick_filings("What does the company do?", FILINGS) == ALL


def test_no_year_defaults_to_the_latest_filing_when_asked():
    q = "Does 3M maintain a stable trend of dividend distribution?"
    assert pick_filings(q, FILINGS, latest_if_no_year=True) == ["3M_2022_10K"]
    assert pick_filings(q, FILINGS) == ["3M_2018_10K", "3M_2022_10K"]  # off by default


def test_latest_default_needs_a_company():
    # without a company, "latest" would mean every company's newest filing: keep everything instead
    assert pick_filings("What does the company do?", FILINGS, latest_if_no_year=True) == ALL


def test_latest_default_does_not_override_a_mentioned_year():
    assert pick_filings("What was 3M's revenue in 2018?", FILINGS, latest_if_no_year=True) == ["3M_2018_10K"]
    # a year with no filing is still a stated year: don't silently swap in the latest one
    assert pick_filings("What was 3M's revenue in 2015?", FILINGS, latest_if_no_year=True) == [
        "3M_2018_10K",
        "3M_2022_10K",
    ]


# --- form type -------------------------------------------------------------------------------------------


SIBLINGS = [
    {"doc_name": "JNJ_2023_10K", "company": "Johnson & Johnson", "doc_period": 2023, "doc_type": "10k"},
    {"doc_name": "JNJ_2023Q2_10Q", "company": "Johnson & Johnson", "doc_period": 2023, "doc_type": "10q"},
    {"doc_name": "JNJ_2023_8K", "company": "Johnson & Johnson", "doc_period": 2023, "doc_type": "8k"},
    {"doc_name": "JNJ_2023Q2_EARNINGS", "company": "Johnson & Johnson", "doc_period": 2023, "doc_type": "Earnings"},
]
SIB = [f["doc_name"] for f in SIBLINGS]


def test_quarter_cues_point_to_10q():
    assert detect_form_type("What was JnJ's revenue in Q2 2023?") == "10q"
    assert detect_form_type("Revenue in Q22023 by region?") == "10q"
    assert detect_form_type("How did sales change this quarter?") == "10q"
    assert detect_form_type("What were q1 margins?") == "10q"


def test_q4_and_q_numbers_are_not_10q_cues():
    assert detect_form_type("What were Q4 2022 sales?") is None  # no 10-Q is filed for Q4
    assert detect_form_type("Is the Q23 model popular?") is None


def test_annual_and_8k_cues():
    assert detect_form_type("Which companies are mentioned in this 10K report?") == "10k"
    assert detect_form_type("Per the 10-K, what is the main risk?") == "10k"
    assert detect_form_type("What does the annual report say about debt?") == "10k"
    assert detect_form_type("What did the 8-K announce?") == "8k"
    assert detect_form_type("What did the 8K announce?") == "8k"


def test_no_cue_is_none():
    assert detect_form_type("Does 3M maintain a stable trend of dividend distribution?") is None
    assert detect_form_type("What is the 10KB file size?") is None


def test_prefer_10k_only_when_no_cue():
    assert form_choice("What was revenue?", prefer_10k=True) == "10k"
    assert form_choice("What was revenue?") is None
    assert form_choice("What was revenue in Q2?", prefer_10k=True) == "10q"  # an explicit cue wins


def test_hard_filter_keeps_only_that_type():
    assert narrow_by_form(SIB, SIBLINGS, "10q") == ["JNJ_2023Q2_10Q"]
    assert narrow_by_form(SIB, SIBLINGS, None) == SIB


def test_hard_filter_never_empties_the_list():
    assert narrow_by_form(["JNJ_2023_10K"], SIBLINGS, "8k") == ["JNJ_2023_10K"]


def test_soft_bonus_marks_only_that_type():
    assert form_bonus(SIB, SIBLINGS, "8k") == {"JNJ_2023_8K": 0.05}
    assert form_bonus(SIB, SIBLINGS, None) == {}

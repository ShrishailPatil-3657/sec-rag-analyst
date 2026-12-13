"""Tests for the metadata filter in corpus.py."""

from sec_rag_analyst.corpus import pick_filings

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

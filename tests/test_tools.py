import pytest

from tools import ToolError, exposure_calculator, resolve_portfolio


def as_dict(result):
    return {row[0]: (row[1], row[2]) for row in result["rows"]}


def test_tech_innovation_fund_is_all_technology(conn):
    result = exposure_calculator(conn, "Tech Innovation Fund")
    assert as_dict(result) == {"Technology": (100.0, 100.0)}


def test_international_equity_fund(conn):
    result = exposure_calculator(conn, "International Equity Fund")
    assert as_dict(result) == {"Energy": (38.0, 38.0), "Technology": (36.0, 36.0),
                               "Automotive": (15.0, 15.0), "Consumer Staples": (11.0, 11.0)}


def test_bonds_are_excluded_and_equities_sum_to_100(conn):
    result = exposure_calculator(conn, "Balanced Portfolio")
    assert result["excluded_bond_weight_pct"] == 64.0
    assert result["equity_weight_pct"] == 36.0
    assert as_dict(result)["Technology"] == (61.11, 22.0)
    assert sum(row[1] for row in result["rows"]) == pytest.approx(100, abs=0.05)


def test_portfolio_without_equities_returns_a_note(conn):
    result = exposure_calculator(conn, "Fixed Income Plus")
    assert result["rows"] == [] and "no equities" in result["note"]


@pytest.mark.parametrize("identifier, expected_id", [
    ("International Equity Fund", 7),
    ("international equity", 7),          # partial name (ground truth Q10)
    ("  Tech   Innovation Fund ", 3),     # extra spaces
    ("Tech Inovation Fund", 3),           # typo
    ("7", 7),                             # portfolio_id
    (7, 7),
])
def test_portfolio_name_resolution(conn, identifier, expected_id):
    assert resolve_portfolio(conn, identifier)[0] == expected_id


@pytest.mark.parametrize("identifier, message", [
    ("Total", "several portfolios"),      # ambiguous: never guess
    ("Hedge Fund", "Unknown portfolio"),
    ("99", "No portfolio with portfolio_id"),
    ("", "No portfolio given"),
    (None, "name or a portfolio_id"),
    (["Tech"], "name or a portfolio_id"),
    ("x" * 300, "too long"),
])
def test_bad_portfolio_input_gives_a_clear_error(conn, identifier, message):
    with pytest.raises(ToolError, match=message):
        resolve_portfolio(conn, identifier)

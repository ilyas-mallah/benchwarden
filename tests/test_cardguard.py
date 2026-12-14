"""The card guard: one test per rule, a fake billing source, and a run refused by an unreadable summary.

`modal billing summary` is the only source, so the tests feed it tuples: (metered, billed, credits applied) in dollars.
Credit left is the configured credit minus the metered figure, so the tests pin a configuration of their own.
"""
import json
from pathlib import Path

import pytest

from benchwarden import cardguard, launcher, ledger, modal_client

CARD = 0.25  # what the card had been charged when the baseline was recorded (the figure conftest.py writes)
LIMITS = {"per_caller": None, "per_day": None, "total": None}
DASHBOARD = cardguard.Credit(total_usd=400.0, extra_usd=0.0, reserve_usd=100.0, probe_cap_usd=2.0)
USED = 315.0  # the dashboard's used figure: $85 of the $400 left
EXTRA = cardguard.Credit(total_usd=400.0, extra_usd=200.0, reserve_usd=100.0, probe_cap_usd=2.0)


def billing(metered=0.0, billed=0.0, credits=0.0):
    """One `modal billing summary`: metered cost, billed to the card, credits applied, all in dollars."""
    return (metered, billed, credits)


def options(tmp_path, **kw):
    base = dict(gpus=["H100"], max_usd=2.0, go=True, budget_confirmed=True, workspace="ws",
                results=tmp_path / "results", ledger=tmp_path / "results" / "ledger.jsonl", quiet=True)
    return launcher.Options(**{**base, **kw})


@pytest.fixture
def modal(monkeypatch, tmp_path):
    """A $30 credit with no reserve, so the runner tests keep their small figures."""
    credit_file = tmp_path / "card_credit.json"
    credit_file.write_text(json.dumps({"total_credit_usd": 30.0, "extra_credit_usd": 0.0, "reserve_usd": 0.0,
                                       "probe_cap_usd": 2.0}))
    monkeypatch.setattr(cardguard, "CREDIT_FILE", credit_file)
    state = {"billing": billing(metered=26.0)}
    monkeypatch.setattr(modal_client, "workspace", lambda: "ws")
    monkeypatch.setattr(modal_client, "billing", lambda: state["billing"])
    monkeypatch.setattr(modal_client, "stop_apps", lambda prefix: [])
    monkeypatch.setattr(launcher, "stream_modal", lambda *a, **k: pytest.fail("Modal was touched"))
    return state


# The rules, against the fake billing source

def test_the_config_files_are_read_from_the_card_directory(tmp_path, monkeypatch):
    """No figure ships with the package: the guard reads `card_credit.json` and `card_baseline.json` from the directory
    `BENCHWARDEN_CARD_DIR` names, or `~/.config/benchwarden` when it is unset."""
    monkeypatch.setenv("BENCHWARDEN_CARD_DIR", str(tmp_path / "card"))
    assert cardguard.card_dir() == tmp_path / "card"
    monkeypatch.delenv("BENCHWARDEN_CARD_DIR")
    assert cardguard.card_dir() == Path.home() / ".config" / "benchwarden"


def test_no_credit_or_baseline_file_ships_in_the_package():
    package = Path(cardguard.__file__).parent
    assert not list(package.glob("card_*.json"))


def test_the_test_configuration_is_the_one_the_guard_reads():
    assert cardguard.baseline() == pytest.approx(CARD)
    assert cardguard.credit().granted_usd == pytest.approx(500.0)


def test_a_missing_configuration_refuses_and_says_where_to_put_it(tmp_path, monkeypatch):
    monkeypatch.setattr(cardguard, "CREDIT_FILE", tmp_path / "none" / "card_credit.json")
    monkeypatch.setattr(cardguard, "BASELINE_FILE", tmp_path / "none" / "card_baseline.json")
    with pytest.raises(cardguard.CardRisk, match="BENCHWARDEN_CARD_DIR"):
        cardguard.credit()
    with pytest.raises(cardguard.CardRisk, match="BENCHWARDEN_CARD_DIR"):
        cardguard.baseline()


def test_the_example_files_read_clean_and_hold_neutral_figures():
    examples = Path(__file__).resolve().parents[1] / "examples" / "card-guard"
    assert cardguard.baseline(examples / "card_baseline.json") == 0.0
    credit = cardguard.credit(examples / "card_credit.json")
    assert credit.granted_usd == 30.0 and credit.reserve_usd == 1.0


def test_a_billed_cost_above_the_baseline_refuses():
    with pytest.raises(cardguard.CardRisk) as info:
        cardguard.check(billing(metered=10.0, billed=CARD + 0.02), 1.0, CARD, DASHBOARD)
    assert info.value.rule == cardguard.RULE_BILLED
    assert "$0.27" in str(info.value) and "$0.25" in str(info.value)


def test_a_billed_cost_at_the_baseline_passes():
    verdict = cardguard.check(billing(metered=10.0, billed=CARD), 1.0, CARD, DASHBOARD)
    assert verdict["billed"] == pytest.approx(CARD) and verdict["left"] == pytest.approx(390.0)


def test_the_credit_applied_column_is_not_the_credit_available():
    """The bug: credits applied $312.50 was compared with metered $315.00 plus the cap, so every start was refused."""
    verdict = cardguard.check(billing(metered=USED, credits=312.50), 1.5, CARD, DASHBOARD)
    assert verdict["left"] == pytest.approx(85.00) and verdict["applied"] == pytest.approx(312.50)


def test_a_probe_under_the_probe_cap_passes_below_the_reserve():
    """(a) $85.00 left is under the $100 reserve, and the $1.50 probe still passes."""
    verdict = cardguard.check(billing(metered=USED), 1.5, CARD, DASHBOARD)
    assert verdict["left"] == pytest.approx(85.00) and verdict["remaining"] == pytest.approx(83.50)


def test_a_probe_cap_over_the_credit_left_still_refuses():
    with pytest.raises(cardguard.CardRisk) as info:
        cardguard.check(billing(metered=399.0), 1.5, CARD, DASHBOARD)
    assert info.value.rule == cardguard.RULE_CREDIT
    assert "over the $1.00 of credit left" in str(info.value) and "by $0.50" in str(info.value)


def test_a_cap_over_the_credit_left_refuses():
    """(b) $90 is over the $85.00 left, and over the reserve headroom too."""
    with pytest.raises(cardguard.CardRisk) as info:
        cardguard.check(billing(metered=USED), 90.0, CARD, DASHBOARD)
    assert info.value.rule == cardguard.RULE_CREDIT
    assert "over the $85.00 of credit left" in str(info.value)


def test_a_cap_that_dips_into_the_reserve_refuses():
    """(c) $30 fits the $85.00 left but would leave $55.00, under the $100 reserve."""
    with pytest.raises(cardguard.CardRisk) as info:
        cardguard.check(billing(metered=USED), 30.0, CARD, DASHBOARD)
    assert info.value.rule == cardguard.RULE_RESERVE
    assert "leave $55.00" in str(info.value) and "under the $100.00 reserve by $45.00" in str(info.value)


def test_extra_credit_raises_the_credit_left_and_clears_the_reserve():
    """(d) $200 more makes $285.00 left, and the $30 run that dipped into the reserve now leaves $255.00."""
    verdict = cardguard.check(billing(metered=USED), 30.0, CARD, EXTRA)
    assert verdict["left"] == pytest.approx(285.00) and verdict["remaining"] == pytest.approx(255.00)


def test_a_cap_leaving_exactly_the_reserve_passes():
    assert cardguard.check(billing(metered=270.0), 30.0, CARD, DASHBOARD)["remaining"] == pytest.approx(100.0)


def test_a_cap_at_the_probe_cap_is_held_by_the_reserve():
    with pytest.raises(cardguard.CardRisk) as info:
        cardguard.check(billing(metered=USED), 2.0, CARD, DASHBOARD)
    assert info.value.rule == cardguard.RULE_RESERVE


def test_other_open_runs_count_against_the_credit_left():
    """(e) $84 of open runs leaves $1.31 of the $85.00, so a $1.50 cap is over it where the same cap alone passes."""
    assert cardguard.check(billing(metered=USED), 1.5, CARD, DASHBOARD, others=0.0)["remaining"] == pytest.approx(83.50)
    with pytest.raises(cardguard.CardRisk) as info:
        cardguard.check(billing(metered=USED), 1.5, CARD, DASHBOARD, others=84.0)
    assert info.value.rule == cardguard.RULE_CREDIT
    assert "other open runs $84.00 and this run's $1.50 cap is $85.50" in str(info.value)


def test_other_open_runs_count_against_the_reserve():
    with pytest.raises(cardguard.CardRisk) as info:
        cardguard.check(billing(metered=USED), 30.0, CARD, EXTRA, others=160.0)
    assert info.value.rule == cardguard.RULE_RESERVE  # 285.00 - 160 - 30 = 95.00, under 100
    verdict = cardguard.check(billing(metered=USED), 30.0, CARD, EXTRA, others=150.0)
    assert verdict["remaining"] == pytest.approx(105.00)


def test_a_summary_that_cannot_be_read_refuses():
    for empty in (None, (), {}):
        with pytest.raises(cardguard.CardRisk, match="did not answer"):
            cardguard.check(empty, 1.0, CARD, DASHBOARD)


def test_a_missing_cap_refuses():
    with pytest.raises(cardguard.CardRisk, match="no --max-usd cap"):
        cardguard.check(billing(metered=USED), 0, CARD, DASHBOARD)


def test_a_baseline_that_cannot_be_read_refuses(tmp_path):
    with pytest.raises(cardguard.CardRisk) as info:
        cardguard.baseline(tmp_path / "absent.json")
    assert info.value.rule == cardguard.RULE_BILLED


@pytest.mark.parametrize("text", ["", "{}", '{"total_credit_usd": "many"}',
                                  '{"total_credit_usd": 430, "extra_credit_usd": -1, "reserve_usd": 100, '
                                  '"probe_cap_usd": 2}'])
def test_a_credit_configuration_that_cannot_be_read_refuses(tmp_path, text):
    path = tmp_path / "card_credit.json"
    path.write_text(text)
    with pytest.raises(cardguard.CardRisk) as info:
        cardguard.credit(path)
    assert info.value.rule == cardguard.RULE_CREDIT
    with pytest.raises(cardguard.CardRisk):
        cardguard.credit(tmp_path / "absent.json")


# The same rules through the runner

def test_an_unreadable_summary_refuses_the_run(tmp_path, modal):
    modal["billing"] = None
    with pytest.raises(launcher.Refusal, match="did not answer"):
        launcher.preflight(options(tmp_path), log=lambda *_: None)


def test_the_run_cap_counts_against_the_credit_not_one_containers_cap(tmp_path, modal):
    """$2.40 of container fits the $2.50 left, the $4.10 the run may spend does not."""
    modal["billing"] = billing(metered=27.5)
    cardguard.check(modal["billing"], 2.40, cardguard.baseline(), cardguard.credit())
    with pytest.raises(launcher.Refusal, match=cardguard.RULE_CREDIT):
        launcher.preflight(options(tmp_path, max_usd=4.10), log=lambda *_: None)


@pytest.mark.parametrize("gpu", ["H100", "H100:2", "H100:4", "H100:8"])
def test_the_guard_holds_whatever_the_gpu_count(tmp_path, modal, gpu):
    modal["billing"] = billing(metered=29.0)  # $1.00 of credit left, whatever the container asks for
    with pytest.raises(launcher.Refusal, match=cardguard.RULE_CREDIT):
        launcher.preflight(options(tmp_path, gpus=[gpu]), log=lambda *_: None)


def test_a_run_another_caller_booked_counts_against_the_credit(tmp_path, modal):
    other = ledger.reserve(options(tmp_path).ledger, "other", 3.0, LIMITS)
    with pytest.raises(launcher.Refusal, match="other open runs"):
        launcher.preflight(options(tmp_path), log=lambda *_: None)
    assert ledger.jobs(ledger.read(options(tmp_path).ledger))[other]["spent"] is None


def test_a_run_booked_while_this_one_reserved_is_refused_and_settled_at_nothing(tmp_path, modal, monkeypatch):
    real = ledger.reserve_all

    def competing(path, caller, items, limits, pool=None):
        ids = real(path, caller, items, limits, pool)
        real(path, "other", [(3.0, "layer")], LIMITS, pool)  # the other caller reserved a moment later
        return ids

    monkeypatch.setattr(ledger, "reserve_all", competing)
    leg = {"label": "", "gpu": "H100", "rate_hour": 3.95, "timeout_s": 600, "job": {}}
    with pytest.raises(launcher.Refusal, match="other open runs"):
        launcher.run_paid("layer-h100", [leg], options(tmp_path), log=lambda *_: None)
    jobs = ledger.jobs(ledger.read(options(tmp_path).ledger))
    assert sum(entry["spent"] is None for entry in jobs.values()) == 1  # the other caller's run stays open
    assert sum(entry["spent"] == 0.0 for entry in jobs.values()) == 1  # ours is released, nothing was booked
    assert any((entry.get("note") or "").startswith("refused by the card guard") for entry in jobs.values())


def test_a_probe_of_a_live_reading_passes_and_a_larger_run_does_not(tmp_path, modal, monkeypatch):
    """Metered $348.38, credits applied $312.50, a $1.50 cap. With $500 granted that leaves $151.62: a $110 cap leaves
    $41.62, under the $50 reserve, and a $200 cap is over the credit left."""
    credit_file = tmp_path / "big_credit.json"
    credit_file.write_text(json.dumps({"total_credit_usd": 300.0, "extra_credit_usd": 200.0, "reserve_usd": 50.0,
                                       "probe_cap_usd": 2.0}))
    monkeypatch.setattr(cardguard, "CREDIT_FILE", credit_file)
    modal["billing"] = billing(metered=348.38, billed=CARD, credits=312.50)
    launcher.preflight(options(tmp_path, max_usd=1.5), log=lambda *_: None)
    with pytest.raises(launcher.Refusal, match=cardguard.RULE_RESERVE):
        launcher.preflight(options(tmp_path, max_usd=110.0), log=lambda *_: None)
    with pytest.raises(launcher.Refusal, match=cardguard.RULE_CREDIT):
        launcher.preflight(options(tmp_path, max_usd=200.0), log=lambda *_: None)


def test_the_reading_is_printed_before_the_run(tmp_path, modal):
    lines = []
    launcher.preflight(options(tmp_path), log=lines.append)
    assert any(f"billed $0.00 against the ${CARD:.2f} baseline" in line for line in lines)
    assert any("of credit" in line for line in lines)


def test_there_is_no_override():
    assert "allow_card" not in launcher.Options.__dataclass_fields__
    with pytest.raises(TypeError):
        launcher.Options(allow_card=True)

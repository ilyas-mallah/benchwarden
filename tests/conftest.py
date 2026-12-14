"""Every test reads a card guard configuration of its own, never the one in the user's home directory."""
import json

import pytest

from benchwarden import cardguard


@pytest.fixture(autouse=True)
def card_guard_files(tmp_path_factory, monkeypatch):
    folder = tmp_path_factory.mktemp("card")
    (folder / "card_credit.json").write_text(json.dumps({"total_credit_usd": 500.0, "extra_credit_usd": 0.0,
                                                          "reserve_usd": 0.5, "probe_cap_usd": 2.0}))
    (folder / "card_baseline.json").write_text(json.dumps({"billed_usd": 0.25}))
    monkeypatch.setattr(cardguard, "CREDIT_FILE", folder / "card_credit.json")
    monkeypatch.setattr(cardguard, "BASELINE_FILE", folder / "card_baseline.json")

"""The card guard: the three rules that stop a paid start from putting dollars on the card.

It reads two small files you keep, `card_baseline.json` and `card_credit.json` (see `card_dir`), so a paid start without
them is refused.

The rules read `modal billing summary` live, the same reading `status` prints, so a run another caller started counts
too. There is no cache and no override:

1. `billed above baseline`: the month's billed cost may not rise above the number recorded in `card_baseline.json`. That
   number is what the card had already been charged when the baseline was recorded; anything above it is a new charge.
2. `cap not covered by credit`: the caps of other callers' runs still open in the shared ledger plus this run's own
   `--max-usd` cap may not pass the credit left. The whole run cap is counted, not the cap of one container.
3. `cap dips into the credit reserve`: a run whose cap is `probe_cap_usd` or more must leave `reserve_usd` of credit
   untouched. A probe under that cap is held by rule 2 alone.

Credit left is the credit granted in `card_credit.json` (`total_credit_usd` plus `extra_credit_usd`) minus the dollars
used. A summary that cannot be read is a refusal, never a pass.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path


def card_dir():
    """Where the two configuration files live: `BENCHWARDEN_CARD_DIR`, else `~/.config/benchwarden`. Nothing ships with
    the package; `examples/card-guard/` holds templates to copy there and edit."""
    return Path(os.environ.get("BENCHWARDEN_CARD_DIR") or Path.home() / ".config" / "benchwarden")


BASELINE_FILE = card_dir() / "card_baseline.json"
CREDIT_FILE = card_dir() / "card_credit.json"
WHERE = ("; copy examples/card-guard/*.json to the directory BENCHWARDEN_CARD_DIR names (default ~/.config/benchwarden) "
         "and edit them")
EPSILON = 0.005  # a rounded cent: a billed figure is reported to two decimals
RULE_BILLED = "billed above baseline"
RULE_CREDIT = "cap not covered by credit"
RULE_RESERVE = "cap dips into the credit reserve"


class CardRisk(Exception):
    """A paid start the guard refuses. `rule` is the rule that stopped it."""

    def __init__(self, rule, message):
        super().__init__(f"{rule}: {message}")
        self.rule = rule


def baseline(path=None):
    """The billed figure recorded as the baseline, in dollars."""
    path = Path(path or BASELINE_FILE)
    try:
        recorded = json.loads(path.read_text(encoding="utf-8"))["billed_usd"]
        return float(recorded)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise CardRisk(RULE_BILLED, f"no readable baseline in {path} ({error}), so a new card charge cannot be told "
                                    f"from the recorded one{WHERE}") from None


@dataclass(frozen=True)
class Credit:
    """The credit the account may spend, in dollars, as `card_credit.json` configures it."""
    total_usd: float
    extra_usd: float
    reserve_usd: float
    probe_cap_usd: float

    @property
    def granted_usd(self):
        return self.total_usd + self.extra_usd


def credit(path=None):
    """The credit configuration from `card_credit.json`. Raises CardRisk when a key is missing or not a non-negative
    number, since the credit left cannot be told without it."""
    path = Path(path or CREDIT_FILE)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        values = [float(data[key]) for key in ("total_credit_usd", "extra_credit_usd", "reserve_usd", "probe_cap_usd")]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise CardRisk(RULE_CREDIT, f"no readable credit configuration in {path} ({error}), so the credit left cannot "
                                    f"be told{WHERE}") from None
    if any(value < 0 for value in values):
        raise CardRisk(RULE_CREDIT, f"a credit figure in {path} is negative")
    return Credit(*values)


def check(billing, cap, baseline_usd, credit_config, others=0.0):
    """Read one `modal billing summary` against the three rules. `billing` is (metered, billed, credits applied) in
    dollars, `cap` the run's own cap, `credit_config` a Credit, `others` the dollars of other callers' runs still open
    in the ledger. Returns the reading and the credit this run leaves spare; raises CardRisk naming the rule that
    stopped it."""
    if not billing or len(billing) < 3:
        raise CardRisk(RULE_BILLED, "`modal billing summary` did not answer, so no rule can be checked")
    # The used figure is the metered cost, never the credits column: that column is the credit already applied, which
    # trails the meter, so reading it as credit available (or as the used figure) overstates what is left.
    metered, billed, applied = (float(value) for value in billing[:3])
    if billed > float(baseline_usd) + EPSILON:
        raise CardRisk(RULE_BILLED, f"the card has been billed ${billed:.2f}, above the recorded baseline of "
                                    f"${float(baseline_usd):.2f}; raise the baseline in {BASELINE_FILE.name} only "
                                    "after a credit lands")
    if not cap or cap <= 0:
        raise CardRisk(RULE_CREDIT, "no --max-usd cap to count against the credit")
    left = credit_config.granted_usd - metered
    need = float(others) + float(cap)
    if need > left + EPSILON:
        raise CardRisk(RULE_CREDIT, f"other open runs ${float(others):.2f} and this run's ${float(cap):.2f} cap is "
                                    f"${need:.2f}, over the ${left:.2f} of credit left "
                                    f"(${credit_config.granted_usd:.2f} granted less ${metered:.2f} used) by "
                                    f"${need - left:.2f}")
    spare = left - need
    if cap >= credit_config.probe_cap_usd and spare < credit_config.reserve_usd - EPSILON:
        raise CardRisk(RULE_RESERVE, f"other open runs ${float(others):.2f} and this run's ${float(cap):.2f} cap leave "
                                     f"${spare:.2f} of the ${left:.2f} of credit left, under the "
                                     f"${credit_config.reserve_usd:.2f} reserve by "
                                     f"${credit_config.reserve_usd - spare:.2f}; only a cap under "
                                     f"${credit_config.probe_cap_usd:.2f} may use the reserve")
    return {"metered": metered, "billed": billed, "applied": applied, "left": round(left, 4), "cap": float(cap),
            "others": float(others), "remaining": round(spare, 4)}

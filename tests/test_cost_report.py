"""The cost table and the Platforms used text, from ledger rows of both generations."""
import json

import pytest

from benchwarden import cost_report as cr


def entry(run, **more):
    base = {"run": run, "stage": "layer", "gpu": "H100", "pool": "competition", "cap": 3.0, "estimate": 1.6, "spent": 0.5,
            "head": "a" * 40, "base": "b" * 40, "billed_before": 0.0, "billed_after": 0.0, "metered_delta": 0.5,
            "left_behind": []}
    return {**base, **more}


def write_summary(results, run, seconds, **more):
    (results / run).mkdir(parents=True)
    (results / run / "summary.json").write_text(json.dumps({"steps": [], "runtime_s": seconds, **more}))


def test_a_run_is_starter_funded_until_the_pool_file_says_otherwise(tmp_path):
    assert cr.paid_from("20261201-214053-layer-h100", tmp_path) == "starter"
    (tmp_path / "pool.json").write_text('{"competition_credit_since": "2026-12-02T08:00:00+00:00"}')
    assert cr.paid_from("20261201-214053-layer-h100", tmp_path) == "starter"
    assert cr.paid_from("20261202-090000-layer-h100", tmp_path) == "competition"
    assert cr.paid_from("20261202-090000-smoke-t4", tmp_path) == "starter"


def test_leftovers_keep_only_the_runs_own_app(tmp_path):
    own = "halo-runner-20261201-214053-layer-h100"
    other = json.dumps({"app_id": "ap-9", "description": "halo-runner-20261201-214051-layer-h100", "state": "ephemeral"})
    mine = json.dumps({"app_id": "ap-8", "description": "halo-runner-20261201-230000-layer-h100", "state": "ephemeral"})
    assert own
    rows = cr.build_rows([entry("20261201-214053-layer-h100", left_behind=[other, "containers still listed: 1"]),
                          entry("20261201-230000-layer-h100",
                                left_behind=[mine, "containers of halo-runner-20261201-230000-layer-h100: 1",
                                             "containers of halo-runner-other: 2"]),
                          entry("20261202-100000-layer-h100", app="benchwarden-20261202-100000-layer-h100",
                                left_behind=["app benchwarden-20261202-100000-layer-h100 lists 2 containers",
                                             "app benchwarden-other lists 1 containers"])], tmp_path)
    assert rows[0]["left"] == [] and rows[0]["unattributed"]
    assert rows[1]["left"] == ["app halo-runner-20261201-230000-layer-h100 still ephemeral",
                               "containers of halo-runner-20261201-230000-layer-h100: 1"]
    assert rows[2]["left"] == ["app benchwarden-20261202-100000-layer-h100 lists 2 containers"]


def test_runs_that_overlap_share_one_meter_reading(tmp_path):
    ledger = [entry("20261201-214051-layer-h100", metered_delta=1.32), entry("20261201-214053-layer-h100", metered_delta=1.32),
              entry("20261201-230000-layer-h100", metered_delta=0.25)]
    for e in ledger:
        write_summary(tmp_path, e["run"], 300.0)
    rows = cr.build_rows(ledger, tmp_path)
    assert [r["shared"] for r in rows] == [True, True, False]
    assert cr.metered_total(rows) == pytest.approx(1.57)
    table = cr.cost_table(rows, 5.0, pool_known=False)
    assert "| Total (3 runs) |" in table and "$1.57" in table and "Starter credit" in table and "$5.00" in table
    assert "$1.32*" in table and "$0.25 |" in table


def test_a_matrix_group_is_one_meter_reading(tmp_path):
    ledger = [entry(f"20261202-100000-matrix-h100-{x}", stage="matrix", group="20261202-100000-matrix-h100",
                    dir=f"20261202-100000-matrix-h100/{x}", metered_delta=0.7) for x in ("a", "b")]
    rows = cr.build_rows(ledger, tmp_path)
    assert cr.metered_total(rows) == pytest.approx(0.7)


def test_new_rows_carry_their_own_runtime_and_open_jobs_are_left_out(tmp_path):
    rows = cr.build_rows([entry("20261202-100000-bakeoff", stage="bakeoff", runtime_s=150.0, fetch_s=30.0),
                          {"run": "20261202-110000-layer-h100", "spent": None, "stage": "layer"}], tmp_path)
    assert len(rows) == 1 and rows[0]["wall_min"] == pytest.approx(3.0)


def test_the_platforms_text_is_plain_facts(tmp_path):
    ledger = [entry("20261201-214053-layer-h100"), entry("20261201-230000-fit-h100", stage="fit", n=8, volume="halo-runs",
                                                         gpu="H100", spent=11.0),
              entry("20261201-210000-smoke-t4", stage="smoke", gpu="T4", pool="starter", spent=0.1)]
    text = cr.platforms_used(cr.build_rows(ledger, tmp_path))
    assert "8x H100" in text and "1x T4" in text and "Volume v2 named halo-runs" in text
    assert "hopper-1.3.0" in text and "Why Modal" in text
    for bad in (chr(0x2014), " - ", " -- "):
        assert bad not in text
    assert "starmap" not in text  # no matrix ran, so it is not claimed

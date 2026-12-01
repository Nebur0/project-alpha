"""Test della dashboard locale (dati e server, nessuna rete esterna)."""

import json
import shutil
import threading
import urllib.error
import urllib.request
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from project_alpha.dashboard.data import overview
from project_alpha.dashboard.server import create_server, page_html
from project_alpha.execution.broker import SimulatedBroker
from project_alpha.paper import load_paper_config, run_paper

REPO = Path(__file__).resolve().parents[1]


def _bars(symbols, days=120, seed=0, end="2026-11-09"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=end, periods=days, tz="UTC") + pd.Timedelta(hours=5)
    rows = []
    for index, symbol in enumerate(symbols):
        price = 100.0 + 10 * index
        for timestamp in dates:
            price *= 1 + rng.normal(0, 0.008)
            rows.append({"symbol": symbol, "timestamp": timestamp, "close": price})
    return pd.DataFrame(rows)


@pytest.fixture()
def repo(tmp_path):
    (tmp_path / "configs").mkdir()
    shutil.copy(REPO / "configs" / "paper_core_v1.toml", tmp_path / "configs")
    shutil.copytree(REPO / "reports" / "research", tmp_path / "reports" / "research")
    return tmp_path


def test_overview_without_paper_runs_explains_what_is_missing(repo) -> None:
    data = overview(repo, "configs/paper_core_v1.toml")

    assert data["paper"]["available"] is False
    assert data["signals"]["available"] is False
    assert data["ips"]["limits"]["stop_drawdown"] == -0.12
    assert data["ips"]["limits"]["ips_max_drawdown"] == -0.15
    assert data["ips"]["group_weights"] == pytest.approx(
        {"azioni": 0.6, "obbligazioni": 0.3, "reali": 0.1}
    )
    names = {run["name"] for run in data["research"]["runs"]}
    assert {"dev15_v1", "etf_multiasset_v1"} <= names
    assert "etf_multiasset_v1" in data["research"]["baselines"]
    json.dumps(data, allow_nan=False)


def test_overview_reads_paper_log(repo) -> None:
    config = load_paper_config(repo / "configs" / "paper_core_v1.toml", root=repo)
    broker = SimulatedBroker(cash=10_000.0, commission_rate=0.0)
    now = datetime(2026, 11, 9, 22, 30, tzinfo=UTC)
    run_paper(config, broker, frame=_bars(config.symbols), submit=True, now=now)

    paper = overview(repo, "configs/paper_core_v1.toml")["paper"]

    assert paper["available"] and paper["runs"] == 1 and paper["submitted_runs"] == 1
    assert paper["last"]["status"] == "EXECUTED"
    assert set(paper["last"]["target_weights"]) == set(config.weights)
    assert paper["last"]["orders"][0]["status"] == "FILLED"
    assert paper["state"]["peak_equity"] == pytest.approx(paper["last"]["equity"], abs=0.01)


def test_old_paper_log_gains_new_columns(repo) -> None:
    config = load_paper_config(repo / "configs" / "paper_core_v1.toml", root=repo)
    config.log.parent.mkdir(parents=True)
    config.log.write_text("run_timestamp_utc,mode,status\n2026-11-01,DRY_RUN,DRY_RUN\n")
    now = datetime(2026, 11, 9, 22, 30, tzinfo=UTC)

    run_paper(replace(config), SimulatedBroker(cash=10_000.0), frame=_bars(config.symbols), now=now)

    header = config.log.read_text().splitlines()[0]
    assert "target_weights" in header and "current_weights" in header


def test_server_is_local_only_and_read_only(repo) -> None:
    with pytest.raises(ValueError, match="locale"):
        create_server(repo, "configs/paper_core_v1.toml", host="0.0.0.0", port=0)

    server = create_server(repo, "configs/paper_core_v1.toml", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    try:
        with urllib.request.urlopen(f"{base}/") as response:
            assert "<title>Alpha</title>" in response.read().decode("utf-8")
            assert "default-src 'none'" in response.headers["Content-Security-Policy"]

        with urllib.request.urlopen(f"{base}/api/overview") as response:
            assert json.loads(response.read())["ips"]["name"] == "core_bilanciato_v1"

        with urllib.request.urlopen(f"{base}/api/candles") as response:
            assert "symbols" in json.loads(response.read())

        post = urllib.request.Request(f"{base}/api/overview", data=b"{}", method="POST")
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(post)
        assert error.value.code == 404  # nessuna azione sui dati via POST

        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(f"{base}/../.env")
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_page_has_no_external_resources() -> None:
    html = page_html()

    assert "http://" not in html.replace("http://127.0.0.1", "")
    assert "https://" not in html


def test_strategies_section_includes_equity_history(tmp_path) -> None:
    from project_alpha.dashboard.data import strategies_section

    (tmp_path / "configs").mkdir()
    shutil.copy(
        Path(__file__).resolve().parents[1] / "configs" / "paper_permanente_v1.toml",
        tmp_path / "configs" / "paper_permanente_v1.toml",
    )
    log = tmp_path / "reports" / "paper_permanente" / "paper_log.csv"
    log.parent.mkdir(parents=True)
    log.write_text(
        "run_timestamp_utc,mode,status,equity,drawdown,current_exposure\n"
        "2026-11-17T22:00:00+00:00,DRY_RUN,DRY_RUN,10000,0,0\n"
        "2026-11-18T22:00:00+00:00,SUBMIT,SUBMITTED,10000,0,0\n"
        "2026-11-19T22:00:00+00:00,SUBMIT,WITHIN_BANDS,10100,0,0.75\n",
        encoding="utf-8",
    )

    (row,) = strategies_section(tmp_path)

    assert row["budget"] == 10000.0
    assert row["history"] == [
        ["2026-11-18T22:00:00+00:00", 10000.0, 0.0],
        ["2026-11-19T22:00:00+00:00", 10100.0, 0.0],
    ]
    assert row["ips"]["limits"]["stop_drawdown"] == -0.12
    assert row["return"] == pytest.approx(0.01)


def test_news_section_keeps_portfolio_news_beyond_the_cap(tmp_path, monkeypatch) -> None:
    from project_alpha.dashboard import data

    now = pd.Timestamp.now(tz="UTC")
    items = [
        {"id": i, "created_at": (now - pd.Timedelta(minutes=i)).isoformat(), "feeds": ["market"]}
        for i in range(10)
    ]
    items.append(
        {"id": 99, "created_at": (now - pd.Timedelta(hours=5)).isoformat(), "feeds": ["portfolio"]}
    )
    news = tmp_path / "data" / "news"
    news.mkdir(parents=True)
    (news / "news.json").write_text(json.dumps(items), encoding="utf-8")
    monkeypatch.setattr(data, "NEWS_MAX", 3)

    section = data.news_section(tmp_path)

    assert [item["id"] for item in section["items"]] == [0, 1, 2, 99]


def test_journal_merges_milestones_evenings_and_engine_events(tmp_path) -> None:
    from project_alpha.dashboard.data import journal_section

    (tmp_path / "configs").mkdir()
    shutil.copy(
        Path(__file__).resolve().parents[1] / "configs" / "paper_permanente_v1.toml",
        tmp_path / "configs" / "paper_permanente_v1.toml",
    )
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "diario.json").write_text(
        json.dumps([{"date": "2026-01-02", "title": "Inizio", "text": "Prima tappa."}]),
        encoding="utf-8",
    )
    now = pd.Timestamp.now(tz="UTC")
    log = tmp_path / "reports" / "paper_permanente" / "paper_log.csv"
    log.parent.mkdir(parents=True)
    orders = json.dumps([{"symbol": "SPY", "side": "BUY", "quantity": 2, "reference_price": 500}])
    frame = pd.DataFrame(
        [
            {
                "run_timestamp_utc": (now - pd.Timedelta(days=2)).isoformat(),
                "mode": "DRY_RUN",
                "status": "DRY_RUN",
                "equity": 10000,
                "orders": "",
            },
            {
                "run_timestamp_utc": (now - pd.Timedelta(days=1)).isoformat(),
                "mode": "SUBMIT",
                "status": "SUBMITTED",
                "equity": 10000,
                "orders": orders,
            },
        ]
    )
    frame.to_csv(log, index=False)
    engine = tmp_path / "reports" / "paper" / "engine.log"
    engine.parent.mkdir(parents=True)
    stamp = (now - pd.Timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    engine.write_text(
        f"{stamp} motore avviato\n{stamp} lavoro orario fallito: rete assente\n"
        f"{stamp} lavoro serale: seduta 2026-11-30 (SUBMIT)\n",
        encoding="utf-8",
    )

    items = journal_section(tmp_path)["items"]

    assert [item["kind"] for item in items] == ["sistema", "problema", "sera", "progetto"]
    assert items[2]["orders"] == [{"symbol": "SPY", "side": "BUY", "notional": 1000}]
    assert items[3]["title"] == "Inizio"


def test_candles_section_builds_daily_and_weekly_candles_with_trend(tmp_path) -> None:
    from project_alpha.dashboard.data import candles_section

    (tmp_path / "configs").mkdir()
    shutil.copy(
        Path(__file__).resolve().parents[1] / "configs" / "paper_permanente_v1.toml",
        tmp_path / "configs" / "paper_permanente_v1.toml",
    )
    days = pd.bdate_range(end="2026-11-27", periods=400, tz="UTC") + pd.Timedelta(hours=5)
    rows = []
    for symbol, slope in (("SPY", 0.2), ("TLT", -0.1), ("GLD", 0.05)):
        for i, ts in enumerate(days):
            price = 100 + slope * i
            rows.append(
                {
                    "symbol": symbol,
                    "timestamp": ts,
                    "open": price - 0.1,
                    "high": price + 0.5,
                    "low": price - 0.5,
                    "close": price,
                    "volume": 1,
                }
            )
    data = tmp_path / "data" / "raw" / "bars_core.csv"
    data.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(data, index=False)

    section = candles_section(tmp_path)

    spy, tlt = section["symbols"]["SPY"], section["symbols"]["TLT"]
    assert spy["trend"] is True and tlt["trend"] is False
    assert spy["weekly"][-1][0] == "2026-11-27"
    week = spy["weekly"][-1]
    assert week[2] >= max(week[1], week[4]) and week[3] <= min(week[1], week[4])
    assert spy["weekly"][-1][5] is not None  # media di 40 settimane disponibile
    assert len(spy["daily"]) <= 260

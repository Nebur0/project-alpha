"""Dati della dashboard: legge solo file del repository, mai il broker né ``.env``.

Ogni sezione è indipendente: se un file manca (es. paper trading non ancora
avviato) la sezione dice cosa manca invece di far fallire tutta la pagina.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from typing import Any

import pandas as pd

from project_alpha.monitor import check_paper, load_inputs
from project_alpha.paper import PaperConfig, PaperState, load_paper_config

HISTORY_LIMIT = 2000


def _clean(value: Any) -> Any:
    """Valori pandas/numpy → JSON (NaN → None)."""
    if value is None:
        return None

    if isinstance(value, float):
        return value if isfinite(value) else None

    if hasattr(value, "item"):
        return _clean(value.item())

    return value


def _json_cell(value: Any) -> Any:
    if not isinstance(value, str) or not value.strip():
        return None

    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists() or path.stat().st_size == 0:
        return None

    frame = pd.read_csv(path)
    return None if frame.empty else frame


# ----------------------------------------------------------------------
# Sezioni
# ----------------------------------------------------------------------


def ips_section(config: PaperConfig) -> dict[str, Any]:
    groups: dict[str, float] = {}
    for symbol, weight in config.weights.items():
        group = config.groups.get(symbol, "altro")
        groups[group] = groups.get(group, 0.0) + weight

    vol = config.vol_target
    risk = config.risk

    return {
        "name": config.name,
        "budget": config.budget,
        "weights": dict(sorted(config.weights.items(), key=lambda item: -item[1])),
        "groups": config.groups,
        "group_weights": groups,
        "vol_target": None if vol is None else vol.target_volatility,
        "limits": {
            "reduce_only_drawdown": -risk.max_drawdown,
            "stop_drawdown": -config.stop_drawdown,
            "ips_max_drawdown": (
                None if config.ips_max_drawdown is None else -config.ips_max_drawdown
            ),
            "max_daily_loss": -risk.max_daily_loss,
            "max_position_weight": risk.max_position_weight,
            "max_group_weight": risk.max_group_weight,
        },
        "bands": {
            "drift_threshold": config.drift_threshold,
            "exposure_threshold": config.exposure_threshold,
        },
    }


def paper_section(config: PaperConfig) -> dict[str, Any]:
    state = PaperState.load(config.state)
    log = _read_csv(config.log)
    base: dict[str, Any] = {
        "log": str(config.log),
        "state": {
            "halted": state.halted,
            "halted_at": state.halted_at,
            "halt_reason": state.halt_reason,
            "peak_equity": state.peak_equity,
            "last_run_utc": state.last_run_utc,
        },
    }

    if log is None:
        return {**base, "available": False, "runs": 0, "history": [], "last": None}

    log = log.tail(HISTORY_LIMIT)
    history = [
        {
            "run": _clean(row.run_timestamp_utc),
            "data": _clean(row.data_timestamp),
            "mode": _clean(row.mode),
            "status": _clean(row.status),
            "equity": _clean(row.equity),
            "drawdown": _clean(row.drawdown),
            "target_exposure": _clean(row.target_exposure),
            "current_exposure": _clean(row.current_exposure),
        }
        for row in log.itertuples()
    ]
    last = log.iloc[-1]
    last_row = {key: _clean(last.get(key)) for key in log.columns}

    for key in ("orders", "target_weights", "current_weights"):
        last_row[key] = _json_cell(last.get(key)) if key in log.columns else None

    submitted = log.loc[log["mode"] == "SUBMIT"]

    return {
        **base,
        "available": True,
        "runs": int(len(log)),
        "submitted_runs": int(len(submitted)),
        "first_run": _clean(log["run_timestamp_utc"].iloc[0]),
        "history": history,
        "last": last_row,
    }


def signals_section(log_path: Path) -> dict[str, Any]:
    log = _read_csv(log_path)

    if log is None:
        return {"available": False, "log": str(log_path), "rows": []}

    last_date = log["data_timestamp"].max()
    latest = log.loc[log["data_timestamp"] == last_date]
    columns = ["symbol", "close", "target_position", "target_weight", "risk_allowed", "strategy"]
    rows = [
        {column: _clean(row[column]) for column in columns if column in latest.columns}
        for _, row in latest.iterrows()
    ]

    return {
        "available": True,
        "log": str(log_path),
        "days": int(log["data_timestamp"].nunique()),
        "first_date": _clean(log["data_timestamp"].min()),
        "last_date": _clean(last_date),
        "long_count": int((latest["target_position"] > 0).sum()),
        "rows": rows,
    }


def research_section(root: Path) -> dict[str, Any]:
    registry = _read_csv(root / "reports" / "research" / "experiment_registry.csv")
    runs: list[dict[str, Any]] = []
    baselines: dict[str, list[dict[str, Any]]] = {}

    if registry is not None:
        columns = [
            "run_id",
            "timestamp_utc",
            "name",
            "git_dirty",
            "execution_mode",
            "annualized_sharpe",
            "cagr",
            "max_drawdown",
            "mean_exposure",
            "cagr_vs_static_exposure",
            "permutation_p_value",
        ]
        latest = registry.sort_values("timestamp_utc").groupby("name").tail(1)

        for _, row in latest.iterrows():
            runs.append({column: _clean(row.get(column)) for column in columns})
            table = _read_csv(
                root / "reports" / "research" / str(row["name"]) / "policy_baselines.csv"
            )
            if table is not None:
                baselines[str(row["name"])] = [
                    {key: _clean(value) for key, value in record.items()}
                    for record in table.to_dict(orient="records")
                ]

    return {
        "available": bool(runs),
        "trials": 0 if registry is None else int(len(registry)),
        "runs": runs,
        "baselines": baselines,
    }


def strategies_section(root: Path) -> list[dict[str, Any]]:
    """Confronto tra le strategie in paper trading (una per configurazione)."""
    rows = []
    for path in sorted((root / "configs").glob("paper_*.toml")):
        try:
            config = load_paper_config(path, root=root)
        except Exception:  # una configurazione rotta non deve spegnere la dashboard
            continue
        log = _read_csv(config.log)
        row: dict[str, Any] = {
            "name": config.name,
            "broker": config.broker,
            "budget": config.budget,
            "ips": ips_section(config),
            "started": False,
        }
        if log is not None:
            real = log.loc[log["mode"] == "SUBMIT"]
            if not real.empty:
                first = float(real["equity"].iloc[0])
                last = real.iloc[-1]
                row.update(
                    {
                        "started": True,
                        "since": _clean(real["run_timestamp_utc"].iloc[0]),
                        "equity": _clean(last["equity"]),
                        "return": float(last["equity"]) / first - 1.0 if first else None,
                        "drawdown": _clean(last["drawdown"]),
                        "exposure": _clean(last["current_exposure"]),
                        "status": _clean(last["status"]),
                        "runs": int(len(real)),
                        "peak_equity": _clean(last.get("peak_equity")),
                        "daily_return": _clean(last.get("daily_return")),
                        "target_weights": _json_cell(last.get("target_weights")),
                        "current_weights": _json_cell(last.get("current_weights")),
                        "history": [
                            [_clean(ts), _clean(eq), _clean(dd)]
                            for ts, eq, dd in zip(
                                real["run_timestamp_utc"].tail(250),
                                real["equity"].tail(250),
                                real["drawdown"].tail(250),
                                strict=True,
                            )
                        ],
                    }
                )
        rows.append(row)
    return rows


SIMULATOR_SOURCES = {
    "Attuale (core bilanciato)": "R_attuale_vol_target",
    "Portafoglio permanente": "C8_portafoglio_permanente",
    "Core al 100% (più rischio)": "C1_core_100",
}


def simulator_section(root: Path) -> dict[str, Any]:
    """Rendimenti mensili storici (torneo, dopo costi) per il simulatore di accumulo."""
    path = root / "reports" / "lab" / "etf_torneo_v1" / "equity.csv"
    if not path.exists():
        return {"available": False}
    equity = pd.read_csv(path, parse_dates=["data"]).set_index("data")
    monthly = equity.resample("ME").last().pct_change().dropna()
    series = {
        label: [round(float(v), 6) for v in monthly[column]]
        for label, column in SIMULATOR_SOURCES.items()
        if column in monthly
    }
    return {
        "available": bool(series),
        "start": str(monthly.index.min().date()),
        "end": str(monthly.index.max().date()),
        "monthly": series,
    }


def engine_section(root: Path) -> dict[str, Any]:
    """Stato del motore: ultimo lavoro serale."""
    import json

    marker = root / "reports" / "paper" / "last_daily.json"
    if not marker.exists():
        return {"available": False}
    data = json.loads(marker.read_text(encoding="utf-8"))
    return {"available": True, **data}


NEWS_DAYS = 7
NEWS_MAX = 400


def news_section(root: Path) -> dict[str, Any]:
    from project_alpha.news import NewsStore, news_directory

    items = NewsStore(news_directory(root)).load()
    if not items:
        return {"available": False, "items": []}

    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=NEWS_DAYS)
    window = [item for item in items if pd.Timestamp(item["created_at"]) >= cutoff]
    # Le notizie sui propri ETF sono poche: non devono sparire sotto quelle di mercato.
    keep = {id(item) for item in window[:NEWS_MAX]}
    keep |= {id(item) for item in window if "portfolio" in item.get("feeds", [])}
    recent = [item for item in window if id(item) in keep]
    return {
        "available": True,
        "total": len(items),
        "updated": items[0]["created_at"],
        "items": recent,
    }


JOURNAL_DAYS = 120
JOURNAL_MAX = 500


def _engine_events(path: Path) -> list[dict[str, Any]]:
    """Avvii ed errori del motore, dal suo registro."""
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stamp, _, message = line.partition(" ")
        if not stamp[:4].isdigit():
            continue
        if message == "motore avviato":
            events.append({"at": stamp, "kind": "sistema", "title": "App avviata"})
        elif "errore" in message or "fallito" in message:
            events.append(
                {"at": stamp, "kind": "problema", "title": "Problema", "text": message[:240]}
            )
    return events


def _evening_events(config: PaperConfig) -> list[dict[str, Any]]:
    """Una voce per ogni sera di lavoro reale del portafoglio."""
    log = _read_csv(config.log)
    if log is None:
        return []
    events = []
    for _, row in log.loc[log["mode"] == "SUBMIT"].iterrows():
        orders = _json_cell(row.get("orders")) or []
        events.append(
            {
                "at": _clean(row["run_timestamp_utc"]),
                "kind": "sera",
                "portfolio": config.name,
                "status": _clean(row.get("status")),
                "equity": _clean(row.get("equity")),
                "daily_return": _clean(row.get("daily_return")),
                "drawdown": _clean(row.get("drawdown")),
                "orders": [
                    {
                        "symbol": order.get("symbol"),
                        "side": order.get("side"),
                        "notional": _clean(
                            (order.get("quantity") or 0) * (order.get("reference_price") or 0)
                        ),
                    }
                    for order in orders
                    if isinstance(order, dict)
                ],
            }
        )
    return events


def journal_section(root: Path) -> dict[str, Any]:
    """Diario: tappe del progetto, sere di lavoro di ogni portafoglio, avvii ed errori."""
    events: list[dict[str, Any]] = []
    milestones = root / "docs" / "diario.json"
    if milestones.exists():
        for item in json.loads(milestones.read_text(encoding="utf-8")):
            events.append(
                {
                    "at": f"{item['date']}T12:00:00+00:00",
                    "kind": "progetto",
                    "title": item["title"],
                    "text": item.get("text", ""),
                }
            )
    for path in sorted((root / "configs").glob("paper_*.toml")):
        try:
            config = load_paper_config(path, root=root)
        except Exception:
            continue
        events.extend(_evening_events(config))
    events.extend(_engine_events(root / "reports" / "paper" / "engine.log"))

    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=JOURNAL_DAYS)
    dated = []
    for event in events:
        stamp = pd.Timestamp(event["at"])
        stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp
        if event["kind"] == "progetto" or stamp >= cutoff:
            dated.append((stamp, event))
    dated.sort(key=lambda pair: pair[0], reverse=True)
    return {"available": bool(dated), "items": [event for _, event in dated[:JOURNAL_MAX]]}


CANDLES_DAILY = 260
CANDLES_WEEKLY = 160
SMA_DAYS = 200
SMA_WEEKS = 40


def _ohlc_rows(frame: pd.DataFrame, sma: pd.Series, limit: int) -> list[list[Any]]:
    tail = frame.tail(limit)
    return [
        [
            stamp.date().isoformat(),
            round(float(row.open), 4),
            round(float(row.high), 4),
            round(float(row.low), 4),
            round(float(row.close), 4),
            None if pd.isna(sma.loc[stamp]) else round(float(sma.loc[stamp]), 4),
        ]
        for stamp, row in tail.iterrows()
    ]


def candles_section(root: Path) -> dict[str, Any]:
    """Candele giornaliere e settimanali di ogni strumento in prova, con le medie di tendenza.

    Solo informazione: la media di 40 settimane (circa 200 giorni) è quella del
    torneo 3 e del portafoglio bitcoin; il sistema non la usa per il core.
    """
    by_data: dict[Path, set[str]] = {}
    for path in sorted((root / "configs").glob("paper_*.toml")):
        try:
            config = load_paper_config(path, root=root)
        except Exception:
            continue
        by_data.setdefault(config.data, set()).update(config.symbols)

    symbols: dict[str, Any] = {}
    for data_path, wanted in by_data.items():
        bars = _read_csv(data_path)
        if bars is None:
            continue
        bars = bars.assign(
            symbol=bars["symbol"].astype(str).str.upper(),
            day=pd.to_datetime(bars["timestamp"], utc=True)
            .dt.tz_convert("America/New_York")
            .dt.tz_localize(None)
            .dt.normalize(),
        )
        for symbol in sorted(wanted):
            daily = (
                bars.loc[bars["symbol"] == symbol]
                .drop_duplicates("day", keep="last")
                .set_index("day")[["open", "high", "low", "close"]]
                .sort_index()
                .astype(float)
            )
            if daily.empty:
                continue
            weekly = (
                daily.resample("W-FRI")
                .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
                .dropna()
            )
            # la settimana in corso porta la data dell'ultimo giorno disponibile
            last_days = daily["close"].resample("W-FRI").apply(lambda s: s.index.max()).dropna()
            weekly.index = pd.DatetimeIndex(last_days.loc[weekly.index].to_numpy())
            sma_daily = daily["close"].rolling(SMA_DAYS).mean()
            sma_weekly = weekly["close"].rolling(SMA_WEEKS).mean()
            last_close = float(daily["close"].iloc[-1])
            last_sma = sma_weekly.iloc[-1]
            symbols[symbol] = {
                "daily": _ohlc_rows(daily, sma_daily, CANDLES_DAILY),
                "weekly": _ohlc_rows(weekly, sma_weekly, CANDLES_WEEKLY),
                "trend": None if pd.isna(last_sma) else bool(last_close > float(last_sma)),
                "distance": None if pd.isna(last_sma) else last_close / float(last_sma) - 1.0,
            }
    return {
        "available": bool(symbols),
        "sma_days": SMA_DAYS,
        "sma_weeks": SMA_WEEKS,
        "symbols": symbols,
    }


def overview(root: Path | str, config_path: Path | str) -> dict[str, Any]:
    """Tutto ciò che mostra la dashboard, in un'unica struttura JSON."""
    repo = Path(root)
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = repo / config_file

    config = load_paper_config(config_file, root=repo)
    log, state, bars = load_inputs(config)
    monitor = check_paper(config, log, state, bars=bars).to_dict()

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "ips": ips_section(config),
        "paper": paper_section(config),
        "monitor": monitor,
        "signals": signals_section(repo / "reports" / "signals" / "signal_log.csv"),
        "research": research_section(repo),
        "news": news_section(repo),
        "strategies": strategies_section(repo),
        "simulator": simulator_section(repo),
        "engine": engine_section(repo),
        "journal": journal_section(repo),
    }

"""Laboratorio pre-registrato GainzAlgo V2 Alpha e inizio mese (``docs/LAB_GAINZALGO.md``).

Le regole dell'indicatore sono quelle dello script open source pubblicato su
TradingView; l'esecuzione simulata è quella fissata nella pre-registrazione:
entrata all'apertura della candela dopo il segnale, uscita su obiettivo o stop
(stop se toccati entrambi nella stessa candela), al massimo 50 candele.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd

STABILITY = 0.7
RSI_LEVEL = 80.0
DELTA_BARS = 10
PERIOD = 14
MAX_BARS = 50
RATIOS = {"1:1": 1.0, "2:3": 1.5, "1:2": 2.0, "1:4": 4.0}
MARKET_TZ = "America/New_York"
_NORMAL = NormalDist()


@dataclass(frozen=True)
class Series:
    symbol: str
    timestamp: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    # indice dell'ultima candela del giorno per ogni candela (solo intraday), altrimenti None
    day_end: np.ndarray | None = None


# ----------------------------------------------------------------------
# Indicatori come in Pine (ta.rsi e ta.atr usano la media di Wilder)
# ----------------------------------------------------------------------


def _rma(values: np.ndarray, length: int) -> np.ndarray:
    out = np.full(len(values), np.nan)
    if len(values) < length:
        return out
    out[length - 1] = np.nanmean(values[:length])
    alpha = 1.0 / length
    for i in range(length, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out


def true_range(s: Series) -> np.ndarray:
    previous = np.concatenate([[np.nan], s.close[:-1]])
    ranges = np.vstack([s.high - s.low, np.abs(s.high - previous), np.abs(s.low - previous)])
    tr = np.nanmax(ranges, axis=0)
    tr[0] = s.high[0] - s.low[0]
    return tr


def atr(s: Series, length: int = PERIOD) -> np.ndarray:
    return _rma(true_range(s), length)


def rsi(close: np.ndarray, length: int = PERIOD) -> np.ndarray:
    change = np.diff(close, prepend=np.nan)
    gain = _rma(np.nan_to_num(np.where(change > 0, change, 0.0))[1:], length)
    loss = _rma(np.nan_to_num(np.where(change < 0, -change, 0.0))[1:], length)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = 100 - 100 / (1 + gain / loss)
    value = np.where(loss == 0, 100.0, value)
    return np.concatenate([[np.nan], value])


# ----------------------------------------------------------------------
# Segnali
# ----------------------------------------------------------------------


def signals(s: Series) -> np.ndarray:
    """+1 BUY, -1 SELL, 0 niente; senza segnali ripetuti dello stesso verso."""
    o, c = s.open, s.close
    tr = true_range(s)
    with np.errstate(divide="ignore", invalid="ignore"):
        stable = np.abs(c - o) / tr > STABILITY
    r = rsi(c)
    prev_o = np.concatenate([[np.nan], o[:-1]])
    prev_c = np.concatenate([[np.nan], c[:-1]])
    back = np.full(len(c), np.nan)
    back[DELTA_BARS:] = c[:-DELTA_BARS] if len(c) > DELTA_BARS else back[DELTA_BARS:]
    bull = (prev_c < prev_o) & (c > o) & (c > prev_o) & stable & (r < RSI_LEVEL) & (c < back)
    bear = (prev_c > prev_o) & (c < o) & (c < prev_o) & stable & (r > 100 - RSI_LEVEL) & (c > back)
    out = np.zeros(len(c))
    last = 0
    for i in range(len(c)):
        if bull[i] and last != 1:
            out[i] = 1
            last = 1
        elif bear[i] and last != -1:
            out[i] = -1
            last = -1
    return out


# ----------------------------------------------------------------------
# Esecuzione
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Trade:
    symbol: str
    entry_index: int
    side: int
    entry: float
    exit: float
    risk: float  # distanza dello stop in prezzo
    net: float  # rendimento netto (frazione)
    r: float  # risultato netto in R


def trade_from(
    s: Series, signal_index: int, side: int, atr_value: float, ratio: float, cost: float
) -> tuple[Trade, int] | None:
    """Operazione aperta dopo il segnale alla candela ``signal_index``; ritorna anche l'uscita."""
    i = signal_index + 1
    n = len(s.close)
    if i >= n or not np.isfinite(atr_value) or atr_value <= 0:
        return None
    if s.day_end is not None and s.day_end[signal_index] == signal_index:
        return None  # segnale sull'ultima candela del giorno: nessuna entrata overnight
    entry = s.open[i]
    stop = entry - side * atr_value
    target = entry + side * atr_value * ratio
    last = min(n - 1, i + MAX_BARS - 1)
    if s.day_end is not None:
        last = min(last, int(s.day_end[i]))
    exit_price, exit_index = s.close[last], last
    for j in range(i, last + 1):
        o, h, low = s.open[j], s.high[j], s.low[j]
        if j > i:  # salto d'apertura oltre un livello
            if side * (o - stop) <= 0:
                exit_price, exit_index = o, j
                break
            if side * (o - target) >= 0:
                exit_price, exit_index = o, j
                break
        hit_stop = low <= stop if side > 0 else h >= stop
        hit_target = h >= target if side > 0 else low <= target
        if hit_stop:
            exit_price, exit_index = stop, j
            break
        if hit_target:
            exit_price, exit_index = target, j
            break
    gross = side * (exit_price / entry - 1.0)
    net = gross - 2 * cost
    risk = atr_value
    return (
        Trade(
            s.symbol,
            i,
            side,
            float(entry),
            float(exit_price),
            float(risk),
            float(net),
            float(net / (risk / entry)),
        ),
        exit_index,
    )


def run_signals(s: Series, ratio: float, cost: float) -> list[Trade]:
    sig, a = signals(s), atr(s)
    trades, busy_until = [], -1
    for k in np.flatnonzero(sig):
        if k <= busy_until:
            continue
        result = trade_from(s, int(k), int(sig[k]), a[k], ratio, cost)
        if result is None:
            continue
        trade, exit_index = result
        trades.append(trade)
        busy_until = exit_index
    return trades


def random_means(
    series: list[Series],
    trades: list[Trade],
    ratio: float,
    cost: float,
    *,
    samples: int = 2000,
    seed: int = 20261201,
) -> np.ndarray:
    """Risultato medio in R di entrate a caso con stessi simboli, numero e direzioni."""
    rng = np.random.default_rng(seed)
    by_symbol = {s.symbol: s for s in series}
    atrs = {s.symbol: atr(s) for s in series}
    plan: dict[str, list[int]] = {}
    for t in trades:
        plan.setdefault(t.symbol, []).append(t.side)
    valid = {
        sym: np.flatnonzero(np.isfinite(atrs[sym][:-1]) & (atrs[sym][:-1] > 0)) for sym in plan
    }
    means = np.empty(samples)
    for k in range(samples):
        results = []
        for sym, sides in plan.items():
            s, candidates = by_symbol[sym], valid[sym]
            for side, idx in zip(sides, rng.choice(candidates, size=len(sides)), strict=True):
                out = trade_from(s, int(idx), side, atrs[sym][idx], ratio, cost)
                if out is not None:
                    results.append(out[0].r)
        means[k] = np.mean(results) if results else np.nan
    return means


# ----------------------------------------------------------------------
# Dati
# ----------------------------------------------------------------------


def daily_series(frame: pd.DataFrame) -> list[Series]:
    out = []
    for symbol, group in frame.groupby(frame["symbol"].astype(str).str.upper()):
        g = group.assign(ts=pd.to_datetime(group["timestamp"], utc=True)).sort_values("ts")
        out.append(
            Series(
                symbol,
                g["ts"].to_numpy(),
                *(g[c].to_numpy(float) for c in ("open", "high", "low", "close")),
            )
        )
    return out


def intraday_series(frame: pd.DataFrame) -> list[Series]:
    out = []
    for symbol, group in frame.groupby(frame["symbol"].astype(str).str.upper()):
        ts = pd.to_datetime(group["timestamp"], utc=True).dt.tz_convert(MARKET_TZ)
        minutes = ts.dt.hour * 60 + ts.dt.minute
        g = group.assign(ts=ts).loc[(minutes >= 570) & (minutes < 960)].sort_values("ts")
        days = g["ts"].dt.date.to_numpy()
        last_of_day = pd.Series(np.arange(len(g))).groupby(days).transform("max").to_numpy()
        out.append(
            Series(
                symbol,
                g["ts"].to_numpy(),
                *(g[c].to_numpy(float) for c in ("open", "high", "low", "close")),
                day_end=last_of_day,
            )
        )
    return out


# ----------------------------------------------------------------------
# Valutazione
# ----------------------------------------------------------------------


def _t_pvalue(values: np.ndarray) -> float:
    if len(values) < 2 or values.std(ddof=1) == 0:
        return 1.0
    t = values.mean() / (values.std(ddof=1) / sqrt(len(values)))
    return 1 - _NORMAL.cdf(t)


def evaluate(
    name: str, series: list[Series], cost: float, *, trials: int = 12, samples: int = 2000
) -> pd.DataFrame:
    alpha = 0.05 / trials
    rows = []
    for label, ratio in RATIOS.items():
        trades = [t for s in series for t in run_signals(s, ratio, cost)]
        stressed = [t for s in series for t in run_signals(s, ratio, 2 * cost)]
        r = np.array([t.r for t in trades])
        net = np.array([t.net for t in trades])
        wins, losses = net[net > 0].sum(), -net[net < 0].sum()
        null = (
            random_means(series, trades, ratio, cost, samples=samples)
            if len(trades)
            else np.array([np.nan])
        )
        mean_r = float(r.mean()) if len(r) else float("nan")
        p_random = float(np.mean(null[np.isfinite(null)] >= mean_r)) if len(r) else 1.0
        p_t = _t_pvalue(r)
        stressed_mean = float(np.mean([t.r for t in stressed])) if stressed else float("nan")
        passed = len(r) >= 30 and p_t <= alpha and p_random <= alpha and stressed_mean > 0
        rows.append(
            {
                "dati": name,
                "rapporto": label,
                "operazioni": len(trades),
                "long": int(sum(t.side > 0 for t in trades)),
                "vinte": float((net > 0).mean()) if len(net) else float("nan"),
                "media_R": mean_r,
                "media_pct": float(net.mean() * 100) if len(net) else float("nan"),
                "fattore_profitto": float(wins / losses) if losses > 0 else float("nan"),
                "caso_media_R": float(np.nanmean(null)),
                "p_t": p_t,
                "p_vs_caso": p_random,
                "media_R_costi_doppi": stressed_mean,
                "esito": "FUNZIONA" if passed else "scartata",
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Curiosità: effetto di inizio mese su SPY
# ----------------------------------------------------------------------


def turn_of_month(close: pd.Series, cost: float = 0.0005) -> pd.DataFrame:
    """Rendimenti giornalieri: in SPY dal penultimo giorno del mese al 3° del mese dopo.

    Si è investiti nei giorni il cui rendimento va dalla chiusura del penultimo
    giorno del mese alla chiusura del 3° giorno del mese successivo: cioè
    l'ultimo giorno del mese e i primi 3 del mese nuovo.
    """
    close = close.sort_index()
    returns = close.pct_change().fillna(0.0)
    months = close.index.to_period("M")
    position_from_end = (
        pd.Series(1, index=close.index).groupby(months).cumsum().groupby(months).transform("max")
        - pd.Series(1, index=close.index).groupby(months).cumsum()
    )
    day_of_month = pd.Series(1, index=close.index).groupby(months).cumsum()
    held = (position_from_end == 0) | (day_of_month <= 3)
    held.iloc[0] = False
    held = held.astype(float)
    turnover = held.diff().abs().fillna(held)
    strategy = held * returns - turnover * cost
    return pd.DataFrame({"spy": returns, "held": held, "strategy": strategy})


def block_bootstrap_sharpe_diff(
    a: pd.Series, b: pd.Series, *, block: int = 252, samples: int = 2000, seed: int = 7
) -> float:
    """p-value unilaterale che lo Sharpe di ``a`` superi quello di ``b`` (blocchi di 12 mesi)."""
    rng = np.random.default_rng(seed)
    x, y = a.to_numpy(), b.to_numpy()
    n = len(x)

    def sharpe(v: np.ndarray) -> float:
        sd = v.std(ddof=1)
        return v.mean() / sd * sqrt(252) if sd > 0 else 0.0

    observed = sharpe(x) - sharpe(y)
    diffs = np.empty(samples)
    for k in range(samples):
        starts = rng.integers(0, n - block, size=n // block + 1)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        diffs[k] = sharpe(x[idx]) - sharpe(y[idx]) - observed
    return float(np.mean(diffs >= observed))


def main(argv: list[str] | None = None) -> None:
    """Esegue G3 (candele da 15 minuti) sul PC: ``python -m project_alpha.gainz_lab``."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Laboratorio GainzAlgo, prova G3 (intraday).")
    parser.add_argument("--data", type=Path, default=Path("data/raw/bars_intraday_15min.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/lab/gainzalgo_v1"))
    parser.add_argument("--samples", type=int, default=2000)
    args = parser.parse_args(argv)

    table = evaluate(
        "G3_15min_SPY_QQQ",
        intraday_series(pd.read_csv(args.data)),
        0.0001,
        samples=args.samples,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "risultati_intraday.csv", index=False)
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()

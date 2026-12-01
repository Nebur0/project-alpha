"""Test del laboratorio GainzAlgo / inizio mese."""

import numpy as np
import pandas as pd
import pytest

from project_alpha import gainz_lab as lab


def _series(opens, highs, lows, closes, day_end=None) -> lab.Series:
    n = len(closes)
    return lab.Series(
        "X",
        np.arange(n),
        np.array(opens, float),
        np.array(highs, float),
        np.array(lows, float),
        np.array(closes, float),
        None if day_end is None else np.array(day_end),
    )


def test_rsi_matches_known_extremes() -> None:
    up = np.linspace(100, 130, 40)
    assert lab.rsi(up)[-1] == pytest.approx(100.0)
    down = np.linspace(130, 100, 40)
    assert lab.rsi(down)[-1] == pytest.approx(0.0, abs=1e-9)


def test_bullish_engulfing_after_a_decline_gives_buy() -> None:
    # 20 candele in discesa (rosse), poi una grande candela verde che ingloba la precedente
    closes = list(np.linspace(120, 100, 20))
    opens = [c + 0.5 for c in closes]
    highs = [o + 0.1 for o in opens]
    lows = [c - 0.1 for c in closes]
    opens.append(99.6)
    closes.append(101.5)
    highs.append(101.6)
    lows.append(99.5)
    s = _series(opens, highs, lows, closes)

    sig = lab.signals(s)

    assert sig[-1] == 1
    assert (sig[:-1] == 0).all()


def test_short_history_gives_no_signal() -> None:
    s = _series([1] * 5, [1] * 5, [1] * 5, [1] * 5)
    assert lab.signals(s).tolist() == [0.0] * 5


def test_trade_hits_target_then_counts_stop_first_when_both_touched() -> None:
    # entrata a 100, ATR 2: stop 98, obiettivo 1:2 = 104
    s = _series(
        [0, 100, 101, 103], [0, 101, 104.5, 104], [0, 99.5, 100.5, 102], [0, 100.5, 104, 103]
    )
    trade, exit_index = lab.trade_from(s, 0, 1, 2.0, 2.0, cost=0.0)
    assert trade.exit == 104 and exit_index == 2
    assert trade.r == pytest.approx(2.0)

    both = _series([0, 100], [0, 105], [0, 97], [0, 100])
    trade, _ = lab.trade_from(both, 0, 1, 2.0, 2.0, cost=0.0)
    assert trade.exit == 98
    assert trade.r == pytest.approx(-1.0)


def test_short_trade_and_costs() -> None:
    s = _series([0, 100, 99], [0, 100.5, 99.2], [0, 99.5, 97.9], [0, 99.8, 98])
    trade, _ = lab.trade_from(s, 0, -1, 1.0, 2.0, cost=0.001)
    assert trade.exit == 98
    assert trade.net == pytest.approx(0.02 - 0.002)


def test_no_overnight_intraday() -> None:
    # due giorni da 2 candele: segnale sull'ultima del primo giorno → niente entrata
    s = _series([1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], day_end=[1, 1, 3, 3])
    assert lab.trade_from(s, 1, 1, 0.5, 1.0, cost=0.0) is None
    trade, exit_index = lab.trade_from(s, 0, 1, 0.5, 1.0, cost=0.0)
    assert exit_index == 1


def test_turn_of_month_holds_last_day_and_first_three() -> None:
    index = pd.bdate_range("2024-01-01", "2024-03-31")
    close = pd.Series(np.linspace(100, 110, len(index)), index=index)
    table = lab.turn_of_month(close, cost=0.0)

    held_days = table.index[table["held"] > 0]
    assert pd.Timestamp("2024-01-31") in held_days  # ultimo giorno di gennaio
    assert pd.Timestamp("2024-02-01") in held_days
    assert pd.Timestamp("2024-02-05") in held_days  # 3° giorno di borsa di febbraio
    assert pd.Timestamp("2024-02-06") not in held_days
    assert pd.Timestamp("2024-01-30") not in held_days

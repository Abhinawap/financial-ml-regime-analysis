"""Momentum and mean-reversion baselines, run through the trade simulator."""
import pandas as pd
import pandas_ta_classic as ta

from backtest.settings import Settings
from backtest.simulator import SimResult, simulate


def baselines(prices: pd.DataFrame, index: pd.Index, settings: Settings) -> dict[str, SimResult]:
    """Run both baselines over `index` (the walk-forward series' dates), simulating like the arms."""
    c = prices["Close"]
    signals = {
        "momentum": c.pct_change(settings.momentum_lookback) > 0,
        "mean_reversion": ta.rsi(c, length=settings.rsi_length) < settings.rsi_entry_below,
    }
    # off-index days count as "not +1"
    return {name: simulate(c, long.astype(int)[index], settings).on(index) for name, long in signals.items()}

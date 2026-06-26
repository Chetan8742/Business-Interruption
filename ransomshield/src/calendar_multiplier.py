"""
Component G — Time-of-Occurrence Revenue Multiplier.

Builds a 365-day calendar lookup so that an outage on a Tuesday in August
costs less revenue than the same outage on a quarter-end Friday. Vectorized:
the simulation samples an integer day-of-year per event and indexes straight
into precomputed arrays — no per-event datetime arithmetic in the hot loop.

Extends the starter script's flat {regular, month_end, quarter_end, weekend}
table with two sub-sector-aware overlays:
  - Trading desks / custodial books: FOMC meeting days carry a higher multiplier
    (market-sensitive institutions lose more per hour of downtime on policy days).
  - Lending / payments fintechs: tax season (mid-Jan to mid-Apr) carries a
    higher multiplier (seasonal revenue concentration).
"""
import numpy as np
import pandas as pd

# Base multipliers (starter-script defaults; exposed as dashboard sliders)
BASE_MULTIPLIERS = {
    "regular": 1.00,
    "month_end": 1.40,
    "quarter_end": 1.85,
    "weekend": 0.55,
}

# 2026 FOMC meeting dates (confirmed Federal Reserve schedule) — used as a
# representative illustrative calendar; the simulation treats every policy
# year as following this same 365-day shape.
FOMC_2026_DATES = [
    "2026-01-27", "2026-01-28", "2026-03-17", "2026-03-18", "2026-04-28", "2026-04-29",
    "2026-06-16", "2026-06-17", "2026-07-28", "2026-07-29", "2026-09-15", "2026-09-16",
    "2026-10-27", "2026-10-28", "2026-12-08", "2026-12-09",
]
FOMC_MULTIPLIER = 2.00

TAX_SEASON_START_DOY = pd.Timestamp("2026-01-15").dayofyear
TAX_SEASON_END_DOY = pd.Timestamp("2026-04-15").dayofyear
TAX_SEASON_MULTIPLIER = 1.50

TRADING_SENSITIVE_SUBSECTORS = {"Hedge Fund", "Broker-Dealer", "Investment Bank", "Custodian Bank"}
TAX_SENSITIVE_SUBSECTORS = {"Fintech-Lending", "Fintech-Payments"}


def build_calendar(year: int = 2026, mults: dict = None) -> dict:
    """
    Returns dict of length-365 numpy arrays:
      base_mult, is_weekend, is_month_end, is_quarter_end, is_fomc_day, is_tax_season
    """
    mults = mults or BASE_MULTIPLIERS
    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    n = len(dates)
    dow = dates.dayofweek.values  # 5,6 = weekend
    is_weekend = (dow >= 5)
    is_month_end = np.asarray(dates.is_month_end)
    is_quarter_end = np.asarray(dates.is_quarter_end)
    # treat the 3 days *up to and including* month/quarter end as elevated, matching
    # how a real outage starting a couple days before period-close still bleeds into it
    is_month_end_window = pd.Series(is_month_end).rolling(3, min_periods=1).max().shift(-2).fillna(False).astype(bool).values
    is_quarter_end_window = pd.Series(is_quarter_end).rolling(3, min_periods=1).max().shift(-2).fillna(False).astype(bool).values

    base_mult = np.full(n, mults["regular"])
    base_mult[is_month_end_window] = mults["month_end"]
    base_mult[is_quarter_end_window] = mults["quarter_end"]  # quarter-end takes precedence
    base_mult[is_weekend] = np.minimum(base_mult[is_weekend], mults["weekend"])

    fomc_doy = pd.DatetimeIndex(FOMC_2026_DATES).dayofyear
    is_fomc_day = np.zeros(n, dtype=bool)
    is_fomc_day[fomc_doy - 1] = True

    doy = np.arange(1, n + 1)
    is_tax_season = (doy >= TAX_SEASON_START_DOY) & (doy <= TAX_SEASON_END_DOY)

    return {
        "base_mult": base_mult, "is_weekend": is_weekend, "is_month_end_window": is_month_end_window,
        "is_quarter_end_window": is_quarter_end_window, "is_fomc_day": is_fomc_day, "is_tax_season": is_tax_season,
        "dates": dates,
    }


def sample_multiplier(day_of_year: np.ndarray, sub_sector: np.ndarray, calendar: dict,
                       fomc_mult: float = FOMC_MULTIPLIER, tax_mult: float = TAX_SEASON_MULTIPLIER) -> np.ndarray:
    """
    Vectorized: day_of_year (1-365) and sub_sector (string array, broadcastable)
    must share shape. Returns the multiplier for each event slot.
    """
    idx = np.clip(day_of_year - 1, 0, len(calendar["base_mult"]) - 1)
    mult = calendar["base_mult"][idx].copy()

    is_trading = np.isin(sub_sector, list(TRADING_SENSITIVE_SUBSECTORS))
    is_tax = np.isin(sub_sector, list(TAX_SENSITIVE_SUBSECTORS))

    fomc_hit = calendar["is_fomc_day"][idx] & is_trading
    tax_hit = calendar["is_tax_season"][idx] & is_tax & ~calendar["is_weekend"][idx]

    mult = np.where(fomc_hit, np.maximum(mult, fomc_mult), mult)
    mult = np.where(tax_hit, np.maximum(mult, tax_mult), mult)
    return mult

"""
Standalone: fill in historical prices (per horizon) + sector from Yahoo Finance.
Input CSV columns:
  Pricing Date | Issuer | Ticker | Exchange | Exchange Region | Country |
  Sector | Type | Region | Day 1 Open | Day 1 Close | Day 1 VWAP | Day 2 |
  Day 5 | Day 7 | Day 14 | 1 Month (~21td) | 3 Months (~63td) | 6 Months (~126td)

Output: the horizon columns populated with PRICES (not returns) at each horizon,
measured from each deal's pricing date, plus a Yahoo 'Sector (yfinance)' column.
"""

import time
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st

st.set_page_config(page_title="Prices & Sector Filler", layout="wide", page_icon="📈")

# --- Exchange code -> Yahoo suffix -------------------------------------------
EXCHANGE_SUFFIX = {
    "XHKG": ".HK", "HK": ".HK", "HKEX": ".HK",
    "XSHG": ".SS", "XSHE": ".SZ",
    "XTKS": ".T",  "JP": ".T",  "TSE": ".T",
    "XKRX": ".KS", "XKOS": ".KQ", "KR": ".KS",
    "XTAI": ".TW", "XSES": ".SI", "SG": ".SI",
}

# Horizon label -> trading-day offset (0 = first trading day on/after pricing)
HORIZON_TDAYS = {
    "Day 2": 1, "Day 5": 4, "Day 7": 6, "Day 14": 13,
    "1 Month (~21td)": 21, "3 Months (~63td)": 63, "6 Months (~126td)": 126,
}
DAY1_COLS = ["Day 1 Open", "Day 1 Close", "Day 1 VWAP"]
ALL_HORIZONS = DAY1_COLS + list(HORIZON_TDAYS.keys())


def yahoo_ticker(raw_ticker, exchange_code):
    """Build Yahoo symbol from raw ticker + exchange code."""
    raw = str(raw_ticker).strip().upper().replace(".", "")
    suffix = EXCHANGE_SUFFIX.get(str(exchange_code).strip().upper(), "")
    if suffix == ".HK" and raw.isdigit():
        raw = raw.zfill(4)          # HK tickers zero-padded to 4 digits on Yahoo
    return f"{raw}{suffix}"


@st.cache_data(ttl=60 * 60 * 12, show_spinner=False)
def fetch_history(ticker, start, end):
    try:
        df = yf.download(ticker, start=start, end=end, interval="1d",
                         auto_adjust=False, progress=False, threads=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60 * 60 * 24, show_spinner=False)
def fetch_sector(ticker):
    """Return Yahoo sector, or 'N/A' if unavailable."""
    try:
        info = yf.Ticker(ticker).info
        return info.get("sector") or "N/A"
    except Exception:
        return "N/A"


def prices_for_deal(pricing_date, ticker):
    """Return {horizon: PRICE} at each horizon from pricing date."""
    out = {c: np.nan for c in ALL_HORIZONS}
    pricing_date = pd.to_datetime(pricing_date, errors="coerce")
    if pd.isna(pricing_date):
        return out

    start = (pricing_date - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    end = (pricing_date + pd.Timedelta(days=320)).strftime("%Y-%m-%d")
    hist = fetch_history(ticker, start, end)
    if hist.empty:
        return out

    hist = hist[hist.index >= pricing_date].reset_index(drop=True)
    if hist.empty:
        return out

    # Day 1
    out["Day 1 Open"] = hist.loc[0, "Open"]
    out["Day 1 Close"] = hist.loc[0, "Close"]
    out["Day 1 VWAP"] = (hist.loc[0, "High"] + hist.loc[0, "Low"] + hist.loc[0, "Close"]) / 3.0

    # Later horizons (Close price at each trading-day offset)
    for label, idx in HORIZON_TDAYS.items():
        if idx < len(hist):
            out[label] = hist.loc[idx, "Close"]
    return out


# --- UI ----------------------------------------------------------------------
st.title("📈 Historical Prices & Sector Filler")
st.caption(
    "Upload your CSV → the app looks up each ticker on Yahoo Finance and fills "
    "the horizon columns with PRICES (from each deal's pricing date) plus a Yahoo "
    "sector column. Day-1 VWAP is a daily proxy (H+L+C)/3 — true intraday VWAP "
    "isn't available beyond ~60 days."
)

with st.sidebar:
    st.header("Options")
    fill_sector = st.checkbox("Look up sector from Yahoo", value=True)
    only_missing_sector = st.checkbox(
        "Only fill sector where CSV blank", value=True,
        help="Keeps your existing Sector column; Yahoo only fills gaps.",
    )
    throttle = st.slider("Throttle per ticker (sec)", 0.0, 1.0, 0.15, 0.05,
                         help="Higher = slower but safer against rate limits.")

up = st.file_uploader("Upload deal CSV", type=["csv"])

if up is not None:
    df = pd.read_csv(up)
    st.write("**Preview of uploaded data:**")
    st.dataframe(df.head(), use_container_width=True)

    needed = {"Pricing Date", "Ticker", "Exchange"}
    missing = needed - set(df.columns)
    if missing:
        st.error(f"CSV is missing required columns: {missing}")
        st.stop()

    if st.button("🚀 Fetch prices & sector", type="primary"):
        df["Pricing Date"] = pd.to_datetime(df["Pricing Date"], errors="coerce")
        df["Yahoo Ticker"] = [
            yahoo_ticker(r["Ticker"], r["Exchange"]) for _, r in df.iterrows()
        ]

        n = len(df)
        bar = st.progress(0.0, text="Starting…")
        price_rows, sectors = [], []

        for i, (_, r) in enumerate(df.iterrows()):
            ytick = r["Yahoo Ticker"]
            price_rows.append(prices_for_deal(r["Pricing Date"], ytick))

            if fill_sector:
                have = str(r.get("Sector", "")).strip()
                if only_missing_sector and have and have.lower() != "nan":
                    sectors.append(have)          # keep CSV's own sector
                else:
                    sectors.append(fetch_sector(ytick))
            else:
                sectors.append(r.get("Sector", ""))

            bar.progress((i + 1) / n, text=f"{ytick} ({i+1}/{n})")
            time.sleep(throttle)
        bar.empty()

        prices_df = pd.DataFrame(price_rows, index=df.index)
        for c in ALL_HORIZONS:                    # overwrite horizon cols with prices
            df[c] = prices_df[c]
        df["Sector (resolved)"] = sectors

        coverage = df["Day 1 Close"].notna().mean()
        matched = (df["Sector (resolved)"] != "N/A").mean()
        c1, c2, c3 = st.columns(3)
        c1.metric("Deals processed", n)
        c2.metric("Price coverage", f"{coverage:.0%}")
        c3.metric("Sector resolved", f"{matched:.0%}")

        st.success("Done. Rows with all-NaN prices usually mean the ticker "
                   "didn't resolve on Yahoo — check the Yahoo Ticker column.")
        st.dataframe(df, use_container_width=True)

        st.download_button(
            "⬇️ Download filled CSV",
            df.to_csv(index=False).encode("utf-8"),
            "prices_and_sector_filled.csv",
            "text/csv",
        )
else:
    st.info("👈 Upload your CSV to begin.")

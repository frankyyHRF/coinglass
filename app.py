import gc
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests

# ==============================================================================
# PAGE & THEME SETUP
# ==============================================================================
st.set_page_config(page_title="CoinGlass Data App", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background-color: #0d0d11; color: #ffffff; }
    [data-testid="stSidebar"] { background-color: #13131a; }
    h1, h2, h3, p, label, span { color: #ffffff !important; }
    div.stButton > button:first-child {
        background-color: #8a2be2;
        color: #ffffff;
        border-radius: 8px;
        font-weight: 700;
        width: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📊 COINGLASS DATA CONNECTOR")
st.caption("Standalone CoinGlass API V4 Historical & Market Data App")
st.divider()

# ==============================================================================
# SIDEBAR CONTROLS & API KEY RESOLUTION
# ==============================================================================
secret_key = ""
try:
    secret_key = str(st.secrets.get("CG_API_KEY", "")).strip()
except Exception:
    secret_key = ""

api_key_input = st.sidebar.text_input(
    "🔑 CoinGlass API Key (CG-API-KEY)",
    value=secret_key,
    type="password",
    help="Set CG_API_KEY in Streamlit Secrets or paste it here if your plan includes API access.",
)
api_key = api_key_input.strip()

if st.sidebar.button("🧹 Clear Cache & Free RAM"):
    st.cache_data.clear()
    gc.collect()
    st.rerun()

# ==============================================================================
# COINGLASS V4 API CLIENT
# ==============================================================================
BASE_URL = "https://open-api-v4.coinglass.com"

PRESET_ENDPOINTS = {
    "Open Interest OHLC History": "/api/futures/openInterest/ohlc-history",
    "Funding Rate OHLC History": "/api/futures/fundingRate/ohlc-history",
    "Global Long/Short Account Ratio": "/api/futures/global-long-short-account-ratio/history",
    "BTC ETF Flow History": "/api/bitcoin/etf/flow-history",
    "Custom Endpoint Path": "",
}


def _parse_timestamp_index(df):
    ts_col = next(
        (c for c in ["time", "t", "timestamp", "createTime", "date"] if c in df.columns),
        None,
    )
    if ts_col is None:
        return df

    s_vals = pd.to_numeric(df[ts_col], errors="coerce")
    if s_vals.notna().any():
        max_v = float(s_vals.max())
        unit = "ms" if max_v > 1e11 else "s"
        idx = pd.to_datetime(s_vals, unit=unit, errors="coerce")
    else:
        idx = pd.to_datetime(df[ts_col], errors="coerce")

    out = df.copy()
    out.index = idx
    out.index.name = "time"
    out = out[~out.index.isna()].sort_index()
    return out[~out.index.duplicated(keep="last")]


@st.cache_data(ttl=300, max_entries=8, show_spinner="Fetching data from CoinGlass...")
def fetch_coinglass_data(endpoint_path, params_tuple, key):
    if not key:
        raise ValueError("Missing CG-API-KEY. Add your CoinGlass API key in the sidebar or Streamlit Secrets.")

    clean_path = endpoint_path.strip()
    if not clean_path.startswith("/"):
        clean_path = "/" + clean_path

    headers = {
        "accept": "application/json",
        "CG-API-KEY": key,
    }
    params = {k: v for k, v in params_tuple if str(v).strip() != ""}

    resp = requests.get(f"{BASE_URL}{clean_path}", headers=headers, params=params, timeout=25)
    resp.raise_for_status()
    payload = resp.json()

    code_val = str(payload.get("code", "0"))
    if code_val not in {"0", "200"}:
        raise ValueError(payload.get("msg") or f"CoinGlass API error (code={code_val})")

    raw_data = payload.get("data")
    if raw_data is None:
        return pd.DataFrame()

    if isinstance(raw_data, list):
        df = pd.DataFrame(raw_data) if raw_data else pd.DataFrame()
    elif isinstance(raw_data, dict):
        df = pd.json_normalize(raw_data)
    else:
        df = pd.DataFrame({"value": [raw_data]})

    if df.empty:
        return df

    df = _parse_timestamp_index(df)
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().any():
            df[col] = converted.astype(np.float32)

    return df


# ==============================================================================
# QUERY FORM & RESULTS
# ==============================================================================
preset_choice = st.selectbox("CoinGlass Dataset Preset", list(PRESET_ENDPOINTS.keys()), index=0)
default_path = PRESET_ENDPOINTS[preset_choice]

col1, col2, col3, col4 = st.columns(4)
with col1:
    endpoint_path = st.text_input(
        "Endpoint Path",
        value=default_path if default_path else "/api/futures/openInterest/ohlc-history",
    )
with col2:
    symbol = st.text_input("Symbol", value="BTC")
with col3:
    interval = st.text_input("Interval", value="4h")
with col4:
    limit = st.number_input("Limit", min_value=1, max_value=5000, value=200, step=10)

extra_col1, extra_col2 = st.columns(2)
with extra_col1:
    exchange = st.text_input("Exchange (Optional)", value="")
with extra_col2:
    extra_param = st.text_input("Extra Query Param (key=val, Optional)", value="")

if st.button("Fetch CoinGlass Data"):
    params_list = [
        ("symbol", symbol.strip()),
        ("interval", interval.strip()),
        ("limit", str(int(limit))),
    ]
    if exchange.strip():
        params_list.append(("exchange", exchange.strip()))
    if "=" in extra_param:
        k_part, v_part = extra_param.split("=", 1)
        if k_part.strip():
            params_list.append((k_part.strip(), v_part.strip()))

    try:
        df_cg = fetch_coinglass_data(endpoint_path, tuple(params_list), api_key)
        if df_cg.empty:
            st.warning("CoinGlass returned no records for this query.")
        else:
            st.success(f"Loaded {len(df_cg)} rows.")
            numeric_cols = [c for c in df_cg.select_dtypes(include=[np.number]).columns]
            if numeric_cols and isinstance(df_cg.index, pd.DatetimeIndex):
                plot_col = st.selectbox("Select Numeric Column to Plot", numeric_cols, index=0)
                plt.style.use("dark_background")
                fig, ax = plt.subplots(figsize=(13, 4.2))
                ax.plot(df_cg.index, df_cg[plot_col].to_numpy(dtype=np.float64), color="#00ffcc", linewidth=1.8)
                ax.set_title(f"{symbol.upper()} — {plot_col} ({interval})", fontweight="bold")
                ax.set_ylabel(plot_col)
                ax.grid(True, color="#222222", alpha=0.5)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            st.dataframe(df_cg.tail(100), use_container_width=True)
        gc.collect()
    except Exception as err:
        st.error(f"CoinGlass fetch failed: {err}")

st.divider()

# ==============================================================================
# FREE COINGLASS WEB LINKS (NO API KEY NEEDED)
# ==============================================================================
st.subheader("Free CoinGlass Web Views")
st.caption("If you only have a free CoinGlass web account without an API key, open these views directly in your browser.")

l1, l2, l3, l4 = st.columns(4)
with l1:
    st.link_button("BTC Dashboard", "https://www.coinglass.com/currencies/BTC")
with l2:
    st.link_button("Open Interest", "https://www.coinglass.com/OpenInterest")
with l3:
    st.link_button("Funding Rates", "https://www.coinglass.com/FundingRate")
with l4:
    st.link_button("Liquidations", "https://www.coinglass.com/LiquidationData")

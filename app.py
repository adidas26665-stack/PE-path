from datetime import date
from dateutil.relativedelta import relativedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from FinMind.data import DataLoader


# --------------------------- Streamlit 設定 ---------------------------

st.set_page_config(
    page_title="台股本益比河流圖",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📈 台股本益比河流圖")
st.caption("以台股歷史收盤價及 FinMind 財報 EPS 計算 TTM 本益比，觀察歷史估值區間。")


# --------------------------- 共用資料處理 ---------------------------

def _to_numeric(series: pd.Series) -> pd.Series:
    """將 API 欄位安全轉為數值。"""
    return pd.to_numeric(series, errors="coerce")


def _quarter_end_to_available_date(period_end: pd.Timestamp) -> pd.Timestamp:
    """
    FinMind 財報日期代表財報期間截止日，不等於市場可取得日期。
    因此採用台灣財報申報期限作保守代理日期，避免把尚未公告的 EPS
    提前套用到歷史股價。若未來取得實際公告日期，應優先改用實際公告日。

    Q1/Q3：季末後 45 日；Q2：季末後 45 日作保守處理；
    年度/Q4：次年 3 月 31 日。
    """
    year = period_end.year
    quarter = period_end.quarter

    if quarter == 1:
        return pd.Timestamp(year=year, month=5, day=15)
    if quarter == 2:
        return pd.Timestamp(year=year, month=8, day=14)
    if quarter == 3:
        return pd.Timestamp(year=year, month=11, day=14)
    return pd.Timestamp(year=year + 1, month=3, day=31)


def prepare_tw_eps(df_fin: pd.DataFrame) -> pd.DataFrame:
    """
    FinMind 的 taiwan_stock_financial_statement 回傳的 EPS 已為單季 EPS。
    此處直接解析數值、以季度 (period) 去重，並加上保守估計的財報可取得日。
    """
    if df_fin is None or df_fin.empty:
        return pd.DataFrame()

    required = {"date", "type", "value"}
    if not required.issubset(df_fin.columns):
        return pd.DataFrame()

    eps = df_fin.loc[df_fin["type"].astype(str).str.upper().eq("EPS")].copy()
    if eps.empty:
        return pd.DataFrame()

    eps["date"] = pd.to_datetime(eps["date"], errors="coerce")
    eps["eps"] = _to_numeric(eps["value"])
    eps = eps.dropna(subset=["date", "eps"])
    if eps.empty:
        return pd.DataFrame()

    eps["period"] = eps["date"].dt.to_period("Q")
    # 以 period 去重，避免同一季因日期不同（如財報重編）造成重複列
    eps = eps.sort_values("date").drop_duplicates("period", keep="last")

    eps["available_date"] = eps["date"].apply(_quarter_end_to_available_date)
    eps["quarter_key"] = eps["period"].astype(str)

    return (
        eps[["date", "available_date", "period", "quarter_key", "eps"]]
        .sort_values("available_date")
        .reset_index(drop=True)
    )


def add_ttm_with_contiguous_quarters(df_eps: pd.DataFrame) -> pd.DataFrame:
    """只對連續四季資料計算 TTM，缺季不跨季硬湊。"""
    result = df_eps.copy()
    result["eps_ttm"] = np.nan

    if result.empty:
        return result

    result = result.sort_values("period").reset_index(drop=True)
    period_ordinals = result["period"].map(lambda p: p.ordinal).to_numpy()
    eps_values = result["eps"].to_numpy(dtype=float)

    for i in range(3, len(result)):
        # 確認這四筆資料真的是連續四季，且 EPS 都有效。
        if (
            period_ordinals[i] - period_ordinals[i - 3] == 3
            and np.all(np.isfinite(eps_values[i - 3 : i + 1]))
        ):
            result.loc[i, "eps_ttm"] = float(np.sum(eps_values[i - 3 : i + 1]))

    return result


def resample_plot_data(df: pd.DataFrame, freq_label: str) -> pd.DataFrame:
    """依據選擇的週期（日 / 周 / 年）轉換繪圖資料。"""
    if freq_label == "日":
        return df.copy()

    rule = "W-FRI" if freq_label == "周" else "YE"
    try:
        resampled = (
            df.set_index("date")
            .resample(rule)
            .agg({"Close": "last", "eps_ttm": "last"})
            .dropna(subset=["Close", "eps_ttm"])
            .reset_index()
        )
    except ValueError:
        # 相容舊版 pandas (< 2.2) 使用 "Y"
        resampled = (
            df.set_index("date")
            .resample("Y")
            .agg({"Close": "last", "eps_ttm": "last"})
            .dropna(subset=["Close", "eps_ttm"])
            .reset_index()
        )
    return resampled


def apply_smooth_eps(
    plot_df: pd.DataFrame,
    df_eps_ttm: pd.DataFrame,
) -> pd.DataFrame:
    """
    將季 EPS（TTM）依照時間做線性內插，消除階梯狀跳動。
    註：內插會提前反映下一季 EPS 變化，僅供視覺趨勢參考。
    """
    result = plot_df.copy()
    eps_series = (
        df_eps_ttm.drop_duplicates("available_date", keep="last")
        .set_index("available_date")["eps_ttm"]
        .sort_index()
    )
    all_dates = pd.Index(result["date"]).union(eps_series.index)
    eps_interp = (
        eps_series.reindex(all_dates)
        .sort_index()
        .interpolate(method="time")
        .ffill()
        .bfill()
        .reindex(result["date"])
    )
    result["eps_ttm_plot"] = eps_interp.values
    return result


# --------------------------- 台股資料抓取 ---------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_tw_stock_raw(stock_id: str, years: int, token: str = ""):
    """
    僅負責抓取成功資料並進行快取。
    若發生 API 錯誤或資料缺失則直接拋出例外，避免 Streamlit 將失敗結果快取 1 小時。
    """
    api = DataLoader()
    if token.strip():
        api.login_by_token(api_token=token.strip())

    today = date.today()
    price_start = (today - relativedelta(years=years)).strftime("%Y-%m-%d")
    # 多抓約 2 年財報，以便涵蓋起始日之前的四季 TTM。
    financial_start = (
        today - relativedelta(years=years + 2)
    ).strftime("%Y-%m-%d")

    df_price = api.taiwan_stock_daily(
        stock_id=stock_id,
        start_date=price_start,
    )
    if df_price is None or df_price.empty:
        raise ValueError(
            f"找不到台股 {stock_id} 的股價資料，請確認代號或 FinMind API 權限。"
        )

    if not {"date", "close"}.issubset(df_price.columns):
        raise ValueError("FinMind 股價資料欄位格式與預期不同，請稍後再試。")

    df_price = df_price[["date", "close"]].copy()
    df_price["date"] = pd.to_datetime(df_price["date"], errors="coerce")
    df_price["Close"] = _to_numeric(df_price.pop("close"))
    df_price = (
        df_price.dropna(subset=["date", "Close"])
        .drop_duplicates("date", keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )

    df_fin = api.taiwan_stock_financial_statement(
        stock_id=stock_id,
        start_date=financial_start,
    )
    if df_fin is None or df_fin.empty:
        raise ValueError(f"找不到台股 {stock_id} 的財報資料。")

    df_eps = prepare_tw_eps(df_fin)
    if df_eps.empty:
        raise ValueError(f"台股 {stock_id} 無可用 EPS 欄位資料。")

    return df_price, df_eps


def fetch_tw_stock(stock_id: str, years: int, token: str = ""):
    """包裝快取函式，統一捕捉錯誤，確保錯誤不會被快取。"""
    try:
        df_price, df_eps = fetch_tw_stock_raw(stock_id, years, token)
        return df_price, df_eps, None
    except ValueError as exc:
        return None, None, str(exc)
    except Exception as exc:
        return None, None, f"FinMind 資料抓取失敗：{type(exc).__name__}: {exc}"


# --------------------------- 側邊欄查詢 ---------------------------

with st.sidebar:
    st.header("⚙️ 查詢設定")

    with st.form("stock_query_form"):
        symbol = st.text_input(
            "台股代號",
            value="2330",
            help="例如：2330（台積電）、2317（鴻海）、2454（聯發科）",
        ).strip()
        years = st.slider("檢視年數", min_value=2, max_value=10, value=5)
        api_token = st.text_input(
            "FinMind Token（選填）",
            type="password",
            help="不填也可嘗試查詢；若遇到 API 次數或權限限制，可至 FinMind 申請 Token。",
        )
        band_count = st.selectbox("分位數模式層數", [5, 6], index=0)
        run_btn = st.form_submit_button(
            "產生河流圖",
            type="primary",
            use_container_width=True,
        )

# 僅在送出表單時查詢，避免每次調整元件都重新呼叫 API。
if run_btn:
    st.session_state["query"] = {
        "symbol": symbol,
        "years": years,
        "api_token": api_token,
        "band_count": band_count,
    }

query = st.session_state.get("query")

if not query:
    st.info("請在左側輸入台股代號及查詢條件，再按「產生河流圖」。")
    st.stop()

symbol = query["symbol"]
years = query["years"]
band_count = query["band_count"]
api_token = query["api_token"]

if not symbol:
    st.warning("請輸入台股代號。")
    st.stop()

if not symbol.isdigit():
    st.error("台股代號請輸入數字，例如 2330。")
    st.stop()

with st.spinner(f"正在抓取台股 {symbol} 的股價與財報資料..."):
    df_price, df_eps, err = fetch_tw_stock(symbol, years, api_token)

if err:
    st.error(err)
    st.stop()

if df_eps is None or df_eps.empty:
    st.error("沒有可用的 EPS 資料。")
    st.stop()

# --------------------------- TTM 與 PE 計算 ---------------------------

df_eps_ttm = add_ttm_with_contiguous_quarters(df_eps)
df_eps_ttm = df_eps_ttm.dropna(subset=["eps_ttm"]).copy()

if df_eps_ttm.empty:
    st.error("目前沒有連續四季的有效 EPS，無法計算 TTM 本益比。")
    st.stop()

# 用「保守估計的財報可取得日」對齊股價，而非財報期間截止日。
df = pd.merge_asof(
    df_price.sort_values("date"),
    df_eps_ttm[["available_date", "eps_ttm"]].sort_values("available_date"),
    left_on="date",
    right_on="available_date",
    direction="backward",
).dropna(subset=["eps_ttm"])

if df.empty:
    st.error("股價與已可取得的財報資料無法對齊，請增加檢視年數或稍後再試。")

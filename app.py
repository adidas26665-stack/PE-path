from datetime import date, datetime
from dateutil.relativedelta import relativedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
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

def _empty_error(message: str):
    return None, None, message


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
    FinMind 的 EPS 財報值按財報期間整理。
    台灣損益表的 Q2/Q3/年度 EPS 可能是年初累計值，先轉成單季 EPS，
    再以連續四季計算 TTM。此處以同年度各季資料差分。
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
    eps["eps_cumulative"] = _to_numeric(eps["value"])
    eps = eps.dropna(subset=["date", "eps_cumulative"])
    eps = eps.sort_values("date").drop_duplicates("date", keep="last")

    if eps.empty:
        return pd.DataFrame()

    eps["fiscal_year"] = eps["date"].dt.year
    eps["quarter"] = eps["date"].dt.quarter
    eps["period"] = eps["date"].dt.to_period("Q")
    eps = eps.sort_values("period").reset_index(drop=True)

    # 同一年度的季報 EPS 以累計值呈現時，差分還原單季 EPS。
    eps["eps"] = eps.groupby("fiscal_year")["eps_cumulative"].diff()
    q1 = eps["quarter"].eq(1)
    eps.loc[q1, "eps"] = eps.loc[q1, "eps_cumulative"]

    # 年度報表通常代表全年累計，Q4 = 全年累計 - Q3 累計。
    # 若同年度缺少 Q3，不能可靠推算 Q4，保留 NaN 以避免錯誤 TTM。
    q4 = eps["quarter"].eq(4)
    for idx in eps.index[q4]:
        year = eps.at[idx, "fiscal_year"]
        q3_rows = eps.index[
            (eps["fiscal_year"] == year) & (eps["quarter"] == 3)
        ]
        if len(q3_rows) == 1:
            q3_idx = q3_rows[0]
            eps.at[idx, "eps"] = (
                eps.at[idx, "eps_cumulative"] - eps.at[q3_idx, "eps_cumulative"]
            )
        else:
            eps.at[idx, "eps"] = np.nan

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


# --------------------------- 台股資料抓取 ---------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_tw_stock(stock_id: str, years: int, token: str = ""):
    """抓取台股日收盤價與 FinMind EPS 財報。"""
    try:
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
            return _empty_error(
                f"找不到台股 {stock_id} 的股價資料，請確認代號或 FinMind API 權限。"
            )

        if not {"date", "close"}.issubset(df_price.columns):
            return _empty_error("FinMind 股價資料欄位格式與預期不同，請稍後再試。")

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
            return df_price, None, f"找不到台股 {stock_id} 的財報資料。"

        df_eps = prepare_tw_eps(df_fin)
        if df_eps.empty:
            return df_price, None, f"台股 {stock_id} 無可用 EPS 欄位資料。"

        return df_price, df_eps, None

    except Exception as exc:
        return _empty_error(
            f"FinMind 資料抓取失敗：{type(exc).__name__}: {exc}"
        )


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
        band_count = st.selectbox("河流倍數層數", [5, 6], index=0)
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
    st.stop()

df["pe"] = np.where(
    (df["eps_ttm"] > 0) & (df["Close"] > 0),
    df["Close"] / df["eps_ttm"],
    np.nan,
)

# 120 倍僅作歷史分布統計的極端值排除門檻，不刪除原始 PE。
valid_pe = df.loc[
    df["pe"].notna() & (df["pe"] > 0) & (df["pe"] < 120), "pe"
]

if valid_pe.empty:
    st.warning("檢視期間內沒有可用的正本益比資料，可能是 EPS 長期為負或 PE 過高。")
    st.stop()

percentiles = (
    [10, 30, 50, 70, 90]
    if band_count == 5
    else [10, 26, 42, 58, 74, 90]
)
multiples = np.percentile(valid_pe.to_numpy(), percentiles)

latest = df.iloc[-1]
curr_price = float(latest["Close"])
curr_eps = float(latest["eps_ttm"])
curr_pe = float(latest["pe"]) if pd.notna(latest["pe"]) else np.nan
median_pe = float(np.median(valid_pe))
pe_percentile = (
    float((valid_pe <= curr_pe).mean() * 100)
    if np.isfinite(curr_pe)
    else np.nan
)

# --------------------------- 指標卡片 ---------------------------

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("最新收盤價", f"{curr_price:,.2f} 元")
col2.metric("近四季 EPS（TTM）", f"{curr_eps:.2f} 元")

if curr_eps < 0:
    pe_label = "虧損"
elif curr_eps == 0:
    pe_label = "EPS = 0"
elif np.isfinite(curr_pe):
    pe_label = f"{curr_pe:.1f}x"
else:
    pe_label = "無法計算"

col3.metric("最新本益比（PE）", pe_label)
col4.metric("期間中位數 PE", f"{median_pe:.1f}x")
col5.metric(
    "目前 PE 歷史百分位",
    f"{pe_percentile:.1f}%" if np.isfinite(pe_percentile) else "N/A",
)

st.caption(
    "歷史百分位僅以正 PE 且低於 120 倍的交易日計算；"
    "最新 PE 若高於 120 倍仍會如實顯示，但不納入河流倍數統計。"
)

# --------------------------- 河流圖 ---------------------------

fig = go.Figure()
colors = [
    "rgba(46, 204, 113, 0.28)",
    "rgba(52, 152, 219, 0.25)",
    "rgba(241, 196, 15, 0.25)",
    "rgba(230, 126, 34, 0.25)",
    "rgba(231, 76, 60, 0.28)",
]

# EPS <= 0 的期間不繪製本益比河流，避免負值河流造成誤讀。
positive_eps = df["eps_ttm"] > 0

for i, multiple in enumerate(multiples):
    band_y = (df["eps_ttm"] * multiple).where(positive_eps)
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=band_y,
            mode="lines",
            line=dict(width=1, dash="dot"),
            name=f"{multiple:.1f}x",
            fill="tonexty" if i > 0 else None,
            fillcolor=colors[min(i - 1, len(colors) - 1)] if i > 0 else None,
            connectgaps=False,
            hovertemplate=f"{multiple:.1f}x：%{{y:.2f}} 元<extra></extra>",
        )
    )

fig.add_trace(
    go.Scatter(
        x=df["date"],
        y=df["Close"],
        mode="lines",
        name="收盤價",
        line=dict(color="#111111", width=2.2),
        hovertemplate="收盤價：%{y:.2f} 元<extra></extra>",
    )
)

fig.update_layout(
    title=f"{symbol} 台股本益比河流圖（近 {years} 年）",
    xaxis_title="日期",
    yaxis_title="股價（元）",
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
    ),
    margin=dict(l=20, r=20, t=65, b=20),
    height=560,
)
fig.update_xaxes(rangeslider_visible=False)
st.plotly_chart(fig, use_container_width=True)

# --------------------------- 財報明細與資料限制 ---------------------------

with st.expander("📋 查看歷史每季 EPS 與 TTM 明細"):
    show_df = df_eps_ttm[
        ["date", "available_date", "quarter_key", "eps", "eps_ttm"]
    ].copy()
    show_df["date"] = show_df["date"].dt.strftime("%Y-%m-%d")
    show_df["available_date"] = show_df["available_date"].dt.strftime("%Y-%m-%d")
    show_df.columns = [
        "財報期間截止日",
        "保守估計可取得日",
        "季度",
        "單季 EPS",
        "近四季 EPS（TTM）",
    ]
    st.dataframe(
        show_df.sort_values("財報期間截止日", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

with st.expander("ℹ️ 計算方式與資料注意事項"):
    st.markdown(
        """
        - 股價使用 FinMind 台股日資料的收盤價。
        - EPS 使用 FinMind 財務報表中的 EPS 欄位；程式先將同年度累計 EPS 差分還原為單季 EPS，再加總連續四季。
        - 歷史股價以保守估計的財報可取得日期套用 TTM，避免直接使用財報期間截止日造成前視偏誤。
        - FinMind 此資料介面提供的財報日期不一定是實際公告日，因此目前以申報期限作保守代理；如需精確到實際公告日，應改接含公告日期的官方資料。
        - 缺少季度、EPS 非數值或無法推算的 Q4，不會硬湊進 TTM。
        - 本益比只適用於正 EPS；虧損期間不繪製河流。
        - 120 倍是歷史百分位統計的極端值排除門檻，不代表股票合理本益比上限。
        - 股票分割、減資、除權息及財報重編可能影響歷史價格與 EPS 的可比性，使用前仍應核對公司重大事件。
        """
    )

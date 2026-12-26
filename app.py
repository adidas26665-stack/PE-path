Python
from datetime import datetime, timedelta

from FinMind.data import DataLoader
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="台美股本益比河流圖",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="auto",
)

st.title("📈 台美股本益比河流圖")
st.caption("支援手機與電腦瀏覽，輸入股票代號即可檢視歷史本益比區間與目前位階。")


# ---------------- 資料抓取函式 (加上快取避免頻繁打 API) ----------------


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_tw_stock(stock_id: str, years: int, token: str = ""):
  api = DataLoader()
  if token:
    api.login_by_token(api_token=token)

  # 多抓 1 年半的季報，確保 TTM (近四季) 計算完整
  start_date = (datetime.today() - timedelta(days=365 * (years + 1.5))).strftime(
      "%Y-%m-%d"
  )
  price_start = (datetime.today() - timedelta(days=365 * years)).strftime(
      "%Y-%m-%d"
  )

  # 1. 抓歷史股價
  df_price = api.taiwan_stock_daily(
      stock_id=stock_id,
      start_date=price_start,
  )
  if df_price.empty:
    return None, None, f"找不到台股 {stock_id} 的股價資料，請確認代號是否正確。"

  df_price["date"] = pd.to_datetime(df_price["date"])
  df_price = (
      df_price[["date", "close"]]
      .sort_values("date")
      .rename(columns={"close": "Close"})
  )

  # 2. 抓每季綜合損益表 (EPS)
  df_fin = api.taiwan_stock_financial_statement(
      stock_id=stock_id,
      start_date=start_date,
  )
  if df_fin.empty:
    return df_price, None, f"找不到台股 {stock_id} 的財報資料。"

  df_eps = df_fin[df_fin["type"] == "EPS"].copy()
  if df_eps.empty:
    return df_price, None, f"台股 {stock_id} 無 EPS 欄位資料。"

  df_eps["date"] = pd.to_datetime(df_eps["date"])
  df_eps = (
      df_eps[["date", "value"]]
      .rename(columns={"value": "eps"})
      .sort_values("date")
  )
  df_eps = df_eps.drop_duplicates(subset=["date"], keep="last")

  return df_price, df_eps, None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_us_stock(symbol: str, years: int, fmp_key: str = ""):
  symbol = symbol.upper().strip()
  price_start = (datetime.today() - timedelta(days=365 * years)).strftime(
      "%Y-%m-%d"
  )

  # 1. 用 yfinance 抓每日股價
  ticker = yf.Ticker(symbol)
  df_price = ticker.history(start=price_start, auto_adjust=False)
  if df_price.empty:
    return None, None, f"找不到美股 {symbol} 的股價資料，請確認代號是否正確。"

  df_price = df_price.reset_index()
  df_price["Date"] = pd.to_datetime(df_price["Date"]).dt.tz_localize(None)
  df_price = (
      df_price[["Date", "Close"]]
      .rename(columns={"Date": "date"})
      .sort_values("date")
  )

  # 2. 抓歷史每季 EPS (優先使用 FMP API，否則退回 yfinance)
  df_eps = pd.DataFrame()
  if fmp_key:
    limit = years * 4 + 4
    url = f"https://financialmodelingprep.com/api/v3/income-statement/{symbol}?period=quarter&limit={limit}&apikey={fmp_key}"
    resp = requests.get(url, timeout=10)
    if resp.status_code == 200:
      data = resp.json()
      if isinstance(data, list) and len(data) > 0:
        rows = [
            {"date": d["date"], "eps": d.get("epsdiluted", d.get("eps", 0))}
            for d in data
        ]
        df_eps = pd.DataFrame(rows)
        df_eps["date"] = pd.to_datetime(df_eps["date"])
        df_eps = df_eps.sort_values("date")

  # 若未提供 FMP Key，使用 yfinance 內建季報 (通常僅約 4~5 季)
  if df_eps.empty:
    q_fin = ticker.quarterly_income_stmt
    if q_fin is not None and not q_fin.empty:
      eps_key = None
      for k in ["Diluted EPS", "Basic EPS"]:
        if k in q_fin.index:
          eps_key = k
          break
      if eps_key:
        s = q_fin.loc[eps_key].dropna()
        df_eps = pd.DataFrame({"date": pd.to_datetime(s.index), "eps": s.values})
        df_eps["date"] = df_eps["date"].dt.tz_localize(None)
        df_eps = df_eps.sort_values("date")

  if df_eps.empty:
    return (
        df_price,
        None,
        f"找不到美股 {symbol} 的季報 EPS 資料（建議在側邊欄填入免費 FMP API Key 以取得多年資料）。",
    )

  return df_price, df_eps, None


# ---------------- 側邊欄控制項 ----------------

with st.sidebar:
  st.header("⚙️ 查詢設定")
  market = st.radio("選擇市場", ["台股 (TW)", "美股 (US)"], horizontal=True)

  if market == "台股 (TW)":
    symbol = st.text_input("股票代號", value="2330", help="例如：2330、2317、2454")
    years = st.slider("檢視年數", min_value=2, max_value=5, value=4)
    api_token = st.text_input(
        "FinMind Token (選填)",
        type="password",
        help="不填也能查，但若超過每小時免費次數限制，可至 FinMind 免費註冊取得。",
    )
  else:
    symbol = st.text_input("股票代號", value="AAPL", help="例如：AAPL、NVDA、MSFT")
    years = st.slider("檢視年數", min_value=2, max_value=5, value=4)
    api_token = st.text_input(
        "FMP API Key (建議填入)",
        type="password",
        help="yfinance 免費版季報較少，建議至 Financial Modeling Prep 免費申請 Key 以畫出完整多年河流圖。",
    )

  band_count = st.selectbox("河流倍數層數", [5, 6], index=0)
  run_btn = st.button("產生河流圖", type="primary", use_container_width=True)


# ---------------- 主畫面運算與繪圖 ----------------

if symbol:
  with st.spinner(f"正在抓取 {symbol} 的股價與財報資料..."):
    if market == "台股 (TW)":
      df_price, df_eps, err = fetch_tw_stock(symbol.strip(), years, api_token)
    else:
      df_price, df_eps, err = fetch_us_stock(symbol.strip(), years, api_token)

  if err:
    st.error(err)
  else:
    # 計算近四季滾動 EPS (TTM)
    df_eps = df_eps.copy()
    df_eps["eps_ttm"] = df_eps["eps"].rolling(window=4).sum()
    df_eps_ttm = df_eps.dropna(subset=["eps_ttm"]).copy()

    if len(df_eps_ttm) < 2:
      st.warning(
          f"⚠️ 目前只取得 {len(df_eps)} 季的 EPS 資料，不足以畫出完整的多年河流圖。"
          + (
              "（美股建議在側邊欄填入免費的 FMP API Key）"
              if market == "美股 (US)"
              else ""
          )
      )

    if not df_eps_ttm.empty:
      # 對齊每日股價與 TTM EPS
      df = pd.merge_asof(
          df_price.sort_values("date"),
          df_eps_ttm[["date", "eps_ttm"]].sort_values("date"),
          on="date",
          direction="backward",
      ).dropna()

      if df.empty:
        st.error("股價與財報日期無法對齊，請嘗試拉長檢視年數。")
      else:
        # 計算每日 PE
        df["pe"] = np.where(df["eps_ttm"] > 0, df["Close"] / df["eps_ttm"], np.nan)
        valid_pe = df["pe"].dropna()
        valid_pe = valid_pe[(valid_pe > 0) & (valid_pe < 120)]

        if valid_pe.empty:
          st.warning(
              "該標的在檢視期間內多為虧損（EPS ≤ 0）或本益比極端，不適合使用本益比河流圖。"
          )
        else:
          # 使用百分位數決定河流倍數，避免極端值拉寬
          percentiles = (
              [10, 30, 50, 70, 90]
              if band_count == 5
              else [10, 26, 42, 58, 74, 90]
          )
          multiples = np.percentile(valid_pe, percentiles)

          # 顯示關鍵指標卡片
          latest = df.iloc[-1]
          curr_price = latest["Close"]
          curr_eps = latest["eps_ttm"]
          curr_pe = latest["pe"] if not pd.isna(latest["pe"]) else 0.0
          median_pe = np.median(valid_pe)

          col1, col2, col3, col4 = st.columns(4)
          col1.metric("最新收盤價", f"{curr_price:.2f}")
          col2.metric("近四季 EPS (TTM)", f"{curr_eps:.2f}")
          col3.metric(
              "目前本益比 (PE)",
              f"{curr_pe:.1f}x" if curr_pe > 0 else "虧損",
          )
          col4.metric("期間中位數 PE", f"{median_pe:.1f}x")

          # 繪製 Plotly 河流圖
          fig = go.Figure()
          colors = [
              "rgba(46, 204, 113, 0.28)",  # 綠 (便宜)
              "rgba(52, 152, 219, 0.25)",  # 藍
              "rgba(241, 196, 15, 0.25)",  # 黃
              "rgba(230, 126, 34, 0.25)",  # 橘
              "rgba(231, 76, 60, 0.28)",   # 紅 (偏貴)
          ]

          for i, m in enumerate(multiples):
            fig.add_trace(
                go.Scatter(
                    x=df["date"],
                    y=df["eps_ttm"] * m,
                    mode="lines",
                    line=dict(width=1, dash="dot"),
                    name=f"{m:.1f}x",
                    fill="tonexty" if i > 0 else None,
                    fillcolor=colors[min(i - 1, len(colors) - 1)]
                    if i > 0
                    else None,
                    hovertemplate=f"{m:.1f}x: %{{y:.2f}}<extra></extra>",
                )
            )

          # 疊加實際股價
          fig.add_trace(
              go.Scatter(
                  x=df["date"],
                  y=df["Close"],
                  mode="lines",
                  name="收盤價",
                  line=dict(color="#111111", width=2.2),
                  hovertemplate="收盤價: %{y:.2f}<extra></extra>",
              )
          )

          fig.update_layout(
              title=f"{symbol.upper()} 本益比河流圖（近 {years} 年）",
              xaxis_title="日期",
              yaxis_title="價格",
              hovermode="x unified",
              legend=dict(
                  orientation="h",
                  yanchor="bottom",
                  y=1.02,
                  xanchor="right",
                  x=1,
              ),
              margin=dict(l=20, r=20, t=60, b=20),
              height=520,
          )

          st.plotly_chart(fig, use_container_width=True)

          # 摺疊區顯示歷史每季 EPS 明細
          with st.expander("📋 查看歷史每季 EPS 明細"):
            show_df = df_eps[["date", "eps", "eps_ttm"]].copy()
            show_df["date"] = show_df["date"].dt.strftime("%Y-%m-%d")
            show_df.columns = ["財報日期", "單季 EPS", "近四季合計 EPS (TTM)"]
            st.dataframe(
                show_df.sort_values("財報日期", ascending=False),
                use_container_width=True,
                hide_index=True,
            )
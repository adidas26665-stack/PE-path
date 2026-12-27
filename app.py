"""台股本益比河流圖：以 FinMind 日收盤價與單季 EPS 計算 TTM PE（支援分割／配股／減資追溯還原）。"""

from datetime import date
from html import escape as html_escape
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

# 縮小主標題字體大小
st.markdown(
    "<h1 style='font-size: 1.6rem; margin-bottom: 0.2rem;'>📈 台股本益比河流圖</h1>",
    unsafe_allow_html=True,
)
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
    eps["eps_raw"] = _to_numeric(eps["value"])
    eps = eps.dropna(subset=["date", "eps_raw"])
    if eps.empty:
        return pd.DataFrame()

    eps["period"] = eps["date"].dt.to_period("Q")
    # 以 period 去重，避免同一季因日期不同（如財報重編）造成重複列
    eps = eps.sort_values("date").drop_duplicates("period", keep="last")

    eps["available_date"] = eps["date"].apply(_quarter_end_to_available_date)
    eps["quarter_key"] = eps["period"].astype(str)

    return (
        eps[["date", "available_date", "period", "quarter_key", "eps_raw"]]
        .sort_values("available_date")
        .reset_index(drop=True)
    )


def apply_share_adjustment(
    df_price: pd.DataFrame,
    df_eps: pd.DataFrame,
    df_events: pd.DataFrame,
    enabled: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    依據配股、股票分割、減資等股本變動事件，計算追溯調整因子。
    factor 代表「事件後股數 / 事件前股數」：
      - 例如 1 拆 10（或每股配發 9 股）：factor = 10.0，事件前股價與 EPS 皆除以 10。
      - 例如現金／彌補虧損減資 50%（每 1 股變 0.5 股）：factor = 0.5，事件前股價與 EPS 皆除以 0.5（即乘以 2）。
    """
    price_out = df_price.copy()
    eps_out = df_eps.copy()
    price_out["Close_raw"] = price_out["Close"]

    if not enabled or df_events is None or df_events.empty:
        eps_out["eps"] = eps_out["eps_raw"]
        return price_out, eps_out

    events = (
        df_events.dropna(subset=["date", "factor"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    def _calc_cumulative_divisor(dates: pd.Series) -> np.ndarray:
        """回傳每個日期對應的累積股數除數（越早的日期套用越多後續事件）。"""
        d_arr = pd.to_datetime(dates).to_numpy()
        divisors = np.ones(len(d_arr), dtype=float)
        for ev in events.itertuples():
            ev_dt = np.datetime64(pd.Timestamp(ev.date))
            # 嚴格早於事件日的歷史股價與財報，才需要換算至事件後的股本基準
            mask = d_arr < ev_dt
            if np.isfinite(ev.factor) and ev.factor > 0:
                divisors[mask] *= float(ev.factor)
        return divisors

    price_div = _calc_cumulative_divisor(price_out["date"])
    price_out["Close"] = price_out["Close_raw"] / price_div

    eps_div = _calc_cumulative_divisor(eps_out["date"])
    eps_out["eps"] = eps_out["eps_raw"] / eps_div

    return price_out, eps_out


def add_ttm_with_contiguous_quarters(df_eps: pd.DataFrame) -> pd.DataFrame:
    """只對連續四季資料計算 TTM，缺季不跨季硬湊。"""
    result = df_eps.copy()
    result["eps_ttm"] = np.nan

    if result.empty:
        return result

    result = result.sort_values("period").reset_index(drop=True)
    period_ordinals = result["period"].map(lambda period: period.ordinal)
    eps_values = pd.to_numeric(result["eps"], errors="coerce")

    # rolling(4) 負責加總；季度 ordinal 差值確保四筆資料沒有缺季。
    rolling_sum = eps_values.rolling(window=4, min_periods=4).sum()
    contiguous = period_ordinals.diff(3).eq(3)
    result["eps_ttm"] = rolling_sum.where(contiguous)

    return result


def resample_plot_data(df: pd.DataFrame, freq_label: str) -> pd.DataFrame:
    """
    依據選擇的週期（日 / 周 / 年）取每期最後一個交易日。
    保留實際交易日期，避免尚未結束的週或年被標成未來日期。
    """
    if freq_label == "日":
        return df.copy()

    periods = df["date"].dt.to_period("W-FRI" if freq_label == "周" else "Y")
    return df.groupby(periods).tail(1).reset_index(drop=True)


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
    # 沒有有效 TTM 的日期（缺季、資料過期）維持空白，不用內插值補上。
    result["eps_ttm_plot"] = np.where(
        result["eps_ttm"].notna(), eps_interp.to_numpy(), np.nan
    )
    return result


# --------------------------- 台股資料抓取 ---------------------------

@st.cache_data(ttl=86400, show_spinner=False)
def _fetch_tw_stock_list_raw() -> pd.DataFrame:
    """取得台股清單（僅保留一般 4 碼普通股，排除權證、ETF、債券、期貨、特別股等）。"""
    api = DataLoader()
    df_info = api.taiwan_stock_info()
    if df_info is None or df_info.empty:
        raise ValueError("台股清單為空")
    df_info = df_info.copy()
    df_info["stock_id"] = df_info["stock_id"].astype(str).str.strip()
    df_info["stock_name"] = df_info["stock_name"].astype(str).str.strip()

    # 1. 只保留純 4 碼數字的普通股（自動排除 710534 權證、00xxx ETF、00679B 債券、2881A 特別股等）
    mask = df_info["stock_id"].str.match(r"^\d{4}$")
    mask &= ~df_info["stock_id"].str.startswith("00")

    # 2. 若有產業別欄位，進一步排除非個股類別
    if "industry_category" in df_info.columns:
        cat = df_info["industry_category"].astype(str)
        mask &= ~cat.str.contains(
            "ETF|ETN|指數|受益證券|存託憑證|大盤|權證|債券",
            case=False,
            na=False,
        )

    # 3. 排除名稱中明顯屬於 ETF、債券、期貨、權證、特別股的標的
    mask &= ~df_info["stock_name"].str.contains(
        r"ETF|ETN|債|期貨|反1|正2|特$|甲特|乙特|購\d+|售\d+|展\d+",
        case=False,
        na=False,
    )

    return (
        df_info.loc[mask, ["stock_id", "stock_name"]]
        .drop_duplicates("stock_id", keep="first")
        .sort_values("stock_id")
        .reset_index(drop=True)
    )


def fetch_tw_stock_list() -> pd.DataFrame:
    """包裝快取函式；抓取失敗時回傳空清單，且下次執行會重試。"""
    try:
        return _fetch_tw_stock_list_raw()
    except Exception:
        return pd.DataFrame(columns=["stock_id", "stock_name"])


def resolve_stock_query(keyword: str, df_info: pd.DataFrame) -> tuple[str, str]:
    """備援解析：當台股清單無法載入或使用者直接輸入代號時解析代號與名稱。"""
    kw = str(keyword).strip()
    if not kw:
        return "", ""

    if kw.isdigit():
        name = ""
        if not df_info.empty:
            row = df_info.loc[df_info["stock_id"] == kw]
            if not row.empty:
                name = str(row.iloc[0]["stock_name"]).strip()
        return kw, name

    if not df_info.empty:
        exact = df_info.loc[df_info["stock_name"].str.strip() == kw]
        if not exact.empty:
            return str(exact.iloc[0]["stock_id"]), str(exact.iloc[0]["stock_name"])
        matches = df_info.loc[
            df_info["stock_name"].str.contains(kw, case=False, na=False, regex=False)
        ]
        if not matches.empty:
            return str(matches.iloc[0]["stock_id"]), str(matches.iloc[0]["stock_name"])

    return "", ""


def fetch_share_adjustment_events(
    api: DataLoader,
    stock_id: str,
    start_date: str,
) -> pd.DataFrame:
    """
    安全抓取影響股數與股價基準的重大事件：
      1. 股票股利／配股（taiwan_stock_dividend）
      2. 股票分割／面額變更（taiwan_stock_split_price，視套件版本而定）
      3. 減資恢復買賣（taiwan_stock_capital_reduction_reference_price，視套件版本而定）
    若任一端點失敗或無權限，會自動略過不影響主流程。
    """
    records = []

    # 1. 股票股利（配股：盈餘轉增資 + 法定盈餘公積／資本公積轉增資）
    try:
        df_div = api.taiwan_stock_dividend(
            stock_id=stock_id,
            start_date=start_date,
        )
        if df_div is not None and not df_div.empty:
            for row in df_div.itertuples():
                ex_date_str = getattr(row, "StockExDividendTradingDate", None)
                if not ex_date_str or str(ex_date_str).strip() in ("", "None", "nan"):
                    continue
                ex_dt = pd.to_datetime(ex_date_str, errors="coerce")
                if pd.isna(ex_dt):
                    continue
                s_earn = pd.to_numeric(
                    getattr(row, "StockEarningsDistribution", 0), errors="coerce"
                )
                s_stat = pd.to_numeric(
                    getattr(row, "StockStatutorySurplus", 0), errors="coerce"
                )
                stock_div = (0.0 if pd.isna(s_earn) else float(s_earn)) + (
                    0.0 if pd.isna(s_stat) else float(s_stat)
                )
                if stock_div > 0:
                    # 台股面額 10 元，配發 X 元股票股利等同每股配發 X/10 股
                    factor = 1.0 + (stock_div / 10.0)
                    records.append(
                        {
                            "date": ex_dt,
                            "type": f"配股 {stock_div:.2f} 元",
                            "factor": factor,
                        }
                    )
    except Exception:
        pass

    # 2. 股票分割／面額變更（若 FinMind 套件支援此方法）
    if hasattr(api, "taiwan_stock_split_price"):
        try:
            df_split = api.taiwan_stock_split_price(
                stock_id=stock_id,
                start_date=start_date,
            )
            if df_split is not None and not df_split.empty:
                for row in df_split.itertuples():
                    dt = pd.to_datetime(getattr(row, "date", None), errors="coerce")
                    b_px = pd.to_numeric(
                        getattr(row, "before_price", np.nan), errors="coerce"
                    )
                    a_px = pd.to_numeric(
                        getattr(row, "after_price", np.nan), errors="coerce"
                    )
                    if (
                        pd.notna(dt)
                        and np.isfinite(b_px)
                        and np.isfinite(a_px)
                        and a_px > 0
                    ):
                        factor = float(b_px / a_px)
                        if abs(factor - 1.0) > 0.01:
                            records.append(
                                {
                                    "date": dt,
                                    "type": f"股票分割/面額變更 ({factor:.2f}x)",
                                    "factor": factor,
                                }
                            )
        except Exception:
            pass

    # 3. 減資（若 FinMind 套件支援此方法）
    if hasattr(api, "taiwan_stock_capital_reduction_reference_price"):
        try:
            df_red = api.taiwan_stock_capital_reduction_reference_price(
                stock_id=stock_id,
                start_date=start_date,
            )
            if df_red is not None and not df_red.empty:
                for row in df_red.itertuples():
                    dt = pd.to_datetime(getattr(row, "date", None), errors="coerce")
                    b_px = pd.to_numeric(
                        getattr(
                            row,
                            "ClosingPriceonTheLastTradingDay",
                            getattr(row, "closing_price", np.nan),
                        ),
                        errors="coerce",
                    )
                    a_px = pd.to_numeric(
                        getattr(
                            row,
                            "PostReductionReferencePrice",
                            getattr(row, "reference_price", np.nan),
                        ),
                        errors="coerce",
                    )
                    if (
                        pd.notna(dt)
                        and np.isfinite(b_px)
                        and np.isfinite(a_px)
                        and a_px > 0
                    ):
                        factor = float(b_px / a_px)
                        if abs(factor - 1.0) > 0.01:
                            records.append(
                                {
                                    "date": dt,
                                    "type": f"減資調整 ({factor:.2f}x)",
                                    "factor": factor,
                                }
                            )
        except Exception:
            pass

    if not records:
        return pd.DataFrame(columns=["date", "type", "factor"])

    return (
        pd.DataFrame(records)
        .sort_values("date")
        .drop_duplicates(subset=["date", "type"], keep="last")
        .reset_index(drop=True)
    )


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_tw_stock_raw(stock_id: str, years: int):
    """
    僅負責抓取成功資料並進行快取。
    若發生 API 錯誤或資料缺失則直接拋出例外，避免 Streamlit 將失敗結果快取 1 小時。
    """
    api = DataLoader()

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
            f"找不到台股 {stock_id} 的股價資料，請確認代號或稍後再試。"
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

    # 同步抓取股本變動事件（配股／分割／減資）
    df_events = fetch_share_adjustment_events(api, stock_id, financial_start)

    return df_price, df_eps, df_events


def fetch_tw_stock(stock_id: str, years: int):
    """包裝快取函式，統一捕捉錯誤，確保錯誤不會被快取。"""
    try:
        df_price, df_eps, df_events = fetch_tw_stock_raw(stock_id, years)
        return df_price, df_eps, df_events, None
    except ValueError as exc:
        return None, None, pd.DataFrame(), str(exc)
    except Exception as exc:
        return (
            None,
            None,
            pd.DataFrame(),
            f"FinMind 資料抓取失敗：{type(exc).__name__}: {exc}",
        )


# --------------------------- 側邊欄查詢 ---------------------------

df_stock_list = fetch_tw_stock_list()

if not df_stock_list.empty:
    # 組成「2330 台積電」格式的下拉選項清單
    stock_options = (
        df_stock_list["stock_id"].str.strip()
        + " "
        + df_stock_list["stock_name"].str.strip()
    ).tolist()
    default_idx = next(
        (i for i, opt in enumerate(stock_options) if opt.startswith("2330 ")),
        0,
    )
else:
    stock_options = []

with st.sidebar:
    st.header("⚙️ 查詢設定")

    if stock_options:
        # selectbox 原生支援打字即時搜尋（輸入「南」就會即時列出南亞、南亞科、南電）
        selected_stock = st.selectbox(
            "台股搜尋",
            options=stock_options,
            index=default_idx,
            placeholder="輸入代號或中文關鍵字（如：南、2330）",
            help="點選輸入框會自動全選舊內容，直接打字即可覆蓋並即時篩選。",
        )
    else:
        selected_stock = st.text_input(
            "台股搜尋",
            value="2330",
            help="台股清單暫時無法載入，請直接輸入股票代號。",
        ).strip()

    # 僅在點擊時全選（不強制清空），避免干擾正常打字輸入
    components.html(
        """
        <script>
          (function () {
            const doc = window.parent.document;
            function attachSelectOnClick() {
              const sidebar = doc.querySelector('[data-testid="stSidebar"]');
              if (!sidebar) {
                setTimeout(attachSelectOnClick, 250);
                return;
              }
              const inputs = sidebar.querySelectorAll('div[data-baseweb="select"] input, input[type="text"]');
              inputs.forEach(function (inp) {
                if (inp.dataset.selectOnClickAttached) return;
                inp.dataset.selectOnClickAttached = "true";
                inp.addEventListener("click", function () {
                  setTimeout(function () {
                    inp.select();
                  }, 10);
                });
              });
            }
            attachSelectOnClick();
            setInterval(attachSelectOnClick, 1000);
          })();
        </script>
        """,
        height=0,
        width=0,
    )

    years = st.slider("檢視年數", min_value=2, max_value=10, value=5)
    band_count = st.selectbox("分位數模式層數", [5, 6], index=0)
    run_btn = st.button(
        "產生河流圖",
        type="primary",
        use_container_width=True,
    )

# 僅在按下按鈕時更新查詢條件，避免打字篩選時重複呼叫 FinMind API
if run_btn:
    st.session_state["query"] = {
        "selected": selected_stock or "",
        "years": years,
        "band_count": band_count,
    }

query = st.session_state.get("query")

if not query:
    st.info("請在左側「台股搜尋」輸入代號或中文關鍵字並點選股票，再按「產生河流圖」。")
    st.stop()

selected = (query.get("selected") or "").strip()
years = query["years"]
band_count = query["band_count"]

if not selected:
    st.warning("請先選擇一檔台股。")
    st.stop()

# 從「2330 台積電」拆解出代號與名稱
if " " in selected:
    symbol, stock_name = selected.split(" ", 1)
else:
    symbol, stock_name = resolve_stock_query(selected, df_stock_list)

if not symbol:
    st.error(f"找不到符合「{selected}」的台股。")
    st.stop()

display_title = f"{symbol} {stock_name}".strip()

with st.spinner(f"正在抓取 {display_title} 的股價、財報與股本變動資料..."):
    df_price_raw, df_eps_raw, df_events, err = fetch_tw_stock(symbol, years)

if err:
    st.error(err)
    st.stop()

if df_eps_raw is None or df_eps_raw.empty:
    st.error("沒有可用的 EPS 資料。")
    st.stop()

# --------------------------- 圖表顯示控制列 ---------------------------

ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4, ctrl_col5 = st.columns(
    [1.0, 1.2, 1.3, 1.3, 1.9]
)

with ctrl_col1:
    freq_label = st.radio(
        "圖表顯示週期",
        ["日", "周", "年"],
        index=0,
        horizontal=True,
    )

with ctrl_col2:
    smooth_mode = st.radio(
        "河流線條樣式",
        ["平滑曲線", "階梯狀"],
        index=0,
        horizontal=True,
        help="平滑曲線為時間線性內插；階梯狀忠實呈現季報公布跳動。",
    )

with ctrl_col3:
    adj_mode = st.radio(
        "配股/分割還原",
        ["開啟還原", "原始數據"],
        index=0,
        horizontal=True,
        help="開啟後會依配股、分割、減資比例同步追溯還原歷史股價與 EPS。",
    )

with ctrl_col4:
    multiple_mode = st.radio(
        "河流倍數模式",
        ["自訂倍數", "依歷史分位數"],
        index=0,
        horizontal=True,
    )

# 依選擇決定是否套用股本變動追溯還原
enable_adj = adj_mode == "開啟還原"
df_price, df_eps = apply_share_adjustment(
    df_price_raw,
    df_eps_raw,
    df_events,
    enabled=enable_adj,
)

# --------------------------- TTM 與 PE 計算 ---------------------------

df_eps_ttm = add_ttm_with_contiguous_quarters(df_eps)
df_eps_ttm = df_eps_ttm.dropna(subset=["eps_ttm"]).copy()

if df_eps_ttm.empty:
    st.error("目前沒有連續四季的有效 EPS，無法計算 TTM 本益比。")
    st.stop()

# 用「保守估計的財報可取得日」對齊股價，而非財報期間截止日。
# tolerance：正常申報間隔最長約 4.5 個月，超過 150 天代表中間缺季，不沿用舊值。
df = pd.merge_asof(
    df_price.sort_values("date").astype({"date": "datetime64[ns]"}),
    df_eps_ttm[["available_date", "eps_ttm"]]
    .astype({"available_date": "datetime64[ns]"})
    .sort_values("available_date"),
    left_on="date",
    right_on="available_date",
    direction="backward",
    tolerance=pd.Timedelta(days=150),
)

if df["eps_ttm"].isna().all():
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

latest = df.iloc[-1]
curr_price = float(latest["Close"])
curr_eps = float(latest["eps_ttm"])
curr_pe = float(latest["pe"]) if pd.notna(latest["pe"]) else np.nan
median_pe = float(np.median(valid_pe))

default_multiples = [10.0, 14.0, 18.0, 22.0, 26.0, 30.0]

with ctrl_col5:
    if multiple_mode == "自訂倍數":
        custom_input = st.text_input(
            "自訂河流倍數（逗號分隔）",
            value="10, 14, 18, 22, 26, 30",
            help="輸入正數倍數，會自動由小到大排序繪製。",
        )
        try:
            parsed_values = []
            for item in custom_input.split(","):
                item = item.strip()
                if not item:
                    continue
                value = float(item)
                if np.isfinite(value) and value > 0:
                    parsed_values.append(value)
            parsed = sorted(set(parsed_values))
            if len(parsed) >= 2:
                multiples = np.array(parsed, dtype=float)
            else:
                st.warning("請至少輸入 2 個不同的正數倍數，已暫用預設值。")
                multiples = np.array(default_multiples, dtype=float)
        except ValueError:
            st.error("格式錯誤，請輸入逗號分隔的正數（例如：10, 14, 18, 22, 26, 30）。")
            multiples = np.array(default_multiples, dtype=float)
    else:
        percentiles = (
            [10, 30, 50, 70, 90]
            if band_count == 5
            else [10, 26, 42, 58, 74, 90]
        )
        multiples = np.percentile(valid_pe.to_numpy(), percentiles)
        st.caption(
            f"目前分位數倍數：{', '.join(f'{m:.1f}x' for m in multiples)}"
        )

# --------------------------- 指標卡片 ---------------------------

eps_label = f"{curr_eps:.2f} 元" if np.isfinite(curr_eps) else "資料不足"

if curr_eps < 0:
    pe_label = "虧損"
elif curr_eps == 0:
    pe_label = "EPS = 0"
elif np.isfinite(curr_pe):
    pe_label = f"{curr_pe:.1f}x"
else:
    pe_label = "無法計算"

# 使用 CSS Grid 固定 2x2 排版（手機與電腦皆為一行兩個、共兩行）
metrics_html = f"""
<style>
  .metric-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px 16px;
    margin: 0.4rem 0 0.6rem;
  }}
  .metric-card {{
    background: rgba(128, 128, 128, 0.06);
    border-radius: 8px;
    padding: 10px 12px;
  }}
  .metric-label {{
    font-size: 1.2rem;
    font-weight: 600;
    color: inherit;
    margin-bottom: 4px;
    line-height: 1.3;
  }}
  .metric-value {{
    font-size: 1.1rem;
    font-weight: 500;
    opacity: 0.85;
    line-height: 1.3;
  }}
</style>
<div class="metric-grid">
  <div class="metric-card">
    <div class="metric-label">最新收盤價</div>
    <div class="metric-value">{curr_price:,.2f} 元</div>
  </div>
  <div class="metric-card">
    <div class="metric-label">近四季 EPS</div>
    <div class="metric-value">{eps_label}</div>
  </div>
  <div class="metric-card">
    <div class="metric-label">最新本益比 PE</div>
    <div class="metric-value">{pe_label}</div>
  </div>
  <div class="metric-card">
    <div class="metric-label">期間中位數 PE</div>
    <div class="metric-value">{median_pe:.1f}x</div>
  </div>
</div>
"""

st.markdown(metrics_html, unsafe_allow_html=True)

adj_note = (
    f"已偵測並還原 {len(df_events)} 筆配股／分割／減資事件。"
    if enable_adj and not df_events.empty
    else "檢視期間內未偵測到須還原的配股／分割／減資事件（或已關閉還原）。"
)
st.caption(
    f"期間中位數 PE 僅以正 PE 且低於 120 倍的交易日計算；{adj_note}"
)

# --------------------------- 河流圖 ---------------------------

plot_df = resample_plot_data(df, freq_label)

if plot_df.empty:
    st.warning("切換後的週期無可用資料，請調整檢視年數或週期。")
    st.stop()

is_smooth = smooth_mode == "平滑曲線"
if is_smooth:
    plot_df = apply_smooth_eps(plot_df, df_eps_ttm)
else:
    plot_df = plot_df.copy()
    plot_df["eps_ttm_plot"] = plot_df["eps_ttm"]

fig = go.Figure()
colors = [
    "rgba(46, 204, 113, 0.28)",
    "rgba(52, 152, 219, 0.25)",
    "rgba(241, 196, 15, 0.25)",
    "rgba(230, 126, 34, 0.25)",
    "rgba(231, 76, 60, 0.28)",
]

# EPS <= 0 的期間不繪製本益比河流，避免負值河流造成誤讀。
positive_eps = plot_df["eps_ttm_plot"] > 0

for i, multiple in enumerate(multiples):
    band_y = (plot_df["eps_ttm_plot"] * multiple).where(positive_eps)
    fig.add_trace(
        go.Scatter(
            x=plot_df["date"],
            y=band_y,
            mode="lines",
            line=dict(
                width=1,
                dash="dot",
                shape="spline" if is_smooth else "linear",
                smoothing=0.6 if is_smooth else 0,
            ),
            name=f"{multiple:g}x" if multiple_mode == "自訂倍數" else f"{multiple:.1f}x",
            fill="tonexty" if i > 0 else None,
            fillcolor=colors[(i - 1) % len(colors)] if i > 0 else None,
            connectgaps=False,
            hoverinfo="skip",  # 不在提示框中顯示各倍數數值
        )
    )

fig.add_trace(
    go.Scatter(
        x=plot_df["date"],
        y=plot_df["Close"],
        mode="lines+markers" if freq_label == "年" else "lines",
        name="收盤價",
        line=dict(color="#111111", width=2.2),
        customdata=plot_df["eps_ttm"].to_numpy(),
        hovertemplate="收盤價：%{y:.2f} 元<br>TTM EPS：%{customdata:.2f} 元<extra></extra>",
    )
)

# 1. 將圖表標題獨立移到外部；股票名稱來自 API，先做 HTML escaping。
safe_display_title = html_escape(display_title)
st.markdown(
    f"<div style='font-size: 1.15rem; font-weight: 600; margin: 0.4rem 0 0.2rem;'>"
    f"{safe_display_title} 河流圖（近 {years} 年）</div>",
    unsafe_allow_html=True,
)

# 2. 移除 Y 軸「股價（元）」標題，並縮小左側內縮留白（適合 iPhone 16 Pro 窄螢幕）
fig.update_layout(
    title=None,
    xaxis_title="",
    yaxis_title="",
    hovermode="x unified",
    dragmode=False,
    legend=dict(
        orientation="h",
        yanchor="top",
        y=-0.18,
        xanchor="center",
        x=0.5,
    ),
    margin=dict(l=34, r=4, t=18, b=80),
    height=520,
)
# 鎖定 X/Y 軸縮放，並貼齊左側減少留白
fig.update_xaxes(rangeslider_visible=False, fixedrange=True)
fig.update_yaxes(fixedrange=True, automargin=False, ticklabelstandoff=4)

# 3. 使用 components.html 注入觸控狀態機（只針對收盤價曲線觸發提示框）
chart_config = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "scrollZoom": False,
    "doubleClick": False,
    "responsive": True,
    "modeBarButtonsToRemove": [
        "zoom2d",
        "pan2d",
        "zoomIn2d",
        "zoomOut2d",
        "lasso2d",
        "select2d",
        "autoScale2d",
    ],
}

chart_html = fig.to_html(
    full_html=False,
    include_plotlyjs="cdn",  # 由 CDN 載入，避免每次重繪傳送數 MB
    config=chart_config,
    div_id="pe-river-chart",
)

full_page_html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <style>
    html, body {{
      margin: 0;
      padding: 0;
      overflow: hidden;
      background: transparent;
    }}
    #pe-river-chart {{
      width: 100% !important;
      height: 520px !important;
      -webkit-user-select: none;
      user-select: none;
      -webkit-touch-callout: none;
    }}
  </style>
</head>
<body>
  {chart_html}
  <script>
    (function () {{
      const LONG_PRESS_MS = 250;
      const MOVE_TOLERANCE = 10;

      function initTouchController() {{
        const plotDiv = document.getElementById("pe-river-chart");
        if (!plotDiv || !plotDiv._fullLayout || !window.Plotly || !Plotly.Fx) {{
          setTimeout(initTouchController, 80);
          return;
        }}

        let state = "idle"; // "idle" | "pending" | "active"
        let pressTimer = null;
        let startX = 0, startY = 0;
        let latestX = 0, latestY = 0;
        let blockMouseUntil = 0;

        ["mousemove", "mouseover", "mousedown", "mouseup", "click"].forEach(function (evtName) {{
          plotDiv.addEventListener(evtName, function (e) {{
            if (Date.now() < blockMouseUntil && e.isTrusted) {{
              e.stopPropagation();
              e.preventDefault();
            }}
          }}, true);
        }});

        function getPointIndexByClientX(clientX) {{
          const dragLayer = plotDiv.querySelector(".nsewdrag");
          const xaxis = plotDiv._fullLayout.xaxis;
          const closeTrace = plotDiv.data && plotDiv.data[plotDiv.data.length - 1];
          if (!dragLayer || !xaxis || !closeTrace || !closeTrace.x || !closeTrace.x.length) {{
            return -1;
          }}
          const rect = dragLayer.getBoundingClientRect();
          const relX = Math.max(0, Math.min(clientX - rect.left, rect.width));
          const targetVal = xaxis.p2d(relX);
          const targetTime = new Date(targetVal).getTime();
          const xArr = closeTrace.x;
          let closestIdx = 0;
          let minDiff = Infinity;
          for (let i = 0; i < xArr.length; i++) {{
            const diff = Math.abs(new Date(xArr[i]).getTime() - targetTime);
            if (diff < minDiff) {{
              minDiff = diff;
              closestIdx = i;
            }}
          }}
          return closestIdx;
        }}

        function showHoverAtClientPos(clientX) {{
          const pointIdx = getPointIndexByClientX(clientX);
          if (pointIdx < 0) return;
          // 只觸發最後一條「收盤價」曲線（包含收盤價與 TTM EPS），不顯示河流倍數
          const closeCurveIdx = plotDiv.data.length - 1;
          try {{
            Plotly.Fx.hover(plotDiv, [{{ curveNumber: closeCurveIdx, pointNumber: pointIdx }}], "xy");
          }} catch (err) {{}}
        }}

        function clearHoverAll() {{
          try {{
            Plotly.Fx.unhover(plotDiv);
          }} catch (err) {{}}
          plotDiv.querySelectorAll(".hoverlayer .hovertext, .hoverlayer .spikeline").forEach(function (el) {{
            el.remove();
          }});
        }}

        function resetToIdle(shouldClear) {{
          if (pressTimer) {{
            clearTimeout(pressTimer);
            pressTimer = null;
          }}
          state = "idle";
          if (shouldClear) {{
            clearHoverAll();
            blockMouseUntil = Date.now() + 450;
            setTimeout(clearHoverAll, 40);
            setTimeout(clearHoverAll, 120);
          }}
        }}

        plotDiv.addEventListener("touchstart", function (e) {{
          if (!e.touches || e.touches.length !== 1) {{
            resetToIdle(true);
            return;
          }}
          const t = e.touches[0];
          startX = latestX = t.clientX;
          startY = latestY = t.clientY;
          state = "pending";
          if (pressTimer) clearTimeout(pressTimer);
          pressTimer = setTimeout(function () {{
            if (state === "pending") {{
              state = "active";
              showHoverAtClientPos(latestX);
            }}
          }}, LONG_PRESS_MS);
        }}, {{ passive: true, capture: true }});

        plotDiv.addEventListener("touchmove", function (e) {{
          if (!e.touches || e.touches.length !== 1) {{
            resetToIdle(true);
            return;
          }}
          const t = e.touches[0];
          latestX = t.clientX;
          latestY = t.clientY;
          if (state === "pending") {{
            if (Math.hypot(latestX - startX, latestY - startY) > MOVE_TOLERANCE) {{
              resetToIdle(false);
            }}
          }} else if (state === "active") {{
            if (e.cancelable) e.preventDefault();
            showHoverAtClientPos(latestX);
          }}
        }}, {{ passive: false, capture: true }});

        function onTouchEnd(e) {{
          if (state === "active") {{
            if (e.cancelable) e.preventDefault();
            resetToIdle(true);
          }} else if (state === "pending") {{
            resetToIdle(false);
            blockMouseUntil = Date.now() + 450;
            clearHoverAll();
          }} else {{
            resetToIdle(false);
          }}
        }}

        plotDiv.addEventListener("touchend", onTouchEnd, {{ passive: false, capture: true }});
        plotDiv.addEventListener("touchcancel", onTouchEnd, {{ passive: false, capture: true }});
      }}

      initTouchController();
    }})();
  </script>
</body>
</html>
"""

components.html(full_page_html, height=540, scrolling=False)

# --------------------------- 財報明細與股本變動事件 ---------------------------

if not df_events.empty:
    with st.expander(f"🔄 偵測到的股本變動事件（共 {len(df_events)} 筆）"):
        ev_df = df_events.copy()
        ev_df["date"] = pd.to_datetime(ev_df["date"]).dt.strftime("%Y-%m-%d")
        ev_df["factor"] = ev_df["factor"].map(lambda x: f"{x:.4f}x")
        ev_df.columns = ["生效／除權日期", "事件類型", "股數調整因子"]
        st.dataframe(
            ev_df.sort_values("生效／除權日期", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

with st.expander("📋 查看歷史每季 EPS 與 TTM 明細"):
    if enable_adj and not df_events.empty:
        show_df = df_eps_ttm[
            ["quarter_key", "eps", "eps_ttm", "eps_raw", "date", "available_date"]
        ].copy()
        show_df["date"] = show_df["date"].dt.strftime("%Y-%m-%d")
        show_df["available_date"] = show_df["available_date"].dt.strftime("%Y-%m-%d")
        show_df.columns = [
            "季度",
            "還原單季EPS",
            "近四季EPS",
            "原始單季EPS",
            "財報期間截止日",
            "保守估計可取得日",
        ]
    else:
        show_df = df_eps_ttm[
            ["quarter_key", "eps", "eps_ttm", "date", "available_date"]
        ].copy()
        show_df["date"] = show_df["date"].dt.strftime("%Y-%m-%d")
        show_df["available_date"] = show_df["available_date"].dt.strftime("%Y-%m-%d")
        show_df.columns = [
            "季度",
            "單季EPS",
            "近四季EPS",
            "財報期間截止日",
            "保守估計可取得日",
        ]
    st.dataframe(
        show_df.sort_values("財報期間截止日", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

with st.expander("ℹ️ 計算方式與資料注意事項"):
    st.markdown(
        """
        - 股價使用 FinMind 台股日資料的收盤價；開啟「配股/分割還原」後，會依事件比例同步追溯調整歷史股價與 EPS。
        - 週期切換：周線以每週五收盤價為基準，年線以每年底收盤價為基準。
        - 線條樣式：預設「平滑曲線」以時間線性內插呈現視覺趨勢（含輕微前視平滑）；若需嚴謹回測當時估值，請切換至「階梯狀」。
        - EPS 使用 FinMind 財務報表中的單季 EPS 欄位，並加總連續四季計算 TTM。
        - 歷史股價以保守估計的財報可取得日期套用 TTM，避免直接使用財報期間截止日造成前視偏誤。
        - FinMind 此資料介面提供的財報日期不一定是實際公告日，因此目前以申報期限作保守代理；如需精確到實際公告日，應改接含公告日期的官方資料。
        - 缺少季度或 EPS 非數值時，不會硬湊進 TTM；超過 150 天沒有新的有效 TTM 時，不沿用舊值。
        - 本益比只適用於正 EPS；虧損期間不繪製河流。
        - 120 倍是歷史百分位統計的極端值排除門檻，不代表股票合理本益比上限。
        - 股本變動追溯還原會自動嘗試抓取配股、股票分割與減資資料；若 FinMind 免費權限或版本未提供特定事件資料，仍建議自行核對公司重大訊息。
        """
    )

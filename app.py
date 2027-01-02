"""台股本益比／股淨比河流圖：以 FinMind 日K線、單季 EPS 與官方 PBR 繪製（支援分割／配股／減資追溯還原、紅漲綠跌K棒、成交量附圖、虧損期間標示與 EPS 季增/年增）。"""

import inspect
import json
import traceback
from datetime import date
from html import escape as html_escape
from importlib.metadata import version as pkg_version
from dateutil.relativedelta import relativedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from FinMind.data import DataLoader


# --------------------------- Streamlit 設定 ---------------------------

st.set_page_config(
    page_title="台股本益比河流圖",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 移除頂端空白列；縮小主標題字體大小；手機版讓圖表延伸到螢幕左右邊緣
st.markdown(
    """
    <style>
      header[data-testid="stHeader"] { display: none; }
      [data-testid="stMainBlockContainer"] { padding-top: 1rem; }
      @media (max-width: 640px) {
        [data-testid="stMainBlockContainer"] { padding-left: 0.6rem; padding-right: 0.6rem; }
      }
      @media (max-width: 640px) {
        .st-key-chart_box {
          margin: 0 -0.6rem; max-width: none !important;
          width: calc(100% + 1.2rem) !important; min-width: calc(100% + 1.2rem) !important;
        }
      }
    </style>
    <h1 style='font-size: 1.6rem; margin-bottom: 0.2rem;'>📈 台股本益比河流圖</h1>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    "<div style='font-size: 0.85rem; line-height: 1.6; opacity: 0.75; margin-bottom: 0.4rem;'>"
    "1. PE（本益比）＝股價／每股盈餘(多數一般股票)<br>"
    "2. PB（股淨比）＝股價／每股淨值(金融、景氣循環股)"
    "</div>",
    unsafe_allow_html=True,
)


WINDOW_YEARS = 5  # 畫面一次最多顯示的年數（預設約 1 年），更早的資料可左右滑動查看
HISTORY_START = "1990-01-01"  # 抓取全部可取得的歷史資料


# --------------------------- 共用資料處理 ---------------------------

def _to_numeric(series: pd.Series) -> pd.Series:
    """將 API 欄位安全轉為數值。"""
    return pd.to_numeric(series, errors="coerce")


def _safe_num(val, ndigits: int | None = 2):
    """安全轉換為 JSON 數值，將 NaN 與 ±Inf 轉為 None。"""
    if pd.isna(val) or not np.isfinite(val):
        return None
    f = float(val)
    if ndigits is None:
        return int(round(f))
    return round(f, ndigits)


def _quarter_end_to_available_date(period_end: pd.Timestamp) -> pd.Timestamp:
    """
    FinMind 財報日期代表財報期間截止日，不等於市場可取得日期。
    因此採用台灣財報申報期限作保守代理日期，避免把尚未公告的 EPS
    提前套用到歷史股價。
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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int, bool]:
    """
    依據配股、股票分割、非現金減資等股本變動事件，同步追溯還原歷史開高低收、成交量與 EPS。
    現金減資因參考價含退還股款，若自動套用會扭曲 EPS 與成交量，故標記但不自動套用。
    回傳：(price_out, eps_out, events_with_status, applied_count, eps_adjusted)。
    """
    price_out = df_price.copy()
    eps_out = df_eps.copy()

    if df_events is None or df_events.empty:
        eps_out["eps"] = eps_out["eps_raw"]
        return price_out, eps_out, pd.DataFrame(), 0, False

    events = (
        df_events.dropna(subset=["date", "factor"])
        .sort_values("date")
        .reset_index(drop=True)
        .copy()
    )
    if "apply_auto" not in events.columns:
        events["apply_auto"] = True

    if price_out.empty:
        eps_out["eps"] = eps_out["eps_raw"]
        events["status"] = "無股價資料（未套用）"
        return price_out, eps_out, events, 0, False

    price_min = price_out["date"].min()
    price_max = price_out["date"].max()
    eps_min = eps_out["date"].min() if not eps_out.empty else price_max

    statuses: list[str] = []
    active_rows = []
    applied_count = 0

    for ev in events.itertuples():
        ev_dt = pd.Timestamp(ev.date)
        apply_auto = bool(ev.apply_auto)
        is_future = ev_dt > price_max
        affects_price = (not is_future) and (ev_dt > price_min)
        affects_eps = (not is_future) and (not eps_out.empty) and (ev_dt > eps_min)

        if not apply_auto:
            statuses.append("未自動套用（含現金退還）")
        elif is_future:
            statuses.append("未生效（晚於最新股價）")
        elif not enabled:
            statuses.append("未套用（原始數據模式）")
        elif affects_price or affects_eps:
            statuses.append("已套用還原")
            applied_count += 1
            active_rows.append(ev)
        else:
            statuses.append("早於檢視區間（無影響）")

    events["status"] = statuses

    if not enabled or not active_rows:
        eps_out["eps"] = eps_out["eps_raw"]
        return price_out, eps_out, events, 0, False

    def _calc_cumulative_divisor(dates: pd.Series) -> np.ndarray:
        d_arr = pd.to_datetime(dates).to_numpy()
        divisors = np.ones(len(d_arr), dtype=float)
        for ev in active_rows:
            ev_dt = np.datetime64(pd.Timestamp(ev.date))
            mask = d_arr < ev_dt
            if np.isfinite(ev.factor) and ev.factor > 0:
                divisors[mask] *= float(ev.factor)
        return divisors

    price_div = _calc_cumulative_divisor(price_out["date"])
    for col in ("Open", "High", "Low", "Close"):
        if col in price_out.columns:
            price_out[col] = price_out[col] / price_div
    if "Volume" in price_out.columns:
        # 股數放大 N 倍，還原後的成交張數同步乘以 N
        price_out["Volume"] = price_out["Volume"] * price_div

    eps_div = _calc_cumulative_divisor(eps_out["date"])
    eps_out["eps"] = eps_out["eps_raw"] / eps_div

    eps_adjusted = (
        bool(((eps_out["eps"] - eps_out["eps_raw"]).abs() > 1e-9).any())
        if not eps_out.empty
        else False
    )

    return price_out, eps_out, events, applied_count, eps_adjusted


def _growth_note(curr, prev, prefix: str) -> str:
    """針對負數基期、虧轉盈、盈轉虧與零基期產生簡短說明。"""
    if pd.isna(curr) or pd.isna(prev):
        return ""
    if prev < 0 and curr > 0:
        return f"{prefix}虧轉盈"
    if prev > 0 and curr < 0:
        return f"{prefix}盈轉虧"
    if prev < 0 and curr < 0:
        if curr > prev:
            return f"{prefix}虧損縮小"
        if curr < prev:
            return f"{prefix}虧損擴大"
        return f"{prefix}連虧持平"
    if prev == 0:
        if curr > 0:
            return f"{prefix}轉正"
        if curr < 0:
            return f"{prefix}轉負"
    return ""


def add_ttm_with_contiguous_quarters(df_eps: pd.DataFrame) -> pd.DataFrame:
    """只對連續四季資料計算 TTM，並計算單季 EPS 的季增（QoQ）與年增（YoY）。"""
    result = df_eps.copy()
    result["eps_ttm"] = np.nan
    result["eps_qoq_pct"] = np.nan
    result["eps_yoy_pct"] = np.nan
    result["eps_note"] = ""

    if result.empty:
        return result

    result = result.sort_values("period").reset_index(drop=True)
    period_ordinals = result["period"].map(lambda period: period.ordinal)
    eps_values = pd.to_numeric(result["eps"], errors="coerce")

    rolling_sum = eps_values.rolling(window=4, min_periods=4).sum()
    contiguous_ttm = period_ordinals.diff(3).eq(3)
    result["eps_ttm"] = rolling_sum.where(contiguous_ttm)

    # 季增（相較前一連續季度）；基期為正值時才計算百分比，負基期改以備註說明避免誤導
    prev_q_eps = eps_values.shift(1)
    contiguous_qoq = period_ordinals.diff(1).eq(1)
    safe_prev_q = prev_q_eps.where(prev_q_eps > 0)
    result["eps_qoq_pct"] = np.where(
        contiguous_qoq & safe_prev_q.notna() & eps_values.notna(),
        ((eps_values - safe_prev_q) / safe_prev_q) * 100.0,
        np.nan,
    )

    # 年增（相較去年同季）
    prev_y_eps = eps_values.shift(4)
    contiguous_yoy = period_ordinals.diff(4).eq(4)
    safe_prev_y = prev_y_eps.where(prev_y_eps > 0)
    result["eps_yoy_pct"] = np.where(
        contiguous_yoy & safe_prev_y.notna() & eps_values.notna(),
        ((eps_values - safe_prev_y) / safe_prev_y) * 100.0,
        np.nan,
    )

    notes: list[str] = []
    for i in range(len(result)):
        parts = []
        if bool(contiguous_qoq.iloc[i]):
            n_q = _growth_note(eps_values.iloc[i], prev_q_eps.iloc[i], "季")
            if n_q:
                parts.append(n_q)
        if bool(contiguous_yoy.iloc[i]):
            n_y = _growth_note(eps_values.iloc[i], prev_y_eps.iloc[i], "年")
            if n_y:
                parts.append(n_y)
        notes.append("／".join(parts))
    result["eps_note"] = notes

    return result


def apply_smooth_eps(
    df_daily: pd.DataFrame,
    df_eps_ttm: pd.DataFrame,
) -> pd.DataFrame:
    """依連續季度區塊在時間軸上做線性內插，避免跨缺季內插與未來財報提前拉高。"""
    result = df_daily.sort_values("date").copy()
    result["eps_ttm_plot"] = np.nan

    if result.empty or df_eps_ttm.empty:
        return result

    max_price_date = result["date"].max()
    eps_work = (
        df_eps_ttm.sort_values("available_date")
        .drop_duplicates("available_date", keep="last")
        .copy()
    )
    eps_work["available_date"] = pd.to_datetime(eps_work["available_date"])
    # 排除晚於最新股價日的財報代理日，確保最新一點與保守 TTM 一致
    eps_work = (
        eps_work.loc[eps_work["available_date"] <= max_price_date]
        .sort_values("available_date")
        .reset_index(drop=True)
    )

    if eps_work.empty:
        result["eps_ttm_plot"] = result["eps_ttm"]
        return result

    ordinals = eps_work["period"].map(lambda p: p.ordinal)
    eps_work["seg_id"] = ordinals.diff().ne(1).cumsum()

    interp_series = pd.Series(np.nan, index=result.index, dtype=float)
    unique_segs = eps_work["seg_id"].unique()

    for idx, seg in enumerate(unique_segs):
        seg_df = eps_work.loc[eps_work["seg_id"] == seg]
        seg_start = seg_df["available_date"].min()
        if idx + 1 < len(unique_segs):
            next_seg_start = eps_work.loc[
                eps_work["seg_id"] == unique_segs[idx + 1], "available_date"
            ].min()
            mask = (result["date"] >= seg_start) & (result["date"] < next_seg_start)
        else:
            mask = result["date"] >= seg_start

        if not mask.any():
            continue

        seg_dates = pd.Index(result.loc[mask, "date"])
        seg_eps = seg_df.set_index("available_date")["eps_ttm"].sort_index()
        all_dates = seg_dates.union(seg_eps.index)
        seg_interp = (
            seg_eps.reindex(all_dates)
            .sort_index()
            .interpolate(method="time")
            .ffill()
            .reindex(seg_dates)
        )
        interp_series.loc[mask] = seg_interp.to_numpy()

    result["eps_ttm_plot"] = np.where(
        result["eps_ttm"].notna(), interp_series.to_numpy(), np.nan
    )
    return result


def resample_plot_data(df: pd.DataFrame, freq_label: str) -> pd.DataFrame:
    """
    依據選擇的週期（日 / 周 / 月）聚合 K 棒與成交量，並計算漲跌與漲跌幅。
    """
    work = df.sort_values("date").copy()

    if freq_label == "日":
        out = work.reset_index(drop=True)
    else:
        period_rule = "W-FRI" if freq_label == "周" else "M"
        periods = work["date"].dt.to_period(period_rule)
        out = (
            work.groupby(periods, as_index=False)
            .agg(
                date=("date", "last"),
                Open=("Open", "first"),
                High=("High", "max"),
                Low=("Low", "min"),
                Close=("Close", "last"),
                Volume=("Volume", "sum"),
                # "last" 會略過 NaN 而沿用舊值，這裡固定取期末那一筆
                base_display=("base_display", lambda s: s.iloc[-1]),
            )
            .reset_index(drop=True)
        )
        out["ratio_display"] = np.where(
            (out["base_display"] > 0) & (out["Close"] > 0),
            out["Close"] / out["base_display"],
            np.nan,
        )

    out["prev_close"] = out["Close"].shift(1)
    out["chg"] = out["Close"] - out["prev_close"]
    out["chg_pct"] = np.where(
        out["prev_close"].notna() & (out["prev_close"] != 0),
        (out["chg"] / out["prev_close"]) * 100.0,
        np.nan,
    )
    return out


def find_loss_intervals(
    plot_df: pd.DataFrame, freq_label: str
) -> list[tuple[str, str]]:
    """找出顯示用基準值（TTM EPS 或 BPS）<= 0的連續區間，並以相鄰K棒中點計算左右邊界避免單根消失。"""
    is_loss = plot_df["base_display"].notna() & (plot_df["base_display"] <= 0)
    if not is_loss.any():
        return []

    dates = pd.to_datetime(plot_df["date"]).reset_index(drop=True)
    flags = is_loss.reset_index(drop=True).to_numpy()
    half_pad = {
        "日": pd.Timedelta(hours=12),
        "周": pd.Timedelta(days=3, hours=12),
        "月": pd.Timedelta(days=15),
    }.get(freq_label, pd.Timedelta(hours=12))

    n = len(flags)
    intervals: list[tuple[str, str]] = []
    start_idx = None

    for i, flag in enumerate(flags):
        if flag and start_idx is None:
            start_idx = i
        elif not flag and start_idx is not None:
            end_idx = i - 1
            x0 = (
                dates.iloc[start_idx] - (dates.iloc[start_idx] - dates.iloc[start_idx - 1]) / 2
                if start_idx > 0
                else dates.iloc[start_idx] - half_pad
            )
            x1 = dates.iloc[end_idx] + (dates.iloc[end_idx + 1] - dates.iloc[end_idx]) / 2
            intervals.append(
                (x0.strftime("%Y-%m-%d %H:%M:%S"), x1.strftime("%Y-%m-%d %H:%M:%S"))
            )
            start_idx = None

    if start_idx is not None:
        end_idx = n - 1
        x0 = (
            dates.iloc[start_idx] - (dates.iloc[start_idx] - dates.iloc[start_idx - 1]) / 2
            if start_idx > 0
            else dates.iloc[start_idx] - half_pad
        )
        x1 = dates.iloc[end_idx] + half_pad
        intervals.append(
            (x0.strftime("%Y-%m-%d %H:%M:%S"), x1.strftime("%Y-%m-%d %H:%M:%S"))
        )

    return intervals


def _build_event_error(
    label: str,
    fn,
    exc: Exception,
    df_cols: list[str] | None = None,
    kwargs: dict | None = None,
    sig_text: str | None = None,
) -> dict:
    """組合股本變動事件抓取錯誤的結構化診斷資訊（供畫面折疊展開）。"""
    try:
        fm_ver = pkg_version("FinMind")
    except Exception:
        fm_ver = "unknown"

    if sig_text is None:
        try:
            sig_text = str(inspect.signature(fn)) if fn is not None else "unknown"
        except Exception:
            sig_text = "unknown"

    tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))

    return {
        "label": label,
        "type": type(exc).__name__,
        "message": str(exc),
        "finmind_version": fm_ver,
        "signature": sig_text,
        "kwargs": kwargs if kwargs is not None else {},
        "columns": df_cols,
        "traceback": tb_text,
    }


# --------------------------- 台股資料抓取 ---------------------------

def _make_api() -> DataLoader:
    """建立 FinMind 連線；secrets 有設定 FINMIND_TOKEN 時自動登入以提高額度。"""
    api = DataLoader()
    try:
        token = st.secrets.get("FINMIND_TOKEN", "")
    except Exception:  # 沒有 secrets.toml
        token = ""
    if token:
        api.login_by_token(api_token=token)
    return api


@st.cache_data(ttl=86400, show_spinner=False)
def _fetch_tw_stock_list_raw() -> pd.DataFrame:
    """取得台股清單（僅保留一般 4 碼普通股，排除權證、ETF、債券、期貨、特別股等）。"""
    api = _make_api()
    df_info = api.taiwan_stock_info()
    if df_info is None or df_info.empty:
        raise ValueError("台股清單為空")
    df_info = df_info.copy()
    df_info["stock_id"] = df_info["stock_id"].astype(str).str.strip()
    df_info["stock_name"] = df_info["stock_name"].astype(str).str.strip()

    mask = df_info["stock_id"].str.match(r"^\d{4}$")
    mask &= ~df_info["stock_id"].str.startswith("00")

    if "industry_category" in df_info.columns:
        cat = df_info["industry_category"].astype(str)
        mask &= ~cat.str.contains(
            "ETF|ETN|指數|受益證券|存託憑證|大盤|權證|債券",
            case=False,
            na=False,
        )

    # 移除「特$」，避免誤殺如「4108 懷特」等普通股
    mask &= ~df_info["stock_name"].str.contains(
        r"ETF|ETN|債|期貨|反1|正2|甲特|乙特|購\d+|售\d+|展\d+",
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
    try:
        return _fetch_tw_stock_list_raw()
    except Exception:
        return pd.DataFrame(columns=["stock_id", "stock_name"])


def resolve_stock_query(keyword: str, df_info: pd.DataFrame) -> tuple[str, str]:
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


def fetch_split_events_safe(
    api: DataLoader,
    stock_id: str,
    start_date: str,
) -> tuple[pd.DataFrame, dict | None]:
    """安全抓取股票分割事件；回傳 (split_df, error_info)，error_info 為 None 代表成功。"""
    empty_df = pd.DataFrame(columns=["date", "factor"])
    fn = getattr(api, "taiwan_stock_split_price", None)
    sig_text = "unknown"
    kwargs: dict = {}
    split_cols: list[str] | None = None

    try:
        if fn is None:
            raise AttributeError("DataLoader 找不到 taiwan_stock_split_price 方法")

        sig = inspect.signature(fn)
        sig_text = str(sig)
        params = sig.parameters
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        accepted_kw = {
            name
            for name, p in params.items()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        }

        passed_stock_arg = False
        if "stock_id" in accepted_kw:
            kwargs["stock_id"] = str(stock_id)
            passed_stock_arg = True
        elif "data_id" in accepted_kw:
            kwargs["data_id"] = str(stock_id)
            passed_stock_arg = True
        elif has_var_kw:
            kwargs["stock_id"] = str(stock_id)
            passed_stock_arg = True

        if "start_date" in accepted_kw or has_var_kw:
            kwargs["start_date"] = str(start_date)

        if (
            "end_date" in accepted_kw
            and params["end_date"].default is inspect.Parameter.empty
        ):
            kwargs["end_date"] = date.today().strftime("%Y-%m-%d")

        df_split = fn(**kwargs)
        split_cols = (
            [str(c) for c in df_split.columns]
            if isinstance(df_split, pd.DataFrame)
            else [f"非DataFrame({type(df_split).__name__})"]
        )

        if not isinstance(df_split, pd.DataFrame):
            raise TypeError(
                f"taiwan_stock_split_price 回傳非 DataFrame：{type(df_split).__name__}"
            )
        if df_split.empty:
            return empty_df, None

        df_split = df_split.loc[:, ~df_split.columns.duplicated()].copy()

        # 若 API 簽名不接受 stock_id/data_id 而回傳全市場資料，需自行過濾目標股票
        if not passed_stock_arg:
            target_id = str(stock_id).strip()
            if "stock_id" in df_split.columns:
                df_split = df_split.loc[
                    df_split["stock_id"].astype(str).str.strip() == target_id
                ].copy()
            elif "data_id" in df_split.columns:
                df_split = df_split.loc[
                    df_split["data_id"].astype(str).str.strip() == target_id
                ].copy()
            else:
                raise ValueError(
                    f"回傳資料未含 stock_id/data_id 欄位，無法識別目標股票（實際欄位：{split_cols}）"
                )
            if df_split.empty:
                return empty_df, None

        required_cols = {"date", "before_price", "after_price"}
        if not required_cols.issubset(df_split.columns):
            missing = sorted(required_cols - set(df_split.columns))
            raise ValueError(f"缺少必要欄位：{missing}（實際欄位：{split_cols}）")

        dates = pd.to_datetime(df_split["date"], errors="coerce")
        before = pd.to_numeric(df_split["before_price"], errors="coerce").astype(float)
        after = pd.to_numeric(df_split["after_price"], errors="coerce").astype(float)

        valid = dates.notna() & np.isfinite(before) & np.isfinite(after) & (after > 0)
        if not valid.any():
            return empty_df, None

        out = pd.DataFrame(
            {
                "date": dates.loc[valid],
                "factor": (before.loc[valid] / after.loc[valid]).astype(float),
            }
        )
        return out.sort_values("date").reset_index(drop=True), None

    except Exception as exc:
        return empty_df, _build_event_error(
            "股票分割事件",
            fn,
            exc,
            df_cols=split_cols,
            kwargs=kwargs,
            sig_text=sig_text,
        )


def fetch_share_adjustment_events(
    api: DataLoader,
    stock_id: str,
    start_date: str,
) -> tuple[pd.DataFrame, list[dict]]:
    """安全抓取配股、股票分割、減資等事件，並回傳結構化診斷資訊。"""
    records = []
    warnings: list[dict] = []

    div_fn = getattr(api, "taiwan_stock_dividend", None)
    div_cols: list[str] | None = None
    div_kwargs = {"stock_id": stock_id, "start_date": start_date}
    try:
        df_div = div_fn(**div_kwargs)
        div_cols = (
            [str(c) for c in df_div.columns]
            if isinstance(df_div, pd.DataFrame)
            else [f"非DataFrame({type(df_div).__name__})"]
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
                    # 依台股常見 10 元面額計算股數放大倍率
                    factor = 1.0 + (stock_div / 10.0)
                    records.append(
                        {
                            "date": ex_dt,
                            "type": f"配股 {stock_div:.2f} 元（按10元面額估算）",
                            "factor": factor,
                            "apply_auto": True,
                        }
                    )
    except Exception as exc:
        warnings.append(
            _build_event_error("配股事件", div_fn, exc, df_cols=div_cols, kwargs=div_kwargs)
        )

    split_df, split_err = fetch_split_events_safe(api, stock_id, start_date)
    if split_err:
        warnings.append(split_err)
    elif not split_df.empty:
        for row in split_df.itertuples(index=False):
            factor = float(row.factor)
            if np.isfinite(factor) and abs(factor - 1.0) > 0.01:
                records.append(
                    {
                        "date": row.date,
                        "type": f"股票分割/面額變更 ({factor:.2f}x)",
                        "factor": factor,
                        "apply_auto": True,
                    }
                )

    if hasattr(api, "taiwan_stock_capital_reduction_reference_price"):
        red_fn = api.taiwan_stock_capital_reduction_reference_price
        red_cols: list[str] | None = None
        red_kwargs = {"stock_id": stock_id, "start_date": start_date}
        try:
            df_red = red_fn(**red_kwargs)
            red_cols = (
                [str(c) for c in df_red.columns]
                if isinstance(df_red, pd.DataFrame)
                else [f"非DataFrame({type(df_red).__name__})"]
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
                    reason = str(
                        getattr(row, "Reason", getattr(row, "reason", "")) or ""
                    )
                    is_cash_reduction = ("現金" in reason) or ("退還" in reason)
                    if (
                        pd.notna(dt)
                        and np.isfinite(b_px)
                        and np.isfinite(a_px)
                        and a_px > 0
                    ):
                        factor = float(b_px / a_px)
                        if abs(factor - 1.0) > 0.01:
                            if is_cash_reduction:
                                records.append(
                                    {
                                        "date": dt,
                                        "type": f"現金減資參考價變動 ({factor:.2f}x，含退現影響)",
                                        "factor": factor,
                                        "apply_auto": False,
                                    }
                                )
                            else:
                                records.append(
                                    {
                                        "date": dt,
                                        "type": f"減資調整 ({factor:.2f}x)",
                                        "factor": factor,
                                        "apply_auto": True,
                                    }
                                )
        except Exception as exc:
            warnings.append(
                _build_event_error("減資事件", red_fn, exc, df_cols=red_cols, kwargs=red_kwargs)
            )

    if not records:
        return pd.DataFrame(columns=["date", "type", "factor", "apply_auto"]), warnings

    df_ev = (
        pd.DataFrame(records)
        .sort_values("date")
        .drop_duplicates(subset=["date", "type"], keep="last")
        .reset_index(drop=True)
    )
    return df_ev, warnings


@st.cache_data(ttl=3600, max_entries=50, show_spinner=False)
def _fetch_tw_stock_raw_full(stock_id: str, cache_day: str):
    """快取全部歷史股價、財報與股本變動。"""
    api = _make_api()

    today = date.fromisoformat(cache_day)
    price_start = financial_start = HISTORY_START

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

    df_price = df_price.copy()
    df_price["date"] = pd.to_datetime(df_price["date"], errors="coerce")
    df_price["Close"] = _to_numeric(df_price["close"])
    df_price["Open"] = (
        _to_numeric(df_price["open"]) if "open" in df_price.columns else df_price["Close"]
    )
    df_price["High"] = (
        _to_numeric(df_price["max"]) if "max" in df_price.columns else df_price["Close"]
    )
    df_price["Low"] = (
        _to_numeric(df_price["min"]) if "min" in df_price.columns else df_price["Close"]
    )
    # FinMind 的 Trading_Volume 單位為「股」，除以 1000 換算為台股習慣的「張」
    df_price["Volume"] = (
        _to_numeric(df_price["Trading_Volume"]).fillna(0) / 1000.0
        if "Trading_Volume" in df_price.columns
        else 0.0
    )

    df_price = df_price[["date", "Open", "High", "Low", "Close", "Volume"]].copy()
    price_cols = ["Open", "High", "Low", "Close"]
    df_price[price_cols] = df_price[price_cols].where(df_price[price_cols] > 0)
    df_price["Open"] = df_price["Open"].fillna(df_price["Close"])
    df_price["High"] = df_price["High"].fillna(df_price["Close"])
    df_price["Low"] = df_price["Low"].fillna(df_price["Close"])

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

    df_events, event_warnings = fetch_share_adjustment_events(
        api, stock_id, financial_start
    )

    return df_price, df_eps, df_events, event_warnings


def _today_tw() -> date:
    """以台灣時間為準（雲端主機多為 UTC，清晨會差一天）。"""
    return pd.Timestamp.now(tz="Asia/Taipei").date()


@st.cache_data(ttl=3600, max_entries=50, show_spinner=False)
def _fetch_tw_pbr(stock_id: str, cache_day: str) -> pd.DataFrame:
    """交易所公布的每日股價淨值比。失敗時丟出例外，避免把錯誤結果快取起來。"""
    df = _make_api().taiwan_stock_per_pbr(stock_id=stock_id, start_date=HISTORY_START)
    if df is None or df.empty or not {"date", "PBR"}.issubset(df.columns):
        raise ValueError(f"找不到台股 {stock_id} 的股價淨值比資料（可能是 FinMind 額度用完）。")
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df["date"], errors="coerce"),
            "PBR": _to_numeric(df["PBR"]),
        }
    )
    out = out.loc[out["date"].notna() & (out["PBR"] > 0)]
    if out.empty:
        raise ValueError(f"台股 {stock_id} 無有效的股價淨值比資料。")
    return out.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def fetch_tw_stock(stock_id: str):
    try:
        df_price, df_eps, df_events, event_warnings = _fetch_tw_stock_raw_full(
            stock_id, _today_tw().isoformat()
        )
        return df_price, df_eps, df_events, event_warnings, None
    except ValueError as exc:
        return None, None, pd.DataFrame(), [], str(exc)
    except Exception as exc:
        return (
            None,
            None,
            pd.DataFrame(),
            [],
            f"FinMind 資料抓取失敗：{type(exc).__name__}: {exc}",
        )


# --------------------------- 股票查詢（副標題下方） ---------------------------

df_stock_list = fetch_tw_stock_list()

if not df_stock_list.empty:
    stock_options = (
        df_stock_list["stock_id"].str.strip()
        + " "
        + df_stock_list["stock_name"].str.strip()
    ).tolist()
    default_idx = next(
        (i for i, opt in enumerate(stock_options) if opt.startswith("2330 ")),
        0,
    )
    selected_stock = st.selectbox(
        "台股搜尋",
        options=stock_options,
        index=default_idx,
        placeholder="輸入代號或中文關鍵字（如：南、2330）",
        help="點選輸入框後直接打字即可篩選，選好股票會自動更新。",
    )
else:
    selected_stock = st.text_input(
        "台股搜尋",
        value="2330",
        help="台股清單暫時無法載入，請直接輸入股票代號或稍後再試。",
    )

# 點選搜尋欄時清空原有文字，直接輸入新代號；沒選新股票就離開則自動帶回原本的股票
st.html(
    """
    <script>
    (function () {
      if (window.__stockSearchClear) return;
      window.__stockSearchClear = true;
      const isBox = function (el) { return el && el.matches && el.matches('input[aria-label="台股搜尋"]'); };
      // 只清除「完整的已選股票」（代號＋空格＋名稱），打到一半的字一律保留
      const clear = function (el) {
        if (el.readOnly || !/^\\d{4} /.test(el.value)) return;
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(el, "");
        el.dispatchEvent(new Event("input", { bubbles: true }));
      };
      // 剛取得焦點時清空（延後一拍，等元件自己的焦點處理完成）
      document.addEventListener("focusin", function (e) {
        // isTrusted=false 是元件內部模擬的焦點事件（例如剛選完股票），不可清空
        if (e.isTrusted && isBox(e.target)) setTimeout(function () { clear(e.target); }, 0);
      });
      // 游標仍在欄位內又點一次時也清空
      document.addEventListener("click", function (e) {
        if (isBox(e.target)) clear(e.target);
      });
    })();
    </script>
    """,
    unsafe_allow_javascript=True,
)

metric_kind = st.radio("顯示指標", ["PE", "PB"], index=0, horizontal=True)
is_pe = metric_kind == "PE"
base_name = "近四季 EPS" if is_pe else "每股淨值"

selected = (selected_stock or "").strip()
if not selected:
    st.info("請輸入股票代號或中文關鍵字。")
    st.stop()

if " " in selected:
    symbol, stock_name = selected.split(" ", 1)
else:
    symbol, stock_name = resolve_stock_query(selected, df_stock_list)

if not symbol:
    st.error(f"找不到符合「{selected}」的台股。")
    st.stop()

display_title = f"{symbol} {stock_name}".strip()

with st.spinner(f"正在抓取 {display_title} 的股價、財報與股本變動資料..."):
    df_price_raw, df_eps_raw, df_events_raw, event_warnings, err = fetch_tw_stock(symbol)
    df_pbr, pbr_error = None, None
    if not is_pe and not err:
        try:
            df_pbr = _fetch_tw_pbr(symbol, _today_tw().isoformat())
        except Exception as exc:
            pbr_error = f"股價淨值比抓取失敗：{exc}"

if err:
    st.error(err)
    st.stop()

if pbr_error:
    st.error(pbr_error)
    st.stop()

if event_warnings:
    for err_info in event_warnings:
        if isinstance(err_info, dict):
            label = err_info.get("label", "股本變動事件")
            st.warning(
                f"{label}抓取失敗（{err_info['type']}：{err_info['message']}）"
            )
            with st.expander(f"查看{label} API 除錯資訊", expanded=False):
                cols_text = (
                    ", ".join(err_info["columns"])
                    if isinstance(err_info.get("columns"), list)
                    else str(err_info.get("columns", "unknown"))
                )
                st.text(
                    f"FinMind: {err_info.get('finmind_version', 'unknown')}\n"
                    f"Signature: {err_info.get('signature', 'unknown')}\n"
                    f"Kwargs: {err_info.get('kwargs', {})}\n"
                    f"Columns: {cols_text}\n\n"
                    f"{err_info.get('traceback', '')}"
                )
        else:
            st.warning(str(err_info))

if df_eps_raw is None or df_eps_raw.empty:
    st.error("沒有可用的 EPS 資料。")
    st.stop()

# --------------------------- 畫面區塊順序（上：指標與河流圖 / 下：控制列） ---------------------------

top_section = st.container()
ctrl_section = st.container()

# --------------------------- 圖表顯示控制列（顯示於河流圖下方） ---------------------------

ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4, ctrl_col5 = ctrl_section.columns(
    [1.0, 1.2, 1.3, 1.3, 1.9]
)

with ctrl_col1:
    freq_label = st.radio(
        "圖表顯示週期",
        ["日", "周", "月"],
        index=0,
        horizontal=True,
    )

with ctrl_col2:
    if is_pe:
        smooth_mode = st.radio(
            "河流線條樣式",
            ["平滑曲線", "階梯狀"],
            index=0,
            horizontal=True,
            help="平滑曲線在相鄰兩季公布日之間做線性內插（歷史區段會參考下一季數值）；階梯狀忠實呈現季報公布跳動。",
        )
    else:
        smooth_mode = "階梯狀"

with ctrl_col3:
    adj_mode = st.radio(
        "配股/分割還原",
        ["開啟還原", "原始數據"],
        index=0,
        horizontal=True,
        help="開啟後會依配股、分割、非現金減資比例同步追溯還原歷史股價與 EPS。",
    )

with ctrl_col4:
    multiple_mode = st.radio(
        "河流倍數模式",
        ["自訂倍數", "依歷史分位數"],
        index=1,
        horizontal=True,
    )

enable_adj = adj_mode == "開啟還原"
df_price, df_eps, df_events_status, applied_ev_count, eps_adjusted = (
    apply_share_adjustment(
        df_price_raw,
        df_eps_raw,
        df_events_raw,
        enabled=enable_adj,
    )
)

has_cash_reduction_skip = (
    not df_events_status.empty
    and df_events_status["status"].eq("未自動套用（含現金退還）").any()
)
if enable_adj and has_cash_reduction_skip:
    st.warning("偵測到含現金退還之減資事件；為避免退現金額扭曲 EPS 與成交量，程式已跳過該筆自動還原，請留意歷史銜接處。")

# --------------------------- TTM 與 PE 計算 ---------------------------

# df_eps_all 保留所有季度（含前 3 季與缺季後單季）供下方明細表顯示
df_eps_all = add_ttm_with_contiguous_quarters(df_eps)
df_eps_ttm = df_eps_all.dropna(subset=["eps_ttm"]).copy()

df = df_price.sort_values("date").astype({"date": "datetime64[ns]"})

if is_pe:
    if df_eps_ttm.empty:
        st.error("目前沒有連續四季的有效 EPS，無法計算 TTM 本益比。")
        st.stop()

    df = pd.merge_asof(
        df,
        df_eps_ttm[["available_date", "eps_ttm"]]
        .astype({"available_date": "datetime64[ns]"})
        .sort_values("available_date"),
        left_on="date",
        right_on="available_date",
        direction="backward",
        tolerance=pd.Timedelta(days=150),
    )
    if df["eps_ttm"].isna().all():
        st.error("股價與已可取得的財報資料無法對齊，請稍後再試。")
        st.stop()

    # 指標卡、分位數、河流線條、虧損灰底與提示框統一使用 base_display / ratio_display
    if smooth_mode == "平滑曲線":
        df = apply_smooth_eps(df, df_eps_ttm)
        df["base_display"] = df["eps_ttm_plot"]
    else:
        df["base_display"] = df["eps_ttm"]
else:
    # 每股淨值由「收盤價 ÷ 官方股淨比」反推；用還原後股價，淨值即同步還原
    df = df.merge(
        df_pbr.astype({"date": "datetime64[ns]"}), on="date", how="left"
    )
    df["base_display"] = (df["Close"] / df["PBR"]).ffill(limit=5)
    if df["base_display"].isna().all():
        st.error("股價與股淨比資料無法對齊，請稍後再試。")
        st.stop()

df["ratio_display"] = np.where(
    (df["base_display"] > 0) & (df["Close"] > 0),
    df["Close"] / df["base_display"],
    np.nan,
)

# 本益比超過 120 倍視為極端值，不納入分位數統計；股淨比不設上限
stats_start = pd.Timestamp(_today_tw() - relativedelta(years=WINDOW_YEARS))
valid_mask = (df["ratio_display"] > 0) & (df["date"] >= stats_start)
if is_pe:
    valid_mask &= df["ratio_display"] < 120
valid_ratio = df.loc[valid_mask, "ratio_display"]
has_valid = not valid_ratio.empty

latest = df.iloc[-1]
curr_price = float(latest["Close"]) if pd.notna(latest["Close"]) else np.nan
curr_base = float(latest["base_display"]) if pd.notna(latest["base_display"]) else np.nan
curr_ratio = float(latest["ratio_display"]) if pd.notna(latest["ratio_display"]) else np.nan
median_ratio = float(np.median(valid_ratio)) if has_valid else np.nan

default_multiples = (
    [10.0, 14.0, 18.0, 22.0, 26.0, 30.0] if is_pe else [1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
)
default_text = ", ".join(f"{m:g}" for m in default_multiples)

with ctrl_col5:
    if multiple_mode == "自訂倍數":
        custom_input = st.text_input(
            "自訂河流倍數（逗號分隔）",
            value=default_text,
            key=f"custom_{metric_kind}",
            help="支援半形與全形逗號，自動由小到大排序繪製。",
        )
        try:
            normalized_input = custom_input.replace("，", ",").replace("、", ",")
            parsed_values = []
            for item in normalized_input.split(","):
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
            st.error(f"格式錯誤，請輸入逗號分隔的正數（例如：{default_text}）。")
            multiples = np.array(default_multiples, dtype=float)
    else:
        band_count = st.radio(
            "分位數層數",
            [5, 6],
            index=0,
            horizontal=True,
        )
        if has_valid:
            percentiles = (
                [10, 30, 50, 70, 90]
                if band_count == 5
                else [10, 26, 42, 58, 74, 90]
            )
            multiples = np.unique(np.percentile(valid_ratio.to_numpy(), percentiles))
            st.caption(
                f"目前倍數：{', '.join(f'{m:.1f}x' for m in multiples)}"
            )
        else:
            multiples = np.array([], dtype=float)
            st.caption("目前期間沒有可統計的正倍數，僅顯示 K 棒與成交量。")

with top_section:
    if not has_valid:
        st.info(f"ℹ️ 近 {WINDOW_YEARS} 年內無有效的 {metric_kind} 資料，下方仍顯示 K 線與成交量。")

# --------------------------- 指標卡片 ---------------------------

price_label = f"{curr_price:,.2f} 元" if np.isfinite(curr_price) else "資料不足"
base_label = f"{curr_base:,.2f} 元" if np.isfinite(curr_base) else "資料不足"
ratio_digits = 1 if is_pe else 2

if not np.isfinite(curr_base):
    ratio_label = "資料不足"
elif curr_base < 0:
    ratio_label = "虧損" if is_pe else "淨值為負"
elif curr_base == 0:
    ratio_label = "EPS = 0" if is_pe else "淨值 = 0"
elif np.isfinite(curr_ratio):
    ratio_label = f"{curr_ratio:.{ratio_digits}f}x"
else:
    ratio_label = "無法計算"

median_label = f"{median_ratio:.{ratio_digits}f}x" if np.isfinite(median_ratio) else "無正值"
ratio_title = "最新本益比 PE" if is_pe else "最新股淨比 PB"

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
    <div class="metric-value">{price_label}</div>
  </div>
  <div class="metric-card">
    <div class="metric-label">{base_name}</div>
    <div class="metric-value">{base_label}</div>
  </div>
  <div class="metric-card">
    <div class="metric-label">{ratio_title}</div>
    <div class="metric-value">{ratio_label}</div>
  </div>
  <div class="metric-card">
    <div class="metric-label">近{WINDOW_YEARS}年中位數 {metric_kind}</div>
    <div class="metric-value">{median_label}</div>
  </div>
</div>
"""

if not enable_adj:
    adj_note = "目前已關閉配股／分割還原（顯示原始數據）。"
elif applied_ev_count > 0:
    adj_note = f"已實際套用 {applied_ev_count} 筆配股／分割／減資還原事件（共偵測 {len(df_events_status)} 筆）。"
elif not df_events_status.empty:
    adj_note = f"偵測到 {len(df_events_status)} 筆事件，但皆未生效、早於檢視區間或含現金退還未套用。"
else:
    adj_note = "檢視期間內未偵測到須還原的配股／分割／減資事件。"

with top_section:
    st.markdown(metrics_html, unsafe_allow_html=True)
    st.caption(
        f"灰底區域代表近四季 EPS ≤ 0（虧損不畫河流）；{adj_note}" if is_pe else adj_note
    )

# --------------------------- 河流圖（K棒 + 成交量附圖） ---------------------------

plot_df = resample_plot_data(df, freq_label)

if plot_df.empty:
    st.warning("切換後的週期無可用資料，請改選其他週期。")
    st.stop()

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.10,  # 中間保留給 EMA 按鍵（維持與原版相近的絕對間距）
    row_heights=[0.78, 0.22],
)

# 標示虧損期間（顯示用 TTM EPS <= 0）：以淡灰底色區塊呈現，與河流斷開位置完全同步
loss_intervals = find_loss_intervals(plot_df, freq_label)
for loss_start, loss_end in loss_intervals:
    fig.add_vrect(
        x0=loss_start,
        x1=loss_end,
        fillcolor="rgba(160, 160, 160, 0.16)",
        layer="below",
        line_width=0,
        row=1,
        col=1,
    )

# 柔和的低飽和色帶（便宜→昂貴：藍綠 → 米黃 → 粉紅），透明度低才不會蓋過 K 棒
band_rgb = ["110, 180, 170", "140, 180, 215", "215, 200, 140", "220, 170, 130", "210, 135, 145"]
colors = [f"rgba({c}, 0.11)" for c in band_rgb]
band_line_colors = [f"rgba({c}, 0.38)" for c in band_rgb]

# 僅在基準值 > 0 時繪製河流，虧損區間自動斷開不顯示
positive_base = plot_df["base_display"] > 0

if len(multiples) >= 2 and positive_base.any():
    for i, multiple in enumerate(multiples):
        band_y = (plot_df["base_display"] * multiple).where(positive_base)
        fig.add_trace(
            go.Scatter(
                x=plot_df["date"],
                y=band_y,
                mode="lines",
                # 基準值已於時間軸線性內插，此處統一使用 linear 避免 spline 過衝
                line=dict(
                    width=0.8,
                    dash="dot",
                    shape="linear",
                    color=(
                        band_line_colors[(i - 1) % len(band_line_colors)]
                        if i > 0
                        else band_line_colors[0]
                    ),
                ),
                name=f"{multiple:g}x" if multiple_mode == "自訂倍數" else f"{multiple:.1f}x",
                fill="tonexty" if i > 0 else None,
                fillcolor=colors[(i - 1) % len(colors)] if i > 0 else None,
                connectgaps=False,
                hoverinfo="skip",
                meta="river",
            ),
            row=1,
            col=1,
        )

# 準備提示文字（漲跌與漲跌幅）
hover_texts = []
for row in plot_df.itertuples():
    if pd.notna(row.chg) and pd.notna(row.chg_pct):
        sign = "+" if row.chg > 0 else ""
        chg_str = f"{sign}{row.chg:.2f} ({sign}{row.chg_pct:.2f}%)"
    else:
        chg_str = "—"
    base_str = f"{row.base_display:.2f} 元" if pd.notna(row.base_display) else "—"
    if pd.notna(row.base_display) and row.base_display <= 0:
        ratio_str = "虧損(無PE)" if is_pe else "—"
    elif pd.notna(row.ratio_display):
        ratio_str = f"{row.ratio_display:.{ratio_digits}f}x"
    else:
        ratio_str = "—"
    hover_texts.append(
        f"開 {row.Open:.2f} / 高 {row.High:.2f}<br>"
        f"低 {row.Low:.2f} / 收 {row.Close:.2f}<br>"
        f"{freq_label}漲跌：{chg_str}<br>"
        f"{base_name}：{base_str} | {metric_kind}：{ratio_str}"
    )

# 主圖：台股 K 棒（紅漲綠跌）
fig.add_trace(
    go.Candlestick(
        x=plot_df["date"],
        open=plot_df["Open"],
        high=plot_df["High"],
        low=plot_df["Low"],
        close=plot_df["Close"],
        name=f"{freq_label}K線",
        increasing=dict(line=dict(color="#e74c3c", width=1), fillcolor="#e74c3c"),
        decreasing=dict(line=dict(color="#27ae60", width=1), fillcolor="#27ae60"),
        text=hover_texts,
        hoverinfo="x+text",
    ),
    row=1,
    col=1,
)

# 若有虧損區間，在圖例補上一筆說明
if loss_intervals:
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker=dict(size=10, color="rgba(160, 160, 160, 0.35)", symbol="square"),
            name="虧損期間",
            showlegend=True,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

# 附圖：成交量（張），依當根 K 棒紅漲綠跌上色
vol_colors = np.where(
    plot_df["Close"] >= plot_df["Open"],
    "rgba(231, 76, 60, 0.78)",
    "rgba(39, 174, 96, 0.78)",
)
fig.add_trace(
    go.Bar(
        x=plot_df["date"],
        y=plot_df["Volume"],
        name="成交量(張)",
        marker_color=vol_colors,
        # plotly_dark 範本預設替柱狀圖加 0.5px 近黑色外框；柱子很細時會整根被蓋掉
        marker_line_width=0,
        hovertemplate="成交量：%{y:,.0f} 張<extra></extra>",
        showlegend=False,
    ),
    row=2,
    col=1,
)

safe_display_title = html_escape(display_title)
with top_section:
    st.markdown(
        f"<div style='font-size: 1.15rem; font-weight: 600; margin: 0.4rem 0 0.2rem;'>"
        f"{safe_display_title} {metric_kind} 河流圖（{freq_label}K線）</div>",
        unsafe_allow_html=True,
    )

try:
    user_agent = st.context.headers.get("User-Agent", "")
except Exception:
    user_agent = ""
is_mobile = any(k in user_agent for k in ("Mobi", "Android", "iPhone", "iPod"))
chart_height = 610

fig.update_layout(
    title=None,
    height=chart_height,
    hovermode="x unified",
    dragmode=False,
    legend=dict(
        orientation="h",
        yanchor="top",
        y=-0.09 if is_mobile else -0.08,
        xanchor="center",
        x=0.5,
        font=dict(size=10 if is_mobile else 12),
        tracegroupgap=2,
        itemwidth=30,
    ),
    margin=dict(l=12, r=28, t=10, b=100 if is_mobile else 80),
    template="plotly_dark",
    paper_bgcolor="#0e1117",
    plot_bgcolor="#0e1117",
)

# automargin=False：避免日期標籤靠近邊緣時 Plotly 自動加寬左邊界，造成縮放時圖表左右跳動
fig.update_xaxes(
    rangeslider_visible=False,
    fixedrange=True,
    automargin=False,
    ticklabeloverflow="hide past domain",
)
fig.update_yaxes(
    fixedrange=True,
    automargin=False,
    side="right",
    ticklabelstandoff=2,
    tickfont=dict(size=9 if is_mobile else 10),
)
fig.update_yaxes(title_text="", row=1, col=1)
fig.update_yaxes(title_text="", row=2, col=1, nticks=3)

chart_config = {
    "displayModeBar": False,  # 隱藏右上角拍照等工具列
    "scrollZoom": False,
    "doubleClick": False,
    "responsive": True,
}

chart_html = fig.to_html(
    full_html=False,
    include_plotlyjs="cdn",
    config=chart_config,
    div_id="pe-river-chart",
)

# 手機長按與縮放 Y 軸自適應資料：
# [日期, 收盤價, EPS/BPS, 漲跌, 漲跌幅%, 成交量(張), 倍率, 最低價, 最高價, 河流下緣, 河流上緣]
band_min = float(multiples[0]) if len(multiples) >= 2 else np.nan
band_max = float(multiples[-1]) if len(multiples) >= 2 else np.nan
touch_data = json.dumps(
    [
        [
            d.strftime("%Y-%m-%d"),
            _safe_num(c, 2),
            _safe_num(e, 2),
            _safe_num(ch, 2),
            _safe_num(cp, 2),
            _safe_num(v, None),
            _safe_num(p, ratio_digits),
            _safe_num(lo, 2),
            _safe_num(hi, 2),
            _safe_num(e * band_min if e > 0 else np.nan, 2),
            _safe_num(e * band_max if e > 0 else np.nan, 2),
        ]
        for d, c, e, ch, cp, v, p, lo, hi in zip(
            plot_df["date"],
            plot_df["Close"],
            plot_df["base_display"],
            plot_df["chg"],
            plot_df["chg_pct"],
            plot_df["Volume"],
            plot_df["ratio_display"],
            plot_df["Low"],
            plot_df["High"],
        )
    ],
    allow_nan=False,
)

# EMA 一律以「日收盤價」計算（週／月圖取期末值），並用完整快取歷史暖機
full_adj = df_price
ema_index = pd.Index(full_adj["date"].astype("datetime64[ns]")).get_indexer(
    plot_df["date"].astype("datetime64[ns]")
)
ema_data = json.dumps(
    {
        "close": [_safe_num(c, 4) for c in full_adj["Close"]],
        "idx": ema_index.tolist(),
    },
    allow_nan=False,
)

page_template = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<style>
  html, body { margin:0; padding:0; overflow:hidden; background:#0e1117; width:100%;
    -webkit-user-select:none; user-select:none; -webkit-touch-callout:none; }
  #chart-wrap { position:relative; width:100%; }
  #pe-river-chart { position:relative; width:100% !important; }
  #load-error {
    display:none; padding:24px 16px; text-align:center;
    font:14px/1.6 sans-serif; color:#888;
  }
  #zoom-bar {
    position:absolute; left:50%; transform:translateX(-50%);
    z-index:30; display:flex; flex-direction:column; align-items:center; gap:2px;
    padding:2px 6px; border-radius:16px;
    background:rgba(255,255,255,0.88);
    border:1px solid rgba(120,120,120,0.28);
    backdrop-filter:blur(4px);
    box-shadow:0 1px 4px rgba(0,0,0,0.08);
  }
  #zoom-bar button {
    border:none; background:transparent; color:#222;
    font:600 12px/1 sans-serif; padding:5px 9px;
    border-radius:12px; cursor:pointer;
    -webkit-tap-highlight-color:transparent;
    white-space:nowrap;
  }
  #zoom-bar button:hover:not(:disabled) { background:rgba(0,0,0,0.08); }
  #zoom-bar button:active:not(:disabled) { background:rgba(0,0,0,0.16); }
  #zoom-bar button:disabled { opacity:0.35; cursor:not-allowed; }
  .bar-row { display:flex; gap:6px; }
  #chart-wrap.can-pan .nsewdrag { cursor:grab !important; }
  #ema-modal { display:none; position:absolute; inset:0; z-index:50;
    align-items:center; justify-content:center; background:rgba(0,0,0,.35); }
  #ema-box { width:240px; padding:14px 16px; border-radius:10px; background:#fff; color:#222;
    font:14px/1.4 sans-serif; box-shadow:0 8px 24px rgba(0,0,0,.25); }
  #ema-box label { display:flex; align-items:center; justify-content:space-between; margin-top:8px; }
  #ema-box input { width:90px; padding:4px 8px; font-size:16px; border:1px solid #999;
    border-radius:6px; background:#fff; color:#222; -webkit-user-select:text; user-select:text; }
  #ema-box input:disabled { background:#ddd; color:#777; }
  #ema-error { min-height:18px; margin-top:6px; color:#d33; font-size:12px; }
  .ema-actions { display:flex; justify-content:flex-end; gap:8px; }
  .ema-actions button { padding:6px 16px; border:1px solid #999; border-radius:6px;
    background:transparent; color:inherit; cursor:pointer; }
  body.dark-theme #ema-box { background:#24272e; color:#f0f2f6; }
  #touch-layer { display:none; position:absolute; z-index:20; touch-action:pan-y;
    -webkit-tap-highlight-color:transparent; }
  @media (pointer: coarse) { #touch-layer { display:block; } }
  #vline, #hline, #dot, #tip { display:none; position:absolute; pointer-events:none; }
  #vline { top:0; bottom:0; width:1px; background:#666; }
  #hline { left:0; right:0; height:0; border-top:1px dashed #666; }
  #dot { width:8px; height:8px; margin:-4px 0 0 -4px; border-radius:50%;
    background:#111; border:1px solid #fff; }
  #tip { top:4px; padding:6px 10px; border-radius:6px; background:rgba(255,255,255,.95);
    border:1px solid #bbb; color:#111; font:12px/1.5 sans-serif; white-space:nowrap;
    max-width:calc(100% - 8px); box-sizing:border-box; }
  .up { color:#e74c3c; font-weight:600; }
  .down { color:#27ae60; font-weight:600; }

  body.light-theme #zoom-bar { background:rgba(255,255,255,0.88); border-color:rgba(120,120,120,0.28); }
  body.light-theme #zoom-bar button { color:#222; }
  body.light-theme #zoom-bar button:hover:not(:disabled) { background:rgba(0,0,0,0.08); }
  body.light-theme #zoom-bar button:active:not(:disabled) { background:rgba(0,0,0,0.16); }
  body.light-theme #tip { background:rgba(255,255,255,0.95); border-color:#bbb; color:#111; }
  body.light-theme #vline { background:#666; }
  body.light-theme #hline { border-top-color:#666; }
  body.light-theme #dot { background:#111; border-color:#fff; }

  body.dark-theme #zoom-bar { background:rgba(36,39,46,0.90); border-color:rgba(255,255,255,0.22); }
  body.dark-theme #zoom-bar button { color:#f0f2f6; }
  body.dark-theme #zoom-bar button:hover:not(:disabled) { background:rgba(255,255,255,0.12); }
  body.dark-theme #zoom-bar button:active:not(:disabled) { background:rgba(255,255,255,0.22); }
  body.dark-theme #tip { background:rgba(36,39,46,0.95); border-color:#555; color:#f0f2f6; }
  body.dark-theme #vline { background:#aaa; }
  body.dark-theme #hline { border-top-color:#aaa; }
  body.dark-theme #dot { background:#f0f2f6; border-color:#111; }
</style>
</head>
<body class="dark-theme">
<div id="chart-wrap">
  __CHART__
  <div id="load-error">圖表元件（Plotly）載入逾時，請確認網路連線後重新整理頁面。</div>
  <div id="zoom-bar" style="display:none;">
    <div class="bar-row">
      <button id="btn-river" type="button">關閉河流</button>
      <button id="btn-ema" type="button">啟用EMA</button>
      <button id="btn-ema-edit" type="button" disabled>編輯</button>
    </div>
  </div>
  <div id="ema-modal">
    <div id="ema-box" role="dialog" aria-label="EMA 天數設定">
      <b>EMA 天數設定</b>
      <div id="ema-fields"></div>
      <div id="ema-error"></div>
      <div class="ema-actions">
        <button id="ema-cancel" type="button">取消</button>
        <button id="ema-ok" type="button">確定</button>
      </div>
    </div>
  </div>
</div>
<script>
(function () {
  const DATA = __DATA__;
  const FREQ = "__FREQ__";
  const WINDOW_YEARS = __YEARS__;
  const RATIO = "__RATIO__", BASE_NAME = "__BASE_NAME__", RATIO_DIGITS = __DIGITS__;
  const LONG_PRESS_MS = 250, TOLERANCE = 10;
  const MAX_INIT_ATTEMPTS = 120;
  let initAttempts = 0;
  let lastMobileState = __IS_MOBILE__;

  let lastBg = "", isDark = true;
  // 讀取 Streamlit 實際背景色；有變化才回傳 true
  function syncTheme() {
    try {
      const win = window.parent, doc = win.document;
      let bg = "";
      [doc.querySelector(".stApp"), doc.body].some(function (el) {
        if (!el) return false;
        const c = win.getComputedStyle(el).backgroundColor;
        if (c === "transparent" || c === "rgba(0, 0, 0, 0)") return false;
        bg = c;
        return true;
      });
      const m = bg.match(/\\d+/g);
      if (!m || m.length < 3 || bg === lastBg) return false;
      lastBg = bg;
      isDark = 0.299 * m[0] + 0.587 * m[1] + 0.114 * m[2] < 128;
      document.body.classList.toggle("dark-theme", isDark);
      document.body.classList.toggle("light-theme", !isDark);
      document.documentElement.style.background = document.body.style.background = bg;
      return true;
    } catch (e) { return false; }
  }

  function init() {
    const gd = document.getElementById("pe-river-chart");
    const zoomBar = document.getElementById("zoom-bar");
    const loadErr = document.getElementById("load-error");

    if (typeof Plotly === "undefined" || !gd || !gd._fullLayout || !gd._fullLayout.xaxis) {
      initAttempts++;
      if (initAttempts >= MAX_INIT_ATTEMPTS) {
        if (loadErr) loadErr.style.display = "block";
        return;
      }
      return setTimeout(init, 80);
    }

    const layer = document.createElement("div");
    layer.id = "touch-layer";
    layer.innerHTML = '<div id="vline"></div><div id="hline"></div><div id="dot"></div><div id="tip"></div>';
    gd.appendChild(layer);
    const [vline, hline, dot, tip] = layer.children;
    let timer = null, active = false, panning = false, x0 = 0, y0 = 0, lastX = 0, xs = null;

    const total = DATA.length;
    let startIdx = 0, endIdx = total - 1;
    const wrap = document.getElementById("chart-wrap");
    const visibleCount = function () { return endIdx - startIdx + 1; };
    const isFull = function () { return visibleCount() >= total; };
    // 最近 years 年的第一筆位置
    function startOfLast(years) {
      if (!total) return 0;
      const cut = new Date(Date.parse(DATA[total - 1][0]));
      cut.setUTCFullYear(cut.getUTCFullYear() - years);
      const cutStr = cut.toISOString().slice(0, 10);
      let i = 0;
      while (i < total - 1 && DATA[i][0] <= cutStr) i++;
      return i;
    }
    const maxCount = total - startOfLast(WINDOW_YEARS);   // 畫面最多容納的 K 棒數
    const defaultStart = Math.max(0, Math.min(startOfLast(1), total - 10));
    startIdx = defaultStart;
    const clampCount = function (n) {
      return Math.max(Math.min(10, total), Math.min(maxCount, Math.round(n)));
    };

    // ---- 只把畫面附近的資料交給 Plotly，長歷史也能順暢滑動 ----
    const KEYS = ["x", "y", "open", "high", "low", "close", "text"];
    const store = new Map();
    let bufLo = 0, bufHi = total;   // 目前載入區段 [bufLo, bufHi)
    gd._fullData.forEach(function (ft, i) {
      const t = gd.data[i], full = {};
      KEYS.forEach(function (k) { if (ft[k] && ft[k].length === total) full[k] = ft[k]; });
      if (t.marker && Array.isArray(t.marker.color) && t.marker.color.length === total) full.color = t.marker.color;
      if (full.x) store.set(t, full);
    });
    function sliceTrace(t, full) {
      KEYS.forEach(function (k) { if (full[k]) t[k] = full[k].slice(bufLo, bufHi); });
      if (full.color) t.marker.color = full.color.slice(bufLo, bufHi);
    }
    function rangeBreaks() {
      if (FREQ !== "日") return [];
      const have = new Set();
      let weekendTrading = false;
      for (let i = bufLo; i < bufHi; i++) {
        have.add(DATA[i][0]);
        const w = new Date(DATA[i][0]).getUTCDay();
        if (w === 0 || w === 6) weekendTrading = true;
      }
      const closed = [];
      for (let ms = Date.parse(DATA[bufLo][0]); ms <= Date.parse(DATA[bufHi - 1][0]); ms += 86400000) {
        const d = new Date(ms), w = d.getUTCDay(), key = d.toISOString().slice(0, 10);
        if (!have.has(key) && (weekendTrading || (w !== 0 && w !== 6))) closed.push(key);
      }
      const out = weekendTrading ? [] : [{ bounds: ["sat", "mon"] }];
      if (closed.length) out.push({ values: closed });
      return out;
    }
    // 視窗接近載入區段邊緣（或區段過大）時才重新切片
    function ensureBuffer(force) {
      const n = visibleCount(), edge = Math.round(n * 0.08);
      const ok = (bufLo === 0 || startIdx - bufLo >= edge) &&
        (bufHi === total || bufHi - 1 - endIdx >= edge) &&
        (bufHi - bufLo <= Math.max(3 * n, 800));
      if (ok && !force) return false;
      const pad = Math.max(Math.round(n * 0.25), 250);
      bufLo = Math.max(0, startIdx - pad);
      bufHi = Math.min(total, endIdx + 1 + pad);
      gd.data.forEach(function (t) { const full = store.get(t); if (full) sliceTrace(t, full); });
      return true;
    }

    // ---- EMA ----
    const EMA_SRC = __EMA__;
    const EMA_NAMES = ["5日線", "10日線", "月線", "季線", "年線"];
    // 淺色／深色各一組，避開 K 棒紅綠與河流色帶
    const EMA_LIGHT = ["#db2777", "#7c3aed", "#0e7490", "#7c4a2d", "#4c6ef5"];
    const EMA_DARK = ["#38bdf8", "#a78bfa", "#fbbf24", "#2dd4bf", "#4c6ef5"];
    let EMA_COLORS = EMA_DARK;

    let riverOn = true;
    try { if (typeof window.parent.__peRiverOn === "boolean") riverOn = window.parent.__peRiverOn; } catch (e) {}

    let ema = { on: false, p: [5, 10, 20, 60, 240] };
    // 存在外層頁面：切換週期／股票時保留，重新整理頁面即回到預設（未啟用）
    try { if (window.parent.__peEma) ema = window.parent.__peEma; } catch (e) {}
    let emaVals = [];
    let forceSlice = true;

    function calcEma(n) {
      const k = 2 / (n + 1);
      let v = null, count = 0;
      const out = EMA_SRC.close.map(function (c) {
        if (c !== null) { v = v === null ? c : c * k + v * (1 - k); count++; }
        return count >= n ? v : null;
      });
      return EMA_SRC.idx.map(function (i) {
        return i < 0 || out[i] === null ? null : Math.round(out[i] * 100) / 100;
      });
    }

    const btnRiver = document.getElementById("btn-river");
    const btnEma = document.getElementById("btn-ema");
    const btnEdit = document.getElementById("btn-ema-edit");
    const modal = document.getElementById("ema-modal");
    const fields = document.getElementById("ema-fields");
    const emaError = document.getElementById("ema-error");

    function applyTheme() {
      EMA_COLORS = isDark ? EMA_DARK : EMA_LIGHT;
      const text = isDark ? "#fafafa" : "#31333f";
      const grid = isDark ? "rgba(255,255,255,0.12)" : "rgba(0,0,0,0.10)";
      const box = isDark ? "#262730" : "#ffffff";
      const bg = lastBg || (isDark ? "#0e1117" : "#ffffff");
      const update = {
        paper_bgcolor: bg, plot_bgcolor: bg, "font.color": text,
        "legend.font.color": text, "legend.bgcolor": bg,
        "hoverlabel.bgcolor": box, "hoverlabel.font.color": text,
        "modebar.bgcolor": "rgba(0,0,0,0)", "modebar.color": grid, "modebar.activecolor": text
      };
      ["xaxis", "xaxis2", "yaxis", "yaxis2"].forEach(function (axis) {
        update[axis + ".gridcolor"] = grid;
        update[axis + ".zerolinecolor"] = grid;
        update[axis + ".linecolor"] = grid;
        update[axis + ".tickfont.color"] = text;
      });
      Plotly.relayout(gd, update);
      let n = 0;
      gd.data.forEach(function (t, i) {
        if (t.meta === "ema") Plotly.restyle(gd, { "line.color": EMA_COLORS[n++] }, [i]);
      });
    }

    function drawEma() {
      try { window.parent.__peEma = ema; } catch (e) {}
      btnEma.textContent = ema.on ? "關閉EMA" : "啟用EMA";
      btnEdit.disabled = !ema.on;
      emaVals = ema.on ? ema.p.map(calcEma) : [];

      // 先鎖定當下各軸範圍，避免 addTraces/deleteTraces 觸發 Plotly 自動縮放與兩段跳動
      const fl = gd._fullLayout;
      const keepRange = {};
      if (fl.xaxis && fl.xaxis.range) {
        const xr = fl.xaxis.range.slice();
        keepRange["xaxis.range"] = xr;
        keepRange["xaxis2.range"] = xr;
      }
      if (fl.yaxis && fl.yaxis.range) {
        keepRange["yaxis.range"] = fl.yaxis.range.slice();
      }
      if (fl.yaxis2 && fl.yaxis2.range) {
        keepRange["yaxis2.range"] = fl.yaxis2.range.slice();
      }

      const old = [];
      gd.data.forEach(function (t, i) { if (t.meta === "ema") old.push(i); });
      const removed = old.length ? Plotly.deleteTraces(gd, old) : Promise.resolve();
      removed.then(function () {
        if (!ema.on) return;
        return Plotly.addTraces(gd, emaVals.map(function (y, i) {
          const trace = {
            type: "scatter", mode: "lines", meta: "ema",
            xaxis: "x", yaxis: "y",
            x: DATA.slice(bufLo, bufHi).map(function (r) { return r[0]; }), y: y.slice(bufLo, bufHi),
            name: EMA_NAMES[i] + "(" + ema.p[i] + ")",
            line: { color: EMA_COLORS[i], width: 1.3 },
            hovertemplate: EMA_NAMES[i] + "：%{y:.2f}<extra></extra>"
          };
          return trace;
        }));
      }).then(function () {
        // addTraces 會複製物件，需以圖上的 trace 登記完整資料
        let n = 0;
        gd.data.forEach(function (t) {
          if (t.meta === "ema" && emaVals[n]) {
            store.set(t, { x: DATA.map(function (r) { return r[0]; }), y: emaVals[n++] });
          }
        });
        if (Object.keys(keepRange).length) {
          return Plotly.relayout(gd, keepRange);
        }
      });
    }

    function drawRiver() {
      try { window.parent.__peRiverOn = riverOn; } catch (e) {}
      const riverIdx = [];
      gd.data.forEach(function (t, i) { if (t.meta === "river") riverIdx.push(i); });
      btnRiver.disabled = riverIdx.length === 0;
      btnRiver.textContent = riverOn ? "關閉河流" : "啟動河流";
      if (!riverIdx.length) return;
      Plotly.restyle(gd, { visible: riverOn }, riverIdx);
    }

    btnRiver.addEventListener("click", function () { riverOn = !riverOn; drawRiver(); applyZoomRange(); });
    btnEma.addEventListener("click", function () { ema.on = !ema.on; drawEma(); });
    btnEdit.addEventListener("click", function () {
      fields.innerHTML = EMA_NAMES.map(function (name, i) {
        return "<label>" + name + '<input type="number" inputmode="numeric" min="2" max="1000" value="' +
          ema.p[i] + '"' + (i < 2 ? " disabled" : "") + "></label>";
      }).join("");
      emaError.textContent = "";
      modal.style.display = "flex";
    });
    function closeModal() { modal.style.display = "none"; }
    document.getElementById("ema-cancel").addEventListener("click", closeModal);
    document.getElementById("ema-ok").addEventListener("click", function () {
      const vals = Array.from(fields.querySelectorAll("input")).map(function (el) { return Number(el.value); });
      if (!vals.every(function (n) { return Number.isInteger(n) && n >= 2 && n <= 1000; })) {
        emaError.textContent = "請輸入 2～1000 的整數";
        return;
      }
      ema.p = vals;
      closeModal();
      drawEma();
    });
    modal.addEventListener("keydown", function (e) {
      if (e.key === "Escape") closeModal();
      if (e.key === "Enter" && e.target.tagName === "INPUT") document.getElementById("ema-ok").click();
    });

    function updatePanState() {
      wrap.classList.toggle("can-pan", !isFull());
    }

    function applyZoomRange() {
      updatePanState();
      if (total < 2) return;
      const startDate = DATA[startIdx][0];
      const endDate = DATA[endIdx][0];

      let minP = Infinity, maxP = -Infinity, maxV = 0;
      for (let i = startIdx; i <= endIdx; i++) {
        const row = DATA[i];
        if (row[7] !== null && row[7] < minP) minP = row[7];
        if (row[8] !== null && row[8] > maxP) maxP = row[8];
        if (row[5] !== null && row[5] > maxV) maxV = row[5];
      }

      const update = {};
      const half = { "日": 0.6, "周": 4, "月": 16 }[FREQ] * 86400000;
      const shift = function (d, ms) {
        return new Date(Date.parse(d) + ms).toISOString().slice(0, 19).replace("T", " ");
      };
      const range = [shift(startDate, -half), shift(endDate, half)];
      update["xaxis.range"] = range;
      update["xaxis2.range"] = range;
      if (isFinite(minP) && isFinite(maxP)) {
        // Y 軸以 K 棒為主，並在合理範圍內多納入河流，避免河流整片跑出畫面
        let low = minP, high = maxP;
        if (riverOn) {
          const reach = (maxP - minP) * 0.6;
          for (let i = startIdx; i <= endIdx; i++) {
            const row = DATA[i];
            if (row[9] !== null) low = Math.min(low, Math.max(row[9], minP - reach));
            if (row[10] !== null) high = Math.max(high, Math.min(row[10], maxP + reach));
          }
          low = Math.max(0, low);
        }
        const pad = (high - low) * 0.06 || high * 0.05 || 1;
        update["yaxis.range"] = [low - pad, high + pad];
      }
      if (maxV > 0) update["yaxis2.range"] = [0, maxV * 1.15];
      if (ensureBuffer(forceSlice)) {
        forceSlice = false;
        const breaks = rangeBreaks();
        gd.layout.xaxis.rangebreaks = breaks;
        gd.layout.xaxis2.rangebreaks = breaks;
        Object.keys(update).forEach(function (key) {
          const parts = key.split(".");
          gd.layout[parts[0]][parts[1]] = update[key].slice();
          gd.layout[parts[0]].autorange = false;
        });
        xs = null;
        Plotly.redraw(gd);
      } else {
        Plotly.relayout(gd, update);
      }
    }

    // ---- 平移與縮放（手勢、滑鼠共用；每個畫格最多重繪一次）----
    let frame = 0, dragX = null, dragStart = 0;
    function setWindow(start, n) {
      n = clampCount(n);
      start = Math.max(0, Math.min(total - n, Math.round(start)));
      if (start === startIdx && start + n - 1 === endIdx) return;
      startIdx = start;
      endIdx = start + n - 1;
      if (!frame) frame = requestAnimationFrame(function () { frame = 0; applyZoomRange(); });
    }
    // anchor：要固定住的資料位置；f：它在畫面寬度中的比例 (0~1)
    function zoomAt(n, anchor, f) {
      n = clampCount(n);
      setWindow(anchor - f * (n - 1), n);
    }
    function fracAt(clientX) {
      const xa = gd._fullLayout.xaxis;
      const px = clientX - gd.getBoundingClientRect().left - xa._offset;
      return Math.max(0, Math.min(1, px / xa._length));
    }
    function resetZoom() { setWindow(defaultStart, total - defaultStart); }
    function panBy(dx) {
      const n = visibleCount();
      setWindow(dragStart - dx / (gd._fullLayout.xaxis._length / n), n);
    }
    gd.addEventListener("wheel", function (e) {
      if (!e.ctrlKey && !e.metaKey) return;   // 一般滾輪保留給頁面捲動
      e.preventDefault();
      const f = fracAt(e.clientX), n = visibleCount();
      const step = Math.max(-25, Math.min(25, e.deltaY));
      let next = Math.round(n * Math.exp(step * 0.01));
      if (next === n && step) next = n + (step > 0 ? 1 : -1);
      zoomAt(next, startIdx + f * (n - 1), f);
    }, { passive: false });
    gd.addEventListener("mousedown", function (e) {
      if (e.button !== 0 || isFull() || !e.target.classList.contains("drag")) return;
      dragX = e.clientX;
      dragStart = startIdx;
    }, true);
    window.addEventListener("mousemove", function (e) {
      if (dragX === null) return;
      if (!(e.buttons & 1)) { dragX = null; return; }
      panBy(e.clientX - dragX);
    }, true);
    let lastClick = 0;
    window.addEventListener("mouseup", function (e) {
      // 自行判斷雙擊：Plotly 的拖曳遮罩會讓原生 dblclick 事件收不到
      if (dragX !== null && Math.abs(e.clientX - dragX) < 4) {
        if (Date.now() - lastClick < 400) { resetZoom(); lastClick = 0; }
        else lastClick = Date.now();
      }
      dragX = null;
    }, true);

    function placeOverlays() {
      const xa = gd._fullLayout.xaxis;
      const ya = gd._fullLayout.yaxis;
      const ya2 = gd._fullLayout.yaxis2;
      const top = ya._offset;
      const bottom = ya2 ? (ya2._offset + ya2._length) : (ya._offset + ya._length);

      Object.assign(layer.style, {
        left: xa._offset + "px",
        top: top + "px",
        width: xa._length + "px",
        height: (bottom - top) + "px"
      });

      if (ya2) {
        // 先設為 flex 再量測 offsetHeight，確保首次定位準確
        zoomBar.style.display = "flex";
        const gapMid = (ya._offset + ya._length + ya2._offset) / 2;
        const barH = zoomBar.offsetHeight || 26;
        zoomBar.style.top = Math.round(gapMid - barH / 2) + "px";
      }
    }

    function syncFrameHeight() {
      try {
        const vw = window.innerWidth || document.documentElement.clientWidth;
        const wantMobile = vw <= 640;
        if (wantMobile === lastMobileState) return;
        lastMobileState = wantMobile;
        const h = 610;
        const b = wantMobile ? 100 : 80;
        const ly = wantMobile ? -0.09 : -0.08;
        const lfs = wantMobile ? 10 : 12;
        Plotly.relayout(gd, {
          height: h,
          "margin.b": b,
          "legend.y": ly,
          "legend.font.size": lfs
        });
        if (window.frameElement) {
          window.frameElement.style.height = h + "px";
        }
      } catch (e) {}
    }

    let resizeTimer = null;
    window.addEventListener("resize", function () {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(syncFrameHeight, 150);
    });

    // 主圖右側 Y 軸價格刻度以 3 位數寬度為基準；4 位數以上自動縮小字體以符合 3 位數寬度
    function fitPriceYAxisTicks() {
      try {
        const yLayer = gd.querySelector(".yaxislayer-above");
        if (!yLayer) return;
        const ya = gd._fullLayout.yaxis;
        if (!ya) return;
        const baseSize = lastMobileState ? 9 : 10;
        const ticks = yLayer.querySelectorAll(".ytick text");
        if (!ticks.length) return;

        const priceTop = ya._offset - 12;
        const priceBottom = ya._offset + ya._length + 12;
        const gdRect = gd.getBoundingClientRect();

        // 以 3 位數 "888" 在基準字體下的實際渲染寬度作為基準
        const svgNS = "http://www.w3.org/2000/svg";
        const refText = document.createElementNS(svgNS, "text");
        const sampleStyle = window.getComputedStyle(ticks[0]);
        refText.setAttribute("font-family", sampleStyle.fontFamily);
        refText.setAttribute("font-size", baseSize + "px");
        refText.setAttribute("visibility", "hidden");
        refText.textContent = "888";
        yLayer.appendChild(refText);
        const refWidth = refText.getBBox().width;
        yLayer.removeChild(refText);
        if (!refWidth || !isFinite(refWidth)) return;

        ticks.forEach(function (t) {
          const rect = t.getBoundingClientRect();
          const midY = rect.top - gdRect.top + rect.height / 2;
          if (midY < priceTop || midY > priceBottom) return;

          t.style.fontSize = baseSize + "px";
          const txt = (t.textContent || "").trim();
          const digits = txt.replace(/[^0-9]/g, "");
          if (digits.length >= 4 || txt.length >= 4) {
            const actualW = t.getBBox().width;
            if (actualW > refWidth && actualW > 0) {
              const scaled = Math.max(5.5, baseSize * (refWidth / actualW));
              t.style.fontSize = scaled.toFixed(2) + "px";
            }
          }
        });
      } catch (e) {}
    }

    placeOverlays();
    syncFrameHeight();
    syncTheme();
    applyTheme();
    drawRiver();
    applyZoomRange();
    drawEma();
    fitPriceYAxisTicks();
    // 使用者切換主題時即時同步
    setInterval(function () { if (syncTheme()) applyTheme(); }, 500);
    gd.on("plotly_afterplot", function () { xs = null; placeOverlays(); fitPriceYAxisTicks(); });

    function show() {
      if (!DATA.length) return;
      const xa = gd._fullLayout.xaxis, ya = gd._fullLayout.yaxis;
      const px = lastX - layer.getBoundingClientRect().left;
      if (!xs) xs = DATA.map(function (row) { return xa.l2p(xa.d2l(row[0])); });
      if (!xs.length) return;
      let lo = startIdx, hi = endIdx;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (xs[mid] < px) lo = mid + 1; else hi = mid;
      }
      if (lo > startIdx && px - xs[lo - 1] < xs[lo] - px) lo--;
      const best = DATA[lo], bx = xs[lo];
      vline.style.left = bx + "px";

      if (best[1] !== null && isFinite(best[1])) {
        dot.style.left = bx + "px";
        dot.style.top = ya.l2p(best[1]) + "px";
        hline.style.top = dot.style.top;
        dot.style.display = hline.style.display = "block";
      } else {
        dot.style.display = hline.style.display = "none";
      }

      const closeStr = best[1] === null ? "—" : best[1].toFixed(2) + " 元";
      let chgHtml = "—";
      if (best[3] !== null && best[4] !== null) {
        const sign = best[3] > 0 ? "+" : "";
        const cls = best[3] > 0 ? "up" : (best[3] < 0 ? "down" : "");
        chgHtml = '<span class="' + cls + '">' + sign + best[3].toFixed(2) +
          ' (' + sign + best[4].toFixed(2) + '%)</span>';
      }
      const volStr = best[5] === null ? "—" : best[5].toLocaleString() + " 張";
      const epsStr = best[2] === null ? "—" : best[2].toFixed(2) + " 元";
      const ratioStr = (best[2] !== null && best[2] <= 0)
        ? (RATIO === "PE" ? "虧損(無PE)" : "—")
        : (best[6] === null ? "—" : best[6].toFixed(RATIO_DIGITS) + "x");

      tip.innerHTML =
        "<b>" + best[0] + "</b><br>" +
        "收盤：" + closeStr + "<br>" +
        FREQ + "漲跌：" + chgHtml + "<br>" +
        "成交量：" + volStr + "<br>" +
        BASE_NAME + "：" + epsStr + "｜" + RATIO + "：" + ratioStr;

      // 先顯示以取得正確 offsetWidth，再夾限左右邊界防止裁切
      vline.style.display = tip.style.display = "block";
      const preferredLeft = bx > xa._length / 2 ? bx - tip.offsetWidth - 12 : bx + 12;
      const maxLeft = Math.max(0, xa._length - tip.offsetWidth);
      tip.style.left = Math.min(maxLeft, Math.max(0, preferredLeft)) + "px";
    }

    function hide() {
      clearTimeout(timer);
      active = false;
      panning = false;
      vline.style.display = hline.style.display = dot.style.display = tip.style.display = "none";
    }

    let pinch = null, lastTap = 0, tapX = 0, downAt = 0;
    const spread = function (t) {
      return Math.max(1, Math.hypot(t[0].clientX - t[1].clientX, t[0].clientY - t[1].clientY));
    };
    const midX = function (t) { return (t[0].clientX + t[1].clientX) / 2; };

    layer.addEventListener("touchstart", function (e) {
      hide();
      if (e.touches.length === 2) {
        if (e.cancelable) e.preventDefault();
        const n = visibleCount();
        pinch = { d: spread(e.touches), n: n, anchor: startIdx + fracAt(midX(e.touches)) * (n - 1) };
        return;
      }
      if (e.touches.length !== 1) return;
      x0 = lastX = e.touches[0].clientX;
      y0 = e.touches[0].clientY;
      dragStart = startIdx;
      downAt = Date.now();
      timer = setTimeout(function () { active = true; show(); }, LONG_PRESS_MS);
    }, { passive: false });

    layer.addEventListener("touchmove", function (e) {
      if (pinch) {
        if (e.cancelable) e.preventDefault();
        if (e.touches.length >= 2) {
          zoomAt(pinch.n * pinch.d / spread(e.touches), pinch.anchor, fracAt(midX(e.touches)));
        }
        return;
      }
      const t = e.touches[0];
      lastX = t.clientX;
      const dx = t.clientX - x0, dy = t.clientY - y0;
      if (active) {
        if (e.cancelable) e.preventDefault();
        show();
      } else if (panning || Math.hypot(dx, dy) > TOLERANCE) {
        clearTimeout(timer);
        // 放大後的水平滑動 = 平移；垂直滑動仍捲動頁面
        if (panning || (!isFull() && Math.abs(dx) > Math.abs(dy))) {
          panning = true;
          if (e.cancelable) e.preventDefault();
          panBy(dx);
        }
      }
    }, { passive: false });

    layer.addEventListener("touchend", function (e) {
      if (pinch) {
        // 兩指都離開後才結束，避免剩下那指被當成滑動
        if (e.touches.length === 0) pinch = null;
        lastTap = 0;
      } else if (!active && !panning && Date.now() - downAt < LONG_PRESS_MS &&
                 Math.abs(e.changedTouches[0].clientX - x0) <= TOLERANCE &&
                 Math.abs(e.changedTouches[0].clientY - y0) <= TOLERANCE) {
        if (Date.now() - lastTap < 350 && Math.abs(x0 - tapX) < 40) {
          resetZoom();
          lastTap = 0;
        } else {
          lastTap = Date.now();
          tapX = x0;
        }
      }
      hide();
    });
    layer.addEventListener("touchcancel", function () { pinch = null; hide(); });
    layer.addEventListener("gesturestart", function (e) { e.preventDefault(); });
    layer.addEventListener("contextmenu", function (e) { e.preventDefault(); });
  }
  init();
})();
</script>
</body>
</html>
"""
full_page_html = (
    page_template
    .replace("__CHART__", chart_html)
    .replace("__DATA__", touch_data)
    .replace("__EMA__", ema_data)
    .replace("__FREQ__", freq_label)
    .replace("__RATIO__", metric_kind)
    .replace("__YEARS__", str(WINDOW_YEARS))
    .replace("__BASE_NAME__", base_name)
    .replace("__DIGITS__", str(ratio_digits))
    .replace("__IS_MOBILE__", "true" if is_mobile else "false")
)

with top_section:
    with st.container(key="chart_box"):
        st.iframe(full_page_html, height=chart_height)
    st.caption(
        "手機：左右滑動平移・雙指縮放・點兩下還原・長按看數值　"
        "電腦：拖曳平移・Ctrl＋滾輪縮放・雙擊還原"
        f"（畫面預設顯示 1 年、最多 {WINDOW_YEARS} 年，滑動可看全部歷史）"
    )

# --------------------------- 財報明細與股本變動事件 ---------------------------

if not df_events_status.empty:
    with st.expander(f"🔄 偵測到的股本變動事件（共 {len(df_events_status)} 筆，已套用 {applied_ev_count} 筆）"):
        ev_df = df_events_status[["date", "type", "factor", "status"]].copy()
        ev_df["date"] = pd.to_datetime(ev_df["date"]).dt.strftime("%Y-%m-%d")
        ev_df["factor"] = ev_df["factor"].map(lambda x: f"{x:.4f}x")
        ev_df.columns = ["生效／除權日期", "事件類型", "股數調整因子", "套用狀態"]
        with st.container(key="ev_table_box"):
            st.markdown(
                """
                <style>
                  .st-key-ev_table_box [data-testid="stElementToolbar"] { display: none !important; }
                </style>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(
                ev_df.sort_values("生效／除權日期", ascending=False),
                height=35 * (len(ev_df) + 1) + 3,
                width="stretch",
                hide_index=True,
            )

@st.fragment  # 切換顯示筆數時只重繪表格，不重置上方圖表
def _render_eps_table(data: pd.DataFrame, columns: list[str], config: dict) -> None:
    """表格高度完整展開（無內部上下捲動），避免手機滑動互相干擾。"""
    if len(data) > 12 and not st.toggle(f"顯示全部 {len(data)} 季", key="eps_show_all"):
        data = data.head(12)
    st.dataframe(
        data,
        column_order=columns,
        column_config=config,
        height=35 * (len(data) + 1) + 3,
        width="stretch",
        hide_index=True,
    )


with st.expander("📋 財報(EPS=每股獲利)"):
    # 使用獨立容器 key，確保隱藏工具列按鈕的 CSS 只作用於此表，不影響上方股本變動表
    eps_container = st.container(key="eps_table_box")

    with eps_container:
        st.markdown(
            """
            <style>
              .st-key-eps_table_box [data-testid="stElementToolbar"] [data-testid="stElementToolbarButton"]:not(:has([aria-label*="column" i], [aria-label*="欄"], [title*="column" i], [title*="欄"])):not([aria-label*="column" i]):not([aria-label*="欄"]) {
                display: none !important;
              }
            </style>
            """,
            unsafe_allow_html=True,
        )

        has_any_note = df_eps_all["eps_note"].ne("").any()

        if eps_adjusted:
            show_df = df_eps_all[
                [
                    "quarter_key",
                    "eps",
                    "eps_ttm",
                    "eps_raw",
                    "eps_qoq_pct",
                    "eps_yoy_pct",
                    "eps_note",
                    "date",
                    "available_date",
                ]
            ].copy()
            show_df["date"] = show_df["date"].dt.strftime("%Y-%m-%d")
            show_df["available_date"] = show_df["available_date"].dt.strftime("%Y-%m-%d")
            show_df.columns = [
                "季度",
                "還原單季EPS",
                "近四季EPS",
                "原始單季EPS",
                "季增",
                "年增",
                "損益備註",
                "財報期間截止日",
                "保守估計可取得日",
            ]
            default_cols = ["季度", "還原單季EPS", "近四季EPS", "原始單季EPS", "季增", "年增"]
            col_config = {
                "還原單季EPS": st.column_config.NumberColumn("還原單季EPS", format="%.2f"),
                "近四季EPS": st.column_config.NumberColumn("近四季EPS", format="%.2f"),
                "原始單季EPS": st.column_config.NumberColumn("原始單季EPS", format="%.2f"),
                "季增": st.column_config.NumberColumn(
                    "季增",
                    format="%.1f%%",
                    help="單季 EPS 相較前一連續季度成長率（基期 ≤ 0 時空白，詳見損益備註）。",
                ),
                "年增": st.column_config.NumberColumn(
                    "年增",
                    format="%.1f%%",
                    help="單季 EPS 相較去年同季成長率（基期 ≤ 0 時空白，詳見損益備註）。",
                ),
            }
        else:
            show_df = df_eps_all[
                [
                    "quarter_key",
                    "eps",
                    "eps_ttm",
                    "eps_qoq_pct",
                    "eps_yoy_pct",
                    "eps_note",
                    "date",
                    "available_date",
                ]
            ].copy()
            show_df["date"] = show_df["date"].dt.strftime("%Y-%m-%d")
            show_df["available_date"] = show_df["available_date"].dt.strftime("%Y-%m-%d")
            show_df.columns = [
                "季度",
                "單季EPS",
                "近四季EPS",
                "季增",
                "年增",
                "損益備註",
                "財報期間截止日",
                "保守估計可取得日",
            ]
            default_cols = ["季度", "單季EPS", "近四季EPS", "季增", "年增"]
            col_config = {
                "單季EPS": st.column_config.NumberColumn("單季EPS", format="%.2f"),
                "近四季EPS": st.column_config.NumberColumn("近四季EPS", format="%.2f"),
                "季增": st.column_config.NumberColumn(
                    "季增",
                    format="%.1f%%",
                    help="單季 EPS 相較前一連續季度成長率（基期 ≤ 0 時空白，詳見損益備註）。",
                ),
                "年增": st.column_config.NumberColumn(
                    "年增",
                    format="%.1f%%",
                    help="單季 EPS 相較去年同季成長率（基期 ≤ 0 時空白，詳見損益備註）。",
                ),
            }

        if has_any_note:
            default_cols.append("損益備註")

        _render_eps_table(
            show_df.sort_values("財報期間截止日", ascending=False),
            default_cols,
            col_config,
        )

with st.expander("ℹ️ 計算方式與資料注意事項"):
    st.markdown(
        """
        - 股價使用 FinMind 台股日資料的開盤、最高、最低、收盤價與成交量（換算為張）；開啟「配股/分割還原」後，會依事件比例同步追溯調整歷史價格、成交量與 EPS。
        - 配股還原因子預設按台股常見 10 元面額計算；若個股採彈性面額或曾變更面額，或財報比較期已由 FinMind 預先追溯重編，建議切換「原始數據」交叉核對以避免重複還原或比例誤差。
        - 現金減資的參考價同時含退還現金影響，程式不會自動套用至 EPS 與成交量，僅於股本變動事件表中列示提醒。
        - 線條樣式：預設「平滑曲線」依連續季度做時間線性內插（相鄰兩季公布日之間的值會參考下一季財報，不使用 spline 過衝），若需嚴謹回測各公告時點估值，請切換至「階梯狀」。
        - EPS 使用 FinMind 財務報表中的單季 EPS 欄位，並加總連續四季計算 TTM；財報明細表保留所有已抓取季度（含缺 TTM 的前 3 季）。
        - 財報表內的「季增」為單季 EPS 相較前一連續季度之成長率；「年增」為相較去年同季之成長率（缺季或基期 EPS ≤ 0 時保留空白，並於「損益備註」標示虧轉盈／盈轉虧／虧損擴大或縮小）。
        - 歷史股價以保守估計的財報可取得日期套用 TTM，避免直接使用財報期間截止日造成前視偏誤。
        - 缺少季度或 EPS 非數值時，不會硬湊進 TTM；超過 150 天沒有新的有效 TTM 時，不沿用舊值。
        - 本益比只適用於正 EPS；虧損期間（TTM EPS ≤ 0）不繪製河流，並於主圖背景以淡灰底色區塊標示。
        - 120 倍是歷史百分位統計的極端值排除門檻，不代表股票合理本益比上限。
        - 股淨比採用 FinMind 提供的交易所每日 PBR；每股淨值以「收盤價 ÷ PBR」反推，因 PBR 僅到小數兩位，淨值線可能有些微抖動。
        - 分位數河流與中位數以近 5 年資料計算，縮放或滑動不會改變倍數。
        """
    )

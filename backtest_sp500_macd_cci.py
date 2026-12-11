#!/usr/bin/env python3
"""
S&P 500 (SPY) 50% 長期底倉 + 50% 週線 MACD／提前進場定期定額回測程式
資料來源：
- SPY 日線還原 OHLC (yfinance，含配息與分割還原)
- S&P 500 歷史本益比 (datasets/s-and-p-500 Shiller 月頻資料)

交易規則（於每週五收盤計算訊號，無未來函數）：
- 核心底倉（預設 50%）：永遠長期持有不動，吃滿大盤長線複利。
- 機動部位（其餘 50% 資金，總持股介於 50% ~ 100%）：
  1. 僅持有底倉 (50%) 且尚未啟動提前進場時：若出現「S&P 500 本益比 <= 滾動 P30」
     或「週線 CCI(20) < -100」，啟動提前定期定額，每週買進 5% 總資金（50% -> 55% -> ...）。
  2. 週線 MACD(12, 26, 9) 黃金交叉：買滿剩餘資金至 100% 持股。
  3. 週線 MACD(12, 26, 9) 死亡交叉：減碼出場 50% 機動部位（持股降回 50% 底倉，現金轉抱 2% 年息）。
同時對照「純週線 MACD（無提前進場、無底倉）」與「SPY 100% 買進持有」。
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import os
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

SHILLER_CSV_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv"
USER_AGENT = "sp500-macd-cci-backtester/1.2"
CASH_ANNUAL_RATE = 0.02


def fetch_shiller_pe(url: str = SHILLER_CSV_URL, use_cape: bool = False) -> pd.Series:
    """下載 S&P 500 月頻本益比，回傳以 YYYY-MM 為索引的 Series。"""
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=30) as resp:
        text = resp.read().decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    data: dict[str, float] = {}
    for r in rows:
        d = (r.get("Date") or "").strip()[:7]
        sp = pd.to_numeric(r.get("SP500"), errors="coerce")
        earn = pd.to_numeric(r.get("Earnings"), errors="coerce")
        cape = pd.to_numeric(r.get("PE10"), errors="coerce")
        val = cape if use_cape else (sp / earn if pd.notna(earn) and earn > 0 else np.nan)
        if d and pd.notna(val) and val > 0:
            data[d] = float(val)
    return pd.Series(data).sort_index()


def compute_weekly_indicators(daily_df: pd.DataFrame) -> pd.DataFrame:
    """將日線 OHLC 轉換為週線（週五收盤），並計算 MACD(12,26,9) 與 CCI(20)。"""
    weekly = daily_df.resample("W-FRI").agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
        }
    ).dropna()

    close = weekly["Close"]
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()

    weekly["DIF"] = dif
    weekly["DEA"] = dea

    tp = (weekly["High"] + weekly["Low"] + weekly["Close"]) / 3.0
    sma_tp = tp.rolling(20).mean()
    mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    weekly["CCI"] = (tp - sma_tp) / (0.015 * mad.replace(0, np.nan))

    return weekly


def align_pe_to_weekly(weekly: pd.DataFrame, pe_monthly: pd.Series, rolling_months: int = 120) -> pd.DataFrame:
    """將月頻本益比對齊到週線（僅使用該週所屬月份或之前已公布的數據與滾動 P30）。"""
    pe_dates = list(pe_monthly.index)
    pe_vals = list(pe_monthly.values)

    aligned_pe: list[float] = []
    aligned_p30: list[float] = []

    for dt_idx in weekly.index:
        ym = dt_idx.strftime("%Y-%m")
        hist = [v for d, v in zip(pe_dates, pe_vals) if d <= ym]
        if hist:
            curr_pe = hist[-1]
            window = hist[-rolling_months:]
            p30 = float(np.percentile(window, 30)) if len(window) >= 24 else float(np.percentile(hist, 30))
        else:
            curr_pe = np.nan
            p30 = np.nan
        aligned_pe.append(curr_pe)
        aligned_p30.append(p30)

    out = weekly.copy()
    out["PE"] = aligned_pe
    out["PE_P30"] = aligned_p30
    return out


def calc_metrics(equity: list[float], weeks: int) -> dict[str, float]:
    start_v = equity[0]
    end_v = equity[-1]
    years = max(0.1, weeks / 52.0)
    total_ret = (end_v - start_v) / start_v * 100.0
    cagr = ((end_v / start_v) ** (1.0 / years) - 1.0) * 100.0

    peak = equity[0]
    max_dd = 0.0
    for eq in equity:
        if eq > peak:
            peak = eq
        dd = (eq - peak) / peak * 100.0
        if dd < max_dd:
            max_dd = dd

    w_rets = [(equity[i] - equity[i - 1]) / equity[i - 1] for i in range(1, len(equity))]
    avg_r = float(np.mean(w_rets))
    std_r = float(np.std(w_rets, ddof=1)) if len(w_rets) > 1 else 0.0
    sharpe = ((avg_r * 52.0 - CASH_ANNUAL_RATE) / (std_r * math.sqrt(52.0))) if std_r > 0 else 0.0

    return {
        "final": end_v,
        "total_ret_pct": total_ret,
        "cagr_pct": cagr,
        "max_dd_pct": max_dd,
        "sharpe": sharpe,
    }


def run_backtest(
    df: pd.DataFrame,
    backtest_years: int = 20,
    core_alloc: float = 0.50,
    weekly_step: float = 0.05,
    cci_threshold: float = -100.0,
) -> dict[str, Any]:
    bt_weeks = backtest_years * 52
    valid = df.dropna(subset=["DIF", "DEA", "CCI"]).copy()
    if len(valid) > bt_weeks:
        valid = valid.iloc[-bt_weeks:]

    weekly_cash_ret = (1.0 + CASH_ANNUAL_RATE) ** (1.0 / 52.0) - 1.0

    eq_hybrid = [10_000.0]
    pos_hybrid = core_alloc  # 起始即持有長期底倉 (50%)
    early_dca_active = False

    early_starts = 0
    early_dca_weeks = 0
    pe_triggers = 0
    cci_triggers = 0
    golden_triggers = 0
    death_triggers = 0

    eq_macd_only = [10_000.0]
    pos_macd_only = 0.0
    eq_bh = [10_000.0]

    closes = valid["Close"].values
    difs = valid["DIF"].values
    deas = valid["DEA"].values
    ccis = valid["CCI"].values
    pes = valid["PE"].values
    p30s = valid["PE_P30"].values

    for i in range(1, len(valid)):
        w_ret = (closes[i] - closes[i - 1]) / closes[i - 1]

        eq_bh.append(eq_bh[-1] * (1.0 + w_ret))
        eq_hybrid.append(eq_hybrid[-1] * (1.0 + pos_hybrid * w_ret + (1.0 - pos_hybrid) * weekly_cash_ret))
        eq_macd_only.append(eq_macd_only[-1] * (1.0 + pos_macd_only * w_ret + (1.0 - pos_macd_only) * weekly_cash_ret))

        is_golden = difs[i] >= deas[i] and difs[i - 1] < deas[i - 1]
        is_death = difs[i] < deas[i] and difs[i - 1] >= deas[i - 1]

        # 純 MACD 對照策略（0% <-> 100%）
        if is_golden or (i == 1 and difs[i] >= deas[i]):
            pos_macd_only = 1.0
        elif is_death:
            pos_macd_only = 0.0

        # 本策略：核心底倉 50% 長期持有 + 50% 機動部位
        if is_death:
            if pos_hybrid > core_alloc or early_dca_active:
                death_triggers += 1
            pos_hybrid = core_alloc  # 死叉只出機動部位，保留 50% 長期底倉
            early_dca_active = False
        elif is_golden or (i == 1 and difs[i] >= deas[i]):
            if pos_hybrid < 1.0:
                golden_triggers += 1
            pos_hybrid = 1.0
            early_dca_active = False
        elif pos_hybrid < 1.0:
            if early_dca_active:
                pos_hybrid = min(1.0, pos_hybrid + weekly_step)
                early_dca_weeks += 1
            else:
                pe_low = pd.notna(pes[i]) and pd.notna(p30s[i]) and pes[i] <= p30s[i]
                cci_low = ccis[i] < cci_threshold
                if pe_low or cci_low:
                    early_dca_active = True
                    pos_hybrid = min(1.0, pos_hybrid + weekly_step)
                    early_starts += 1
                    early_dca_weeks += 1
                    if pe_low:
                        pe_triggers += 1
                    if cci_low:
                        cci_triggers += 1

    weeks = len(valid) - 1
    return {
        "start_date": valid.index[0].strftime("%Y-%m-%d"),
        "end_date": valid.index[-1].strftime("%Y-%m-%d"),
        "weeks": weeks,
        "core_alloc_pct": core_alloc * 100.0,
        "weekly_step_pct": weekly_step * 100.0,
        "cci_threshold": cci_threshold,
        "early_starts": early_starts,
        "early_dca_weeks": early_dca_weeks,
        "pe_triggers": pe_triggers,
        "cci_triggers": cci_triggers,
        "golden_triggers": golden_triggers,
        "death_triggers": death_triggers,
        "hybrid": calc_metrics(eq_hybrid, weeks),
        "macd_only": calc_metrics(eq_macd_only, weeks),
        "bh": calc_metrics(eq_bh, weeks),
    }


def format_report(res: dict[str, Any], use_cape: bool) -> str:
    h = res["hybrid"]
    m = res["macd_only"]
    b = res["bh"]
    pe_mode = "Shiller CAPE (PE10)" if use_cape else "Trailing P/E"

    return f"""## S&P 500 (SPY) {res['core_alloc_pct']:.0f}% 底倉 + 週線 MACD／提前定期定額・回測報告

- **回測期間**：`{res['start_date']}` ～ `{res['end_date']}`（共 `{res['weeks']}` 週 / 約 `{res['weeks']/52:.1f}` 年）
- **進出場規則**：
  - 長期底倉：永遠持有 `{res['core_alloc_pct']:.0f}%`（不因死叉賣出）
  - 啟動提前定期定額：`{pe_mode} ≤ 滾動 P30` **OR** `週線 CCI(20) < {res['cci_threshold']:.0f}` → 每週買進 `{res['weekly_step_pct']:.1f}%`
  - 買滿條件：週線 `MACD(12,26,9) 黃金交叉` 買滿剩餘資金至 `100%`
  - 出場條件：週線 `MACD(12,26,9) 死亡交叉` 減碼回 `{res['core_alloc_pct']:.0f}%` 底倉（其餘現金享 2% 年息）
- **訊號統計**：啟動提前定期定額 `{res['early_starts']}` 次（共執行 `{res['early_dca_weeks']}` 週；本益比 `{res['pe_triggers']}` 次／CCI `{res['cci_triggers']}` 次）｜MACD 金叉 `{res['golden_triggers']}` 次｜MACD 死叉減碼 `{res['death_triggers']}` 次

| 績效指標（期初 $10,000） | 本策略（50% 底倉 + 50% 機動） | 純週線 MACD（0%～100%） | SPY 100% 買進持有 |
| :--- | ---: | ---: | ---: |
| 期末總資產 | **${h['final']:,.0f}** | ${m['final']:,.0f} | ${b['final']:,.0f} |
| **總報酬率** | **{h['total_ret_pct']:+.2f}%** | {m['total_ret_pct']:+.2f}% | {b['total_ret_pct']:+.2f}% |
| **年化報酬率 (CAGR)** | **{h['cagr_pct']:+.2f}%** | {m['cagr_pct']:+.2f}% | {b['cagr_pct']:+.2f}% |
| **最大回撤 (Max DD)** | **{h['max_dd_pct']:.2f}%** | {m['max_dd_pct']:.2f}% | {b['max_dd_pct']:.2f}% |
| 夏普值 (Sharpe Ratio) | **{h['sharpe']:.2f}** | {m['sharpe']:.2f} | {b['sharpe']:.2f} |
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="S&P 500 50% 底倉 + 週線 MACD／提前進場定期定額回測")
    parser.add_argument("--years", type=int, default=20, help="回測年數（預設 20 年）")
    parser.add_argument("--core-alloc", type=float, default=0.50, help="長期持有底倉比例（0.50 = 50%）")
    parser.add_argument("--weekly-step", type=float, default=0.05, help="提前定期定額每週買進比例（0.05 = 5%）")
    parser.add_argument("--cci", type=float, default=-100.0, help="CCI 啟動門檻")
    parser.add_argument("--use-cape", action="store_true", help="改用 Shiller CAPE")
    parser.add_argument("--mock-mode", action="store_true", help="離線模擬測試模式")
    args = parser.parse_args()

    if args.mock_mode:
        dates = pd.date_range("2003-01-01", "2026-12-01", freq="B")
        n = len(dates)
        px = 100.0 * np.exp(np.linspace(0, 1.8, n) + 0.15 * np.sin(np.linspace(0, 28, n)))
        daily_df = pd.DataFrame({"Open": px * 0.998, "High": px * 1.005, "Low": px * 0.995, "Close": px}, index=dates)
        ym_idx = pd.date_range("1995-01-01", "2026-12-01", freq="MS").strftime("%Y-%m")
        pe_monthly = pd.Series(20.0 + 5.0 * np.sin(np.linspace(0, 20, len(ym_idx))), index=ym_idx)
    else:
        import yfinance as yf
        daily_df = yf.download("SPY", period="max", auto_adjust=True, progress=False)
        if isinstance(daily_df.columns, pd.MultiIndex):
            daily_df.columns = daily_df.columns.get_level_values(0)
        pe_monthly = fetch_shiller_pe(use_cape=args.use_cape)

    weekly = compute_weekly_indicators(daily_df)
    aligned = align_pe_to_weekly(weekly, pe_monthly)
    res = run_backtest(
        aligned,
        backtest_years=args.years,
        core_alloc=args.core_alloc,
        weekly_step=args.weekly_step,
        cci_threshold=args.cci,
    )
    report_md = format_report(res, use_cape=args.use_cape)
    print(report_md)

    summary_file = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write(report_md + "\n")


if __name__ == "__main__":
    main()

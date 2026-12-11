#!/usr/bin/env python3
"""
S&P 500 歷史本益比投資策略回測程式 (S&P 500 Historical P/E Strategy Backtester)
資料來源：GitHub datasets/s-and-p-500 (Robert Shiller 月頻歷史資料，免費免金鑰，含股價、股利與盈餘)。

回測兩種經典實戰用法（無未來函數，使用過去 10 年 = 120 個月滾動 P/E 分位數）：
1. 策略 A（波段切換）：P/E <= 滾動 P30 全倉買進 S&P 500；P/E >= 滾動 P75 賣出轉抱現金（假設年息 2%）。
2. 策略 B（定期定額 + 本益比加減碼）：每月固定提撥 $1,000 預算，
   - 偏低 (<= P25)：投入 $1,500（不足從現金池補，或最多全押現金池）
   - 正常 (P25 ~ P75)：投入 $1,000
   - 偏高 (>= P75)：只投入 $500，省下 $500 存入現金池（享年息 2%）等便宜時加碼。
對照基準：單筆買進持有 (Buy & Hold 含息總報酬) 與 固定定期定額 ($1,000/月)。
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import os
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

SHILLER_CSV_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv"
USER_AGENT = "sp500-pe-backtester/1.0"
CASH_ANNUAL_RATE = 0.02  # 現金／短債年化利息假設 2%


def fetch_csv_rows(url: str, timeout: int = 30) -> list[dict[str, str]]:
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def percentile(sorted_vals: list[float], p: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def parse_shiller_series(rows: list[dict[str, str]], use_cape: bool = False) -> list[dict[str, Any]]:
    """整理月頻 S&P 500 資料，計算 Trailing P/E (或 CAPE/PE10) 與含息月報酬率。"""
    cleaned: list[dict[str, Any]] = []
    for r in rows:
        d = (r.get("Date") or "").strip()
        sp = to_float(r.get("SP500"))
        div = to_float(r.get("Dividend")) or 0.0
        earn = to_float(r.get("Earnings"))
        cape = to_float(r.get("PE10"))

        if not d or not sp or sp <= 0:
            continue

        pe_val = cape if use_cape else ((sp / earn) if (earn and earn > 0) else None)
        if not pe_val or pe_val <= 0:
            continue

        cleaned.append(
            {
                "date": d,
                "sp500": sp,
                "div_monthly": div / 12.0,
                "pe": pe_val,
            }
        )

    cleaned.sort(key=lambda x: x["date"])

    tr_index = 100.0
    for i, item in enumerate(cleaned):
        if i == 0:
            item["tr_index"] = tr_index
            item["tr_ret"] = 0.0
        else:
            prev = cleaned[i - 1]
            ret = (item["sp500"] + item["div_monthly"]) / prev["sp500"] - 1.0
            tr_index *= 1.0 + ret
            item["tr_index"] = tr_index
            item["tr_ret"] = ret

    return cleaned


def calc_stats(equity_curve: list[float], months: int) -> dict[str, float]:
    start_val = equity_curve[0]
    end_val = equity_curve[-1]
    years = max(0.1, months / 12.0)
    total_ret = (end_val - start_val) / start_val * 100.0
    cagr = ((end_val / start_val) ** (1.0 / years) - 1.0) * 100.0

    peak = equity_curve[0]
    max_dd = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (eq - peak) / peak * 100.0
        if dd < max_dd:
            max_dd = dd

    m_rets = [
        (equity_curve[i] - equity_curve[i - 1]) / equity_curve[i - 1]
        for i in range(1, len(equity_curve))
    ]
    avg_r = sum(m_rets) / len(m_rets)
    std_r = math.sqrt(sum((r - avg_r) ** 2 for r in m_rets) / max(1, len(m_rets) - 1))
    sharpe = ((avg_r * 12.0 - CASH_ANNUAL_RATE) / (std_r * math.sqrt(12.0))) if std_r > 0 else 0.0

    return {
        "final": end_val,
        "total_ret_pct": total_ret,
        "cagr_pct": cagr,
        "max_dd_pct": max_dd,
        "sharpe": sharpe,
    }


def run_sp500_backtest(
    series: list[dict[str, Any]],
    backtest_years: int = 20,
    rolling_years: int = 10,
    low_pct: float = 30.0,
    high_pct: float = 75.0,
) -> dict[str, Any]:
    window_months = rolling_years * 12
    bt_months = backtest_years * 12
    if len(series) < window_months + bt_months:
        bt_months = max(24, len(series) - window_months)

    start_idx = len(series) - bt_months
    monthly_cash_rate = (1.0 + CASH_ANNUAL_RATE) ** (1.0 / 12.0) - 1.0

    bh_curve: list[float] = [10_000.0]
    strat_a_curve: list[float] = [10_000.0]
    in_market = True
    switches = 0

    fixed_dca_shares = 0.0
    fixed_dca_total_in = 0.0
    val_dca_shares = 0.0
    val_dca_cash = 0.0
    val_dca_total_in = 0.0

    for idx in range(start_idx, len(series)):
        curr = series[idx]
        tr_ret = curr["tr_ret"]
        tr_px = curr["tr_index"]

        hist_pes = sorted(x["pe"] for x in series[idx - window_months : idx])
        p_low = percentile(hist_pes, low_pct)
        p_25 = percentile(hist_pes, 25.0)
        p_high = percentile(hist_pes, high_pct)

        if idx > start_idx:
            bh_curve.append(bh_curve[-1] * (1.0 + tr_ret))
            if in_market:
                strat_a_curve.append(strat_a_curve[-1] * (1.0 + tr_ret))
            else:
                strat_a_curve.append(strat_a_curve[-1] * (1.0 + monthly_cash_rate))

            val_dca_cash *= 1.0 + monthly_cash_rate

        if idx == start_idx:
            in_market = curr["pe"] <= p_high
        else:
            if in_market and curr["pe"] >= p_high:
                in_market = False
                switches += 1
            elif not in_market and curr["pe"] <= p_low:
                in_market = True
                switches += 1

        fixed_dca_shares += 1000.0 / tr_px
        fixed_dca_total_in += 1000.0

        val_dca_cash += 1000.0
        val_dca_total_in += 1000.0
        if curr["pe"] <= p_25:
            invest = min(val_dca_cash, 1500.0)
        elif curr["pe"] >= p_high:
            invest = min(val_dca_cash, 500.0)
        else:
            invest = min(val_dca_cash, 1000.0)

        val_dca_shares += invest / tr_px
        val_dca_cash -= invest

    last_px = series[-1]["tr_index"]
    fixed_dca_final = fixed_dca_shares * last_px
    val_dca_final = val_dca_shares * last_px + val_dca_cash

    bh_stats = calc_stats(bh_curve, bt_months)
    strat_a_stats = calc_stats(strat_a_curve, bt_months)

    return {
        "start_date": series[start_idx]["date"],
        "end_date": series[-1]["date"],
        "months": bt_months,
        "latest_pe": series[-1]["pe"],
        "bh": bh_stats,
        "strat_a": strat_a_stats,
        "switches": switches,
        "dca_total_in": fixed_dca_total_in,
        "fixed_dca_final": fixed_dca_final,
        "fixed_dca_ret_pct": (fixed_dca_final - fixed_dca_total_in) / fixed_dca_total_in * 100.0,
        "val_dca_final": val_dca_final,
        "val_dca_cash_left": val_dca_cash,
        "val_dca_ret_pct": (val_dca_final - val_dca_total_in) / val_dca_total_in * 100.0,
    }


def format_report(res: dict[str, Any], use_cape: bool, low_pct: float, high_pct: float) -> str:
    pe_label = "Shiller CAPE (PE10)" if use_cape else "Trailing P/E (SP500 ÷ 盈餘)"
    bh = res["bh"]
    sa = res["strat_a"]

    return f"""## S&P 500 歷史本益比策略・回測績效報告（含股息再投資）

- **估值指標**：`{pe_label}`（最新值：`{res['latest_pe']:.2f}` 倍）
- **回測期間**：`{res['start_date']}` ～ `{res['end_date']}`（共 `{res['months']}` 個月 / 約 `{res['months']/12:.1f}` 年）

### 1. 單筆投資比較：波段切換 vs. 買進持有（期初 $10,000 美元）

| 績效指標 | 策略 A（P{low_pct:.0f} 進 / P{high_pct:.0f} 退抱現金） | S&P 500 買進持有 (Buy & Hold) |
| :--- | ---: | ---: |
| 期末總資產 | ${sa['final']:,.0f} | **${bh['final']:,.0f}** |
| 總報酬率 | {sa['total_ret_pct']:+.2f}% | **{bh['total_ret_pct']:+.2f}%** |
| 年化報酬率 (CAGR) | {sa['cagr_pct']:+.2f}% | **{bh['cagr_pct']:+.2f}%** |
| 最大回撤 (Max DD) | **{sa['max_dd_pct']:.2f}%** | {bh['max_dd_pct']:.2f}% |
| 夏普值 (Sharpe) | {sa['sharpe']:.2f} | {bh['sharpe']:.2f} |
| 換倉次數 | {res['switches']} 次 | 0 次 |

### 2. 定期定額比較：估值加減碼 vs. 固定扣款（每月預算 $1,000 美元）

| 績效指標 | 策略 B（偏低買 $1,500 / 偏高買 $500） | 固定每月扣款 $1,000 |
| :--- | ---: | ---: |
| 累積總投入本金 | ${res['dca_total_in']:,.0f} | ${res['dca_total_in']:,.0f} |
| 期末總資產（含保留現金） | **${res['val_dca_final']:,.0f}** | ${res['fixed_dca_final']:,.0f} |
| 累積總報酬率 | **{res['val_dca_ret_pct']:+.2f}%** | {res['fixed_dca_ret_pct']:+.2f}% |
| 期末尚未投入現金池 | ${res['val_dca_cash_left']:,.0f} | $0 |
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="S&P 500 歷史本益比策略回測")
    parser.add_argument("--years", type=int, default=20, help="回測年數（預設 20 年）")
    parser.add_argument("--rolling-years", type=int, default=10, help="滾動歷史本益比視窗年數")
    parser.add_argument("--low-pct", type=float, default=30.0, help="策略 A 買進門檻百分位")
    parser.add_argument("--high-pct", type=float, default=75.0, help="策略 A/B 偏高門檻百分位")
    parser.add_argument("--use-cape", action="store_true", help="改用 Shiller CAPE (PE10) 而非 Trailing P/E")
    parser.add_argument("--mock-csv", type=Path, default=None, help="離線測試用 CSV")
    args = parser.parse_args()

    if args.mock_csv:
        with args.mock_csv.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = fetch_csv_rows(SHILLER_CSV_URL)

    series = parse_shiller_series(rows, use_cape=args.use_cape)
    res = run_sp500_backtest(
        series=series,
        backtest_years=args.years,
        rolling_years=args.rolling_years,
        low_pct=args.low_pct,
        high_pct=args.high_pct,
    )
    report_md = format_report(res, use_cape=args.use_cape, low_pct=args.low_pct, high_pct=args.high_pct)
    print(report_md)

    summary_file = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write(report_md + "\n")


if __name__ == "__main__":
    main()

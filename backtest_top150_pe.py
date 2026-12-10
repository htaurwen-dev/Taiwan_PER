#!/usr/bin/env python3
"""
台股歷史本益比偏低策略回測程式 (Historical P/E Low-Valuation Backtester - 含除權息與分割還原)
專為 GitHub Actions 執行設計，使用 TWSE OpenAPI + FinMind 免費資料集。

改進重點：
1. 價格還原：自動抓取 FinMind `TaiwanStockDividendResult`（除權息）與 `TaiwanStockSplitPrice`（股票分割），
   並針對單日異常跳空個股自動補查 `TaiwanStockCapitalReductionReferencePrice`（減資）與
   `TaiwanStockParValueChange`（面額變更），進行向後復權（Backward Adjustment），
   確保 0050（含 1 拆 4 分割）與個股報酬率包含完整配息與分割還原。
2. 無未來函數 Rolling Window 回測：
   - 買進：當個股當日 PER > 0 且 PER <= 歷史滾動 P25。
   - 賣出：當個股 PER >= 歷史滾動 P50（中位數）或出現虧損（PER <= 0）。
   - 交易成本：單邊手續費 0.1425%（買賣各一次）＋ 賣出證交稅 0.3%。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

TWSE_BASE = "https://openapi.twse.com.tw/v1"
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
USER_AGENT = "twse-pe-backtester/2.0"

BUY_FEE_RATE = 0.001425
SELL_FEE_RATE = 0.001425 + 0.003  # 手續費 + 證交稅


def fetch_json_url(url: str, headers: dict[str, str] | None = None, timeout: int = 30) -> Any:
    req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = Request(url, headers=req_headers)
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    s = str(value).strip().replace(",", "")
    if not s or s in {"-", "－", "N/A", "null", "None"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def is_common_stock(code: str) -> bool:
    return bool(re.fullmatch(r"[1-9]\d{3}", code.strip()))


def percentile(sorted_vals: list[float], p: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def get_top_market_cap_codes(top_n: int) -> list[tuple[str, str]]:
    """從 TWSE OpenAPI 取得目前市值前 N 大上市普通股 (code, name)。"""
    companies = fetch_json_url(f"{TWSE_BASE}/opendata/t187ap03_L")
    prices = fetch_json_url(f"{TWSE_BASE}/exchangeReport/STOCK_DAY_ALL")

    shares_map: dict[str, tuple[str, float]] = {}
    for row in companies:
        code = str(row.get("公司代號", "")).strip()
        if not is_common_stock(code):
            continue
        shares = to_float(row.get("已發行普通股數或TDR原股發行股數"))
        if shares and shares > 0:
            shares_map[code] = (str(row.get("公司簡稱", code)).strip(), shares)

    ranked: list[tuple[float, str, str]] = []
    for row in prices:
        code = str(row.get("Code", "")).strip()
        if code not in shares_map:
            continue
        close = to_float(row.get("ClosingPrice"))
        if close and close > 0:
            name, shares = shares_map[code]
            ranked.append((close * shares, code, name))

    ranked.sort(reverse=True)
    return [(code, name) for _, code, name in ranked[:top_n]]


def fetch_finmind_series(dataset: str, stock_id: str, start_date: str, token: str = "") -> list[dict[str, Any]]:
    params = urlencode({"dataset": dataset, "data_id": stock_id, "start_date": start_date})
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    payload = fetch_json_url(f"{FINMIND_URL}?{params}", headers=headers)
    return payload.get("data", [])


def extract_adjustment_events(rows: list[dict[str, Any]]) -> list[tuple[str, float]]:
    """從除權息／分割／減資／面額變更資料表提取 (事件日期, after/before 調整係數)。"""
    events: list[tuple[str, float]] = []
    for r in rows:
        d = str(r.get("date", "")).strip()
        before_p = to_float(r.get("before_price"))
        after_p = to_float(r.get("after_price"))
        if d and before_p and after_p and before_p > 0 and after_p > 0:
            events.append((d, after_p / before_p))
    return events


def apply_backward_adjustment(
    raw_prices: dict[str, float],
    events: list[tuple[str, float]],
) -> dict[str, float]:
    """
    向後復權（Backward Adjustment）：
    針對發生於日期 d_event 的除權息或分割事件，將所有 d < d_event 的歷史收盤價
    乘上 (after_price / before_price)，使事件前後價格序列連續無斷層。
    """
    if not raw_prices or not events:
        return dict(raw_prices)

    sorted_dates = sorted(raw_prices.keys())
    sorted_events = sorted(events, key=lambda x: x[0])

    adjusted: dict[str, float] = {}
    cum_factor = 1.0
    ev_idx = len(sorted_events) - 1

    for d in reversed(sorted_dates):
        while ev_idx >= 0 and sorted_events[ev_idx][0] > d:
            cum_factor *= sorted_events[ev_idx][1]
            ev_idx -= 1
        adjusted[d] = raw_prices[d] * cum_factor

    return adjusted


def has_unexplained_jump(adj_prices: dict[str, float]) -> bool:
    """偵測還原後是否仍有單日超過 ±35% 的異常跳空（可能為減資或面額變更）。"""
    dates = sorted(adj_prices.keys())
    for i in range(1, len(dates)):
        prev_p = adj_prices[dates[i - 1]]
        curr_p = adj_prices[dates[i]]
        if prev_p > 0:
            chg = (curr_p - prev_p) / prev_p
            if chg > 0.35 or chg < -0.35:
                return True
    return False


def fetch_adjusted_price_map(
    code: str,
    fetch_start: str,
    token: str = "",
    sleep_sec: float = 0.3,
) -> dict[str, float]:
    """抓取個股或 ETF 的收盤價並套用除權息與分割向後復權。"""
    px_rows = fetch_finmind_series("TaiwanStockPrice", code, fetch_start, token=token)
    time.sleep(sleep_sec)
    raw_prices: dict[str, float] = {}
    for r in px_rows:
        d = r.get("date")
        c = to_float(r.get("close"))
        if d and c and c > 0:
            raw_prices[d] = c

    if not raw_prices:
        return {}

    events: list[tuple[str, float]] = []
    for ds in ("TaiwanStockDividendResult", "TaiwanStockSplitPrice"):
        try:
            ev_rows = fetch_finmind_series(ds, code, fetch_start, token=token)
            events.extend(extract_adjustment_events(ev_rows))
            time.sleep(sleep_sec)
        except Exception:
            pass

    adj_prices = apply_backward_adjustment(raw_prices, events)

    if has_unexplained_jump(adj_prices):
        for ds in ("TaiwanStockCapitalReductionReferencePrice", "TaiwanStockParValueChange"):
            try:
                ev_rows = fetch_finmind_series(ds, code, fetch_start, token=token)
                events.extend(extract_adjustment_events(ev_rows))
                time.sleep(sleep_sec)
            except Exception:
                pass
        adj_prices = apply_backward_adjustment(raw_prices, events)

    return adj_prices


def run_backtest(
    stock_data: dict[str, dict[str, dict[str, float]]],
    benchmark_prices: dict[str, float],
    backtest_start_date: str,
    max_positions: int = 10,
    min_history_days: int = 240,
    cheap_pct: float = 25.0,
    exit_pct: float = 50.0,
    initial_capital: float = 1_000_000.0,
) -> dict[str, Any]:
    """執行無未來函數的每日投資組合回測（使用還原後收盤價）。"""
    all_dates = sorted(
        {
            d
            for series in stock_data.values()
            for d in series.keys()
            if d >= backtest_start_date
        }
    )
    if len(all_dates) < 20:
        raise RuntimeError("回測區間交易日過少，無法計算績效。")

    hist_pe_buffer: dict[str, list[float]] = {code: [] for code in stock_data}
    for code, series in stock_data.items():
        for d in sorted(series.keys()):
            if d < backtest_start_date:
                pe = series[d].get("per", 0.0)
                if 0 < pe <= 300:
                    hist_pe_buffer[code].append(pe)

    cash = initial_capital
    positions: dict[str, dict[str, Any]] = {}
    equity_curve: list[tuple[str, float]] = []
    closed_trades: list[dict[str, Any]] = []

    for d in all_dates:
        # 1. 檢查現有持股是否觸發賣出
        for code in list(positions.keys()):
            bar = stock_data[code].get(d)
            if not bar:
                continue
            price = bar["close"]
            pe = bar["per"]
            buf = hist_pe_buffer[code]

            should_sell = False
            if pe <= 0:
                should_sell = True
            elif len(buf) >= min_history_days:
                exit_pe = percentile(sorted(buf[-750:]), exit_pct)
                if pe >= exit_pe:
                    should_sell = True

            if should_sell:
                pos = positions.pop(code)
                proceeds = pos["shares"] * price * (1.0 - SELL_FEE_RATE)
                cash += proceeds
                pnl_pct = (proceeds - pos["cost_basis"]) / pos["cost_basis"] * 100.0
                closed_trades.append(
                    {
                        "code": code,
                        "entry_date": pos["entry_date"],
                        "exit_date": d,
                        "pnl_pct": pnl_pct,
                    }
                )

        # 2. 掃描當日符合偏低門檻 (PER <= P25) 的買進候選股
        if len(positions) < max_positions:
            buy_candidates: list[tuple[float, str, float]] = []
            for code, series in stock_data.items():
                if code in positions:
                    continue
                bar = series.get(d)
                if not bar:
                    continue
                price = bar["close"]
                pe = bar["per"]
                buf = hist_pe_buffer[code]
                if 0 < pe <= 300 and len(buf) >= min_history_days:
                    recent_sorted = sorted(buf[-750:])
                    p25 = percentile(recent_sorted, cheap_pct)
                    if pe <= p25:
                        discount = (p25 - pe) / p25
                        buy_candidates.append((discount, code, price))

            buy_candidates.sort(reverse=True)
            slots_open = max_positions - len(positions)
            for _, code, price in buy_candidates[:slots_open]:
                remaining_slots = max_positions - len(positions)
                alloc = cash / max(1, remaining_slots)
                if alloc < 10_000:
                    continue
                shares = (alloc * (1.0 - BUY_FEE_RATE)) / price
                cash -= alloc
                positions[code] = {
                    "shares": shares,
                    "entry_price": price,
                    "entry_date": d,
                    "cost_basis": alloc,
                }

        # 3. 盤後更新歷史 PE buffer
        for code, series in stock_data.items():
            bar = series.get(d)
            if bar and 0 < bar["per"] <= 300:
                hist_pe_buffer[code].append(bar["per"])

        # 4. 計算當日總資產淨值
        holdings_val = 0.0
        for code, pos in positions.items():
            bar = stock_data[code].get(d)
            if bar:
                pos["last_price"] = bar["close"]
            holdings_val += pos["shares"] * pos.get("last_price", pos["entry_price"])

        equity_curve.append((d, cash + holdings_val))

    final_equity = equity_curve[-1][1]
    total_return_pct = (final_equity - initial_capital) / initial_capital * 100.0
    years = max(0.1, len(all_dates) / 252.0)
    cagr_pct = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    peak = equity_curve[0][1]
    max_dd_pct = 0.0
    for _, eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (eq - peak) / peak * 100.0
        if dd < max_dd_pct:
            max_dd_pct = dd

    daily_rets = [
        (equity_curve[i][1] - equity_curve[i - 1][1]) / equity_curve[i - 1][1]
        for i in range(1, len(equity_curve))
    ]
    avg_ret = sum(daily_rets) / len(daily_rets)
    std_ret = math.sqrt(sum((r - avg_ret) ** 2 for r in daily_rets) / max(1, len(daily_rets) - 1))
    sharpe = ((avg_ret * 252.0 - 0.015) / (std_ret * math.sqrt(252.0))) if std_ret > 0 else 0.0

    win_trades = [t for t in closed_trades if t["pnl_pct"] > 0]
    win_rate_pct = (len(win_trades) / len(closed_trades) * 100.0) if closed_trades else 0.0

    # 基準 0050 買進持有績效（使用還原權息與分割後的股價）
    bench_dates = [d for d in all_dates if d in benchmark_prices]
    bench_total_pct = None
    bench_cagr_pct = None
    bench_mdd_pct = None
    if len(bench_dates) >= 20:
        b_start = benchmark_prices[bench_dates[0]]
        b_end = benchmark_prices[bench_dates[-1]]
        bench_total_pct = (b_end - b_start) / b_start * 100.0
        bench_cagr_pct = ((b_end / b_start) ** (1.0 / years) - 1.0) * 100.0
        b_peak = b_start
        b_mdd = 0.0
        for d in bench_dates:
            p = benchmark_prices[d]
            if p > b_peak:
                b_peak = p
            dd = (p - b_peak) / b_peak * 100.0
            if dd < b_mdd:
                b_mdd = dd
        bench_mdd_pct = b_mdd

    return {
        "start_date": all_dates[0],
        "end_date": all_dates[-1],
        "trading_days": len(all_dates),
        "initial_capital": initial_capital,
        "final_equity": final_equity,
        "total_return_pct": total_return_pct,
        "cagr_pct": cagr_pct,
        "max_dd_pct": max_dd_pct,
        "sharpe": sharpe,
        "total_trades": len(closed_trades),
        "open_positions": len(positions),
        "win_rate_pct": win_rate_pct,
        "bench_total_pct": bench_total_pct,
        "bench_cagr_pct": bench_cagr_pct,
        "bench_mdd_pct": bench_mdd_pct,
    }


def format_backtest_report(res: dict[str, Any], top_n: int, cheap_pct: float, exit_pct: float) -> str:
    b_tot = f"{res['bench_total_pct']:+.2f}%" if res["bench_total_pct"] is not None else "N/A"
    b_cagr = f"{res['bench_cagr_pct']:+.2f}%" if res["bench_cagr_pct"] is not None else "N/A"
    b_mdd = f"{res['bench_mdd_pct']:.2f}%" if res["bench_mdd_pct"] is not None else "N/A"

    return f"""## 台股歷史本益比偏低策略・回測績效報告（含除權息與分割還原）

- **測試樣本**：台股市值前 `{top_n}` 大上市普通股
- **回測期間**：`{res['start_date']}` ～ `{res['end_date']}`（共 `{res['trading_days']}` 個交易日）
- **進出場規則**：`PER ≤ 滾動 P{cheap_pct:.0f}` 買進 ｜ `PER ≥ 滾動 P{exit_pct:.0f}` 賣出（已計入手續費、0.3% 證交稅、除權息與分割減資還原）

| 績效指標 | 本益比偏低策略 | 0050 買進持有 (還原後對照) |
| :--- | ---: | ---: |
| 期末資產（期初 100 萬） | {res['final_equity']:,.0f} 元 | - |
| **總報酬率** | **{res['total_return_pct']:+.2f}%** | {b_tot} |
| **年化報酬率 (CAGR)** | **{res['cagr_pct']:+.2f}%** | {b_cagr} |
| **最大回撤 (Max DD)** | **{res['max_dd_pct']:.2f}%** | {b_mdd} |
| 夏普值 (Sharpe Ratio) | {res['sharpe']:.2f} | - |
| 已平倉交易次數 / 勝率 | {res['total_trades']} 次 / {res['win_rate_pct']:.1f}% | - |
| 期末未平倉持股數 | {res['open_positions']} 檔 | - |
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="台股歷史本益比偏低策略回測（含除權息與分割還原）")
    parser.add_argument("--top-n", type=int, default=50, help="回測市值前 N 大個股（無 Token 建議 <= 60）")
    parser.add_argument("--backtest-years", type=int, default=3, help="正式回測年數")
    parser.add_argument("--warmup-years", type=int, default=2, help="建立初始滾動本益比所需的暖機年數")
    parser.add_argument("--max-positions", type=int, default=10, help="最多同時持有幾檔")
    parser.add_argument("--cheap-pct", type=float, default=25.0, help="買進門檻百分位")
    parser.add_argument("--exit-pct", type=float, default=50.0, help="賣出門檻百分位")
    parser.add_argument("--sleep", type=float, default=0.3)
    parser.add_argument("--mock-json", type=Path, default=None)
    args = parser.parse_args()

    tw_now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    fetch_start = (tw_now - dt.timedelta(days=365 * (args.backtest_years + args.warmup_years))).strftime("%Y-%m-%d")
    bt_start = (tw_now - dt.timedelta(days=365 * args.backtest_years)).strftime("%Y-%m-%d")
    token = os.getenv("FINMIND_TOKEN", "").strip()

    stock_data: dict[str, dict[str, dict[str, float]]] = {}
    benchmark_prices: dict[str, float] = {}

    if args.mock_json:
        payload = json.loads(args.mock_json.read_text(encoding="utf-8"))
        stock_data = payload["stock_data"]
        benchmark_prices = payload["benchmark_prices"]
    else:
        top_list = get_top_market_cap_codes(args.top_n)
        for code, _ in top_list:
            try:
                per_rows = fetch_finmind_series("TaiwanStockPER", code, fetch_start, token=token)
                time.sleep(args.sleep)
                adj_prices = fetch_adjusted_price_map(code, fetch_start, token=token, sleep_sec=args.sleep)
            except Exception as exc:
                print(f"[警告] {code} 抓取失敗，略過：{exc}")
                continue

            per_by_date = {r["date"]: to_float(r.get("PER")) or 0.0 for r in per_rows if r.get("date")}
            series: dict[str, dict[str, float]] = {}
            for d, adj_c in adj_prices.items():
                if d in per_by_date:
                    series[d] = {"close": adj_c, "per": per_by_date[d]}
            if series:
                stock_data[code] = series

        try:
            benchmark_prices = fetch_adjusted_price_map("0050", bt_start, token=token, sleep_sec=args.sleep)
        except Exception as exc:
            print(f"[警告] 0050 基準資料抓取失敗：{exc}")

    res = run_backtest(
        stock_data=stock_data,
        benchmark_prices=benchmark_prices,
        backtest_start_date=bt_start,
        max_positions=args.max_positions,
        cheap_pct=args.cheap_pct,
        exit_pct=args.exit_pct,
    )
    report_md = format_backtest_report(res, args.top_n, args.cheap_pct, args.exit_pct)
    print(report_md)

    summary_file = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write(report_md + "\n")


if __name__ == "__main__":
    main()

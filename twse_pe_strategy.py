#!/usr/bin/env python3
"""
台股大盤本益比與預估本益比投資策略 (TWSE Market P/E & Forward P/E Strategy)
專為 GitHub Actions 自動化排程執行設計，串接臺灣證券交易所官方 OpenAPI（免費、免金鑰）。

策略公式：
1. 台股目前本益比 = 台股目前總市值 / 台股目前盈餘 (TTM)
2. 明年預估指標：
   - 標準定義「明年預估本益比 (Forward P/E)」 = 台股目前總市值 / 預估明年台股盈餘
   - 依提問公式「預估明年台股盈餘 / 台股總市值」 = 明年預估盈餘殖利率 (Forward Earnings Yield)
3. 列出三種估值情境門檻（偏低／正常／過高）與歷史最高、最低統計。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

TWSE_BASE = "https://openapi.twse.com.tw/v1"
USER_AGENT = "twse-pe-strategy-bot/1.1"

# 預設估值區間門檻（以明年預估本益比 Forward P/E 為準，可透過環境變數調整）
DEFAULT_CHEAP_PE = 14.0      # 1. 本益比偏低：< 14.0 倍
DEFAULT_FAIR_HIGH_PE = 18.0  # 2. 本益比正常：14.0 ~ 18.0 倍；3. 本益比過高：> 18.0 倍

# 台股大盤長期歷史本益比參考區間（供累積初期對照）
LONG_TERM_REF_LOW_PE = 13.0
LONG_TERM_REF_HIGH_PE = 23.0


def fetch_json(endpoint: str, timeout: int = 30) -> list[dict[str, Any]]:
    """從 TWSE OpenAPI 取得 JSON 陣列。"""
    url = f"{TWSE_BASE}{endpoint}"
    req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError(f"預期回傳 list，實際取得 {type(data).__name__}: {url}")
    return data


def to_float(value: Any) -> float | None:
    """安全轉換 TWSE 字串數值（排除空值、全形空白、'-' 等）。"""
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
    """篩選台股一般上市普通股（4 碼純數字，排除 ETF 00xx 與權證）。"""
    return bool(re.fullmatch(r"[1-9]\d{3}", code.strip()))


def compute_market_metrics(
    companies: list[dict[str, Any]],
    prices: list[dict[str, Any]],
    valuations: list[dict[str, Any]],
    revenues: list[dict[str, Any]] | None = None,
    custom_growth_rate: float | None = None,
) -> dict[str, Any]:
    """計算台股總市值、推算近四季總盈餘、目前本益比、明年預估盈餘與策略訊號。"""
    shares_map: dict[str, float] = {}
    for row in companies:
        code = str(row.get("公司代號", "")).strip()
        if not is_common_stock(code):
            continue
        shares = to_float(row.get("已發行普通股數或TDR原股發行股數"))
        if shares and shares > 0:
            shares_map[code] = shares

    price_map: dict[str, float] = {}
    trade_date = ""
    for row in prices:
        code = str(row.get("Code", "")).strip()
        if not is_common_stock(code):
            continue
        close = to_float(row.get("ClosingPrice"))
        if close and close > 0:
            price_map[code] = close
        if not trade_date and row.get("Date"):
            trade_date = str(row["Date"]).strip()

    pe_map: dict[str, float] = {}
    for row in valuations:
        code = str(row.get("Code", "")).strip()
        if not is_common_stock(code):
            continue
        pe = to_float(row.get("PEratio"))
        if pe and pe > 0:
            pe_map[code] = pe

    total_market_cap = 0.0
    total_ttm_earnings = 0.0
    counted_stocks = 0
    profitable_stocks = 0

    for code, shares in shares_map.items():
        close = price_map.get(code)
        if not close:
            continue
        mcap = close * shares
        total_market_cap += mcap
        counted_stocks += 1

        pe = pe_map.get(code)
        if pe and pe > 0:
            total_ttm_earnings += mcap / pe
            profitable_stocks += 1

    if total_ttm_earnings <= 0 or total_market_cap <= 0:
        raise RuntimeError("無法計算有效的總市值或總盈餘，請檢查資料來源。")

    auto_yoy_rate: float | None = None
    if revenues:
        curr_rev_sum = 0.0
        prev_rev_sum = 0.0
        for row in revenues:
            code = str(row.get("公司代號", "")).strip()
            if not is_common_stock(code):
                continue
            curr_rev = to_float(row.get("營業收入-當月營收"))
            prev_rev = to_float(row.get("營業收入-去年當月營收"))
            if curr_rev and prev_rev and prev_rev > 0:
                curr_rev_sum += curr_rev
                prev_rev_sum += prev_rev
        if prev_rev_sum > 0:
            auto_yoy_rate = (curr_rev_sum - prev_rev_sum) / prev_rev_sum

    if custom_growth_rate is not None:
        growth_rate = custom_growth_rate
        growth_source = "手動設定參數 (GROWTH_RATE)"
    elif auto_yoy_rate is not None:
        growth_rate = max(-0.30, min(0.50, auto_yoy_rate))
        growth_source = "上市全體最新月營收年增率 (t187ap05_L)"
    else:
        growth_rate = 0.08
        growth_source = "預設年成長率 (+8.0%)"

    current_pe = total_market_cap / total_ttm_earnings
    estimated_next_year_earnings = total_ttm_earnings * (1.0 + growth_rate)
    forward_pe = total_market_cap / estimated_next_year_earnings
    forward_earnings_yield = estimated_next_year_earnings / total_market_cap

    cheap_pe = float(os.getenv("CHEAP_PE", DEFAULT_CHEAP_PE))
    fair_high_pe = float(os.getenv("FAIR_HIGH_PE", DEFAULT_FAIR_HIGH_PE))
    signal, action = evaluate_strategy_signal(
        forward_pe=forward_pe,
        current_pe=current_pe,
        cheap_pe=cheap_pe,
        fair_high_pe=fair_high_pe,
    )

    return {
        "run_date": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d"),
        "twse_trade_date": trade_date or "N/A",
        "counted_stocks": counted_stocks,
        "profitable_stocks": profitable_stocks,
        "total_market_cap_ntd": total_market_cap,
        "total_market_cap_trillion": total_market_cap / 1e12,
        "total_ttm_earnings_trillion": total_ttm_earnings / 1e12,
        "current_pe": current_pe,
        "growth_rate_pct": growth_rate * 100.0,
        "growth_source": growth_source,
        "estimated_next_year_earnings_trillion": estimated_next_year_earnings / 1e12,
        "forward_pe": forward_pe,
        "forward_earnings_yield_pct": forward_earnings_yield * 100.0,
        "cheap_pe": cheap_pe,
        "fair_high_pe": fair_high_pe,
        "signal": signal,
        "action": action,
    }


def evaluate_strategy_signal(
    forward_pe: float,
    current_pe: float,
    cheap_pe: float,
    fair_high_pe: float,
) -> tuple[str, str]:
    """依據明年預估本益比區間產生操作建議。"""
    if forward_pe < cheap_pe:
        return (
            "1. 本益比偏低（買進／加碼訊號）",
            f"明年預估本益比 {forward_pe:.2f}x 低於 {cheap_pe:.1f}x，具安全邊際，建議分批加碼台股大盤（如 0050 / 006208）。",
        )
    if forward_pe <= fair_high_pe:
        return (
            "2. 本益比正常（持有／定期定額）",
            f"明年預估本益比 {forward_pe:.2f}x 位於 {cheap_pe:.1f}x–{fair_high_pe:.1f}x 正常區間，建議維持紀律定期定額或續抱。",
        )
    return (
        "3. 本益比過高（減碼／保留現金）",
        f"明年預估本益比 {forward_pe:.2f}x 高於 {fair_high_pe:.1f}x（目前本益比 {current_pe:.2f}x），建議停止單筆追高並分批調節部位。",
    )


def append_history_csv(result: dict[str, Any], csv_path: Path) -> list[dict[str, str]]:
    """將每日計算結果寫入 CSV 歷史紀錄（若同日已存在則覆寫更新），並回傳完整歷史清單。"""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_date",
        "twse_trade_date",
        "counted_stocks",
        "profitable_stocks",
        "total_market_cap_trillion",
        "total_ttm_earnings_trillion",
        "current_pe",
        "growth_rate_pct",
        "estimated_next_year_earnings_trillion",
        "forward_pe",
        "forward_earnings_yield_pct",
        "signal",
    ]
    existing_rows: list[dict[str, str]] = []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            existing_rows = [r for r in reader if r.get("run_date") != result["run_date"]]

    new_row = {k: (f"{result[k]:.4f}" if isinstance(result[k], float) else str(result[k])) for k in fieldnames}
    existing_rows.append(new_row)
    existing_rows.sort(key=lambda r: r["run_date"])

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows)

    return existing_rows


def summarize_history(history_rows: list[dict[str, str]]) -> dict[str, Any]:
    """從 data/history.csv 計算追蹤期間的本益比歷史最高與最低。"""
    valid_curr: list[tuple[float, str]] = []
    valid_fwd: list[tuple[float, str]] = []
    for row in history_rows:
        d = row.get("run_date", "")
        c_pe = to_float(row.get("current_pe"))
        f_pe = to_float(row.get("forward_pe"))
        if c_pe is not None:
            valid_curr.append((c_pe, d))
        if f_pe is not None:
            valid_fwd.append((f_pe, d))

    return {
        "days_tracked": len(history_rows),
        "curr_max": max(valid_curr, key=lambda x: x[0]) if valid_curr else None,
        "curr_min": min(valid_curr, key=lambda x: x[0]) if valid_curr else None,
        "fwd_max": max(valid_fwd, key=lambda x: x[0]) if valid_fwd else None,
        "fwd_min": min(valid_fwd, key=lambda x: x[0]) if valid_fwd else None,
    }


def format_markdown_report(result: dict[str, Any], history_stats: dict[str, Any]) -> str:
    """產生適合終端機與 GitHub Actions Step Summary 的 Markdown 報告。"""
    cheap_pe = result["cheap_pe"]
    fair_high_pe = result["fair_high_pe"]
    est_earn = result["estimated_next_year_earnings_trillion"]

    cheap_mcap = est_earn * cheap_pe
    high_mcap = est_earn * fair_high_pe

    curr_max_str = f"{history_stats['curr_max'][0]:.2f} 倍 ({history_stats['curr_max'][1]})" if history_stats["curr_max"] else "N/A"
    curr_min_str = f"{history_stats['curr_min'][0]:.2f} 倍 ({history_stats['curr_min'][1]})" if history_stats["curr_min"] else "N/A"
    fwd_max_str = f"{history_stats['fwd_max'][0]:.2f} 倍 ({history_stats['fwd_max'][1]})" if history_stats["fwd_max"] else "N/A"
    fwd_min_str = f"{history_stats['fwd_min'][0]:.2f} 倍 ({history_stats['fwd_min'][1]})" if history_stats["fwd_min"] else "N/A"

    return f"""## 台股大盤估值與預估本益比策略報告 ({result['run_date']})

- **資料交易日 (TWSE)**：`{result['twse_trade_date']}`
- **納入統計上市普通股**：`{result['counted_stocks']}` 檔（具正盈餘推算家數：`{result['profitable_stocks']}` 檔）

### 1. 核心計算結果

| 指標項目 | 數值 | 說明 |
| :--- | ---: | :--- |
| 台股目前總市值 | {result['total_market_cap_trillion']:.2f} 兆元 | 各上市普通股收盤價 × 已發行普通股數加總 |
| 台股目前盈餘 (TTM) | {result['total_ttm_earnings_trillion']:.2f} 兆元 | 依個股市值 ÷ 個股本益比推算加總 |
| **台股目前本益比 (Trailing P/E)** | **{result['current_pe']:.2f} 倍** | `目前總市值 ÷ 目前盈餘` |
| 明年盈餘成長率假設 | {result['growth_rate_pct']:+.2f}% | 來源：{result['growth_source']} |
| 預估明年台股盈餘 | {est_earn:.2f} 兆元 | `目前盈餘 × (1 + 成長率)` |
| **明年預估本益比 (Forward P/E)** | **{result['forward_pe']:.2f} 倍** | `目前總市值 ÷ 預估明年盈餘` |
| **明年預估盈餘 / 總市值 (E/P)** | **{result['forward_earnings_yield_pct']:.2f}%** | 盈餘殖利率（`預估明年盈餘 ÷ 總市值`） |

### 2. 三種本益比情境標準（以明年預估本益比計算）

| 情境分類 | 本益比門檻 | 對應台股總市值（依預估盈餘 {est_earn:.2f} 兆元） | 建議操作 |
| :--- | :---: | :---: | :--- |
| **1. 本益比偏低** | `< {cheap_pe:.1f} 倍` | `< {cheap_mcap:.2f} 兆元` | 具安全邊際，分批買進／加碼 |
| **2. 本益比正常** | `{cheap_pe:.1f} ~ {fair_high_pe:.1f} 倍` | `{cheap_mcap:.2f} ~ {high_mcap:.2f} 兆元` | 維持定期定額／續抱 |
| **3. 本益比過高** | `> {fair_high_pe:.1f} 倍` | `> {high_mcap:.2f} 兆元` | 停止追高，分批減碼／保留現金 |

### 3. 歷史最高與最低統計

- **本專案追蹤期間（共 `{history_stats['days_tracked']}` 個紀錄日）**：
  - 目前本益比：**歷史最高 `{curr_max_str}`** ｜ **歷史最低 `{curr_min_str}`**
  - 明年預估本益比：**歷史最高 `{fwd_max_str}`** ｜ **歷史最低 `{fwd_min_str}`**
- **台股大盤長期歷史參考區間**：約 `{LONG_TERM_REF_LOW_PE:.0f} 倍`（低估區）至 `{LONG_TERM_REF_HIGH_PE:.0f} 倍`（高檔區）。

### 4. 今日策略訊號：{result['signal']}

> {result['action']}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="台股總市值與預估本益比投資策略")
    parser.add_argument(
        "--growth-rate",
        type=float,
        default=float(os.getenv("GROWTH_RATE")) if os.getenv("GROWTH_RATE") else None,
        help="手動指定明年台股盈餘成長率（例如 0.10 代表 +10%%）；未指定時自動抓取全體上市月營收年增率",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("data/history.csv"),
        help="每日估值紀錄 CSV 輸出路徑",
    )
    parser.add_argument(
        "--mock-json",
        type=Path,
        default=None,
        help="離線測試用的本機 JSON 檔案（僅供測試驗證）",
    )
    args = parser.parse_args()

    if args.mock_json:
        payload = json.loads(args.mock_json.read_text(encoding="utf-8"))
        companies = payload["companies"]
        prices = payload["prices"]
        valuations = payload["valuations"]
        revenues = payload.get("revenues")
    else:
        companies = fetch_json("/opendata/t187ap03_L")
        prices = fetch_json("/exchangeReport/STOCK_DAY_ALL")
        valuations = fetch_json("/exchangeReport/BWIBBU_ALL")
        try:
            revenues = fetch_json("/opendata/t187ap05_L")
        except Exception:
            revenues = None

    result = compute_market_metrics(
        companies=companies,
        prices=prices,
        valuations=valuations,
        revenues=revenues,
        custom_growth_rate=args.growth_rate,
    )

    history_rows = append_history_csv(result, args.output_csv)
    history_stats = summarize_history(history_rows)
    report_md = format_markdown_report(result, history_stats)
    print(report_md)

    summary_file = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write(report_md + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
台股市值前 150 大個股・歷史本益比偏低提醒系統 (Top 150 TWSE Stocks Historical P/E Screener)
串接 TWSE OpenAPI（免費、免金鑰）與 FinMind TaiwanStockPER（免費額度內可匿名執行）。

功能：
1. 計算全體上市普通股總市值，篩選出市值前 150 大個股。
2. 抓取前 150 大個股過去 5 年每日歷史本益比（剔除 <= 0 虧損日）。
3. 串接 TWSE 月營收彙總表 (t187ap05_L)，計算最新月營收年增率 (YoY)。
4. 雙重濾網篩選偏低提醒名單：
   - 估值濾網：目前本益比 > 0（排除 TTM EPS 為負）且 <= 歷史 P25（目前股價 <= 便宜價）
   - 基本面濾網：最新月營收年增率 >= 0%（排除營收衰退股，避免低本益比陷阱）
5. 輸出至 GitHub Actions Summary 與 data/top150_pe_latest.csv。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

TWSE_BASE = "https://openapi.twse.com.tw/v1"
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
USER_AGENT = "twse-top150-pe-screener/1.2"

TOP_N = 150
DEFAULT_LOOKBACK_YEARS = 5
DEFAULT_CHEAP_PERCENTILE = 25.0  # 歷史第 25 百分位以下視為「本益比偏低（便宜區）」
DEFAULT_MIN_REV_YOY = 0.0        # 最新月營收年增率門檻（>= 0% 代表排除營收衰退股）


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
    """線性內插計算百分位數（p 介於 0 ~ 100）。"""
    if not sorted_vals:
        raise ValueError("空序列無法計算百分位數")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def build_revenue_yoy_map(revenues: list[dict[str, Any]]) -> dict[str, float]:
    """從 TWSE 月營收彙總表 (t187ap05_L) 計算各公司最新月營收年增率 (%)。"""
    yoy_map: dict[str, float] = {}
    for row in revenues:
        code = str(row.get("公司代號", "")).strip()
        if not is_common_stock(code):
            continue
        curr_rev = to_float(row.get("營業收入-當月營收"))
        prev_rev = to_float(row.get("營業收入-去年當月營收"))
        if curr_rev is not None and prev_rev is not None and prev_rev > 0:
            yoy_map[code] = ((curr_rev - prev_rev) / prev_rev) * 100.0
    return yoy_map


def get_top150_stocks(
    companies: list[dict[str, Any]],
    prices: list[dict[str, Any]],
    valuations: list[dict[str, Any]],
    rev_yoy_map: dict[str, float],
    top_n: int = TOP_N,
) -> tuple[str, list[dict[str, Any]]]:
    """依最新總市值排序取得台股前 N 大上市普通股。"""
    company_map: dict[str, dict[str, Any]] = {}
    for row in companies:
        code = str(row.get("公司代號", "")).strip()
        if not is_common_stock(code):
            continue
        shares = to_float(row.get("已發行普通股數或TDR原股發行股數"))
        if shares and shares > 0:
            company_map[code] = {
                "name": str(row.get("公司簡稱", code)).strip(),
                "shares": shares,
            }

    val_map: dict[str, dict[str, float | None]] = {}
    for row in valuations:
        code = str(row.get("Code", "")).strip()
        if is_common_stock(code):
            val_map[code] = {
                "pe": to_float(row.get("PEratio")),
                "dy": to_float(row.get("DividendYield")),
                "pb": to_float(row.get("PBratio")),
            }

    trade_date = ""
    candidates: list[dict[str, Any]] = []
    for row in prices:
        code = str(row.get("Code", "")).strip()
        if code not in company_map:
            continue
        close = to_float(row.get("ClosingPrice"))
        if not close or close <= 0:
            continue
        if not trade_date and row.get("Date"):
            trade_date = str(row["Date"]).strip()

        info = company_map[code]
        mcap = close * info["shares"]
        v = val_map.get(code, {})
        candidates.append(
            {
                "code": code,
                "name": info["name"],
                "close": close,
                "market_cap_billion": mcap / 1e9,
                "current_pe": v.get("pe"),
                "dividend_yield": v.get("dy"),
                "pb": v.get("pb"),
                "rev_yoy_pct": rev_yoy_map.get(code),
            }
        )

    candidates.sort(key=lambda x: x["market_cap_billion"], reverse=True)
    top_stocks = candidates[:top_n]
    for idx, item in enumerate(top_stocks, start=1):
        item["mcap_rank"] = idx
    return trade_date or "N/A", top_stocks


def fetch_finmind_pe_history(
    stock_id: str,
    start_date: str,
    token: str = "",
) -> list[float]:
    """從 FinMind 取得單一股票歷史正本益比清單。"""
    params = urlencode(
        {
            "dataset": "TaiwanStockPER",
            "data_id": stock_id,
            "start_date": start_date,
        }
    )
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    payload = fetch_json_url(f"{FINMIND_URL}?{params}", headers=headers)
    rows = payload.get("data", [])
    pe_values: list[float] = []
    for r in rows:
        pe = to_float(r.get("PER"))
        if pe is not None and 0 < pe <= 300:
            pe_values.append(pe)
    return pe_values


def analyze_stock_valuation(
    stock: dict[str, Any],
    hist_pes: list[float],
    cheap_percentile: float = DEFAULT_CHEAP_PERCENTILE,
    min_rev_yoy: float = DEFAULT_MIN_REV_YOY,
) -> dict[str, Any]:
    """結合個股目前本益比、歷史本益比分布與營收年增率，計算便宜價並篩選提醒名單。"""
    curr_pe = stock["current_pe"]
    close = stock["close"]
    rev_yoy = stock.get("rev_yoy_pct")
    valid_sorted = sorted(hist_pes)

    base = {
        **stock,
        "hist_samples": len(valid_sorted),
        "ttm_eps": (close / curr_pe) if (curr_pe and curr_pe > 0) else None,
        "hist_min_pe": None,
        "cheap_pe_p25": None,
        "fair_pe_median": None,
        "expensive_pe_p75": None,
        "hist_max_pe": None,
        "cheap_price": None,
        "fair_price": None,
        "pe_percentile": None,
        "discount_to_cheap_pct": None,
        "status": "資料不足／無正本益比",
        "is_cheap": False,
        "excluded_by_rev": False,
    }

    if not curr_pe or curr_pe <= 0 or len(valid_sorted) < 60:
        return base

    ttm_eps = close / curr_pe
    hist_min = valid_sorted[0]
    p25_pe = percentile(valid_sorted, cheap_percentile)
    median_pe = percentile(valid_sorted, 50.0)
    p75_pe = percentile(valid_sorted, 75.0)
    hist_max = valid_sorted[-1]

    cheap_price = ttm_eps * p25_pe
    fair_price = ttm_eps * median_pe
    rank_count = sum(1 for x in valid_sorted if x <= curr_pe)
    curr_pct = (rank_count / len(valid_sorted)) * 100.0
    discount_to_cheap_pct = ((cheap_price - close) / cheap_price) * 100.0

    pe_is_low = curr_pe <= p25_pe
    rev_ok = rev_yoy is not None and rev_yoy >= min_rev_yoy

    is_cheap = False
    excluded_by_rev = False
    if pe_is_low:
        if rev_ok:
            status = "偏低（便宜區且營收成長）"
            is_cheap = True
        else:
            status = "本益比偏低（營收衰退排除）"
            excluded_by_rev = True
    elif curr_pe <= p75_pe:
        status = "合理區間"
    else:
        status = "偏高"

    base.update(
        {
            "ttm_eps": ttm_eps,
            "hist_min_pe": hist_min,
            "cheap_pe_p25": p25_pe,
            "fair_pe_median": median_pe,
            "expensive_pe_p75": p75_pe,
            "hist_max_pe": hist_max,
            "cheap_price": cheap_price,
            "fair_price": fair_price,
            "pe_percentile": curr_pct,
            "discount_to_cheap_pct": discount_to_cheap_pct,
            "status": status,
            "is_cheap": is_cheap,
            "excluded_by_rev": excluded_by_rev,
        }
    )
    return base


def write_results_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "mcap_rank",
        "code",
        "name",
        "close",
        "market_cap_billion",
        "current_pe",
        "ttm_eps",
        "rev_yoy_pct",
        "cheap_price",
        "fair_price",
        "discount_to_cheap_pct",
        "pe_percentile",
        "hist_min_pe",
        "cheap_pe_p25",
        "fair_pe_median",
        "expensive_pe_p75",
        "hist_max_pe",
        "dividend_yield",
        "pb",
        "hist_samples",
        "status",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            formatted = {}
            for k in fieldnames:
                v = r.get(k)
                if isinstance(v, float):
                    formatted[k] = f"{v:.2f}"
                elif v is None:
                    formatted[k] = ""
                else:
                    formatted[k] = str(v)
            writer.writerow(formatted)


def format_markdown_report(
    run_date: str,
    trade_date: str,
    lookback_years: int,
    cheap_percentile: float,
    min_rev_yoy: float,
    analyzed: list[dict[str, Any]],
) -> str:
    cheap_list = [r for r in analyzed if r["is_cheap"]]
    cheap_list.sort(key=lambda x: x["pe_percentile"])
    excluded_list = [r for r in analyzed if r["excluded_by_rev"]]

    lines = [
        f"## 台股市值前 {len(analyzed)} 大・歷史本益比偏低提醒 ({run_date})",
        "",
        f"- **資料交易日 (TWSE)**：`{trade_date}`",
        f"- **篩選條件**：近 `{lookback_years}` 年本益比 `≤ P{cheap_percentile:.0f}`、TTM EPS > 0、且最新月營收年增率 `≥ {min_rev_yoy:+.1f}%`",
        f"- **今日通過雙重濾網家數**：**`{len(cheap_list)}` 檔**（另有 `{len(excluded_list)}` 檔本益比偏低但因營收衰退已排除）",
        "",
        "### 1. 本益比偏低且營收成長提醒名單",
        "",
    ]

    if not cheap_list:
        lines.append("> 今日市值前 150 大個股中，暫無同時符合「本益比偏低」與「營收未衰退」的個股。")
    else:
        lines.extend(
            [
                "| 市值排名 | 代號 | 名稱 | 收盤價 | 便宜價 (P25) | 合理價 (中位) | 折價空間 | 月營收 YoY | 目前 PE | 歷史 P25 / 中位 / 最低 | 百分位 | 殖利率 |",
                "| :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
            ]
        )
        for r in cheap_list:
            dy = f"{r['dividend_yield']:.2f}%" if r["dividend_yield"] is not None else "-"
            yoy = f"{r['rev_yoy_pct']:+.1f}%" if r["rev_yoy_pct"] is not None else "-"
            lines.append(
                f"| {r['mcap_rank']} | {r['code']} | {r['name']} | "
                f"{r['close']:.2f} | **{r['cheap_price']:.2f}** | {r['fair_price']:.2f} | "
                f"{r['discount_to_cheap_pct']:+.1f}% | {yoy} | {r['current_pe']:.2f} | "
                f"{r['cheap_pe_p25']:.1f} / {r['fair_pe_median']:.1f} / {r['hist_min_pe']:.1f} | "
                f"P{r['pe_percentile']:.0f} | {dy} |"
            )

    if excluded_list:
        excluded_names = "、".join(
            f"{r['code']} {r['name']} ({r['rev_yoy_pct']:+.1f}%)" if r["rev_yoy_pct"] is not None else f"{r['code']} {r['name']} (無營收資料)"
            for r in excluded_list[:15]
        )
        lines.extend(
            [
                "",
                "### 2. 已排除清單（本益比雖偏低，但最新月營收年減）",
                f"- {excluded_names}" + ("⋯等" if len(excluded_list) > 15 else ""),
            ]
        )

    lines.extend(
        [
            "",
            "### 3. 欄位與便宜價計算說明",
            "- **推算 TTM EPS**：`目前收盤價 ÷ 目前本益比`（僅保留正數，自動排除虧損股）。",
            f"- **便宜價 (P{cheap_percentile:.0f})**：`推算 TTM EPS × 過去 {lookback_years} 年第 {cheap_percentile:.0f} 百分位本益比`。",
            "- **合理價 (中位)**：`推算 TTM EPS × 過去 5 年中位數本益比`。",
            "- 完整 150 檔個股明細與排除原因皆已儲存於 `data/top150_pe_latest.csv`。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="台股市值前 150 大個股歷史本益比偏低提醒（含營收濾網）")
    parser.add_argument("--top-n", type=int, default=TOP_N)
    parser.add_argument("--years", type=int, default=DEFAULT_LOOKBACK_YEARS)
    parser.add_argument("--cheap-pct", type=float, default=DEFAULT_CHEAP_PERCENTILE)
    parser.add_argument("--min-rev-yoy", type=float, default=DEFAULT_MIN_REV_YOY, help="最低月營收年增率門檻 (%%)，預設 0.0 排除衰退")
    parser.add_argument("--sleep", type=float, default=0.3, help="每次呼叫 FinMind 的間隔秒數")
    parser.add_argument("--output-csv", type=Path, default=Path("data/top150_pe_latest.csv"))
    parser.add_argument("--mock-json", type=Path, default=None, help="離線測試用 JSON")
    args = parser.parse_args()

    tw_now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    run_date = tw_now.strftime("%Y-%m-%d")
    start_date = (tw_now - dt.timedelta(days=365 * args.years)).strftime("%Y-%m-%d")
    finmind_token = os.getenv("FINMIND_TOKEN", "").strip()

    if args.mock_json:
        payload = json.loads(args.mock_json.read_text(encoding="utf-8"))
        companies = payload["companies"]
        prices = payload["prices"]
        valuations = payload["valuations"]
        revenues = payload.get("revenues", [])
        mock_hist = payload["hist_pe"]
    else:
        companies = fetch_json_url(f"{TWSE_BASE}/opendata/t187ap03_L")
        prices = fetch_json_url(f"{TWSE_BASE}/exchangeReport/STOCK_DAY_ALL")
        valuations = fetch_json_url(f"{TWSE_BASE}/exchangeReport/BWIBBU_ALL")
        revenues = fetch_json_url(f"{TWSE_BASE}/opendata/t187ap05_L")
        mock_hist = None

    rev_yoy_map = build_revenue_yoy_map(revenues)
    trade_date, top_stocks = get_top150_stocks(
        companies, prices, valuations, rev_yoy_map=rev_yoy_map, top_n=args.top_n
    )

    analyzed: list[dict[str, Any]] = []
    for stock in top_stocks:
        code = stock["code"]
        if mock_hist is not None:
            hist_pes = mock_hist.get(code, [])
        else:
            try:
                hist_pes = fetch_finmind_pe_history(code, start_date=start_date, token=finmind_token)
            except Exception as exc:
                print(f"[警告] {code} 歷史本益比抓取失敗：{exc}")
                hist_pes = []
            time.sleep(args.sleep)

        analyzed.append(
            analyze_stock_valuation(
                stock,
                hist_pes,
                cheap_percentile=args.cheap_pct,
                min_rev_yoy=args.min_rev_yoy,
            )
        )

    write_results_csv(analyzed, args.output_csv)
    report_md = format_markdown_report(
        run_date=run_date,
        trade_date=trade_date,
        lookback_years=args.years,
        cheap_percentile=args.cheap_pct,
        min_rev_yoy=args.min_rev_yoy,
        analyzed=analyzed,
    )
    print(report_md)

    summary_file = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write(report_md)


if __name__ == "__main__":
    main()

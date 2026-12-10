name: 台股大盤本益比策略排程 (TWSE P/E Strategy)

on:
  schedule:
    # 台灣時間週一至週五 15:30（UTC 07:30）收盤資料更新後執行
    - cron: '30 7 * * 1-5'
  workflow_dispatch:
    inputs:
      growth_rate:
        description: '手動覆寫明年盈餘成長率（例如 0.10 代表 +10%，留空則自動依上市月營收 YoY 推估）'
        required: false
        default: ''

permissions:
  contents: write

jobs:
  run-strategy:
    runs-on: ubuntu-latest
    steps:
      - name: 簽出程式碼 (Checkout)
        uses: actions/checkout@v4

      - name: 設定 Python 環境
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: 執行台股大盤估值策略腳本
        env:
          GROWTH_RATE: ${{ github.event.inputs.growth_rate }}
          CHEAP_PE: '14.0'
          FAIR_HIGH_PE: '18.0'
        run: |
          python3 twse_pe_strategy.py

      - name: 執行市值前 150 大個股歷史本益比偏低篩選
        run: |
          python3 twse_top150_pe_screener.py

      - name: 自動提交每日紀錄至 data/
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
          git add data/history.csv data/top150_pe_latest.csv
          git diff --staged --quiet || git commit -m "chore: update TWSE P/E & top150 screener ($(date +%Y-%m-%d))"
          git push

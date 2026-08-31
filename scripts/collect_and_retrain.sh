#!/usr/bin/env bash
# collect_and_retrain.sh
#
# Collects a session of real Binance LOB data, merges it into the master
# dataset, and retrains the LSTM model.
#
# Usage:
#   ./scripts/collect_and_retrain.sh           # default: 30 min, then retrain
#   ./scripts/collect_and_retrain.sh --no-train # collect only, skip retrain
#   MINUTES=60 ./scripts/collect_and_retrain.sh # collect 60 min

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$SCRIPT_DIR/../backend"
DATA_DIR="$BACKEND_DIR/data"
MASTER_FILE="$DATA_DIR/master.jsonl"

MINUTES="${MINUTES:-30}"
RETRAIN=true
if [[ "${1:-}" == "--no-train" ]]; then
    RETRAIN=false
fi

echo "=============================="
echo "  QuantFin — Collect & Retrain"
echo "  $(date '+%Y-%m-%d %H:%M %Z')"
echo "=============================="

# Collect
echo ""
echo "[1/3] Collecting ${MINUTES} min of Binance LOB data…"
cd "$BACKEND_DIR"
python collect_data.py --minutes "$MINUTES"

# Merge all session files into master.jsonl
echo ""
echo "[2/3] Merging all session files into master.jsonl…"
# Sort by filename (timestamp-based names) to keep chronological order
find "$DATA_DIR" -name 'btcusdt_*.jsonl' | sort | xargs cat > "$MASTER_FILE"
TOTAL_LINES=$(wc -l < "$MASTER_FILE")
echo "  master.jsonl: ${TOTAL_LINES} snapshots across $(find "$DATA_DIR" -name 'btcusdt_*.jsonl' | wc -l | tr -d ' ') sessions"

# Retrain
if $RETRAIN; then
    echo ""
    echo "[3/3] Retraining LSTM on master.jsonl…"
    python train.py --source real --data "$MASTER_FILE" --epochs 40
    echo ""
    echo "Done. Model saved to models/ofi_weights.pt"
else
    echo ""
    echo "[3/3] Skipped retraining (--no-train)"
fi

echo ""
echo "Sessions in master.jsonl:"
NSESSIONS=$(find "$DATA_DIR" -name 'btcusdt_*.jsonl' | wc -l | tr -d ' ')
echo "  $NSESSIONS session files  |  ${TOTAL_LINES} total snapshots"
echo ""
echo "To download more historical data:"
echo "  cd $BACKEND_DIR && python download_historical.py --days 14 --end-date YYYY-MM-DD"

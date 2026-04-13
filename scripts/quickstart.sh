#!/bin/bash
# CR-Mem Quick Start

echo "🔮 CR-Mem Quick Start"
echo "===================="

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 not found"
    exit 1
fi

# Install deps (optional)
# pip install -r requirements.txt

echo ""
echo "Choose an option:"
echo "  1. Run Demo (scripts/demo.py)"
echo "  2. Run Tests (scripts/test_full.py)"
echo "  3. Start API Server (src/api.py)"
echo "  4. Run Benchmark (scripts/benchmark.py)"
echo "  5. CLI Interactive Mode"
echo ""

read -p "Enter choice [1-5]: " choice

case $choice in
    1) python3 scripts/demo.py ;;
    2) python3 scripts/test_full.py ;;
    3) python3 src/api.py ;;
    4) python3 scripts/benchmark.py ;;
    5) python3 -m src.cli interactive ;;
    *) echo "Invalid choice" ;;
esac

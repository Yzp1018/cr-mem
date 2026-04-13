#!/bin/bash
# CR-Mem 快速安装脚本

set -e

echo "🔧 安装 CR-Mem..."

# 创建虚拟环境 (可选)
# python3 -m venv venv
# source venv/bin/activate

# 安装依赖
echo "📦 安装依赖..."
pip install -r requirements.txt

# 创建必要目录
echo "📁 创建目录..."
mkdir -p checkpoints data logs results

echo "✅ 安装完成!"
echo ""
echo "快速开始:"
echo "  python scripts/demo.py          # 运行演示"
echo "  python -m src.cli interactive   # 交互模式"
echo "  python src/api.py               # 启动 API"
echo "  python scripts/train_mvp.py     # 训练模型"

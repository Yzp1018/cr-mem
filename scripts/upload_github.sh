#!/bin/bash
# CR-Mem 上传 GitHub 脚本

echo "🔮 CR-Mem 上传 GitHub"
echo "===================="

# 检查 gh 是否已登录
if ! gh auth status &>/dev/null; then
    echo "❌ 请先登录 GitHub:"
    echo "   gh auth login"
    echo ""
    echo "登录步骤:"
    echo "   1. gh auth login"
    echo "   2. 选择 GitHub.com"
    echo "   3. 选择 HTTPS"
    echo "   4. 登录 GitHub"
    echo "   5. 生成 token (repo 权限)"
    exit 1
fi

REPO_NAME="cr-mem"
echo "📁 当前目录: $(pwd)"

# 初始化 git (如果需要)
if [ ! -d .git ]; then
    echo "📦 初始化 Git 仓库..."
    git init
    
    # 创建 .gitignore
    cat > .gitignore << 'IG'
__pycache__/
*.pyc
*.pyo
*.egg-info/
dist/
build/
.venv/
venv/
*.log
.DS_Store
IG

    git add .
    git commit -m "Initial commit: CR-Mem cognitive memory architecture"
fi

# 检查远程仓库
if ! git remote -v | grep -q origin; then
    echo "🔗 创建 GitHub 仓库..."
    gh repo create $REPO_NAME --public --source=. --description "CR-Mem: 认知重构记忆架构 - Neural memory system with 6 modules" --push
else
    echo "📤 推送到 GitHub..."
    git push -u origin main
fi

echo ""
echo "✅ 完成! 仓库地址:"
echo "   https://github.com/$(gh api user --jq '.login')/$REPO_NAME"

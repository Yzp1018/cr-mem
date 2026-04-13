# Changelog

## [0.1.0] - 2026-04-13

### Added
- 六大核心模块完整实现
  - MetaCognitiveController (元认知调控器)
  - ProbabilisticEncoder (概率模糊编码器)
  - ModernHopfieldLayer (吸引子存储)
  - DiffusionGNNLayer (扩散激活网络)
  - GenerativeReconstructor (生成式重构器)
  - ReconsolidationLoop (在线重固化回路)
- 完整 CRMemorySystem 核心系统
- MemoryAgent 对话接口
- LangChain/MemGPT 集成适配器
- 多模态记忆支持 (文本/图像/音频)
- CLI 交互界面
- Web API 服务器
- Docker 支持
- 训练脚本 (MVP)
- 评估脚本

### Architecture
- 概率分布表征 N(μ, Σ) 替代固定向量
- Hopfield 吸引子匹配 + GNN 扩散激活
- 生成式重构而非静态回放
- 检索触发重固化，动态演化

## [0.0.1] - 2026-04-03

### Initial Draft
- 架构设计文档
- 核心概念验证

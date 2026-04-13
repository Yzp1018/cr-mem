#!/usr/bin/env python3
"""
CR-Mem 演示脚本 - 快速验证核心功能
"""
import torch
import sys
sys.path.insert(0, '.')

from src.core import CRMemorySystem, MemoryAgent
from src.modules import (
    MetaCognitiveController,
    ProbabilisticEncoder,
    ModernHopfieldLayer,
    DiffusionGNNLayer,
    GenerativeReconstructor,
    ReconsolidationLoop,
)


def demo_probabilistic_encoder():
    """演示概率模糊编码器"""
    print("\n" + "="*50)
    print("1. 概率模糊编码器 (Probabilistic Encoder)")
    print("="*50)
    
    encoder = ProbabilisticEncoder(input_dim=256, latent_dim=128)
    
    # 模拟输入
    x = torch.randn(2, 256)
    
    # 编码（新记忆，模糊）
    z, info = encoder.encode(x, time_decay=0.0, usage_count=1.0)
    print(f"新记忆 - 方差: {info['log_var'].mean().item():.4f} (较大，模糊)")
    
    # 编码（旧记忆，多次提取）
    z, info = encoder.encode(x, time_decay=0.5, usage_count=10.0)
    print(f"旧记忆 - 方差: {info['log_var'].mean().item():.4f} (较小，较清晰)")
    
    print("✅ 概率编码演示完成")


def demo_hopfield():
    """演示 Hopfield 吸引子"""
    print("\n" + "="*50)
    print("2. Hopfield 吸引子存储")
    print("="*50)
    
    hopfield = ModernHopfieldLayer(embedding_dim=128, num_patterns=100)
    
    # 存储模式
    patterns = torch.randn(10, 128)
    hopfield.store_patterns(patterns, salience=torch.ones(10) * 0.8)
    print(f"已存储 {hopfield.pattern_count} 个记忆模式")
    
    # 检索
    query = patterns[0] + torch.randn(1, 128) * 0.2  # 带噪声的查询
    result = hopfield(query.unsqueeze(0), top_k=3)
    
    print(f"检索 Top-3 能量: {result['scores'].squeeze().tolist()}")
    print(f"能量间隙: {result['energy_gap'].item():.4f} (越大越确定)")
    
    print("✅ Hopfield 演示完成")


def demo_meta_controller():
    """演示元认知控制器"""
    print("\n" + "="*50)
    print("3. 元认知控制器 (Meta-Cognitive Controller)")
    print("="*50)
    
    controller = MetaCognitiveController(hidden_dim=256)
    
    # 模拟查询
    query = torch.randn(1, 256)
    
    # 获取调控决策
    ctrl = controller(query)
    
    task_types = ["情景记忆", "语义记忆", "程序记忆", "工作记忆"]
    task_idx = ctrl["task_type"].argmax(dim=-1).item()
    
    print(f"任务类型: {task_types[task_idx]}")
    print(f"检索深度: {ctrl['retrieval_depth'].item():.2f}")
    print(f"置信度: {ctrl['confidence'].item():.2f}")
    print(f"情感强度: {ctrl['affective_strength'].item():.2f}")
    
    print("✅ 元认知控制器演示完成")


def demo_reconsolidation():
    """演示重固化回路"""
    print("\n" + "="*50)
    print("4. 在线重固化回路 (Reconsolidation)")
    print("="*50)
    
    reconsolidation = ReconsolidationLoop(embedding_dim=128)
    
    # 模拟被提取的记忆
    memories = [
        {
            "id": "mem_1",
            "mu": torch.randn(128),
            "log_var": torch.zeros(128),
            "salience": 0.5,
            "usage_count": 5,
        }
    ]
    
    # 确认反馈 → 强化
    updates = reconsolidation.forward(
        memories, 
        user_feedback="confirmed",
        affective_signal=torch.tensor([0.5])
    )
    print(f"确认反馈 → 产生 {len(updates)} 个更新指令")
    print(f"  操作: {updates[0].action if updates else 'none'}")
    
    # 纠正反馈 → 修改
    new_emb = torch.randn(128)
    updates = reconsolidation.forward(
        memories,
        user_feedback="corrected",
        query_embedding=new_emb,
    )
    print(f"纠正反馈 → 产生 {len(updates)} 个更新指令")
    print(f"  操作: {updates[0].action if updates else 'none'}")
    
    print("✅ 重固化回路演示完成")


def demo_full_system():
    """演示完整系统"""
    print("\n" + "="*50)
    print("5. 完整 CR-Mem 系统")
    print("="*50)
    
    # 初始化系统
    system = CRMemorySystem(
        embedding_dim=256,
        latent_dim=128,
        vocab_size=10000,
    )
    
    # 添加记忆
    memories = [
        ("去年夏天去了青岛海边", "episodic"),
        ("Python是一种编程语言", "semantic"),
        ("骑自行车的方法", "procedural"),
    ]
    
    for content, mtype in memories:
        emb = torch.randn(1, 256)
        mem_id = system.add_memory(content, emb, mtype, salience=0.7)
        print(f"添加记忆: {content[:20]}... -> {mem_id}")
    
    # 检索
    query = torch.randn(1, 256)
    results = system.retrieve(query, top_k=3)
    
    print(f"\n检索到 {len(results)} 个结果:")
    for r in results:
        print(f"  - {r.content[:30]}... (置信度: {r.confidence:.2f})")
    
    # 重固化
    if results:
        update_result = system.reconsolidate(
            results, 
            user_feedback="confirmed"
        )
        print(f"\n重固化更新: {update_result}")
    
    print("\n✅ 完整系统演示完成")


def demo_memory_agent():
    """演示 MemoryAgent 对话接口"""
    print("\n" + "="*50)
    print("6. MemoryAgent 对话接口")
    print("="*50)
    
    agent = MemoryAgent(device="cpu")
    
    # 存储记忆
    agent.store("我爱吃火锅", "episodic")
    agent.store("今天天气很好", "episodic")
    agent.store("Python是动态语言", "semantic")
    
    print("已存储 3 条记忆")
    
    # 统计
    stats = agent.get_memory_stats()
    print(f"记忆统计: {stats}")
    
    print("✅ MemoryAgent 演示完成")


def main():
    print("\n" + "🔮"*25)
    print("   CR-Mem 认知重构记忆架构 - 演示")
    print("🔮"*25)
    
    # 各模块演示
    demo_probabilistic_encoder()
    demo_hopfield()
    demo_meta_controller()
    demo_reconsolidation()
    demo_full_system()
    demo_memory_agent()
    
    print("\n" + "="*50)
    print("🎉 所有演示完成！")
    print("="*50)
    print("""
下一步:
1. 运行训练: python scripts/train_mvp.py
2. 扩展更多模块
3. 接入真实 LLM 和向量数据库
""")


if __name__ == "__main__":
    main()

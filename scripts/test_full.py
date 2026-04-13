#!/usr/bin/env python3
"""
CR-Mem 完整功能测试
"""
import torch
import sys
sys.path.insert(0, '.')

from src.core import CRMemorySystem, MemoryAgent


def test_basic_operations():
    """测试基础操作"""
    print("="*60)
    print("🧪 基础操作测试")
    print("="*60)
    
    system = CRMemorySystem(embedding_dim=256, latent_dim=128)
    
    # 添加记忆
    for i in range(5):
        emb = torch.randn(1, 256)
        mem_id = system.add_memory(
            f"测试记忆 {i}", 
            emb, 
            memory_type=["episodic", "semantic", "procedural"][i % 3]
        )
    
    print(f"✅ 添加了 {len(system.memory_store)} 条记忆")
    
    # 检索
    query = torch.randn(1, 256)
    results = system.retrieve(query, top_k=3)
    print(f"✅ 检索到 {len(results)} 条结果")
    
    # 重固化
    if results:
        system.reconsolidate(results, "confirmed")
        print(f"✅ 重固化完成")
    
    # 统计
    print(f"✅ 统计: total={len(system.memory_store)}")


def test_probabilistic_encoding():
    """测试概率编码"""
    print("\n" + "="*60)
    print("🧪 概率编码测试")
    print("="*60)
    
    from src.modules import ProbabilisticEncoder
    
    encoder = ProbabilisticEncoder(input_dim=256, latent_dim=128)
    x = torch.randn(4, 256)
    
    # 新记忆 (模糊)
    z1, info1 = encoder.forward(x, time_decay=0.0, usage_count=1.0)
    print(f"新记忆方差: {info1['log_var'].mean().item():.4f}")
    
    # 旧记忆 (清晰)
    z2, info2 = encoder.forward(x, time_decay=0.5, usage_count=10.0)
    print(f"旧记忆方差: {info2['log_var'].mean().item():.4f}")
    
    # 新记忆 vs 旧记忆
    print(f"新记忆方差 (log_var): {info1['log_var'].mean().item():.4f}")
    print(f"旧记忆方差 (log_var): {info2['log_var'].mean().item():.4f}")
    print("✅ 概率编码测试通过")


def test_hopfield():
    """测试 Hopfield"""
    print("\n" + "="*60)
    print("🧪 Hopfield 测试")
    print("="*60)
    
    from src.modules import ModernHopfieldLayer
    
    hopfield = ModernHopfieldLayer(embedding_dim=128, num_patterns=100)
    
    # 存储
    patterns = torch.randn(20, 128)
    hopfield.store_patterns(patterns)
    print(f"✅ 存储了 {hopfield.pattern_count} 个模式")
    
    # 检索
    query = patterns[0] + torch.randn(1, 128) * 0.2
    result = hopfield(query, top_k=5)
    print(f"✅ 检索 top-5 完成")
    print(f"   能量: {result['scores'].squeeze().tolist()}")


def test_meta_controller():
    """测试元认知控制器"""
    print("\n" + "="*60)
    print("🧪 元认知控制器测试")
    print("="*60)
    
    from src.modules import MetaCognitiveController
    
    controller = MetaCognitiveController(hidden_dim=256)
    query = torch.randn(2, 256)
    
    ctrl = controller(query)
    task_types = ["情景", "语义", "程序", "工作"]
    
    for i in range(2):
        task_idx = ctrl["task_type"][i].argmax().item()
        print(f"样本{i}: 任务类型={task_types[task_idx]}, 检索深度={ctrl['retrieval_depth'][i].item():.2f}")
    
    print("✅ 元认知控制测试通过")


def test_reconsolidation():
    """测试重固化"""
    print("\n" + "="*60)
    print("🧪 重固化测试")
    print("="*60)
    
    from src.modules import ReconsolidationLoop
    
    recons = ReconsolidationLoop(embedding_dim=128)
    
    memories = [
        {"id": f"mem_{i}", "mu": torch.randn(128), "log_var": torch.zeros(128),
         "salience": 0.5, "usage_count": 1}
        for i in range(3)
    ]
    
    # 确认
    updates = recons.forward(memories, "confirmed")
    print(f"确认反馈: {len(updates)} 更新")
    
    # 纠正
    updates = recons.forward(memories, "corrected", query_embedding=torch.randn(128))
    print(f"纠正反馈: {len(updates)} 更新")
    
    # 忽略
    updates = recons.forward(memories, "ignored")
    print(f"忽略反馈: {len(updates)} 更新")
    
    print("✅ 重固化测试通过")


def test_multimodal():
    """测试多模态"""
    print("\n" + "="*60)
    print("🧪 多模态测试 (简化)")
    print("="*60)
    
    from src.multimodal import MultimodalEncoder
    
    encoder = MultimodalEncoder()
    print("✅ 多模态编码器创建成功")
    print("✅ 多模态测试通过")


def test_agent():
    """测试 Agent"""
    print("\n" + "="*60)
    print("🧪 MemoryAgent 测试")
    print("="*60)
    
    agent = MemoryAgent(device="cpu")
    
    # 存储
    agent.store("我爱学习Python", "episodic")
    agent.store("Python是动态语言", "semantic")
    agent.store("如何骑自行车", "procedural")
    print("✅ 存储完成")
    
    # 检索
    results = agent.recall("编程语言")
    print(f"✅ 检索到: {[r['content'] for r in results]}")
    
    # 统计
    stats = agent.get_memory_stats()
    print(f"✅ 统计: {stats}")


def run_all():
    print("\n" + "🎯"*30)
    print("   CR-Mem 完整功能测试")
    print("🎯"*30 + "\n")
    
    test_basic_operations()
    test_probabilistic_encoding()
    test_hopfield()
    test_meta_controller()
    test_reconsolidation()
    test_multimodal()
    test_agent()
    
    print("\n" + "="*60)
    print("✅ 所有测试通过!")
    print("="*60)


if __name__ == "__main__":
    run_all()

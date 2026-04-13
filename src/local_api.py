#!/usr/bin/env python3
"""
CR-Mem 本地模拟 API (无需 Flask，直接交互)
"""
import torch
import sys
sys.path.insert(0, '.')

from src.core import MemoryAgent

class LocalAPI:
    """本地 API (模拟 Flask API)"""
    
    def __init__(self):
        self.agent = MemoryAgent(device="cpu")
        self.memories = {}
    
    def memory_add(self, content: str, mem_type: str = "episodic") -> dict:
        mem_id = self.agent.store(content, mem_type)
        self.memories[mem_id] = {"content": content, "type": mem_type}
        return {"id": mem_id}
    
    def memory_get(self, mem_id: str) -> dict:
        return self.memories.get(mem_id, {"error": "Not found"})
    
    def recall(self, query: str, top_k: int = 5) -> list:
        results = self.agent.recall(query, top_k=top_k)
        return results
    
    def remember(self, query: str, feedback: str, correction: str = None) -> dict:
        return self.agent.remember_with_feedback(query, feedback, correction)
    
    def stats(self) -> dict:
        return self.agent.get_memory_stats()


def demo_local_api():
    """演示本地 API"""
    print("\n" + "="*50)
    print("🌐 CR-Mem 本地 API 演示")
    print("="*50)
    
    api = LocalAPI()
    
    # 添加记忆
    print("\n1. 添加记忆:")
    r1 = api.memory_add("昨天吃了火锅", "episodic")
    print(f"   添加: {r1}")
    
    r2 = api.memory_add("Python是一种编程语言", "semantic")
    print(f"   添加: {r2}")
    
    r3 = api.memory_add("骑自行车需要平衡", "procedural")
    print(f"   添加: {r3}")
    
    # 检索
    print("\n2. 检索记忆:")
    results = api.recall("编程")
    for r in results:
        print(f"   - {r['content']} (置信度: {r['confidence']:.2f})")
    
    # 统计
    print("\n3. 统计:")
    stats = api.stats()
    print(f"   {stats}")
    
    # 带反馈的记忆
    print("\n4. 带反馈的记忆:")
    result = api.remember("昨天吃了火锅", "confirmed")
    print(f"   确认反馈: {result}")
    
    print("\n✅ 本地 API 演示完成")


if __name__ == "__main__":
    demo_local_api()

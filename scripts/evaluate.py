"""
CR-Mem 评估脚本
测试记忆系统的各项指标
"""
import torch
import numpy as np
from typing import List, Dict
import json
from pathlib import Path
import sys
sys.path.insert(0, '.')

from src.core import CRMemorySystem
from src.modules import ProbabilisticEncoder, ModernHopfieldLayer, ReconsolidationLoop


class MemoryEvaluator:
    """记忆系统评估器"""
    
    def __init__(self, system: CRMemorySystem):
        self.system = system
        self.results = {}
    
    def evaluate_retrieval_accuracy(self, n_tests: int = 100) -> Dict:
        """评估检索准确率"""
        correct = 0
        
        for _ in range(n_tests):
            # 添加记忆
            content = f"test_memory_{_}"
            emb = torch.randn(1, 256)
            mem_id = self.system.add_memory(content, emb)
            
            # 用相同/相似 embedding 检索
            query_emb = emb + torch.randn(1, 256) * 0.1
            results = self.system.retrieve(query_emb, top_k=1)
            
            if results and results[0].memory_id == mem_id:
                correct += 1
        
        accuracy = correct / n_tests
        self.results["retrieval_accuracy"] = accuracy
        return {"accuracy": accuracy, "correct": correct, "total": n_tests}
    
    def evaluate_confidence_calibration(self, n_tests: int = 50) -> Dict:
        """评估置信度校准"""
        confidence_errors = []
        
        for i in range(n_tests):
            # 添加记忆
            emb = torch.randn(1, 256)
            mem_id = self.system.add_memory(f"memory_{i}", emb)
            
            # 检索
            results = self.system.retrieve(emb, top_k=1)
            
            if results:
                confidence = results[0].confidence
                error = abs(1.0 - confidence)
                confidence_errors.append(error)
        
        mean_error = np.mean(confidence_errors)
        self.results["confidence_calibration"] = mean_error
        return {"mean_error": mean_error, "lower_is_better": True}
    
    def evaluate_reconsolidation(self, n_tests: int = 30) -> Dict:
        """评估重固化效果"""
        strengthened = 0
        
        for i in range(n_tests):
            # 添加记忆
            emb = torch.randn(1, 256)
            mem_id = self.system.add_memory(f"memory_{i}", emb)
            
            # 检索
            results = self.system.retrieve(emb, top_k=1)
            
            # 确认反馈 → 重固化
            self.system.reconsolidate(results, "confirmed")
            
            # 检查显著性是否提升
            mem = self.system.memory_store.get(mem_id)
            if mem and mem.salience > 0.5:
                strengthened += 1
        
        rate = strengthened / n_tests
        self.results["reconsolidation_strengthen_rate"] = rate
        return {"strengthen_rate": rate}
    
    def run_all(self) -> Dict:
        print("🧪 CR-Mem 评估\n")
        
        print("1. 检索准确率...")
        r1 = self.evaluate_retrieval_accuracy(50)
        print(f"   准确率: {r1['accuracy']:.2%}")
        
        print("\n2. 置信度校准...")
        r2 = self.evaluate_confidence_calibration(30)
        print(f"   平均误差: {r2['mean_error']:.4f}")
        
        print("\n3. 重固化效果...")
        r3 = self.evaluate_reconsolidation(20)
        print(f"   强化率: {r3['strengthen_rate']:.2%}")
        
        print("\n" + "="*40)
        return self.results


def main():
    system = CRMemorySystem(embedding_dim=256, latent_dim=128)
    evaluator = MemoryEvaluator(system)
    results = evaluator.run_all()
    
    Path("results").mkdir(exist_ok=True)
    with open("results/evaluation.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"结果已保存")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
CR-Mem 性能基准测试
"""
import time
import torch
import numpy as np
import sys
sys.path.insert(0, '.')

from src.core import CRMemorySystem


class Benchmark:
    """性能基准测试"""
    
    def __init__(self, system: CRMemorySystem):
        self.system = system
        self.results = {}
    
    def benchmark_add_memory(self, n: int = 1000) -> dict:
        """测试添加记忆速度"""
        times = []
        
        for i in range(n):
            start = time.perf_counter()
            emb = torch.randn(1, 256)
            self.system.add_memory(f"memory_{i}", emb)
            times.append(time.perf_counter() - start)
        
        return {
            "total_time": sum(times),
            "avg_time": np.mean(times),
            "throughput": n / sum(times),
        }
    
    def benchmark_retrieval(self, n: int = 100, top_k: int = 10) -> dict:
        """测试检索速度"""
        # 先添加足够记忆
        for i in range(100):
            emb = torch.randn(1, 256)
            self.system.add_memory(f"bench_mem_{i}", emb)
        
        times = []
        
        for i in range(n):
            query = torch.randn(1, 256)
            start = time.perf_counter()
            self.system.retrieve(query, top_k=top_k)
            times.append(time.perf_counter() - start)
        
        return {
            "total_time": sum(times),
            "avg_time": np.mean(times),
            "p50": np.percentile(times, 50),
            "p95": np.percentile(times, 95),
            "p99": np.percentile(times, 99),
        }
    
    def benchmark_reconsolidation(self, n: int = 50) -> dict:
        """测试重固化速度"""
        # 添加记忆并检索
        for i in range(20):
            emb = torch.randn(1, 256)
            self.system.add_memory(f"recon_{i}", emb)
        
        times = []
        
        for i in range(n):
            query = torch.randn(1, 256)
            results = self.system.retrieve(query, top_k=3)
            
            start = time.perf_counter()
            self.system.reconsolidate(results, "confirmed")
            times.append(time.perf_counter() - start)
        
        return {
            "total_time": sum(times),
            "avg_time": np.mean(times),
        }
    
    def benchmark_throughput(self, duration: float = 5.0) -> dict:
        """测试持续吞吐量"""
        count = 0
        start = time.perf_counter()
        
        while time.perf_counter() - start < duration:
            emb = torch.randn(1, 256)
            self.system.add_memory(f"tp_{count}", emb)
            count += 1
        
        elapsed = time.perf_counter() - start
        
        return {
            "total_ops": count,
            "throughput": count / elapsed,
            "elapsed": elapsed,
        }
    
    def run_all(self) -> dict:
        """运行所有基准测试"""
        print("🚀 CR-Mem 性能基准测试\n")
        
        print("1. 添加记忆 (1000 次)...")
        r1 = self.benchmark_add_memory(1000)
        print(f"   平均: {r1['avg_time']*1000:.2f}ms, 吞吐: {r1['throughput']:.1f}/s")
        
        print("\n2. 检索 (100 次, top_k=10)...")
        r2 = self.benchmark_retrieval(100)
        print(f"   平均: {r2['avg_time']*1000:.2f}ms, P95: {r2['p95']*1000:.2f}ms")
        
        print("\n3. 重固化 (50 次)...")
        r3 = self.benchmark_reconsolidation(50)
        print(f"   平均: {r3['avg_time']*1000:.2f}ms")
        
        print("\n4. 持续吞吐 (5秒)...")
        r4 = self.benchmark_throughput(5.0)
        print(f"   吞吐量: {r4['throughput']:.1f} ops/s")
        
        print("\n" + "="*50)
        
        return {
            "add_memory": r1,
            "retrieval": r2,
            "reconsolidation": r3,
            "throughput": r4,
        }


def main():
    system = CRMemorySystem(embedding_dim=256, latent_dim=128)
    bench = Benchmark(system)
    results = bench.run_all()
    
    print("✅ 基准测试完成")


if __name__ == "__main__":
    main()

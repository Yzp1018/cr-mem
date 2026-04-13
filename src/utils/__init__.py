"""
CR-Mem 工具函数
"""
import torch
import numpy as np
from typing import List, Dict, Tuple
import json
from pathlib import Path


def set_random_seed(seed: int = 42):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """计算余弦相似度"""
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def euclidean_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """计算欧氏距离"""
    return torch.norm(a - b, dim=-1)


def memory_to_json(mem: dict, path: str):
    """保存记忆到 JSON"""
    def convert(obj):
        if isinstance(obj, torch.Tensor):
            return obj.cpu().numpy().tolist()
        return obj
    
    with open(path, 'w') as f:
        json.dump({k: convert(v) for k, v in mem.items()}, f, indent=2)


def json_to_memory(path: str) -> dict:
    """从 JSON 加载记忆"""
    with open(path, 'r') as f:
        return json.load(f)


class MetricsTracker:
    """指标跟踪器"""
    
    def __init__(self):
        self.metrics = {}
    
    def update(self, name: str, value: float):
        if name not in self.metrics:
            self.metrics[name] = []
        self.metrics[name].append(value)
    
    def get(self, name: str) -> Dict:
        values = self.metrics.get(name, [])
        return {
            "mean": np.mean(values) if values else 0,
            "std": np.std(values) if values else 0,
            "min": np.min(values) if values else 0,
            "max": np.max(values) if values else 0,
        }
    
    def summary(self) -> Dict:
        return {name: self.get(name) for name in self.metrics}


class MemoryVisualizer:
    """记忆可视化工具"""
    
    @staticmethod
    def plot_memory_distribution(memory_store: Dict, save_path: str = None):
        """绘制记忆分布图 (ASCII 版本)"""
        saliences = [m.salience for m in memory_store.values()]
        
        print("\n记忆显著性分布:")
        bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
        for i in range(len(bins) - 1):
            count = sum(1 for s in saliences if bins[i] <= s < bins[i+1])
            bar = "█" * (count // max(1, len(saliences) // 20))
            print(f"  {bins[i]:.1f}-{bins[i+1]:.1f}: {bar} ({count})")
    
    @staticmethod
    def print_memory_tree(memory_store: Dict, causal_graph):
        """打印记忆树"""
        print("\n记忆网络结构:")
        
        # 按类型分组
        by_type = {}
        for mem in memory_store.values():
            if mem.memory_type not in by_type:
                by_type[mem.memory_type] = []
            by_type[mem.memory_type].append(mem)
        
        for mtype, mems in by_type.items():
            print(f"\n📁 {mtype.upper()} ({len(mems)} 个):")
            for mem in mems[:5]:  # 只显示前5个
                print(f"  • {mem.content[:40]}...")
            if len(mems) > 5:
                print(f"  ... 还有 {len(mems)-5} 个")

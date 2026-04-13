"""
CR-Mem 数据导出/导入工具
"""
import json
import torch
from pathlib import Path
from typing import Dict, List
import sys
sys.path.insert(0, '.')

from src.core import CRMemorySystem


class MemoryExporter:
    """记忆导出器"""
    
    def __init__(self, system: CRMemorySystem):
        self.system = system
    
    def export_json(self, path: str):
        """导出为 JSON 格式"""
        data = {
            "version": "CR-Mem v0.1",
            "memory_count": len(self.system.memory_store),
            "memories": []
        }
        
        for mem_id, mem in self.system.memory_store.items():
            data["memories"].append({
                "id": mem_id,
                "content": mem.content,
                "type": mem.memory_type,
                "salience": mem.salience,
                "timestamp": mem.timestamp,
                "usage_count": mem.usage_count,
                "embedding": mem.embedding.cpu().numpy().tolist() if mem.embedding is not None else None,
            })
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, f, ensure_ascii=False, indent=2)
        
        print(f"✅ 导出 {len(data['memories'])} 条记忆到 {path}")
    
    def export_bin(self, path: str):
        """导出为二进制格式 (PyTorch)"""
        data = {
            "memories": {},
            "causal_graph": {
                "nodes": list(self.system.causal_graph.nodes.keys()),
                "edges": [(e[0], e[1], self.system.causal_graph.edges[e]) 
                         for e in self.system.causal_graph.edges],
            }
        }
        
        for mem_id, mem in self.system.memory_store.items():
            data["memories"][mem_id] = {
                "content": mem.content,
                "type": mem.memory_type,
                "salience": mem.salience,
                "embedding": mem.embedding,
            }
        
        torch.save(data, path)
        print(f"✅ 二进制导出到 {path}")
    
    def export_csv(self, path: str):
        """导出为 CSV 格式"""
        import csv
        
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["id", "content", "type", "salience", "timestamp", "usage_count"])
            
            for mem_id, mem in self.system.memory_store.items():
                writer.writerow([
                    mem_id,
                    mem.content,
                    mem.memory_type,
                    mem.salience,
                    mem.timestamp,
                    mem.usage_count
                ])
        
        print(f"✅ CSV 导出到 {path}")


class MemoryImporter:
    """记忆导入器"""
    
    def __init__(self, system: CRMemorySystem):
        self.system = system
    
    def import_json(self, path: str) -> int:
        """从 JSON 导入"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        count = 0
        for mem_data in data.get("memories", []):
            embedding = torch.tensor(mem_data["embedding"]) if mem_data.get("embedding") else torch.randn(1, 256)
            
            self.system.add_memory(
                content=mem_data["content"],
                embedding=embedding,
                memory_type=mem_data.get("type", "episodic"),
                salience=mem_data.get("salience", 0.5),
            )
            count += 1
        
        print(f"✅ 导入 {count} 条记忆")
        return count
    
    def import_bin(self, path: str) -> int:
        """从二进制导入"""
        data = torch.load(path)
        
        count = 0
        for mem_id, mem_data in data.get("memories", {}).items():
            self.system.add_memory(
                content=mem_data["content"],
                embedding=mem_data["embedding"],
                memory_type=mem_data.get("type", "episodic"),
                salience=mem_data.get("salience", 0.5),
            )
            count += 1
        
        print(f"✅ 二进制导入 {count} 条记忆")
        return count


def backup_and_restore():
    """备份恢复示例"""
    system = CRMemorySystem(embedding_dim=256)
    
    # 添加一些记忆
    for i in range(10):
        system.add_memory(f"测试记忆 {i}", torch.randn(1, 256))
    
    # 导出
    exporter = MemoryExporter(system)
    exporter.export_json("backup.json")
    exporter.export_bin("backup.pt")
    
    # 恢复
    new_system = CRMemorySystem(embedding_dim=256)
    importer = MemoryImporter(new_system)
    importer.import_json("backup.json")
    
    print(f"原始: {len(system.memory_store)}, 恢复: {len(new_system.memory_store)}")


if __name__ == "__main__":
    backup_and_restore()

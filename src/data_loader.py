"""
CR-Mem 数据加载器
支持 JSONL, CSV, JSON 格式
"""
import json
import csv
import torch
from pathlib import Path
from typing import List, Dict, Optional
from torch.utils.data import Dataset


class MemoryDataset(Dataset):
    """记忆数据集"""
    
    def __init__(
        self,
        file_path: str,
        embedding_dim: int = 256,
        max_samples: Optional[int] = None,
    ):
        self.file_path = file_path
        self.embedding_dim = embedding_dim
        self.samples = self._load(file_path, max_samples)
    
    def _load(self, path: str, max_samples: Optional[int]) -> List[Dict]:
        samples = []
        ext = Path(path).suffix.lower()
        
        if ext == '.jsonl':
            samples = self._load_jsonl(path)
        elif ext == '.json':
            samples = self._load_json(path)
        elif ext == '.csv':
            samples = self._load_csv(path)
        else:
            raise ValueError(f"Unsupported format: {ext}")
        
        if max_samples:
            samples = samples[:max_samples]
        
        return samples
    
    def _load_jsonl(self, path: str) -> List[Dict]:
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
        return samples
    
    def _load_json(self, path: str) -> List[Dict]:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, dict) and 'memories' in data:
            return data['memories']
        return data
    
    def _load_csv(self, path: str) -> List[Dict]:
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                samples.append(row)
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        
        # 生成随机 embedding (实际应用中应使用预训练模型)
        embedding = torch.randn(self.embedding_dim)
        
        return {
            'id': sample.get('id', f'mem_{idx}'),
            'content': sample.get('content', ''),
            'type': sample.get('type', 'episodic'),
            'salience': float(sample.get('salience', 0.5)),
            'embedding': embedding,
        }


def load_dataset(
    file_path: str,
    batch_size: int = 32,
    shuffle: bool = True,
    embedding_dim: int = 256,
):
    """加载数据集并返回 DataLoader"""
    dataset = MemoryDataset(file_path, embedding_dim=embedding_dim)
    
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
    )
    
    return loader


# 示例用法
if __name__ == "__main__":
    # 加载训练数据
    train_loader = load_dataset("data/train.jsonl", batch_size=8)
    
    print(f"数据集大小: {len(train_loader.dataset)}")
    
    for batch in train_loader:
        print(f"Batch IDs: {batch['id']}")
        print(f"Batch Types: {batch['type']}")
        print(f"Batch Shapes: embedding={batch['embedding'].shape}")
        break

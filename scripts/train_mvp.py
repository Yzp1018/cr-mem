#!/usr/bin/env python3
"""
CR-Mem MVP 训练脚本
阶段 1：验证概率编码 + Hopfield + 轻量重固化的核心闭环
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import yaml
import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class MemoryDataset(Dataset):
    """模拟记忆数据集 - 生成用于训练的记忆对"""
    
    def __init__(self, size: int = 1000, dim: int = 256):
        self.size = size
        self.dim = dim
        
        # 模拟记忆文本和查询对
        self.memories = []
        self.queries = []
        self.labels = []
        
        for i in range(size // 2):
            # 正样本对
            emb_base = torch.randn(1, dim)
            emb_pos = emb_base + torch.randn(1, dim) * 0.1
            emb_neg = emb_base + torch.randn(1, dim) * 5
            
            self.memories.append(emb_pos)
            self.queries.append(torch.zeros_like(emb_base))
            self.labels.append(1)
            
            # 负样本对
            self.memories.append(emb_neg)
            self.queries.append(torch.zeros_like(emb_base))
            self.labels.append(0)
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return {
            "memory": self.memories[idx],
            "query": self.queries[idx],
            "label": self.labels[idx],
        }


class CRMemoryMVP(nn.Module):
    """CR-Mem MVP (最小可产品版本)"""
    
    def __init__(self, config: dict):
        super().__init__()
        
        self.config = config
        
        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(config["model"]["embedding_dim"], config["encoder"]["hidden_dim"]),
            nn.LayerNorm(config["encoder"]["hidden_dim"]),
            nn.GELU(),
        )
        
        # 分布预测头
        self.mu_head = nn.Linear(config["encoder"]["hidden_dim"], config["model"]["latent_dim"])
        self.log_var_head = nn.Linear(config["encoder"]["hidden_dim"], config["model"]["latent_dim"])
        
        # Hopfield 存储
        self.hopfield_patterns = nn.Parameter(
            torch.randn(
                config["hopfield"]["num_patterns"], 
                config["model"]["latent_dim"]
            ) * 0.1
        )
        
        # 解码器头
        self.decoder = nn.Sequential(
            nn.Linear(config["model"]["latent_dim"], config["model"]["embedding_dim"]),
            nn.GELU(),
            nn.Linear(config["model"]["embedding_dim"], 1),  # 二分类
        )
        
        # 损失函数
        self.kl_criterion = KLCriterion()
        self.bce = nn.BCEWithLogitsLoss()
    
    def encode(self, x: torch.Tensor) -> tuple:
        """编码为概率分布"""
        h = self.encoder(x)
        mu = self.mu_head(h)
        log_var = self.log_var_head(h)
        return mu, log_var
    
    def retrieve(self, query: torch.Tensor) -> torch.Tensor:
        """Hopfield 检索"""
        beta = self.config["hopfield"]["beta"]
        
        # 归一化
        q_norm = torch.nn.functional.normalize(query, dim=-1)
        p_norm = torch.nn.functional.normalize(self.hopfield_patterns[:self.hopfield_num], dim=-1)
        
        # 能量计算
        energies = -beta * torch.mm(q_norm, p_norm.t())
        
        # Top-K
        scores, indices = torch.topk(energies, min(self.config["hopfield"]["retrieval_top_k"], self.hopfield_num))
        
        return indices, scores
    
    def forward(self, memory: torch.Tensor, query: torch.Tensor) -> dict:
        batch_size = memory.shape[0]
        
        # 编码
        mu, log_var = self.encode(memory)
        
        # 采样
        z = mu + torch.exp(0.5 * log_var) * torch.randn_like(log_var)
        
        # 存储模式 (简化：只存一个批次)
        self.store_patterns(mu.squeeze(0))
        
        # 检索
        indices, scores = self.retrieve(query)
        
        # 聚合 retrieved embeddings
        retrieved_z = torch.index_select(self.hopfield_patterns[:self.hopfield_num], 0, indices.view(-1))
        retrieved_z = retrieved_z.reshape(batch_size, -1, retrieved_z.shape[-1]).mean(dim=1)
        
        # 重构并预测匹配度
        match_score = self.decoder(retrieved_z)
        
        return {
            "mu": mu,
            "log_var": log_var,
            "match_score": match_score,
        }


class KLCriterion(nn.Module):
    """KL 散度损失"""
    
    def forward(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        return -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())


def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    
    for batch in tqdm(dataloader, desc="Training"):
        memory = batch["memory"].to(device)
        query = batch["query"].to(device)
        label = batch["label"].to(device)
        
        optimizer.zero_grad()
        
        # 前向
        output = model(memory, query)
        
        # KL 正则
        kl_loss = model.kl_criterion(output["mu"], output["log_var"])
        
        # BCE 匹配损失
        bce_loss = model.bce(output["match_score"].squeeze(-1), label.float())
        
        # 总损失
        loss = bce_loss + model.config["encoder"]["kl_weight"] * kl_loss
        
        # 反向传播
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), model.config["training"]["gradient_clip"])
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def evaluate(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.inference_mode():
        for batch in dataloader:
            memory = batch["memory"].to(device)
            query = batch["query"].to(device)
            label = batch["label"].to(device)
            
            output = model(memory, query)
            pred = (torch.sigmoid(output["match_score"]).squeeze(-1) > 0.5).float()
            
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
    
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    return accuracy


def main():
    parser = argparse.ArgumentParser(description="CR-Mem MVP Training")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 设备设置
    device = torch.device(
        args.device or "cuda" if torch.cuda.is_available() else "cpu"
    )
    
    print(f"Training on: {device}")
    print("=" * 50)
    
    # 初始化模型
    model = CRMemoryMVP(config).to(device)
    model.hopfield_num = config["hopfield"]["num_patterns"]
    
    # 优化器
    optimizer = optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    
    # 数据
    train_dataset = MemoryDataset(
        size=config.get("data_size", 10000),
        dim=config["model"]["embedding_dim"]
    )
    val_dataset = MemoryDataset(size=2000, dim=config["model"]["embedding_dim"])
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=0
    )
    
    # 训练循环
    best_acc = 0.0
    for epoch in range(args.epochs):
        # 训练
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        
        # 评估
        val_acc = evaluate(model, val_loader, device)
        
        if val_acc > best_acc:
            best_acc = val_acc
            # 保存最佳模型
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "accuracy": val_acc,
            }, "checkpoints/best_mvp.pt")
        
        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} | "
              f"Best: {best_acc:.4f}")
    
    print("\n✅ MVP training complete!")
    print(f"Final validation accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()

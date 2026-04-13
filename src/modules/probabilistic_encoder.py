"""
② 概率模糊编码器 (Probabilistic Encoder)
核心：用 VAE 输出分布 N(μ, Σ) 替代固定向量
实现：记忆模糊度动态调整、置信度衰减
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ProbabilisticEncoder(nn.Module):
    """概率模糊编码器 - 记忆不确定性建模"""
    
    def __init__(
        self, 
        input_dim: int = 768,
        latent_dim: int = 256,
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        
        # 分布均值网络
        self.mu_network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, latent_dim),
        )
        
        # 分布方差网络 (输出 log_var 确保正值)
        self.log_var_network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, latent_dim),
        )
        
        # 置信度衰减调制器 (基于时间和使用频率)
        self.confidence_decay = nn.Linear(1, latent_dim)
    
    def encode(
        self, 
        x: torch.Tensor, 
        time_decay: float = 0.0,
        usage_count: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        编码为高斯分布
        Args:
            x: 输入 embedding [B, input_dim]
            time_decay: 时间衰减因子 (0-1, 越大越旧)
            usage_count: 使用次数 (越多越清晰)
        Returns:
            mu: 均值 [B, latent_dim]
            log_var: 对数方差 [B, latent_dim]
        """
        mu = self.mu_network(x)
        log_var = self.log_var_network(x)
        
        # 应用时间衰减：旧记忆方差变大
        decay_factor = 1.0 + time_decay * 2.0
        log_var = log_var * decay_factor
        
        # 使用次数越多，方差越小 (越清晰)
        clarity_factor = 1.0 / (1.0 + 0.1 * (usage_count - 1))
        log_var = log_var * clarity_factor
        
        return mu, log_var
    
    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """重参数化技巧：z = μ + σ * ε"""
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def kl_divergence(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """计算 KL 散度 (用于训练时的正则化)"""
        return -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=-1)
    
    def forward(
        self, 
        x: torch.Tensor,
        time_decay: float = 0.0,
        usage_count: float = 1.0
    ) -> Tuple[torch.Tensor, dict]:
        """
        完整前向：编码 + 重参数化
        Returns:
            z: 采样向量
            info: 包含 mu, log_var, kl 的字典
        """
        mu, log_var = self.encode(x, time_decay, usage_count)
        z = self.reparameterize(mu, log_var)
        
        return z, {
            "mu": mu,
            "log_var": log_var,
            "kl": self.kl_divergence(mu, log_var),
        }


class MemoryBlock:
    """记忆块 - 存储单元"""
    
    def __init__(
        self,
        content: str,
        embedding: torch.Tensor,
        memory_type: str = "episodic",  # episodic/semantic/procedural
        salience: float = 0.5,  # 显著性 0-1
        timestamp: float = 0.0,
    ):
        self.id = f"mem_{torch.randint(0, 1000000, (1,)).item()}"
        self.content = content
        self.embedding = embedding  # 原始 embedding
        self.memory_type = memory_type
        self.salience = salience
        self.timestamp = timestamp
        self.usage_count = 0
        self.associations = {}  # {mem_id: weight}
        
        # 编码后的分布参数 (初始化时与输入相同)
        self.mu = embedding.clone()
        self.log_var = torch.zeros_like(embedding)
    
    def get_confidence(self) -> float:
        """计算记忆置信度"""
        variance = torch.exp(0.5 * self.log_var).mean().item()
        # 置信度 = 1 / (1 + variance)
        return 1.0 / (1.0 + variance)
    
    def update_on_recall(self, confirmed: bool, new_embedding: torch.Tensor = None):
        """回忆后的重固化更新"""
        self.usage_count += 1
        
        if confirmed and new_embedding is not None:
            # 确认：收缩方差，增强显著性
            self.mu = 0.7 * self.mu + 0.3 * new_embedding
            self.log_var = self.log_var * 0.9  # 方差收缩
            self.salience = min(1.0, self.salience * 1.1)
        elif not confirmed:
            # 纠正：偏移均值，增大冲突边的不确定性
            if new_embedding is not None:
                # 移动到新位置
                self.mu = 0.5 * self.mu + 0.5 * new_embedding
            # 增大方差 (变得不确定)
            self.log_var = self.log_var * 1.2
            # 降低显著性
            self.salience = max(0.1, self.salience * 0.8)
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "content": self.content,
            "memory_type": self.memory_type,
            "salience": self.salience,
            "timestamp": self.timestamp,
            "usage_count": self.usage_count,
            "confidence": self.get_confidence(),
        }

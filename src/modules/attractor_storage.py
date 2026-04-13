"""
③ 吸引子存储 (Hopfield Network) + ④ 扩散激活网络 (GNN)
核心：现代 Hopfield 层 + 因果图存储 + GNN 扩散激活
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple, Optional


class ModernHopfieldLayer(nn.Module):
    """现代 Hopfield 层 - 能量 Basin 匹配
    
    核心思想：将记忆存储为能量极小点，检索时梯度下降找到最低能量位置
    相比传统 Hopfield：容量 O(n) → O(n²)，支持精确检索 + 模式补全
    """
    
    def __init__(
        self,
        embedding_dim: int = 256,
        num_patterns: int = 10000,
        beta: float = 1.0,  # 温度参数
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_patterns = num_patterns
        self.beta = beta
        
        # 记忆矩阵 [num_patterns, embedding_dim]
        self.register_buffer('patterns', torch.randn(num_patterns, embedding_dim) * 0.1)
        
        # 记忆显著性权重
        self.register_buffer('salience_weights', torch.ones(num_patterns))
        
        # 模式计数器
        self.pattern_count = 0
    
    def store_patterns(self, patterns: torch.Tensor, salience: Optional[torch.Tensor] = None):
        """存储新模式到 Hopfield 网络"""
        n = patterns.shape[0]
        if self.pattern_count + n <= self.num_patterns:
            self.patterns[self.pattern_count:self.pattern_count + n] = patterns
            if salience is not None:
                self.salience_weights[self.pattern_count:self.pattern_count + n] = salience
            self.pattern_count += n
        else:
            # 循环覆盖 (简单策略)
            self.patterns = torch.cat([
                self.patterns[n:],
                patterns
            ], dim=0)
            self.salience_weights = torch.cat([
                self.salience_weights[n:],
                salience if salience is not None else torch.ones(n)
            ], dim=0)
            self.pattern_count = self.num_patterns
    
    def retrieve(
        self, 
        query: torch.Tensor, 
        top_k: int = 5,
        return_scores: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Hopfield 检索：找到能量最低的记忆
        使用现代 Hopfield 的核技巧实现
        """
        # 归一化
        query_norm = F.normalize(query, dim=-1)
        patterns_norm = F.normalize(self.patterns[:self.pattern_count], dim=-1)
        
        # 计算相似度 (能量 = -相似度)
        # [batch, num_patterns]
        energies = -self.beta * (query_norm @ patterns_norm.T)
        
        # 加权 (显著性影响)
        energies = energies + (1 - self.salience_weights[:self.pattern_count]) * 10
        
        # Top-K 最低能量
        actual_k = min(top_k, self.pattern_count)
        if actual_k == 0:
            # No patterns stored yet
            return torch.zeros(query.shape[0], top_k, self.embedding_dim, device=query.device), torch.zeros(query.shape[0], top_k)
        scores, indices = torch.topk(energies, actual_k, largest=False)
        
        retrieved = self.patterns[:self.pattern_count][indices]  # [batch, top_k, dim]
        
        if return_scores:
            return retrieved, -scores  # 返回正值分数
        return retrieved
    
    def retrieve_with_mask(
        self,
        query: torch.Tensor,
        memory_mask: torch.Tensor,  # 布尔掩码
        top_k: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """带掩码的检索 (限定特定类型的记忆)"""
        masked_patterns = self.patterns[:self.pattern_count] * memory_mask.unsqueeze(-1)
        masked_weights = self.salience_weights[:self.pattern_count] * memory_mask.float()
        
        query_norm = F.normalize(query, dim=-1)
        patterns_norm = F.normalize(masked_patterns + 1e-8, dim=-1)
        
        energies = -self.beta * (query_norm @ patterns_norm.T)
        energies = energies + (1 - masked_weights) * 10
        
        scores, indices = torch.topk(energies, min(top_k, memory_mask.sum()), largest=False)
        retrieved = masked_patterns[indices]
        
        return retrieved, -scores
    
    def forward(self, query: torch.Tensor, top_k: int = 5) -> dict:
        """完整检索流程"""
        retrieved, scores = self.retrieve(query, top_k)
        
        # 能量盆地分析
        best_energy = -scores[:, 0]
        energy_gap = scores[:, 1] - scores[:, 0]  # 第一与第二的差距
        
        return {
            "retrieved": retrieved,  # [B, top_k, dim]
            "scores": scores,  # [B, top_k]
            "best_energy": best_energy,  # [B]
            "energy_gap": energy_gap,  # [B] 越大越确定
        }


class DiffusionGNNLayer(nn.Module):
    """扩散激活网络 - GNN 实现记忆联想扩散
    
    模拟：线索注入 → 能量扩散 → 阈值触发 → 节点竞争
    """
    
    def __init__(
        self,
        node_dim: int = 256,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        
        # 节点特征变换
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        
        # GNN 层
        self.conv_layers = nn.ModuleList([
            GATConvLayer(hidden_dim, hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        # 可微阈值门控 (模拟"话到嘴边"效应)
        self.threshold_gate = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        
        # 能量衰减调度
        self.energy_decay = nn.Parameter(torch.tensor(0.9))
    
    def forward(
        self,
        node_features: torch.Tensor,  # [N, node_dim]
        edge_index: torch.Tensor,     # [2, E]
        query_features: torch.Tensor, # [B, node_dim]
        edge_weights: torch.Tensor = None,  # [E]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        扩散激活前向传播
        
        Returns:
            activated: 激活后的节点特征 [N, hidden_dim]
            activation_scores: 各节点的激活分数 [N]
        """
        # 编码查询 (注入线索)
        query_encoded = self.node_encoder(query_features)
        
        # 初始化节点激活 (基于与查询的相似度)
        node_encoded = self.node_encoder(node_features)
        
        # 初始激活分数 = 节点与查询的相似度
        activation_scores = (node_encoded @ query_encoded.T).sigmoid()
        
        # GNN 扩散层
        x = node_encoded
        for conv in self.conv_layers:
            x = conv(x, edge_index, edge_weights)
            x = F.relu(x)
            x = F.dropout(x, p=0.1, training=self.training)
        
        # 阈值门控 (超过阈值的节点被激活)
        thresholds = self.threshold_gate(x)
        activation_scores = activation_scores * thresholds.squeeze(-1)
        
        # 能量衰减
        activation_scores = activation_scores * self.energy_decay
        
        return x, activation_scores
    
    def competitive_activation(
        self,
        activation_scores: torch.Tensor,
        k: int = 10
    ) -> torch.Tensor:
        """节点竞争激活：只保留 top-k 最高激活"""
        if activation_scores.shape[0] <= k:
            return activation_scores
        
        scores, indices = torch.topk(activation_scores, k)
        mask = torch.zeros_like(activation_scores)
        mask[indices] = 1.0
        
        return activation_scores * mask


class GATConvLayer(nn.Module):
    """图注意力卷积层"""
    
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.W = nn.Parameter(torch.randn(in_dim, out_dim) * 0.1)
        self.att = nn.Parameter(torch.randn(2 * out_dim, 1) * 0.1)
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)
    
    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor = None
    ) -> torch.Tensor:
        h = x @ self.W
        
        # 注意力计算
        src, dst = edge_index
        h_src = h[src]
        h_dst = h[dst]
        
        e = torch.cat([h_src, h_dst], dim=-1) @ self.att
        e = self.leaky_relu(e)
        
        # 注意力权重
        alpha = F.softmax(e, dim=0)
        alpha = self.dropout(alpha)
        
        # 特征聚合
        if edge_weight is not None:
            alpha = alpha * edge_weight.unsqueeze(-1)
        
        out = torch.zeros_like(h)
        out = out.scatter_add(0, dst.unsqueeze(-1).expand_as(h_src), alpha * h_src)
        
        return out


class CausalGraph:
    """因果图存储 - 边含因果/共现/情感权重"""
    
    def __init__(self):
        self.nodes = {}  # {mem_id: {content, type, embedding}}
        self.edges = {}  # {(from_id, to_id): {weight, type, timestamp}}
    
    def add_node(self, mem_id: str, content: str, embedding: torch.Tensor, mem_type: str = "episodic"):
        """添加记忆节点"""
        self.nodes[mem_id] = {
            "content": content,
            "type": mem_type,
            "embedding": embedding,
            "timestamp": 0.0,
        }
    
    def add_edge(
        self, 
        from_id: str, 
        to_id: str, 
        weight: float = 0.5,
        edge_type: str = "cooccurrence"  # causal/cooccurrence/affective
    ):
        """添加边"""
        if from_id in self.nodes and to_id in self.nodes:
            self.edges[(from_id, to_id)] = {
                "weight": weight,
                "type": edge_type,
                "timestamp": 0.0,
            }
    
    def get_neighbors(self, mem_id: str, edge_type: str = None) -> List[str]:
        """获取邻居节点"""
        neighbors = []
        for (from_id, to_id), edge in self.edges.items():
            if from_id == mem_id:
                if edge_type is None or edge["type"] == edge_type:
                    neighbors.append(to_id)
        return neighbors
    
    def get_edge_weight(self, from_id: str, to_id: str) -> float:
        """获取边权重"""
        return self.edges.get((from_id, to_id), {}).get("weight", 0.0)
    
    def update_edge_weight(self, from_id: str, to_id: str, delta: float):
        """更新边权重 (用于重固化)"""
        if (from_id, to_id) in self.edges:
            self.edges[(from_id, to_id)]["weight"] = max(0, min(1, 
                self.edges[(from_id, to_id)]["weight"] + delta
            ))
    
    def to_edge_index(self) -> torch.Tensor:
        """转换为 PyG 格式"""
        if not self.edges:
            return torch.tensor([[], []], dtype=torch.long)
        
        edges = list(self.edges.keys())
        edge_list = [[e[0] for e in edges], [e[1] for e in edges]]
        return torch.tensor(edge_list, dtype=torch.long)
    
    def to_edge_weights(self) -> torch.Tensor:
        """获取边权重张量"""
        if not self.edges:
            return torch.tensor([])
        return torch.tensor([e["weight"] for e in self.edges.values()])

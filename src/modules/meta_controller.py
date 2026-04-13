"""
① 元认知调控器 (Meta-Cognitive Controller)
负责：任务分类、策略选择、注意力分配、层级调度
"""
import torch
import torch.nn as nn


class MetaCognitiveController(nn.Module):
    """元认知调控器 - 智能记忆系统的大脑"""
    
    def __init__(self, hidden_dim: int = 256, num_memory_types: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # 任务类型分类器 (情景/语义/程序/工作记忆)
        self.task_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_memory_types),
        )
        
        # 注意力门控网络 (决定各模块权重)
        self.attention_gating = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_memory_types),
            nn.Softmax(dim=-1),
        )
        
        # 检索深度预测器 (决定调用哪些记忆)
        self.depth_predictor = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),  # 0-1 控制调用记忆比例
        )
        
        # 置信度校准器 (调整输出置信度)
        self.confidence_calibrator = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
        
        # 情感强度映射器 (影响显著性权重)
        self.affective_strength = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh(),  # -1 到 1，负值衰减正值增强
        )
    
    def forward(self, query_embedding: torch.Tensor) -> dict:
        """
        输入：query embedding
        输出：调控决策字典
        """
        batch_size = query_embedding.shape[0]
        
        # 任务分类
        task_logits = self.task_classifier(query_embedding)
        task_probs = torch.softmax(task_logits, dim=-1)
        
        # 注意力分配 (给各记忆模块的权重)
        attention_weights = self.attention_gating(
            torch.cat([query_embedding, query_embedding], dim=-1)
        )
        
        # 检索深度 (调用多少记忆)
        retrieval_depth = self.depth_predictor(query_embedding).squeeze(-1)
        
        # 置信度预估
        confidence = self.confidence_calibrator(query_embedding).squeeze(-1)
        
        # 情感强度 (用于显著性计算)
        affective = self.affective_strength(query_embedding).squeeze(-1)
        
        return {
            "task_type": task_probs,  # [B, 4]
            "attention_weights": attention_weights,  # [B, 4]
            "retrieval_depth": retrieval_depth,  # [B]
            "confidence": confidence,  # [B]
            "affective_strength": affective,  # [B]
        }
    
    @torch.inference_mode()
    def select_strategy(self, query_emb: torch.Tensor) -> str:
        """选择最合适的记忆策略"""
        ctrl = self.forward(query_emb)
        task_idx = ctrl["task_type"].argmax(dim=-1).item()
        strategies = ["episodic", "semantic", "procedural", "working"]
        return strategies[task_idx]

"""
⑥ 在线重固化回路 (Online Reconsolidation Loop)
核心：每次回忆都会修改记忆，实现"检索即更新"
机制：可微突触可塑性 + LoRA微调 + 显著性调度器
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import math


@dataclass
class ReconsolidationUpdate:
    """重固化更新指令"""
    memory_id: str
    action: str  # "strengthen" / "modify" / "forget" / "integrate"
    mu_delta: Optional[torch.Tensor] = None
    var_delta: Optional[torch.Tensor] = None
    new_associations: Optional[Dict[str, float]] = None  # {mem_id: weight_delta}


class ReconsolidationLoop(nn.Module):
    """在线重固化回路 - 记忆动态演化
    
    工作机制：
    1. 检测记忆是否被提取 (recall event)
    2. 根据用户反馈 (确认/纠正) 决定更新策略
    3. 应用突触可塑性规则修改记忆表征
    4. 更新显著性权重 (影响未来检索优先级)
    """
    
    def __init__(
        self,
        embedding_dim: int = 256,
        use_lora: bool = True,
        lora_rank: int = 8,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        
        # 可微突触可塑性规则
        self.plasticity_rule = SynapticPlasticity(embedding_dim)
        
        # LoRA 适配器 (可选，用于记忆特化)
        if use_lora:
            self.lora = LoRAMemory(embedding_dim, rank=lora_rank)
        
        # 显著性调度器 (Ebbinghaus 遗忘曲线)
        self.salience_scheduler = SalienceScheduler()
        
        # 记忆融合器 (整合相似记忆)
        self.memory_integrator = MemoryIntegrator(embedding_dim)
        
        # 情感权重调制器
        self.affective_modulator = AffectiveModulator()
    
    def forward(
        self,
        memories: List[Dict],  # 提取的记忆列表
        user_feedback: str,    # "confirmed" / "corrected" / "ignored"
        query_embedding: Optional[torch.Tensor] = None,
        affective_signal: Optional[torch.Tensor] = None,
    ) -> List[ReconsolidationUpdate]:
        """
        执行重固化流程
        
        Args:
            memories: 被提取的记忆列表
            user_feedback: 用户反馈类型
            query_embedding: 查询嵌入 (可选，用于融合)
            affective_signal: 情感信号 (可选)
        
        Returns: 更新指令列表
        """
        updates = []
        
        for mem in memories:
            mem_id = mem["id"]
            
            if user_feedback == "confirmed":
                # 确认：强化记忆
                update = self._strengthen_memory(mem, affective_signal)
            elif user_feedback == "corrected":
                # 纠正：修改记忆
                update = self._modify_memory(mem, query_embedding, affective_signal)
            elif user_feedback == "ignored":
                # 忽略：轻微衰减
                update = self._decay_memory(mem)
            else:
                update = None
            
            if update:
                updates.append(update)
        
        # 尝试融合相似记忆
        if query_embedding is not None and len(memories) > 1:
            integration = self.memory_integrator.compute_integration(
                memories, query_embedding
            )
            if integration["should_integrate"]:
                updates.extend(integration["updates"])
        
        return updates
    
    def _strengthen_memory(
        self, 
        mem: Dict, 
        affective: Optional[torch.Tensor]
    ) -> ReconsolidationUpdate:
        """强化记忆：收缩方差，增强显著性"""
        # 情感增强
        salience_delta = 0.1
        if affective is not None:
            salience_delta *= (1 + affective.mean().item())
        
        # 方差收缩
        var_delta = -0.1 * torch.ones(self.embedding_dim)
        
        return ReconsolidationUpdate(
            memory_id=mem["id"],
            action="strengthen",
            var_delta=var_delta,
            new_associations={},  # 边权增强在外部处理
        )
    
    def _modify_memory(
        self,
        mem: Dict,
        new_embedding: Optional[torch.Tensor],
        affective: Optional[torch.Tensor]
    ) -> ReconsolidationUpdate:
        """修改记忆：偏移均值，增大冲突区域的不确定性"""
        mu_delta = None
        var_delta = None
        
        if new_embedding is not None:
            # 向新信息移动
            old_mu = mem.get("mu", torch.zeros(self.embedding_dim))
            mu_delta = 0.3 * (new_embedding - old_mu)
        
        # 增大方差 (变得不确定)
        var_delta = 0.2 * torch.ones(self.embedding_dim)
        
        # 显著性下降
        salience_delta = -0.1
        
        return ReconsolidationUpdate(
            memory_id=mem["id"],
            action="modify",
            mu_delta=mu_delta,
            var_delta=var_delta,
        )
    
    def _decay_memory(self, mem: Dict) -> ReconsolidationUpdate:
        """遗忘：按 Ebbinghaus 曲线衰减"""
        decay_rate = self.salience_scheduler.compute_decay(
            mem.get("usage_count", 0),
            mem.get("time_since_last_recall", 0)
        )
        
        return ReconsolidationUpdate(
            memory_id=mem["id"],
            action="forget",
            var_delta=decay_rate * torch.ones(self.embedding_dim),
        )
    
    def apply_updates(self, memory_store: Dict, updates: List[ReconsolidationUpdate]):
        """将更新应用到记忆存储"""
        for update in updates:
            if update.memory_id not in memory_store:
                continue
            
            mem = memory_store[update.memory_id]
            
            if update.var_delta is not None:
                # 更新方差
                if "log_var" not in mem:
                    mem["log_var"] = torch.zeros(self.embedding_dim)
                mem["log_var"] = mem["log_var"] + update.var_delta.to(mem["log_var"].device)
            
            if update.mu_delta is not None:
                # 更新均值
                if "mu" not in mem:
                    mem["mu"] = mem.get("embedding", torch.zeros(self.embedding_dim))
                mem["mu"] = mem["mu"] + update.mu_delta.to(mem["mu"].device)
            
            # 更新显著性
            if update.action == "strengthen":
                mem["salience"] = min(1.0, mem.get("salience", 0.5) + 0.1)
            elif update.action in ["modify", "forget"]:
                mem["salience"] = max(0.1, mem.get("salience", 0.5) - 0.1)


class SynapticPlasticity(nn.Module):
    """可微突触可塑性规则
    
    实现 Hebbian 学习规则的变体：
    - 同步激活的神经元连接增强 (Fire together, wire together)
    - 考虑时间差别的 STDP (Spike-Timing-Dependent Plasticity)
    """
    
    def __init__(self, dim: int):
        super().__init__()
        
        # Hebbian 学习率
        self.hebbian_lr = nn.Parameter(torch.tensor(0.01))
        
        # 抑制学习率
        self.inhibitory_lr = nn.Parameter(torch.tensor(0.005))
        
        # 时间差敏感度
        self.temporal_sensitivity = nn.Parameter(torch.tensor(1.0))
    
    def compute_weight_update(
        self,
        pre_activation: torch.Tensor,
        post_activation: torch.Tensor,
        dt: float,  # 时间差
    ) -> torch.Tensor:
        """
        计算权重更新
        
        Args:
            pre_activation: 前突触激活 [dim]
            post_activation: 后突触激活 [dim]
            dt: 时间差 (正=前激活在先, 负=后激活在先)
        
        Returns:
            weight_delta: 权重变化
        """
        # Hebbian 强化：同时激活 → 增强
        hebbian = torch.outer(post_activation, pre_activation)
        
        # STDP 时间调节
        temporal_factor = torch.exp(-dt / self.temporal_sensitivity)
        
        # 如果 dt > 0 (前激活在先)，强化
        # 如果 dt < 0 (后激活在先)，抑制
        weight_delta = (
            self.hebbian_lr * hebbian * max(0, temporal_factor) -
            self.inhibitory_lr * hebbian * max(0, -temporal_factor)
        )
        
        return weight_delta


class LoRAMemory(nn.Module):
    """LoRA 记忆特化适配器
    
    使用 LoRA 机制对特定记忆进行快速特化
    不修改原始权重，只添加低秩适配
    """
    
    def __init__(self, dim: int, rank: int = 8):
        super().__init__()
        self.dim = dim
        self.rank = rank
        
        # Down 投影
        self.lora_A = nn.Parameter(torch.randn(rank, dim) * 0.01)
        # Up 投影
        self.lora_B = nn.Parameter(torch.zeros(dim, rank))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """LoRA forward: Wx + BAx"""
        # 原始权重为单位矩阵 (identity)
        identity = torch.eye(self.dim, device=x.device, dtype=x.dtype)
        
        # LoRA 适配
        lora_effect = (self.lora_B @ self.lora_A) @ x.T
        
        return x + lora_effect.T
    
    def apply_to_model(self, model: nn.Module, target_modules: List[str]):
        """将 LoRA 权重应用到模型"""
        for name, module in model.named_modules():
            if any(tm in name for tm in target_modules):
                # 合并 LoRA 权重
                original_weight = module.weight.data
                lora_weight = self.lora_B @ self.lora_A
                module.weight.data = original_weight + lora_weight


class SalienceScheduler:
    """显著性调度器 - Ebbinghaus 遗忘曲线
    
    核心：记忆显著性随时间和使用频率动态变化
    """
    
    def __init__(
        self,
        initial_salience: float = 0.5,
        decay_base: float = 0.9,
        boost_factor: float = 1.2,
    ):
        self.initial_salience = initial_salience
        self.decay_base = decay_base
        self.boost_factor = boost_factor
    
    def compute_decay(
        self,
        usage_count: int,
        time_since_recall: float,
    ) -> float:
        """
        计算衰减因子
        
        公式：decay = base^time * (1 / usage)
        """
        if usage_count == 0:
            return 0.0
        
        time_decay = self.decay_base ** time_since_recall
        usage_boost = 1.0 / (1.0 + 0.1 * (usage_count - 1))
        
        return time_decay * usage_boost
    
    def compute_next_recall_interval(
        self,
        current_interval: float,
        recall_success: bool,
        salience: float,
    ) -> float:
        """
        计算下次回忆间隔
        
        成功回忆 → 延长间隔
        失败回忆 → 缩短间隔
        """
        if recall_success:
            # 成功：间隔延长 (最大 7 天)
            return min(current_interval * self.boost_factor, 7 * 24 * 3600)
        else:
            # 失败：间隔缩短 (最小 1 小时)
            return max(current_interval / self.boost_factor, 3600)


class AffectiveModulator:
    """情感权重调制器
    
    情感强度影响记忆的显著性权重
    强烈情感 → 更高显著性，更难遗忘
    """
    
    def __init__(self):
        # 情感极性 → 显著性乘数
        self.positive_factor = 1.3
        self.negative_factor = 1.2  # 负面情感也印象深刻
        self.neutral_factor = 1.0
    
    def compute_salience_multiplier(
        self,
        affective_signal: torch.Tensor,
    ) -> float:
        """
        计算显著性乘数
        
        Args:
            affective_signal: 情感信号 [-1, 1]
                -1 = 非常负面, 0 = 中性, 1 = 非常正面
        
        Returns: 显著性乘数
        """
        signal = affective_signal.mean().item()
        
        if signal > 0.3:
            return self.positive_factor
        elif signal < -0.3:
            return self.negative_factor
        else:
            return self.neutral_factor


class MemoryIntegrator:
    """记忆融合器
    
    检测相似记忆，必要时进行整合
    """
    
    def __init__(self, dim: int, similarity_threshold: float = 0.85):
        self.dim = dim
        self.similarity_threshold = similarity_threshold
    
    def compute_integration(
        self,
        memories: List[Dict],
        query_embedding: torch.Tensor,
    ) -> Dict:
        """
        判断是否需要融合
        
        Returns:
            {
                "should_integrate": bool,
                "updates": List[ReconsolidationUpdate]
            }
        """
        if len(memories) < 2:
            return {"should_integrate": False, "updates": []}
        
        embeddings = []
        for mem in memories:
            emb = mem.get("mu", mem.get("embedding"))
            if isinstance(emb, torch.Tensor):
                embeddings.append(emb)
        
        if len(embeddings) < 2:
            return {"should_integrate": False, "updates": []}
        
        # 计算两两相似度
        stacked = torch.stack(embeddings)
        similarities = F.cosine_similarity(
            stacked.unsqueeze(1), stacked.unsqueeze(0), dim=-1
        )
        
        # 检查是否有高相似度对
        n = len(embeddings)
        max_sim = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                max_sim = max(max_sim, similarities[i, j].item())
        
        if max_sim > self.similarity_threshold:
            # 融合
            new_mu = torch.mean(torch.stack(embeddings), dim=0)
            
            updates = []
            for mem in memories:
                updates.append(ReconsolidationUpdate(
                    memory_id=mem["id"],
                    action="integrate",
                    mu_delta=new_mu - mem.get("mu", mem.get("embedding")),
                ))
            
            return {"should_integrate": True, "updates": updates}
        
        return {"should_integrate": False, "updates": []}

"""
CR-Mem 核心系统 - 完整记忆架构整合
五大模块协同：编码 → 存储 → 扩散 → 重构 → 重固化
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from tqdm import tqdm

from .modules.meta_controller import MetaCognitiveController
from .modules.probabilistic_encoder import ProbabilisticEncoder, MemoryBlock
from .modules.attractor_storage import ModernHopfieldLayer, DiffusionGNNLayer, CausalGraph
from .modules.reconstructor import GenerativeReconstructor, ReconstructionOutput
from .modules.reconsolidation import ReconsolidationLoop


@dataclass
class MemoryItem:
    """记忆项数据结构"""
    id: str
    content: str
    embedding: torch.Tensor
    memory_type: str = "episodic"  # episodic/semantic/procedural/working
    salience: float = 0.5
    timestamp: float = 0.0
    mu: Optional[torch.Tensor] = None
    log_var: Optional[torch.Tensor] = None
    usage_count: int = 0
    associations: Dict[str, float] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """检索结果"""
    memory_id: str
    content: str
    confidence: float
    energy: float
    activation_score: float
    reconstruction: Optional[str] = None


class CRMemorySystem(nn.Module):
    """认知重构记忆系统 - 完整闭环实现"""
    
    def __init__(
        self,
        embedding_dim: int = 256,
        latent_dim: int = 256,
        vocab_size: int = 50000,
        max_memory: int = 10000,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.latent_dim = latent_dim
        self.max_memory = max_memory
        
        # 初始化六大模块
        self.meta_controller = MetaCognitiveController(
            hidden_dim=embedding_dim, 
            num_memory_types=4
        )
        
        self.encoder = ProbabilisticEncoder(
            input_dim=embedding_dim,
            latent_dim=latent_dim,
        )
        
        self.hopfield = ModernHopfieldLayer(
            embedding_dim=latent_dim,
            num_patterns=max_memory,
            beta=1.0,
        )
        
        self.gnn = DiffusionGNNLayer(
            node_dim=latent_dim,
            hidden_dim=128,
            num_layers=2,
        )
        
        self.reconstructor = GenerativeReconstructor(
            latent_dim=latent_dim,
            hidden_dim=512,
            vocab_size=vocab_size,
            use_diffusion=False,  # 默认用轻量级
        )
        
        self.reconsolidation = ReconsolidationLoop(
            embedding_dim=latent_dim,
            use_lora=True,
            lora_rank=8,
        )
        
        # 记忆存储
        self.memory_store: Dict[str, MemoryItem] = {}
        self.causal_graph = CausalGraph()
        self.memory_count = 0
        
        # 时间戳
        self.current_time = 0.0
    
    def add_memory(
        self,
        content: str,
        embedding: torch.Tensor,
        memory_type: str = "episodic",
        salience: float = 0.5,
    ) -> str:
        """添加新记忆"""
        mem_id = f"mem_{self.memory_count}"
        self.memory_count += 1
        
        # 编码为概率分布
        mu, log_var = self.encoder.encode(embedding, time_decay=0.0, usage_count=1.0)
        
        mem = MemoryItem(
            id=mem_id,
            content=content,
            embedding=embedding,
            memory_type=memory_type,
            salience=salience,
            timestamp=self.current_time,
            mu=mu,
            log_var=log_var,
        )
        
        self.memory_store[mem_id] = mem
        
        # 存储到 Hopfield
        self.hopfield.store_patterns(mu.unsqueeze(0), torch.tensor([salience]))
        
        # 添加到因果图
        self.causal_graph.add_node(mem_id, content, embedding, memory_type)
        
        return mem_id
    
    def retrieve(
        self,
        query_embedding: torch.Tensor,
        top_k: int = 5,
        use_gnn: bool = True,
    ) -> List[RetrievalResult]:
        """记忆检索主流程"""
        batch_size = query_embedding.shape[0]
        
        # ① 元认知调控
        ctrl = self.meta_controller(query_embedding)
        task_type = ctrl["task_type"].argmax(dim=-1).item()
        retrieval_depth = ctrl["retrieval_depth"].mean().item()
        
        # ② 概率编码查询
        query_mu, query_log_var = self.encoder.encode(
            query_embedding, 
            time_decay=0.0, 
            usage_count=1.0
        )
        
        # ③ Hopfield 吸引子匹配
        hopfield_result = self.hopfield(query_mu, top_k=top_k)
        retrieved_patterns = hopfield_result["retrieved"]  # [B, top_k, latent]
        scores = hopfield_result["scores"]
        
        results = []
        for b in range(batch_size):
            batch_results = []
            
            for k in range(top_k):
                # 找到对应的记忆
                mem_idx = k  # 简化：直接用索引
                if mem_idx >= len(self.memory_store):
                    continue
                
                mem = list(self.memory_store.values())[mem_idx]
                
                # ④ GNN 扩散激活 (可选)
                activation_score = 1.0
                if use_gnn and len(self.causal_graph.nodes) > 1:
                    node_embs = torch.stack([
                        m.mu if m.mu is not None else m.embedding 
                        for m in self.memory_store.values()
                    ])
                    edge_idx = self.causal_graph.to_edge_index()
                    edge_w = self.causal_graph.to_edge_weights()
                    
                    if edge_idx.shape[1] > 0:
                        _, activation = self.gnn(
                            node_embs, edge_idx, query_mu[b:b+1], edge_w
                        )
                        activation_score = activation[mem_idx].item()
                
                # 综合得分
                confidence = (1 / (1 + scores[b, k].abs().item())) * activation_score
                
                result = RetrievalResult(
                    memory_id=mem.id,
                    content=mem.content,
                    confidence=confidence,
                    energy=scores[b, k].item(),
                    activation_score=activation_score,
                )
                batch_results.append(result)
            
            results.extend(batch_results)
        
        return results
    
    def reconstruct(
        self,
        retrieval_results: List[RetrievalResult],
        query_embedding: torch.Tensor,
        tokenizer=None,
    ) -> List[ReconstructionOutput]:
        """生成式重构"""
        if not retrieval_results or tokenizer is None:
            return []
        
        # 聚合检索到的记忆
        mem_ids = [r.memory_id for r in retrieval_results]
        mus = torch.stack([
            self.memory_store[mid].mu 
            for mid in mem_ids 
            if mid in self.memory_store and self.memory_store[mid].mu is not None
        ]).mean(dim=0, keepdim=True)
        
        # 生成重构
        outputs = []
        for _ in range(len(retrieval_results)):
            if mus.shape[0] > 0:
                # 简化：直接返回检索内容作为重构结果
                # 实际生产中会调用 reconstructor.generate
                recon = self.reconstructor.generate(
                    mus[0:1], tokenizer, prompt="", max_new_tokens=64
                )
                outputs.append(recon)
        
        return outputs
    
    def reconsolidate(
        self,
        retrieval_results: List[RetrievalResult],
        user_feedback: str,  # "confirmed" / "corrected" / "ignored"
        new_information: Optional[torch.Tensor] = None,
    ) -> Dict:
        """重固化更新"""
        memories = []
        for r in retrieval_results:
            if r.memory_id in self.memory_store:
                mem = self.memory_store[r.memory_id]
                memories.append({
                    "id": mem.id,
                    "mu": mem.mu,
                    "log_var": mem.log_var,
                    "salience": mem.salience,
                    "usage_count": mem.usage_count,
                })
        
        # 执行重固化
        updates = self.reconsolidation.forward(
            memories=memories,
            user_feedback=user_feedback,
            query_embedding=new_information,
        )
        
        # 应用更新
        self.reconsolidation.apply_updates(
            {m["id"]: m for m in memories}, 
            updates
        )
        
        # 更新因果图边权
        for update in updates:
            if update.new_associations:
                for assoc_id, weight_delta in update.new_associations.items():
                    current = self.causal_graph.get_edge_weight(update.memory_id, assoc_id)
                    self.causal_graph.update_edge_weight(
                        update.memory_id, assoc_id, weight_delta
                    )
        
        return {"updates_applied": len(updates)}
    
    def forward(self, query: torch.Tensor) -> dict:
        """完整前向传播"""
        # 检索
        results = self.retrieve(query, top_k=5)
        
        return {
            "retrieval_results": results,
            "meta_control": None,  # 可添加
        }


class MemoryAgent:
    """记忆智能体 - 对话式接口"""
    
    def __init__(
        self,
        embedding_model=None,  # 文本embedding模型
        tokenizer=None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = device
        self.embedding_model = embedding_model
        self.tokenizer = tokenizer
        
        # 初始化系统
        self.memory_system = CRMemorySystem(
            embedding_dim=256,
            latent_dim=256,
            vocab_size=50000,
            max_memory=10000,
        ).to(device)
    
    def _get_embedding(self, text: str) -> torch.Tensor:
        """获取文本 embedding"""
        if self.embedding_model is not None:
            with torch.inference_mode():
                emb = self.embedding_model.encode(text)
                return torch.tensor(emb, device=self.device)
        else:
            # 随机初始化 (placeholder)
            return torch.randn(1, 256, device=self.device)
    
    def store(self, content: str, memory_type: str = "episodic") -> str:
        """存储记忆"""
        emb = self._get_embedding(content)
        return self.memory_system.add_memory(content, emb, memory_type)
    
    def recall(self, query: str, top_k: int = 5) -> List[Dict]:
        """回忆"""
        query_emb = self._get_embedding(query)
        results = self.memory_system.retrieve(query_emb, top_k=top_k)
        
        return [
            {
                "id": r.memory_id,
                "content": r.content,
                "confidence": r.confidence,
            }
            for r in results
        ]
    
    def remember_with_feedback(
        self, 
        query: str, 
        feedback: str,  # "confirmed"/"corrected"/"ignored"
        correction: Optional[str] = None,
    ) -> Dict:
        """带反馈的记忆"""
        # 先检索
        query_emb = self._get_embedding(query)
        results = self.memory_system.retrieve(query_emb, top_k=3)
        
        # 重固化
        correction_emb = self._get_embedding(correction) if correction else None
        update_result = self.memory_system.reconsolidate(
            results, feedback, correction_emb
        )
        
        return {
            "retrieved": results,
            "update": update_result,
        }
    
    def get_memory_stats(self) -> Dict:
        """获取记忆统计"""
        return {
            "total_memories": len(self.memory_system.memory_store),
            "by_type": self._count_by_type(),
            "avg_salience": self._avg_salience(),
        }
    
    def _count_by_type(self) -> Dict[str, int]:
        counts = {}
        for mem in self.memory_system.memory_store.values():
            counts[mem.memory_type] = counts.get(mem.memory_type, 0) + 1
        return counts
    
    def _avg_salience(self) -> float:
        if not self.memory_system.memory_store:
            return 0.0
        return sum(m.salience for m in self.memory_system.memory_store.values()) / len(self.memory_system.memory_store)
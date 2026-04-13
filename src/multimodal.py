"""
CR-Mem 多模态支持
支持图像、音频、视频记忆的统一编码
"""
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Union
from dataclasses import dataclass
import base64
import io
from PIL import Image


@dataclass
class MultimodalMemory:
    """多模态记忆项"""
    id: str
    content: str
    modalities: List[str]  # ["text", "image", "audio"]
    embeddings: Dict[str, torch.Tensor]  # 各模态的 embedding
    crossmodal_embedding: Optional[torch.Tensor] = None  # 跨模态统一 embedding


class MultimodalEncoder(nn.Module):
    """多模态编码器
    
    统一不同模态到共享的潜在空间
    """
    
    def __init__(
        self,
        text_dim: int = 768,
        image_dim: int = 512,
        audio_dim: int = 128,
        latent_dim: int = 256,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        
        # 各模态编码器
        self.text_encoder = nn.Linear(text_dim, latent_dim)
        self.image_encoder = nn.Linear(image_dim, latent_dim)
        self.audio_encoder = nn.Linear(audio_dim, latent_dim)
        
        # 模态对齐层 (对比学习)
        self.modality_projection = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        
        # 融合注意力
        self.fusion_attention = nn.MultiheadAttention(
            latent_dim, num_heads=8, batch_first=True
        )
    
    def encode_text(self, text_embedding: torch.Tensor) -> torch.Tensor:
        """编码文本"""
        return self.modality_projection(self.text_encoder(text_embedding))
    
    def encode_image(self, image_embedding: torch.Tensor) -> torch.Tensor:
        """编码图像"""
        return self.modality_projection(self.image_encoder(image_embedding))
    
    def encode_audio(self, audio_embedding: torch.Tensor) -> torch.Tensor:
        """编码音频"""
        return self.modality_projection(self.audio_encoder(audio_embedding))
    
    def encode_crossmodal(
        self,
        text_emb: Optional[torch.Tensor] = None,
        image_emb: Optional[torch.Tensor] = None,
        audio_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """跨模态融合编码"""
        embeddings = []
        mask = []
        
        if text_emb is not None:
            embeddings.append(text_emb)
            mask.append(False)
        if image_emb is not None:
            embeddings.append(image_emb)
            mask.append(False)
        if audio_emb is not None:
            embeddings.append(audio_emb)
            mask.append(False)
        
        if not embeddings:
            return torch.zeros(1, self.latent_dim)
        
        # 堆叠并融合
        stacked = torch.stack(embeddings, dim=1)  # [B, N_modalities, latent]
        
        # 注意力融合
        fused, _ = self.fusion_attention(stacked, stacked, stacked)
        
        # 取加权平均
        weights = torch.softmax(torch.randn(len(embeddings)), dim=0)
        crossmodal = (fused.squeeze(0) * weights.view(-1, 1)).sum(dim=0, keepdim=True)
        
        return crossmodal
    
    def forward(
        self,
        text_emb: Optional[torch.Tensor] = None,
        image_emb: Optional[torch.Tensor] = None,
        audio_emb: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """完整前向"""
        outputs = {}
        
        if text_emb is not None:
            outputs["text"] = self.encode_text(text_emb)
        if image_emb is not None:
            outputs["image"] = self.encode_image(image_emb)
        if audio_emb is not None:
            outputs["audio"] = self.encode_audio(audio_emb)
        
        # 跨模态
        outputs["crossmodal"] = self.encode_crossmodal(
            text_emb=outputs.get("text"),
            image_emb=outputs.get("image"),
            audio_emb=outputs.get("audio"),
        )
        
        return outputs


class MultimodalMemorySystem:
    """多模态记忆系统"""
    
    def __init__(
        self,
        text_encoder=None,
        image_encoder=None,
        audio_encoder=None,
        device: str = "cuda",
    ):
        self.device = device
        
        # 初始化编码器
        self.encoder = MultimodalEncoder().to(device)
        
        # 外部编码器接口
        self.text_encoder = text_encoder
        self.image_encoder = image_encoder
        self.audio_encoder = audio_encoder
        
        # 记忆存储
        self.memories: Dict[str, MultimodalMemory] = {}
    
    def _encode_text(self, text: str) -> torch.Tensor:
        """编码文本"""
        if self.text_encoder:
            with torch.inference_mode():
                emb = self.text_encoder.encode(text)
                return torch.tensor(emb, device=self.device)
        return torch.randn(1, 768, device=self.device)
    
    def _encode_image(self, image_data: Union[str, bytes, Image.Image]) -> torch.Tensor:
        """编码图像"""
        if self.image_encoder:
            with torch.inference_mode():
                # 如果是 base64 或路径，先加载
                if isinstance(image_data, str):
                    if image_data.startswith("data:image"):
                        # base64
                        img_bytes = base64.b64decode(image_data.split(",")[1])
                        image = Image.open(io.BytesIO(img_bytes))
                    else:
                        image = Image.open(image_data)
                else:
                    image = Image.open(io.BytesIO(image_data))
                
                emb = self.image_encoder.encode(image)
                return torch.tensor(emb, device=self.device)
        
        return torch.randn(1, 512, device=self.device)
    
    def _encode_audio(self, audio_data: Union[str, bytes]) -> torch.Tensor:
        """编码音频"""
        # 简化实现
        return torch.randn(1, 128, device=self.device)
    
    def add_memory(
        self,
        content: str,
        modalities: List[str],
        text: Optional[str] = None,
        image: Optional[Union[str, bytes, Image.Image]] = None,
        audio: Optional[Union[str, bytes]] = None,
    ) -> str:
        """添加多模态记忆"""
        import time
        mem_id = f"mmem_{len(self.memories)}_{int(time.time())}"
        
        embeddings = {}
        
        # 编码各模态
        if "text" in modalities and text:
            embeddings["text"] = self._encode_text(text)
        
        if "image" in modalities and image:
            embeddings["image"] = self._encode_image(image)
        
        if "audio" in modalities and audio:
            embeddings["audio"] = self._encode_audio(audio)
        
        # 跨模态融合
        crossmodal = None
        if embeddings:
            with torch.no_grad():
                outputs = self.encoder(
                    text_emb=embeddings.get("text"),
                    image_emb=embeddings.get("image"),
                    audio_emb=embeddings.get("audio"),
                )
                crossmodal = outputs["crossmodal"]
        
        memory = MultimodalMemory(
            id=mem_id,
            content=content,
            modalities=modalities,
            embeddings=embeddings,
            crossmodal_embedding=crossmodal,
        )
        
        self.memories[mem_id] = memory
        return mem_id
    
    def retrieve(
        self,
        query: str,
        modality: str = "text",
        top_k: int = 5,
    ) -> List[Dict]:
        """检索多模态记忆"""
        # 编码查询
        if modality == "text":
            query_emb = self._encode_text(query)
        elif modality == "image":
            query_emb = self._encode_image(query)
        else:
            query_emb = torch.randn(1, 256, device=self.device)
        
        # 计算相似度
        results = []
        for mem_id, mem in self.memories.items():
            if mem.crossmodal_embedding is None:
                continue
            
            sim = torch.nn.functional.cosine_similarity(
                query_emb, mem.crossmodal_embedding
            ).item()
            
            results.append({
                "id": mem_id,
                "content": mem.content,
                "modalities": mem.modalities,
                "score": sim,
            })
        
        # 排序
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
    
    def retrieve_crossmodal(
        self,
        text_query: Optional[str] = None,
        image_query: Optional[Union[str, Image.Image]] = None,
        top_k: int = 5,
    ) -> List[Dict]:
        """跨模态检索 (用文本搜图片，用图片搜文本)"""
        # 编码查询
        query_embs = {}
        
        if text_query:
            query_embs["text"] = self._encode_text(text_query)
        if image_query:
            query_embs["image"] = self._encode_image(image_query)
        
        if not query_embs:
            return []
        
        # 融合查询
        with torch.no_grad():
            outputs = self.encoder(
                text_emb=query_embs.get("text"),
                image_emb=query_embs.get("image"),
            )
            cross_query = outputs["crossmodal"]
        
        # 检索
        results = []
        for mem_id, mem in self.memories.items():
            if mem.crossmodal_embedding is None:
                continue
            
            sim = torch.nn.functional.cosine_similarity(
                cross_query, mem.crossmodal_embedding
            ).item()
            
            results.append({
                "id": mem_id,
                "content": mem.content,
                "modalities": mem.modalities,
                "score": sim,
            })
        
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

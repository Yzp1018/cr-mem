"""
⑤ 生成式重构解码器 (Generative Reconstructor)
核心：回忆不是回放，而是用线索+上下文重建场景
支持：轻量扩散模型 / 自回归解码器
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List
from dataclasses import dataclass


@dataclass
class ReconstructionOutput:
    """重构输出"""
    text: str
    confidence: float
    filled_details: List[str]  # 补全的细节
    distortion_warnings: List[str]  # 可能扭曲的区域


class GenerativeReconstructor(nn.Module):
    """生成式重构解码器 - 记忆重建而非回放
    
    两种模式：
    1. 自回归模式：轻量级，适合快速推理
    2. 扩散模式：质量更高，适合精细重建
    """
    
    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 512,
        vocab_size: int = 50000,
        max_length: int = 512,
        use_diffusion: bool = False,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.max_length = max_length
        self.use_diffusion = use_diffusion
        
        # 潜在向量到隐藏状态
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        
        # 自回归解码器
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=hidden_dim,
                nhead=8,
                dim_feedforward=hidden_dim * 4,
                dropout=0.1,
                batch_first=True,
            ),
            num_layers=4,
        )
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        
        # 置信度预测头
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        
        # 细节补全预测头 (预测哪些部分是"填充"的)
        self.detail_filler_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        
        # 扩散模型 (可选)
        if use_diffusion:
            self.diffusion = DiffusionReconstructor(latent_dim, hidden_dim, vocab_size)
    
    def forward(
        self,
        latent: torch.Tensor,
        prompt_ids: Optional[torch.Tensor] = None,
        target_ids: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        自回归前向
        Returns: logits, confidence, detail_mask
        """
        # 潜在向量 → 隐藏状态
        hidden = self.latent_to_hidden(latent)  # [B, hidden]
        hidden = hidden.unsqueeze(1)  # [B, 1, hidden]
        
        # 如果有 prompt，拼接
        if prompt_ids is not None:
            prompt_emb = self.embedding(prompt_ids)  # [B, L, hidden]
            hidden = torch.cat([hidden, prompt_emb], dim=1)
        
        # 解码
        decoder_output = self.decoder(hidden, hidden)  # 自回归
        
        # 预测
        logits = self.lm_head(decoder_output)  # [B, L, vocab]
        
        # 置信度
        confidence = self.confidence_head(decoder_output.mean(dim=1)).squeeze(-1)
        
        # 细节补全标记
        detail_mask = self.detail_filler_head(decoder_output).squeeze(-1)
        
        return {
            "logits": logits,
            "confidence": confidence,
            "detail_mask": detail_mask,
        }
    
    @torch.inference_mode()
    def generate(
        self,
        latent: torch.Tensor,
        tokenizer,
        prompt: str = "",
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> ReconstructionOutput:
        """推理时生成文本"""
        self.eval()
        
        # 潜在向量 → 隐藏状态
        hidden = self.latent_to_hidden(latent)
        hidden = hidden.unsqueeze(1)
        
        # Tokenize prompt
        if prompt:
            prompt_ids = tokenizer.encode(prompt, return_tensors="pt").to(latent.device)
            prompt_emb = self.embedding(prompt_ids)
            hidden = torch.cat([hidden, prompt_emb], dim=1)
        
        # 自回归生成
        generated_ids = []
        for _ in range(max_new_tokens):
            decoder_output = self.decoder(hidden, hidden)
            logits = self.lm_head(decoder_output[:, -1:])
            
            # 采样
            logits = logits / temperature
            probs = F.softmax(logits, dim=-1)
            
            # Top-p 采样
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumsum = torch.cumsum(sorted_probs, dim=-1)
            mask = cumsum > top_p
            sorted_probs[mask] = 0
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
            
            next_token = sorted_indices.gather(1, torch.multinomial(sorted_probs, 1))
            generated_ids.append(next_token.item())
            
            # 更新 hidden
            next_emb = self.embedding(next_token)
            hidden = torch.cat([hidden, next_emb], dim=1)
            
            if next_token.item() == tokenizer.eos_token_id:
                break
        
        # 解码
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # 置信度
        confidence = self.confidence_head(hidden.mean(dim=1)).item()
        
        return ReconstructionOutput(
            text=generated_text,
            confidence=confidence,
            filled_details=[],  # 可扩展
            distortion_warnings=["高方差区域"] if confidence < 0.5 else [],
        )


class DiffusionReconstructor(nn.Module):
    """扩散模型重构器 (可选的高质量模式)"""
    
    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 512,
        vocab_size: int = 50000,
        num_steps: int = 50,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_steps = num_steps
        
        # 条件编码器
        self.condition_encoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        
        # U-Net 主干
        self.unet = DiffusionUNet(hidden_dim, vocab_size)
        
        # 噪声调度
        self.beta_schedule = self._cosine_schedule()
    
    def _cosine_schedule(self) -> torch.Tensor:
        t = torch.arange(self.num_steps + 1)
        alphas = torch.cos((t / self.num_steps + 0.008) / 1.008 * torch.pi / 2) ** 2
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        return torch.clip(betas, 0.0001, 0.02)
    
    @torch.inference_mode()
    def generate(
        self,
        latent: torch.Tensor,
        tokenizer,
    ) -> str:
        """DDPM 采样生成"""
        # 条件
        cond = self.condition_encoder(latent)
        
        # 从噪声开始
        x = torch.randn(1, self.latent_dim, device=latent.device)
        
        for t in reversed(range(self.num_steps)):
            t_tensor = torch.tensor([t], device=latent.device)
            
            # 预测噪声
            noise_pred = self.unet(x, t_tensor, cond)
            
            # 去噪
            alpha = 1 - self.beta_schedule[t]
            x = (x - noise_pred * self.beta_schedule[t].sqrt()) / alpha.sqrt()
            
            if t > 0:
                x += torch.randn_like(x) * self.beta_schedule[t].sqrt()
        
        # 简化：返回嵌入而非文本 (实际需要解码器)
        return "[重构的记忆]"


class DiffusionUNet(nn.Module):
    """简化 U-Net 用于文本扩散"""
    
    def __init__(self, hidden_dim: int, vocab_size: int):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
        )
        
        self.encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        
        self.output = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t.float().unsqueeze(-1))
        h = self.encoder(x + t_emb + cond)
        h = self.decoder(h)
        return self.output(h)

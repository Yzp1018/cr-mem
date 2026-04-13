"""CR-Mem 模块单元测试"""
import pytest
import torch
import sys
sys.path.insert(0, '.')

from src.modules import (
    MetaCognitiveController,
    ProbabilisticEncoder,
    ModernHopfieldLayer,
    DiffusionGNNLayer,
    GenerativeReconstructor,
    ReconsolidationLoop,
)


def test_meta_controller():
    controller = MetaCognitiveController(hidden_dim=128)
    x = torch.randn(2, 128)
    result = controller(x)
    
    assert result["task_type"].shape == (2, 4)
    assert result["attention_weights"].shape == (2, 4)
    assert result["retrieval_depth"].shape == (2,)
    print("✅ MetaController test passed")


def test_probabilistic_encoder():
    encoder = ProbabilisticEncoder(input_dim=128, latent_dim=64)
    x = torch.randn(2, 128)
    
    z, info = encoder.encode(x, time_decay=0.0, usage_count=1.0)
    assert z.shape == (2, 64)
    
    # 测试时间衰减
    z2, info2 = encoder.encode(x, time_decay=0.5, usage_count=1.0)
    assert info['log_var'].mean() <= info2['log_var'].mean()  # 时间久方差大
    
    print("✅ ProbabilisticEncoder test passed")


def test_hopfield():
    hopfield = ModernHopfieldLayer(embedding_dim=64, num_patterns=100)
    
    patterns = torch.randn(10, 64)
    hopfield.store_patterns(patterns, salience=torch.ones(10))
    
    query = patterns[0] + torch.randn(1, 64) * 0.1
    result = hopfield(query, top_k=3)
    
    assert result["retrieved"].shape == (1, 3, 64)
    print("✅ Hopfield test passed")


def test_gnn():
    gnn = DiffusionGNNLayer(node_dim=64, hidden_dim=32, num_layers=2)
    
    node_feats = torch.randn(5, 64)
    edge_idx = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    query = torch.randn(1, 64)
    
    out, scores = gnn(node_feats, edge_idx, query)
    assert out.shape == (5, 32)
    assert scores.shape == (5,)
    print("✅ GNN test passed")


def test_reconsolidation():
    recons = ReconsolidationLoop(embedding_dim=64)
    
    memories = [
        {"id": "m1", "mu": torch.randn(64), "log_var": torch.zeros(64),
         "salience": 0.5, "usage_count": 1}
    ]
    
    # confirmed
    updates = reconsolidation.forward(memories, "confirmed")
    assert len(updates) > 0
    
    print("✅ Reconsolidation test passed")


if __name__ == "__main__":
    test_meta_controller()
    test_probabilistic_encoder()
    test_hopfield()
    test_gnn()
    test_reconsolidation()
    print("\n🎉 All tests passed!")

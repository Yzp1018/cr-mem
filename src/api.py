#!/usr/bin/env python3
"""
CR-Mem Web API 服务器
"""
from flask import Flask, request, jsonify
import torch
import sys
sys.path.insert(0, '.')

from src.core import MemoryAgent

app = Flask(__name__)
agent = None

def get_agent():
    global agent
    if agent is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        agent = MemoryAgent(device=device)
    return agent

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/memory", methods=["POST"])
def add_memory():
    data = request.json
    agent = get_agent()
    mem_id = agent.store(data["content"], data.get("type", "episodic"))
    return jsonify({"id": mem_id})

@app.route("/memory/<mem_id>", methods=["GET"])
def get_memory(mem_id):
    agent = get_agent()
    mem = agent.memory_system.memory_store.get(mem_id)
    if mem:
        return jsonify({"id": mem.id, "content": mem.content, "salience": mem.salience})
    return jsonify({"error": "Not found"}), 404

@app.route("/recall", methods=["POST"])
def recall():
    data = request.json
    agent = get_agent()
    results = agent.recall(data["query"], top_k=data.get("top_k", 5))
    return jsonify([{"id": r["id"], "content": r["content"], "confidence": r["confidence"]} for r in results])

@app.route("/remember", methods=["POST"])
def remember_with_feedback():
    """带反馈的记忆"""
    data = request.json
    agent = get_agent()
    result = agent.remember_with_feedback(
        query=data["query"],
        feedback=data["feedback"],
        correction=data.get("correction")
    )
    return jsonify(result)

@app.route("/stats", methods=["GET"])
def stats():
    agent = get_agent()
    return jsonify(agent.get_memory_stats())

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)

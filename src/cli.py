#!/usr/bin/env python3
"""CR-Mem CLI"""
import argparse, torch, sys
sys.path.insert(0, '.')
from src.core import MemoryAgent

def cmd_store(agent, content, mtype):
    mem_id = agent.store(content, mtype)
    print(f"Stored: {mem_id}")

def cmd_recall(agent, query, k=5):
    results = agent.recall(query, top_k=k)
    for i, r in enumerate(results, 1):
        print(f"{i}. {r['content'][:50]}... (conf:{r['confidence']:.2f})")

def cmd_stats(agent):
    stats = agent.get_memory_stats()
    print(f"Total: {stats['total_memories']}, Avg Salience: {stats['avg_salience']:.3f}")

def interactive():
    agent = MemoryAgent(device="cpu")
    print("CR-Mem Interactive. Commands: store, recall, stats, quit")
    while True:
        cmd = input("> ").strip().lower()
        if cmd == "quit": break
        elif cmd.startswith("store "):
            content = cmd[6:].strip('"')
            cmd_store(agent, content, "episodic")
        elif cmd.startswith("recall "):
            cmd_recall(agent, cmd[7:].strip('"'))
        elif cmd == "stats": cmd_stats(agent)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", nargs="?", default="interactive")
    parser.add_argument("content", nargs="?")
    parser.add_argument("--type", "-t", default="episodic")
    parser.add_argument("--top-k", "-k", type=int, default=5)
    args = parser.parse_args()
    
    agent = MemoryAgent(device="cuda" if torch.cuda.is_available() else "cpu")
    
    if args.cmd == "store" and args.content:
        cmd_store(agent, args.content, args.type)
    elif args.cmd == "recall" and args.content:
        cmd_recall(agent, args.content, args.top_k)
    elif args.cmd == "stats":
        cmd_stats(agent)
    else:
        interactive()

if __name__ == "__main__":
    main()

"""
CR-Mem 与 LangChain/MemGPT 集成层
"""
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
import torch


class CRMemLangChainAdapter:
    """LangChain 记忆适配器
    
    将 CR-Mem 接入 LangChain 的 Memory 接口
    """
    
    def __init__(
        self,
        cr_memory,
        return_messages: bool = True,
        output_key: str = "output",
        input_key: str = "input",
    ):
        self.cr_memory = cr_memory
        self.return_messages = return_messages
        self.output_key = output_key
        self.input_key = input_key
    
    def load_memory_variables(self) -> Dict[str, Any]:
        """加载记忆变量 (LangChain 接口)"""
        # 获取所有记忆
        memories = []
        for mem_id, mem in self.cr_memory.memory_store.items():
            memories.append({
                "content": mem.content,
                "type": mem.memory_type,
                "salience": mem.salience,
            })
        
        if self.return_messages:
            # 转换为消息格式
            from langchain.schema import HumanMessage, AIMessage
            messages = []
            for mem in memories[-10:]:  # 最近10条
                messages.append(HumanMessage(content=mem["content"]))
            return {"memory": memories, "messages": messages}
        
        return {"memory": memories}
    
    def save_context(self, inputs: Dict, output: Dict):
        """保存上下文 (LangChain 接口)"""
        # 从输入提取内容并存储
        input_text = inputs.get(self.input_key, "")
        output_text = output.get(self.output_key, "")
        
        if input_text:
            emb = self.cr_memory._get_embedding(input_text)
            self.cr_memory.add_memory(
                content=input_text,
                embedding=emb,
                memory_type="episodic",
            )
        
        if output_text:
            emb = self.cr_memory._get_embedding(output_text)
            self.cr_memory.add_memory(
                content=output_text,
                embedding=emb,
                memory_type="semantic",
            )
    
    def clear(self):
        """清除所有记忆"""
        self.cr_memory.memory_store.clear()
        self.cr_memory.causal_graph.nodes.clear()
        self.cr_memory.causal_graph.edges.clear()


class CRMemMemGPTAdapter:
    """MemGPT 记忆适配器
    
    实现 MemGPT 的基础接口
    """
    
    def __init__(self, cr_memory):
        self.cr_memory = cr_memory
        self.message_history = []
        self.persona = "You are a helpful AI assistant with persistent memory."
    
    def get_context(self, max_tokens: int = 2000) -> str:
        """获取上下文 (类似 MemGPT 的 get_context_window)"""
        # 检索相关记忆
        context_parts = [self.persona, "\n\nRelevant memories:"]
        
        for mem in list(self.cr_memory.memory_store.values())[-5:]:
            context_parts.append(f"- {mem.content}")
        
        return "\n".join(context_parts)
    
    def insert(self, message: str):
        """插入新消息到记忆"""
        self.message_history.append(message)
        
        # 提取并存储
        emb = self.cr_memory._get_embedding(message)
        self.cr_memory.add_memory(
            content=message,
            embedding=emb,
            memory_type="episodic",
        )
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """搜索记忆"""
        emb = self.cr_memory._get_embedding(query)
        results = self.cr_memory.retrieve(emb, top_k=k)
        
        return [
            {"content": r.content, "relevance": r.confidence}
            for r in results
        ]
    
    def prune(self, keep_last_n: int = 10):
        """修剪旧记忆"""
        # 按显著性排序，保留最重要的
        mems = sorted(
            self.cr_memory.memory_store.values(),
            key=lambda m: m.salience,
            reverse=True,
        )
        
        to_keep = {m.id for m in mems[:keep_last_n]}
        to_remove = set(self.cr_memory.memory_store.keys()) - to_keep
        
        for mem_id in to_remove:
            del self.cr_memory.memory_store[mem_id]


class CRMemVectorStore:
    """CR-Mem 向量存储适配器
    
    封装为 LangChain VectorStore 接口
    """
    
    def __init__(self, cr_memory, embedding_function=None):
        self.cr_memory = cr_memory
        self.embedding_function = embedding_function
    
    def add_texts(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict]] = None,
    ) -> List[str]:
        """添加文本"""
        ids = []
        for i, text in enumerate(texts):
            emb = self.cr_memory._get_embedding(text)
            mem_id = self.cr_memory.add_memory(
                content=text,
                embedding=emb,
                memory_type=metadatas[i].get("type", "semantic") if metadatas else "semantic",
            )
            ids.append(mem_id)
        return ids
    
    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[Dict] = None,
    ) -> List[Dict]:
        """相似度搜索"""
        emb = self.cr_memory._get_embedding(query)
        results = self.cr_memory.retrieve(emb, top_k=k)
        
        return [
            {"content": r.content, "metadata": {"id": r.memory_id}}
            for r in results
        ]
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
    ) -> List[tuple]:
        """带分数的相似度搜索"""
        emb = self.cr_memory._get_embedding(query)
        results = self.cr_memory.retrieve(emb, top_k=k)
        
        return [
            ({"content": r.content, "metadata": {"id": r.memory_id}}, r.confidence)
            for r in results
        ]


# LangChain LCEL 集成
def create_cr_mem_retriever(cr_memory, search_kwargs: dict = None):
    """创建 LangChain Retriever"""
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    
    class CRMemRetriever(BaseRetriever):
        cr_memory = cr_memory
        
        def _get_relevant_documents(
            self,
            query: str,
            *,
            run_manager: CallbackManagerForRetrieverRun,
        ) -> List:
            k = search_kwargs.get("k", 4) if search_kwargs else 4
            emb = self.cr_memory._get_embedding(query)
            results = self.cr_memory.retrieve(emb, top_k=k)
            
            from langchain.schema import Document
            return [
                Document(
                    page_content=r.content,
                    metadata={"id": r.memory_id, "confidence": r.confidence}
                )
                for r in results
            ]
    
    return CRMemRetriever()

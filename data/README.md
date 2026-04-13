# CR-Mem 数据集说明

## 1. 数据集获取

### 内置模拟数据集
项目内置了 `MemoryDataset` 类，自动生成模拟数据进行训练测试。

### 外部数据集格式

#### JSONL 格式 (推荐)
```jsonl
{"id": "mem_001", "content": "昨天去了海边", "type": "episodic", "salience": 0.8, "timestamp": 1700000000}
{"id": "mem_002", "content": "Python是编程语言", "type": "semantic", "salience": 0.6, "timestamp": 1700000100}
{"id": "mem_003", "content": "骑自行车方法", "type": "procedural", "salience": 0.7, "timestamp": 1700000200}
```

#### CSV 格式
```csv
id,content,type,salience,timestamp
mem_001,昨天去了海边,episodic,0.8,1700000000
mem_002,Python是编程语言,semantic,0.6,1700000100
```

---

## 2. 字段说明

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| id | string | ✅ | 唯一标识符 |
| content | string | ✅ | 记忆内容文本 |
| type | string | ✅ | 记忆类型: episodic/semantic/procedural/working |
| salience | float | ❌ | 显著性 0-1，默认 0.5 |
| timestamp | float | ❌ | 时间戳，默认当前时间 |
| embedding | array | ❌ | 预计算 embedding，可选 |
| modalities | array | ❌ | 多模态: ["text", "image", "audio"] |
| associations | object | ❌ | 关联记忆: {mem_id: weight} |

---

## 3. 示例数据

### 情景记忆 (episodic)
```json
{"id": "ep_001", "content": "2024年夏天我去青岛金沙滩玩沙子", "type": "episodic", "salience": 0.9}
```

### 语义记忆 (semantic)
```json
{"id": "sem_001", "content": "Python是一种高级编程语言", "type": "semantic", "salience": 0.7}
```

### 程序记忆 (procedural)
```json
{"id": "proc_001", "content": "骑自行车保持平衡: 眼睛看前方、身体放松", "type": "procedural", "salience": 0.8}
```

### 多模态记忆
```json
{"id": "mm_001", "content": "海边日出照片", "type": "episodic", "modalities": ["text", "image"]}
```

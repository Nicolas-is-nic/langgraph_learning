# State 与 Stream Mode 总结

## State（状态）

图的全局数据容器，节点通过返回字典来更新。

```python
class State(TypedDict):
    messages: Annotated[list, add_messages]  # add_messages = 追加，不覆盖
    name: str                                 # 可选自定义字段
```

---

## Stream Mode（流式模式）

### 五种模式

| 模式 | 返回内容 | 粒度 | 典型场景 |
|------|---------|------|---------|
| 默认 | `{"节点名": State}` | 节点级 | 需要知道哪个节点产出 |
| `"updates"` | `{"节点名": 增量}` | 节点级 | 只关心新内容 |
| `"values"` | 完整State | 节点级 | 不需要节点名包裹 |
| `"messages"` | LLM的token | token级 | 打字机效果 |
| `"custom"` | 自定义数据 | 任意 | 工具执行进度 |

### 核心代码与chunk结构

```python
# 默认模式 - chunk结构: {"节点名": 完整State}
# 示例: {"chatbot": {"messages": [Human, AI]}}
for event in graph.stream({...}):
    for value in event.values():  # 取出State
        print(value["messages"][-1].content)

# updates模式 - chunk结构: {"节点名": 增量更新}
# 示例: {"chatbot": {"messages": [AI]}}  ← 只有新增的消息
for chunk in graph.stream({...}, stream_mode="updates"):

# values模式 - chunk结构: 直接是State，无节点名包裹
# 示例: {"messages": [Human, AI]}
for chunk in graph.stream({...}, stream_mode="values"):

# messages模式 - chunk结构: 单个token字符串
# 示例: "你" "好" "啊"  ← 逐字输出
for chunk in graph.stream({...}, stream_mode="messages"):

# custom模式 - chunk结构: get_stream_writer发送的任意数据
# 示例: "已加载 10 条"  ← 工具内部发送的进度
for chunk in graph.stream({...}, stream_mode="custom"):
```

---

## get_stream_writer

在工具执行**过程中**发送进度，普通stream mode只能在节点执行**完成后**返回。

```python
def search_tool(query: str):
    writer = get_stream_writer()
    writer("正在搜索...")  # 进度信息
    return results
```

**必须配合 `stream_mode="custom"` 使用**，其他模式接收不到。

---

## 多模式组合

```python
for chunk in graph.stream({...}, stream_mode=["updates", "messages"]):
    ...
```

**使用场景**：需要同时观察多种信息时。比如既要看到节点执行流程（updates），又要看到AI逐字回复（messages）。

---

## 同步 vs 异步

核心逻辑一样，只是函数定义和调用方式不同：

| 方面 | 同步 | 异步 |
|------|------|------|
| 函数 | `def` | `async def` |
| 调用 | `graph.stream()` | `graph.astream()` |
| 遍历 | `for` | `async for` |

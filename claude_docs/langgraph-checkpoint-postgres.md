# LangGraph Checkpoint（PostgresSaver）详解

## 一、Checkpoint 的作用

LangGraph 的 checkpoint 机制解决了一个核心问题：**图的执行状态持久化**。

没有 checkpoint 时，图是无状态的——每次 `invoke` 都是全新的对话。有了 checkpoint 后：

- 每个**节点执行完毕后**，当前 State 会自动保存
- 通过相同的 `thread_id` 再次调用，图会加载上一次的状态，实现多轮对话
- 保留完整的状态历史，支持时间旅行（回溯到任意历史快照）
- 支持中断恢复（节点执行到一半崩溃了，可以从断点继续）

## 二、基本用法

### 2.1 创建 checkpointer

```python
from langgraph.checkpoint.postgres import PostgresSaver

# from_conn_string 返回上下文管理器，需要用 with 语句管理连接生命周期
with PostgresSaver.from_conn_string(
    "postgresql://user:pass@localhost:5432/dbname"
) as checkpointer:
    # setup() 在数据库中创建所需的表结构（幂等操作，重复调用不会报错）
    checkpointer.setup()

    # 传入 agent
    agent = create_agent(
        model=llm,
        tools=[get_weather],
        checkpointer=checkpointer
    )
```

### 2.2 多轮对话

```python
config = {"configurable": {"thread_id": "1"}}

# 第一轮
response1 = agent.invoke(
    {"messages": [{"role": "user", "content": "北京的天气如何？"}]},
    config
)

# 第二轮（同一个 thread_id，能看到第一轮的对话历史）
response2 = agent.invoke(
    {"messages": [{"role": "user", "content": "上海呢？"}]},
    config
)
```

- **相同的 `thread_id`** → 加载上一次的状态，实现连续对话
- **不同的 `thread_id`** → 全新对话，互不干扰

### 2.3 日常开发只需关注的 API

开发时不需要直接操作数据库表，通过以下 API 即可完成所有操作：

```python
checkpointer.setup()                          # 初始化（只调一次）
agent = create_agent(checkpointer=checkpointer)  # 传入 checkpointer
agent.invoke({"messages": [...]}, config)       # 自动存状态
graph.get_state(config)                         # 读当前状态
graph.get_state_history(config)                 # 读历史状态
graph.update_state(config, {"name": "新值"})    # 手动改状态
```

## 三、数据库表结构

`checkpointer.setup()` 按顺序执行迁移 SQL，创建 4 张表。

### 3.1 checkpoint_migrations（迁移版本管理）

```sql
CREATE TABLE checkpoint_migrations (
    v INTEGER PRIMARY KEY
);
```

记录当前数据库执行到了第几条迁移 SQL。`setup()` 每次运行时先查这张表，只执行还没跑过的迁移。

开发时**不需要关注**这张表，它是数据库表结构的版本管理机制，类似于 Django 的 `migrate`、Flyway。随着 LangGraph 版本迭代，可能需要新增表、加字段、加索引，迁移机制确保升级不会丢数据。

### 3.2 checkpoints（核心表 — 检查点元数据）

```sql
CREATE TABLE checkpoints (
    thread_id TEXT NOT NULL,            -- 对话线程 ID
    checkpoint_ns TEXT NOT NULL DEFAULT '', -- 命名空间（嵌套图使用）
    checkpoint_id TEXT NOT NULL,        -- 检查点唯一 ID（单调递增，可用于排序）
    parent_checkpoint_id TEXT,          -- 父检查点 ID（用于时间旅行回溯）
    type TEXT,                          -- 序列化类型标识
    checkpoint JSONB NOT NULL,          -- 完整的 Checkpoint 对象
    metadata JSONB NOT NULL DEFAULT '{}', -- 元数据
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);
```

其中 `checkpoint` 字段存储的 JSONB 结构如下：

```json
{
    "v": 1,
    "id": "1ef5...",
    "ts": "2025-01-15T10:30:00+00:00",
    "channel_values": {
        "messages": [HumanMessage(...), AIMessage(...), ToolMessage(...)],
        "llm_calls": 3
    },
    "channel_versions": {
        "messages": "000002",
        "llm_calls": "000003"
    },
    "versions_seen": {
        "llm_call": {"messages": "000001", "llm_calls": "000002"}
    }
}
```

各字段含义：

| 字段 | 含义 |
|------|------|
| `v` | 检查点格式版本，当前为 `1` |
| `id` | 检查点唯一 ID，单调递增 |
| `ts` | 时间戳（ISO 8601 格式） |
| `channel_values` | **你的 State 数据**，key 是字段名，value 是实际值 |
| `channel_versions` | 每个 channel 的版本号，每次更新 +1 |
| `versions_seen` | 每个节点已处理过的 channel 版本，用于决定下一步执行哪个节点 |

### 3.3 checkpoint_blobs（存储每个 channel 的增量数据）

```sql
CREATE TABLE checkpoint_blobs (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL,        -- State 中的字段名
    version TEXT NOT NULL,        -- 该 channel 的版本号
    type TEXT NOT NULL,           -- 序列化类型
    blob BYTEA,                   -- 序列化后的二进制数据
    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
);
```

存储每个 State 字段在某个版本下的原始值（二进制格式）。每次 channel 被更新就写一条新记录，**旧记录保留**。这是实现版本回溯的基础。

### 3.4 checkpoint_writes（存储节点执行中的中间写入）

```sql
CREATE TABLE checkpoint_writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,        -- 任务 ID
    idx INTEGER NOT NULL,         -- 写入顺序索引
    channel TEXT NOT NULL,        -- 写入的 channel 名
    type TEXT,                     -- 序列化类型
    blob BYTEA NOT NULL,          -- 写入的数据
    task_path TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);
```

存储节点还没完成时的中间写入。比如节点正在并行执行多个工具调用，每个工具调用的结果先写到这里，等全部完成后合并成完整的 checkpoint。这就是中断恢复的基础。

### 3.5 表之间的关系

```
checkpoints（检查点元数据）
    ├── channel_values：State 的当前值（存在 JSONB 中）
    ├── channel_versions：每个 channel 的版本号
    │
    ├── checkpoint_blobs（每个 channel 每个版本的原始数据）
    │   └── 支持：版本回溯、时间旅行
    │
    └── checkpoint_writes（节点执行中的中间写入）
        └── 支持：中断恢复、并行工具调用
```

## 四、核心概念

### 4.1 Channel 与 State 的关系

**Channel 就是 State 中的每个字段**，是同一个东西的不同视角：

```python
class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]  # channel "messages"
    llm_calls: int                                        # channel "llm_calls"
```

| 用户视角 | LangGraph 内部视角 |
|---------|-------------------|
| State 的字段 `messages` | channel `"messages"` |
| State 的字段 `llm_calls` | channel `"llm_calls"` |

Channel 在 State 字段基础上还携带了额外信息：

- **版本号**（version）— 每次 channel 被更新，版本号 +1
- **更新策略**（Reducer）— `operator.add`（追加）或无 Reducer（直接覆盖）
- **序列化数据**（blob）— 存在 `checkpoint_blobs` 表中的二进制数据

`checkpoint_blobs` 中的记录示例：

```
thread_id="1", channel="messages",  version="000001", blob=<序列化数据>
thread_id="1", channel="messages",  version="000002", blob=<序列化数据>
thread_id="1", channel="llm_calls", version="000001", blob=<序列化数据>
```

每一个版本都保留，这就是 LangGraph 能做到时间旅行的原因。

### 4.2 checkpoint_ns（命名空间）

`ns` 是 namespace 的缩写，用于**嵌套图**（一个图里面包含另一个子图）。每个子图有自己的 State，`checkpoint_ns` 用来区分不同层级的 State：

| 层级 | checkpoint_ns 值 |
|------|-----------------|
| 根图 | `""`（空字符串，默认值） |
| 子图 A | `"subgraph_a"` |
| 子图 A 内的子图 B | `"subgraph_a:subgraph_b"` |

单层图中 `checkpoint_ns` 永远是空字符串，不会用到。

### 4.3 为什么 State 只有两三个字段，却需要这么多表

| 需求 | 对应的表 |
|------|---------|
| 存当前 State 的完整快照 | `checkpoints.channel_values` |
| 存每个字段的**历史版本**（支持回溯） | `checkpoint_blobs` |
| 存节点执行中的**中间结果**（支持中断恢复） | `checkpoint_writes` |
| 记录每个节点**看到过哪些版本**（决定下一步执行谁） | `checkpoints.versions_seen` |
| 追踪数据库迁移版本 | `checkpoint_migrations` |

核心思想：checkpointer 不仅保存 State，还要支持版本回溯、中断恢复、嵌套图等高级功能，所以把 State 拆成了多张表来存储。

## 五、为什么选择 PostgreSQL 而非 MySQL

LangGraph 官方选择 PostgreSQL 作为 checkpoint 的推荐后端，是基于其应用场景的技术权衡。

### 5.1 JSONB 数据类型的原生优势

Checkpoint 需要高效存储复杂的 AI 应用状态，这些状态被序列化为 JSON（非结构化数据）。PostgreSQL 的 `jsonb` 数据类型支持高效的二进制存储和索引，查询性能约为 MySQL 的 3 倍。且 PostgreSQL 对单个字段的大小限制为 1GB，远高于 MongoDB 的 16MB 限制，对需要保存大量上下文的 AI 应用至关重要。

### 5.2 完整的 ACID 事务支持

Checkpoint 机制要求数据的绝对可靠。PostgreSQL 在所有配置下都默认提供完整的 ACID 事务支持，保证状态数据在并发访问和系统故障时的一致性。此外，PostgreSQL 的"管道模式"（Pipeline Mode）允许在单个网络往返中批量处理多个命令，显著减少高延迟环境下的数据库交互次数。

### 5.3 复杂查询性能

在大数据量、高并发的复杂查询场景下，PostgreSQL 的综合性能约为 MySQL 的 1.6 倍。其成熟的查询优化器能更好地为复杂 checkpoint 查询生成高效的执行计划。

### 5.4 生态与扩展性

PostgreSQL 拥有丰富的插件生态，如 `pgvector`（高效向量检索，同样源自 LangChain 团队），适应 AI 技术栈的快速发展。

### 5.5 架构开放性

LangGraph 的架构并未与 PostgreSQL 强耦合。它通过 `BaseCheckpointSaver` 抽象接口支持接入任何后端。社区中已有 MySQL、OceanBase 等的实现（如 `langgraph-checkpoint-mysql`，要求 MySQL >= 8.0.19 以确保 JSON 支持），JSON 处理能力是关键考量因素。

### 5.6 总结

| 维度 | PostgreSQL | MySQL |
|------|-----------|-------|
| JSON 存储与查询 | `jsonb` 原生支持，性能优异 | `JSON` 类型支持，性能较弱 |
| 单字段大小限制 | 1GB | 约 4GB（取决于配置） |
| 事务支持 | 全配置 ACID | 部分引擎不支持 |
| 复杂查询优化 | 成熟优化器 | 相对较弱 |
| AI 生态 | pgvector 等插件丰富 | 较少 |
| LangGraph 官方支持 | 首选 | 社区实现 |

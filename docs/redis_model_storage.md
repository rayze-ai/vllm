# Redis Model Storage for vLLM

vLLM 现在支持将模型权重存储在 Redis 数据库中，这为分布式模型加载提供了高效的解决方案。Redis 7.0+ 支持更大的单个值存储，使得存储大型模型权重成为可能。

## 功能特性

- **分布式存储**: 模型权重存储在 Redis 中，支持多节点访问
- **大模型支持**: 利用 Redis 7.0+ 的大值存储能力
- **数据压缩**: 支持 gzip 压缩以减少存储空间
- **分块存储**: 将大型权重文件分块存储，避免单个值过大
- **元数据管理**: 完整的模型元数据存储和检索
- **多种格式支持**: 支持 safetensors 和 PyTorch 格式

## 安装要求

1. **Redis 服务器**: 版本 7.0 或更高（推荐）
2. **Python 依赖**:
   ```bash
   pip install redis tqdm
   ```

## 快速开始

### 1. 启动 Redis 服务器

```bash
# 使用 Docker
docker run -d --name redis-server -p 6379:6379 redis:7.0

# 或使用本地安装
redis-server
```

### 2. 存储模型到 Redis

#### 使用命令行工具

```bash
# 存储 Hugging Face 模型
python -m vllm.model_executor.model_loader.redis_put \
    "microsoft/DialoGPT-medium" \
    "dialogpt-medium" \
    --redis-host localhost \
    --redis-port 6379

# 存储本地模型
python -m vllm.model_executor.model_loader.redis_put \
    "/path/to/local/model" \
    "my-local-model" \
    --redis-host localhost \
    --redis-port 6379
```

#### 使用 Python API

```python
from vllm.model_executor.model_loader.redis_put import store_model_to_redis

# 存储 Hugging Face 模型
store_model_to_redis(
    model_path="microsoft/DialoGPT-medium",
    model_name="dialogpt-medium",
    redis_host="localhost",
    redis_port=6379
)

# 存储本地模型
store_model_to_redis(
    model_path="/path/to/local/model",
    model_name="my-local-model",
    redis_host="localhost",
    redis_port=6379
)
```

### 3. 从 Redis 加载模型

#### 使用 vLLM API

```python
from vllm import LLM, SamplingParams
from vllm.config import LoadConfig, LoadFormat
from vllm.model_executor.model_loader.redis_loader import create_redis_loader_config

# 创建 Redis 加载器配置
loader_config = create_redis_loader_config(
    model_name="dialogpt-medium",
    redis_host="localhost",
    redis_port=6379
)

# 创建加载配置
load_config = LoadConfig(
    load_format=LoadFormat.REDIS,
    model_loader_extra_config=loader_config
)

# 加载模型
llm = LLM(
    model="dummy",  # 会被 Redis 加载器覆盖
    load_config=load_config,
    trust_remote_code=True
)

# 运行推理
sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=100)
outputs = llm.generate(["Hello, how are you?"], sampling_params)
print(outputs[0].outputs[0].text)
```

#### 使用命令行工具

```bash
# 列出 Redis 中的模型
python -m vllm.model_executor.model_loader.redis_loader list \
    --redis-host localhost \
    --redis-port 6379

# 获取模型信息
python -m vllm.model_executor.model_loader.redis_loader info \
    "dialogpt-medium" \
    --redis-host localhost \
    --redis-port 6379
```

### 4. 使用示例脚本

```bash
# 存储模型
python examples/redis_model_example.py store \
    --model-path "microsoft/DialoGPT-medium" \
    --model-name "dialogpt-medium"

# 加载模型并运行推理
python examples/redis_model_example.py load \
    --model-name "dialogpt-medium"

# 列出所有模型
python examples/redis_model_example.py list
```

## 配置选项

### Redis 配置

| 参数             | 默认值      | 描述                   |
| ---------------- | ----------- | ---------------------- |
| `redis_host`     | `localhost` | Redis 服务器地址       |
| `redis_port`     | `6379`      | Redis 服务器端口       |
| `redis_db`       | `0`         | Redis 数据库编号       |
| `redis_password` | `None`      | Redis 密码（如果需要） |
| `redis_ssl`      | `False`     | 是否使用 SSL 连接      |

### 存储配置

| 参数              | 默认值  | 描述                          |
| ----------------- | ------- | ----------------------------- |
| `compression`     | `True`  | 是否压缩模型权重              |
| `chunk_size`      | `500MB` | 每个分块的最大大小            |
| `max_memory_mb`   | `10240MB` | Redis 内存限制（MB）         |
| `enable_pipeline` | `True`  | 是否启用 Redis 管道优化       |
| `use_safetensors` | `True`  | 是否优先使用 safetensors 格式 |
| `fall_back_to_pt` | `True`  | 是否回退到 PyTorch 格式       |

## 高级用法

### 自定义 Redis 配置

```python
from vllm.model_executor.model_loader.redis_put import RedisModelStorage

# 创建自定义存储实例
storage = RedisModelStorage(
    redis_host="redis.example.com",
    redis_port=6380,
    redis_db=1,
    redis_password="your_password",
    redis_ssl=True,
    compression=True,
    chunk_size=1024 * 1024 * 500,  # 500MB chunks
    max_memory_mb=20480,  # 20GB memory limit
    enable_pipeline=True  # Enable Redis pipeline for better performance
)

# 存储模型
storage.store_model_from_hf(
    model_id="microsoft/DialoGPT-medium",
    model_name="dialogpt-medium",
    show_progress=True
)

# 获取模型元数据
metadata = storage.get_model_metadata("dialogpt-medium")
print(f"Model has {len(metadata['weights'])} weights")

# 删除模型
storage.delete_model("dialogpt-medium")

# 关闭连接
storage.close()
```

### 批量操作

```python
from vllm.model_executor.model_loader.redis_put import RedisModelStorage

storage = RedisModelStorage()

# 批量存储多个模型
models = [
    ("microsoft/DialoGPT-small", "dialogpt-small"),
    ("microsoft/DialoGPT-medium", "dialogpt-medium"),
    ("microsoft/DialoGPT-large", "dialogpt-large")
]

for model_id, model_name in models:
    print(f"Storing {model_id} as {model_name}...")
    storage.store_model_from_hf(model_id, model_name)

# 列出所有模型
models = storage.list_stored_models()
print(f"Stored models: {models}")

storage.close()
```

## 性能优化

### Redis 配置优化

1. **内存配置**: 确保 Redis 有足够的内存存储模型权重

   ```bash
   # redis.conf
   maxmemory 10gb
   maxmemory-policy allkeys-lru
   ```

2. **持久化配置**: 根据需要配置 RDB 或 AOF 持久化

   ```bash
   # redis.conf
   save 900 1
   save 300 10
   save 60 10000
   ```

3. **网络优化**: 对于分布式部署，优化网络配置
   ```bash
   # redis.conf
   tcp-keepalive 300
   timeout 0
   ```

### 分块大小优化

根据模型大小和网络条件调整分块大小：

```python
# 小模型，快速网络
chunk_size = 1024 * 1024 * 100  # 100MB

# 中等模型，标准网络
chunk_size = 1024 * 1024 * 500  # 500MB

# 大模型，高速网络
chunk_size = 1024 * 1024 * 1000  # 1GB
```

### 大模型存储优化

对于大型模型（如 70B+ 参数模型），建议以下配置：

```python
# 大模型存储配置
storage = RedisModelStorage(
    chunk_size=1024 * 1024 * 1000,  # 1GB chunks
    max_memory_mb=51200,  # 50GB memory limit
    enable_pipeline=True,  # 启用管道优化
    compression=True  # 启用压缩
)

# 检查内存使用情况
memory_info = storage.get_memory_info()
print(f"Memory usage: {memory_info['memory_usage_percent']:.1f}%")

# 检查是否有足够内存存储新模型
if storage.check_memory_available(5000):  # 5GB
    print("Sufficient memory available")
else:
    print("Insufficient memory")
```

## 故障排除

### 常见问题

1. **连接错误**

   ```
   ConnectionError: Failed to connect to Redis
   ```

   解决方案：检查 Redis 服务器是否运行，网络连接是否正常

2. **内存不足**

   ```
   OOM command not allowed when used memory > 'maxmemory'
   ```

   解决方案：增加 Redis 内存限制或启用 LRU 策略

3. **模型未找到**

   ```
   ValueError: Model 'model-name' not found in Redis
   ```

   解决方案：检查模型名称是否正确，使用 `list` 命令查看可用模型

4. **权重加载失败**
   ```
   ValueError: Following weights were not initialized from Redis
   ```
   解决方案：检查模型架构是否匹配，重新存储模型

### 调试技巧

1. **启用详细日志**

   ```python
   import logging
   logging.basicConfig(level=logging.DEBUG)
   ```

2. **检查 Redis 内存使用**

   ```bash
   redis-cli info memory
   ```

3. **监控 Redis 性能**
   ```bash
   redis-cli monitor
   ```

## 最佳实践

1. **模型命名**: 使用有意义的模型名称，包含版本信息
2. **备份策略**: 定期备份重要的模型权重
3. **监控**: 监控 Redis 内存使用和性能指标
4. **安全**: 在生产环境中使用 Redis 密码和 SSL 连接
5. **测试**: 在部署前测试模型加载和推理功能

## 限制和注意事项

1. **Redis 版本**: 需要 Redis 7.0+ 以支持大值存储
2. **内存要求**: Redis 需要足够的内存存储模型权重
3. **网络延迟**: 分布式部署时需要考虑网络延迟
4. **并发访问**: 多个进程同时访问同一模型时需要注意并发控制

## 贡献

欢迎提交 Issue 和 Pull Request 来改进 Redis 模型存储功能！

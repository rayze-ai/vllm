# vLLM Redis 模型存储功能

vLLM 现在支持将模型权重存储在 Redis 数据库中，为分布式模型加载提供高效解决方案。

## 快速开始

### 1. 安装依赖

```bash
pip install redis>=4.0.0
```

### 2. 启动 Redis 服务器

```bash
# 使用 Docker
docker run -d --name redis-server -p 6379:6379 redis:7.0

# 或使用本地安装
redis-server
```

### 3. 存储模型到 Redis

```bash
# 存储 Hugging Face 模型（使用默认配置）
python -m vllm.model_executor.model_loader.redis_put \
    "microsoft/DialoGPT-medium" \
    "dialogpt-medium"

# 存储大模型（自定义配置）
python -m vllm.model_executor.model_loader.redis_put \
    "meta-llama/Llama-2-70b-chat-hf" \
    "llama-70b" \
    --chunk-size 1000 \
    --max-memory 51200
```

### 4. 从 Redis 加载模型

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

## 主要特性

- **分布式存储**: 模型权重存储在 Redis 中，支持多节点访问
- **大模型支持**: 利用 Redis 7.0+ 的大值存储能力
- **数据压缩**: 支持 gzip 压缩以减少存储空间
- **分块存储**: 将大型权重文件分块存储，避免单个值过大
- **元数据管理**: 完整的模型元数据存储和检索

## 命令行工具

### 存储模型

```bash
python -m vllm.model_executor.model_loader.redis_put \
    <model_path_or_id> \
    <model_name> \
    [--redis-host localhost] \
    [--redis-port 6379] \
    [--redis-db 0] \
    [--redis-password <password>] \
    [--redis-ssl] \
    [--chunk-size 500] \
    [--max-memory 10240] \
    [--no-pipeline] \
    [--no-safetensors] \
    [--no-fallback] \
    [--no-progress]
```

### 列出模型

```bash
python -m vllm.model_executor.model_loader.redis_loader list \
    [--redis-host localhost] \
    [--redis-port 6379] \
    [--redis-db 0] \
    [--redis-password <password>] \
    [--redis-ssl]
```

### 获取模型信息

```bash
python -m vllm.model_executor.model_loader.redis_loader info \
    <model_name> \
    [--redis-host localhost] \
    [--redis-port 6379] \
    [--redis-db 0] \
    [--redis-password <password>] \
    [--redis-ssl]
```

## 示例脚本

查看 `examples/redis_model_example.py` 获取完整的使用示例。

## 详细文档

查看 `docs/redis_model_storage.md` 获取详细的使用说明和配置选项。

## 要求

- Redis 服务器 7.0+
- Python redis 库 >= 4.0.0
- vLLM 已安装

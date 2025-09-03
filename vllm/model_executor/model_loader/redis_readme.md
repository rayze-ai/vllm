# .torchair_cache

# VLLM_CUDAGRAPH_SAVE_PATH = "/mnt/data/vllm_cache"

# VLLM_CUDAGRAPH_SAVE_PATH=/tmp/vllm_cudagraph_cache.pt \

# python -m vllm.entrypoints.api_server \

# --model your-model \

# --max-seq-len-to-capture 2048 \

# --enforce-eager False

# VLLM_CUDAGRAPH_LOAD_PATH=/tmp/vllm_cudagraph_cache.pt \

# python -m vllm.entrypoints.api_server \

# --model your-model \

# --enforce-eager False

# 在 VLLM 中，enforce_eager 选项用于控制是否强制使用即时执行（eager execution）。关闭这个选项会导致执行图的捕获（capture），从而可能延长启动时间。

# 如果希望在启动之前先进行捕获以提高启动速度，可以考虑以下方法：

# 预先编译模型：在应用启动前，通过 VLLM 的 API 先加载并编译模型，这样可以在后续的推理过程中直接使用已经捕获的图。

# 使用缓存文件：确保在模型第一次加载时，将捕获的图保存到磁盘中，以便后续可以直接加载，避免重复捕获。

# 优化模型结构：尽量简化模型，减少不必要的计算，以缩短捕获时间。

# 并行处理：如果可能，考虑在模型加载的同时执行其他初始化任务，以减少整体启动时间。

# 通过这些方法，可以在一定程度上改善启动性能。

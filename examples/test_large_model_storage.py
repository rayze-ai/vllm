#!/usr/bin/env python3
"""
Test script for large model storage in Redis.

This script demonstrates how to store and load large models efficiently.
"""

import time
import torch
from vllm.model_executor.model_loader.redis_put import RedisModelStorage
from vllm.model_executor.model_loader.redis_loader import (
    create_redis_loader_config, list_redis_models, get_redis_model_info
)


def test_memory_management():
    """Test memory management functionality."""
    print("=== Testing Memory Management ===")
    
    storage = RedisModelStorage(
        redis_host="localhost",
        redis_port=6379,
        chunk_size=1024 * 1024 * 500,  # 500MB chunks
        max_memory_mb=10240,  # 10GB limit
        enable_pipeline=True
    )
    
    # Get memory info
    memory_info = storage.get_memory_info()
    print(f"Current memory usage: {memory_info['used_memory_mb']:.1f}MB")
    print(f"Memory limit: {memory_info['max_memory_mb']:.1f}MB")
    print(f"Memory usage percentage: {memory_info['memory_usage_percent']:.1f}%")
    print(f"Available memory: {memory_info['available_memory_mb']:.1f}MB")
    
    # Test memory availability check
    required_mb = 1000  # 1GB
    if storage.check_memory_available(required_mb):
        print(f"✓ Sufficient memory available for {required_mb}MB")
    else:
        print(f"✗ Insufficient memory for {required_mb}MB")
    
    storage.close()


def test_large_tensor_storage():
    """Test storing large tensors."""
    print("\n=== Testing Large Tensor Storage ===")
    
    storage = RedisModelStorage(
        redis_host="localhost",
        redis_port=6379,
        chunk_size=1024 * 1024 * 100,  # 100MB chunks for testing
        enable_pipeline=True
    )
    
    # Create a large tensor (simulating a large model weight)
    print("Creating large tensor...")
    large_tensor = torch.randn(10000, 10000, dtype=torch.float16)  # ~200MB
    print(f"Tensor shape: {large_tensor.shape}")
    print(f"Tensor size: {large_tensor.numel() * 2 / (1024*1024):.1f}MB")
    
    # Serialize and store
    print("Serializing tensor...")
    start_time = time.time()
    serialized_data = storage._serialize_tensor(large_tensor)
    serialize_time = time.time() - start_time
    print(f"Serialization time: {serialize_time:.2f}s")
    print(f"Serialized size: {len(serialized_data) / (1024*1024):.1f}MB")
    
    # Store in chunks
    print("Storing tensor chunks...")
    start_time = time.time()
    metadata = storage._store_weight_chunks("test-model", "large_weight", serialized_data)
    store_time = time.time() - start_time
    print(f"Storage time: {store_time:.2f}s")
    print(f"Number of chunks: {metadata['num_chunks']}")
    
    # Load from chunks
    print("Loading tensor chunks...")
    start_time = time.time()
    loaded_data = storage._load_weight_chunks("test-model", "large_weight", metadata)
    load_time = time.time() - start_time
    print(f"Load time: {load_time:.2f}s")
    
    # Deserialize
    print("Deserializing tensor...")
    start_time = time.time()
    loaded_tensor = storage._deserialize_tensor(loaded_data)
    deserialize_time = time.time() - start_time
    print(f"Deserialization time: {deserialize_time:.2f}s")
    
    # Verify
    if torch.equal(large_tensor, loaded_tensor):
        print("✓ Tensor verification successful")
    else:
        print("✗ Tensor verification failed")
    
    # Clean up
    storage.delete_model("test-model")
    storage.close()
    
    print(f"\nPerformance Summary:")
    print(f"  Serialization: {serialize_time:.2f}s")
    print(f"  Storage: {store_time:.2f}s")
    print(f"  Loading: {load_time:.2f}s")
    print(f"  Deserialization: {deserialize_time:.2f}s")


def test_pipeline_performance():
    """Test Redis pipeline performance."""
    print("\n=== Testing Pipeline Performance ===")
    
    # Test with pipeline enabled
    storage_with_pipeline = RedisModelStorage(
        redis_host="localhost",
        redis_port=6379,
        chunk_size=1024 * 1024 * 10,  # 10MB chunks
        enable_pipeline=True
    )
    
    # Test with pipeline disabled
    storage_without_pipeline = RedisModelStorage(
        redis_host="localhost",
        redis_port=6379,
        chunk_size=1024 * 1024 * 10,  # 10MB chunks
        enable_pipeline=False
    )
    
    # Create test data
    test_tensor = torch.randn(1000, 1000, dtype=torch.float16)  # ~2MB
    serialized_data = storage_with_pipeline._serialize_tensor(test_tensor)
    
    # Test with pipeline
    print("Testing with pipeline enabled...")
    start_time = time.time()
    metadata1 = storage_with_pipeline._store_weight_chunks("test-pipeline", "weight1", serialized_data)
    pipeline_time = time.time() - start_time
    
    # Test without pipeline
    print("Testing with pipeline disabled...")
    start_time = time.time()
    metadata2 = storage_without_pipeline._store_weight_chunks("test-no-pipeline", "weight1", serialized_data)
    no_pipeline_time = time.time() - start_time
    
    print(f"Pipeline enabled time: {pipeline_time:.3f}s")
    print(f"Pipeline disabled time: {no_pipeline_time:.3f}s")
    print(f"Speedup: {no_pipeline_time/pipeline_time:.2f}x")
    
    # Clean up
    storage_with_pipeline.delete_model("test-pipeline")
    storage_without_pipeline.delete_model("test-no-pipeline")
    storage_with_pipeline.close()
    storage_without_pipeline.close()


def main():
    """Main test function."""
    print("Redis Large Model Storage Test")
    print("=" * 40)
    
    try:
        # Test memory management
        test_memory_management()
        
        # Test large tensor storage
        test_large_tensor_storage()
        
        # Test pipeline performance
        test_pipeline_performance()
        
        print("\n✓ All tests completed successfully!")
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main()) 
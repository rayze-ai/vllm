# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Redis model storage utilities for vLLM.

This module provides functionality to store model weights in Redis database
for efficient distributed model loading.
"""

import io
import json
import pickle
from typing import Any, Dict, Generator, Optional, Tuple
import time

import torch
import torch.nn as nn
from torch import Tensor
import redis
from tqdm import tqdm

from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_utils import (
    download_weights_from_hf, safetensors_weights_iterator, pt_weights_iterator)

logger = init_logger(__name__)


class RedisModelStorage:
    """Redis-based model storage for vLLM models."""
    
    def __init__(self, 
                 redis_host: str = "localhost",
                 redis_port: int = 6379,
                 redis_db: int = 0,
                 redis_password: Optional[str] = None,
                 redis_ssl: bool = False,
                 compression: bool = True,
                 chunk_size: int = 1024 * 1024 * 500,  # 500MB chunks
                 max_memory_mb: int = 10240,  # 10GB default memory limit
                 enable_pipeline: bool = True):  # Enable Redis pipeline for better performance
        """Initialize Redis model storage.
        
        Args:
            redis_host: Redis server host
            redis_port: Redis server port
            redis_db: Redis database number
            redis_password: Redis password (if required)
            redis_ssl: Whether to use SSL connection
            compression: Whether to compress model weights
            chunk_size: Maximum size of each chunk in bytes
        """
        self.redis_host = redis_host
        self.redis_port = redis_port
        self.redis_db = redis_db
        self.redis_password = redis_password
        self.redis_ssl = redis_ssl
        self.compression = compression
        self.chunk_size = chunk_size
        self.max_memory_mb = max_memory_mb
        self.enable_pipeline = enable_pipeline
        
        # Initialize Redis connection
        self.redis_client = redis.Redis(
            host=redis_host,
            port=redis_port,
            db=redis_db,
            password=redis_password,
            ssl=redis_ssl,
            decode_responses=False  # Keep binary data as bytes
        )
        
        # Test connection
        try:
            self.redis_client.ping()
            logger.info(f"Successfully connected to Redis at {redis_host}:{redis_port}")
            
            # Check Redis memory usage
            info = self.redis_client.info('memory')
            used_memory_mb = info.get('used_memory', 0) / (1024 * 1024)
            max_memory_mb = info.get('maxmemory', 0) / (1024 * 1024)
            
            if max_memory_mb > 0:
                memory_usage_percent = (used_memory_mb / max_memory_mb) * 100
                logger.info(f"Redis memory usage: {used_memory_mb:.1f}MB / {max_memory_mb:.1f}MB ({memory_usage_percent:.1f}%)")
            else:
                logger.info(f"Redis memory usage: {used_memory_mb:.1f}MB (no memory limit set)")
                
        except redis.ConnectionError as e:
            raise ConnectionError(f"Failed to connect to Redis: {e}")
    
    def _get_model_key(self, model_name: str, weight_name: str) -> str:
        """Generate Redis key for a model weight."""
        return f"vllm:model:{model_name}:weight:{weight_name}"
    
    def _get_model_metadata_key(self, model_name: str) -> str:
        """Generate Redis key for model metadata."""
        return f"vllm:model:{model_name}:metadata"
    
    def _get_model_chunk_key(self, model_name: str, weight_name: str, chunk_idx: int) -> str:
        """Generate Redis key for a weight chunk."""
        return f"vllm:model:{model_name}:weight:{weight_name}:chunk:{chunk_idx}"
    
    def _serialize_tensor(self, tensor: Tensor) -> bytes:
        """Serialize a PyTorch tensor to bytes."""
        buffer = io.BytesIO()
        torch.save(tensor, buffer)
        data = buffer.getvalue()
        
        if self.compression:
            import gzip
            data = gzip.compress(data)
        
        return data
    
    def _deserialize_tensor(self, data: bytes) -> Tensor:
        """Deserialize bytes back to a PyTorch tensor."""
        if self.compression:
            import gzip
            data = gzip.decompress(data)
        
        buffer = io.BytesIO(data)
        return torch.load(buffer, map_location='cpu')
    
    def _chunk_data(self, data: bytes) -> list[bytes]:
        """Split data into chunks."""
        chunks = []
        for i in range(0, len(data), self.chunk_size):
            chunks.append(data[i:i + self.chunk_size])
        return chunks
    
    def _store_weight_chunks(self, model_name: str, weight_name: str, data: bytes) -> Dict[str, Any]:
        """Store weight data in chunks and return metadata."""
        chunks = self._chunk_data(data)
        chunk_keys = []
        
        if self.enable_pipeline and len(chunks) > 1:
            # Use Redis pipeline for better performance with multiple chunks
            pipe = self.redis_client.pipeline()
            for i, chunk in enumerate(chunks):
                chunk_key = self._get_model_chunk_key(model_name, weight_name, i)
                pipe.set(chunk_key, chunk)
                chunk_keys.append(chunk_key)
            pipe.execute()
        else:
            # Store chunks individually
            for i, chunk in enumerate(chunks):
                chunk_key = self._get_model_chunk_key(model_name, weight_name, i)
                self.redis_client.set(chunk_key, chunk)
                chunk_keys.append(chunk_key)
        
        return {
            "chunk_keys": chunk_keys,
            "total_size": len(data),
            "num_chunks": len(chunks),
            "compression": self.compression
        }
    
    def _load_weight_chunks(self, model_name: str, weight_name: str, metadata: Dict[str, Any]) -> bytes:
        """Load weight data from chunks."""
        chunk_keys = metadata["chunk_keys"]
        data_parts = []
        
        if self.enable_pipeline and len(chunk_keys) > 1:
            # Use Redis pipeline for better performance with multiple chunks
            pipe = self.redis_client.pipeline()
            for chunk_key in chunk_keys:
                pipe.get(chunk_key)
            chunk_data_list = pipe.execute()
            
            for i, chunk_data in enumerate(chunk_data_list):
                if chunk_data is None:
                    raise ValueError(f"Chunk {chunk_keys[i]} not found in Redis")
                data_parts.append(chunk_data)
        else:
            # Load chunks individually
            for chunk_key in chunk_keys:
                chunk_data = self.redis_client.get(chunk_key)
                if chunk_data is None:
                    raise ValueError(f"Chunk {chunk_key} not found in Redis")
                data_parts.append(chunk_data)
        
        return b''.join(data_parts)
    
    def store_model_from_path(self, 
                             model_path: str, 
                             model_name: str,
                             use_safetensors: bool = True,
                             fall_back_to_pt: bool = True,
                             show_progress: bool = True) -> None:
        """Store a model from local path to Redis.
        
        Args:
            model_path: Path to the model directory
            model_name: Name to use for storing the model in Redis
            use_safetensors: Whether to prefer safetensors format
            fall_back_to_pt: Whether to fall back to PyTorch format
            show_progress: Whether to show progress bar
        """
        logger.info(f"Storing model from {model_path} to Redis as '{model_name}'")
        
        # Get weights iterator
        if use_safetensors:
            try:
                weights_iterator = safetensors_weights_iterator(
                    [model_path], show_progress=False)
            except Exception as e:
                if fall_back_to_pt:
                    logger.warning(f"Failed to load safetensors, falling back to PyTorch: {e}")
                    weights_iterator = pt_weights_iterator(
                        [model_path], show_progress=False)
                else:
                    raise
        else:
            weights_iterator = pt_weights_iterator(
                [model_path], show_progress=False)
        
        # Store weights
        metadata = {
            "model_name": model_name,
            "source_path": model_path,
            "weights": {},
            "created_at": time.time(),
            "compression": self.compression,
            "chunk_size": self.chunk_size
        }
        
        total_weights = 0
        total_size = 0
        
        if show_progress:
            # Count total weights first
            temp_iterator = list(weights_iterator)
            total_weights = len(temp_iterator)
            weights_iterator = temp_iterator
            pbar = tqdm(total=total_weights, desc="Storing weights")
        else:
            pbar = None
        
        try:
            for weight_name, tensor in weights_iterator:
                # Serialize tensor
                serialized_data = self._serialize_tensor(tensor)
                serialized_size_mb = len(serialized_data) / (1024 * 1024)
                
                # Check memory availability
                if not self.check_memory_available(serialized_size_mb * 1.1):  # 10% buffer
                    memory_info = self.get_memory_info()
                    raise MemoryError(
                        f"Insufficient Redis memory. Required: {serialized_size_mb:.1f}MB, "
                        f"Available: {memory_info['available_memory_mb']:.1f}MB"
                    )
                
                # Store in chunks
                weight_metadata = self._store_weight_chunks(
                    model_name, weight_name, serialized_data)
                
                # Update metadata
                metadata["weights"][weight_name] = {
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "size": tensor.numel(),
                    **weight_metadata
                }
                
                total_size += len(serialized_data)
                
                if pbar:
                    pbar.update(1)
                    pbar.set_postfix({
                        "weight": weight_name,
                        "shape": tensor.shape,
                        "total_size_mb": total_size / (1024 * 1024),
                        "memory_usage": f"{self.get_memory_info()['memory_usage_percent']:.1f}%"
                    })
        
        finally:
            if pbar:
                pbar.close()
        
        # Store metadata
        metadata_key = self._get_model_metadata_key(model_name)
        metadata_json = json.dumps(metadata, indent=2)
        self.redis_client.set(metadata_key, metadata_json.encode('utf-8'))
        
        logger.info(f"Successfully stored model '{model_name}' to Redis")
        logger.info(f"Total weights: {len(metadata['weights'])}")
        logger.info(f"Total size: {total_size / (1024 * 1024):.2f} MB")
    
    def store_model_from_hf(self, 
                           model_id: str, 
                           model_name: str,
                           revision: Optional[str] = None,
                           use_safetensors: bool = True,
                           fall_back_to_pt: bool = True,
                           show_progress: bool = True) -> None:
        """Store a model from Hugging Face to Redis.
        
        Args:
            model_id: Hugging Face model ID
            model_name: Name to use for storing the model in Redis
            revision: Model revision/branch
            use_safetensors: Whether to prefer safetensors format
            fall_back_to_pt: Whether to fall back to PyTorch format
            show_progress: Whether to show progress bar
        """
        logger.info(f"Downloading and storing model {model_id} to Redis as '{model_name}'")
        
        # Download model from Hugging Face
        model_path = download_weights_from_hf(
            model_id, 
            revision=revision,
            use_safetensors=use_safetensors,
            fall_back_to_pt=fall_back_to_pt
        )
        
        # Store the downloaded model
        self.store_model_from_path(
            model_path, 
            model_name,
            use_safetensors=use_safetensors,
            fall_back_to_pt=fall_back_to_pt,
            show_progress=show_progress
        )
    
    def get_model_metadata(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get model metadata from Redis."""
        metadata_key = self._get_model_metadata_key(model_name)
        metadata_data = self.redis_client.get(metadata_key)
        
        if metadata_data is None:
            return None
        
        return json.loads(metadata_data.decode('utf-8'))
    
    def list_stored_models(self) -> list[str]:
        """List all models stored in Redis."""
        pattern = "vllm:model:*:metadata"
        keys = self.redis_client.keys(pattern)
        
        models = []
        for key in keys:
            # Extract model name from key: vllm:model:{model_name}:metadata
            parts = key.decode('utf-8').split(':')
            if len(parts) >= 3:
                models.append(parts[2])
        
        return list(set(models))  # Remove duplicates
    
    def delete_model(self, model_name: str) -> None:
        """Delete a model from Redis."""
        metadata = self.get_model_metadata(model_name)
        if metadata is None:
            logger.warning(f"Model '{model_name}' not found in Redis")
            return
        
        # Delete all weight chunks
        for weight_name, weight_info in metadata["weights"].items():
            chunk_keys = weight_info["chunk_keys"]
            for chunk_key in chunk_keys:
                self.redis_client.delete(chunk_key)
        
        # Delete metadata
        metadata_key = self._get_model_metadata_key(model_name)
        self.redis_client.delete(metadata_key)
        
        logger.info(f"Successfully deleted model '{model_name}' from Redis")
    
    def get_weights_iterator(self, model_name: str) -> Generator[Tuple[str, Tensor], None, None]:
        """Get an iterator for model weights from Redis."""
        metadata = self.get_model_metadata(model_name)
        if metadata is None:
            raise ValueError(f"Model '{model_name}' not found in Redis")
        
        for weight_name, weight_info in metadata["weights"].items():
            # Load weight data from chunks
            data = self._load_weight_chunks(model_name, weight_name, weight_info)
            
            # Deserialize tensor
            tensor = self._deserialize_tensor(data)
            
            yield weight_name, tensor
    
    def get_memory_info(self) -> Dict[str, Any]:
        """Get Redis memory usage information."""
        info = self.redis_client.info('memory')
        used_memory_mb = info.get('used_memory', 0) / (1024 * 1024)
        max_memory_mb = info.get('maxmemory', 0) / (1024 * 1024)
        
        return {
            "used_memory_mb": used_memory_mb,
            "max_memory_mb": max_memory_mb,
            "memory_usage_percent": (used_memory_mb / max_memory_mb * 100) if max_memory_mb > 0 else 0,
            "available_memory_mb": max_memory_mb - used_memory_mb if max_memory_mb > 0 else float('inf')
        }
    
    def check_memory_available(self, required_mb: float) -> bool:
        """Check if enough memory is available for storing data."""
        memory_info = self.get_memory_info()
        return memory_info["available_memory_mb"] >= required_mb
    
    def close(self):
        """Close Redis connection."""
        self.redis_client.close()


def store_model_to_redis(model_path: str,
                        model_name: str,
                        redis_host: str = "localhost",
                        redis_port: int = 6379,
                        redis_db: int = 0,
                        redis_password: Optional[str] = None,
                        redis_ssl: bool = False,
                        chunk_size: int = 1024 * 1024 * 500,  # 500MB default
                        max_memory_mb: int = 10240,  # 10GB default
                        enable_pipeline: bool = True,
                        use_safetensors: bool = True,
                        fall_back_to_pt: bool = True,
                        show_progress: bool = True) -> None:
    """Convenience function to store a model to Redis.
    
    Args:
        model_path: Path to the model directory or Hugging Face model ID
        model_name: Name to use for storing the model in Redis
        redis_host: Redis server host
        redis_port: Redis server port
        redis_db: Redis database number
        redis_password: Redis password (if required)
        redis_ssl: Whether to use SSL connection
        use_safetensors: Whether to prefer safetensors format
        fall_back_to_pt: Whether to fall back to PyTorch format
        show_progress: Whether to show progress bar
    """
    storage = RedisModelStorage(
        redis_host=redis_host,
        redis_port=redis_port,
        redis_db=redis_db,
        redis_password=redis_password,
        redis_ssl=redis_ssl,
        chunk_size=chunk_size,
        max_memory_mb=max_memory_mb,
        enable_pipeline=enable_pipeline
    )
    
    try:
        # Check if it's a Hugging Face model ID
        if "/" in model_path and not model_path.startswith("/"):
            storage.store_model_from_hf(
                model_path,
                model_name,
                use_safetensors=use_safetensors,
                fall_back_to_pt=fall_back_to_pt,
                show_progress=show_progress
            )
        else:
            storage.store_model_from_path(
                model_path,
                model_name,
                use_safetensors=use_safetensors,
                fall_back_to_pt=fall_back_to_pt,
                show_progress=show_progress
            )
    finally:
        storage.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Store model to Redis")
    parser.add_argument("model_path", help="Path to model or Hugging Face model ID")
    parser.add_argument("model_name", help="Name for the model in Redis")
    parser.add_argument("--redis-host", default="localhost", help="Redis host")
    parser.add_argument("--redis-port", type=int, default=6379, help="Redis port")
    parser.add_argument("--redis-db", type=int, default=0, help="Redis database")
    parser.add_argument("--redis-password", help="Redis password")
    parser.add_argument("--redis-ssl", action="store_true", help="Use SSL connection")
    parser.add_argument("--chunk-size", type=int, default=500, help="Chunk size in MB (default: 500)")
    parser.add_argument("--max-memory", type=int, default=10240, help="Max memory limit in MB (default: 10240)")
    parser.add_argument("--no-pipeline", action="store_true", help="Disable Redis pipeline")
    parser.add_argument("--no-safetensors", action="store_true", help="Don't use safetensors")
    parser.add_argument("--no-fallback", action="store_true", help="Don't fall back to PyTorch")
    parser.add_argument("--no-progress", action="store_true", help="Don't show progress bar")
    
    args = parser.parse_args()
    
    store_model_to_redis(
        model_path=args.model_path,
        model_name=args.model_name,
        redis_host=args.redis_host,
        redis_port=args.redis_port,
        redis_db=args.redis_db,
        redis_password=args.redis_password,
        redis_ssl=args.redis_ssl,
        chunk_size=args.chunk_size * 1024 * 1024,  # Convert MB to bytes
        max_memory_mb=args.max_memory,
        enable_pipeline=not args.no_pipeline,
        use_safetensors=not args.no_safetensors,
        fall_back_to_pt=not args.no_fallback,
        show_progress=not args.no_progress
    )

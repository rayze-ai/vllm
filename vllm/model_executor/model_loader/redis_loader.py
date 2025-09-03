# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Redis model loader for vLLM.

This module provides functionality to load model weights from Redis database
for efficient distributed model loading.
"""

import dataclasses
import time
from collections.abc import Generator
from typing import Any, Dict, Optional

import torch
from torch import nn

from vllm.config import LoadConfig, ModelConfig
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.redis_put import RedisModelStorage

logger = init_logger(__name__)


@dataclasses.dataclass
class RedisConfig:
    """Configuration for Redis model loading."""
    
    redis_host: str = "localhost"
    """Redis server host."""
    
    redis_port: int = 6379
    """Redis server port."""
    
    redis_db: int = 0
    """Redis database number."""
    
    redis_password: Optional[str] = None
    """Redis password (if required)."""
    
    redis_ssl: bool = False
    """Whether to use SSL connection."""
    
    model_name: str = ""
    """Name of the model stored in Redis."""
    
    compression: bool = True
    """Whether model weights are compressed."""
    
    chunk_size: int = 1024 * 1024 * 500
    """Maximum size of each chunk in bytes."""


class RedisModelLoader(BaseModelLoader):
    """Model loader that loads weights from Redis database."""
    
    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        
        # Parse Redis configuration from extra config
        if not load_config.model_loader_extra_config:
            raise ValueError("Redis configuration is required in model_loader_extra_config")
        
        if isinstance(load_config.model_loader_extra_config, dict):
            redis_config_dict = load_config.model_loader_extra_config
        else:
            # If it's a RedisConfig object, convert to dict
            redis_config_dict = {
                "redis_host": load_config.model_loader_extra_config.redis_host,
                "redis_port": load_config.model_loader_extra_config.redis_port,
                "redis_db": load_config.model_loader_extra_config.redis_db,
                "redis_password": load_config.model_loader_extra_config.redis_password,
                "redis_ssl": load_config.model_loader_extra_config.redis_ssl,
                "model_name": load_config.model_loader_extra_config.model_name,
                "compression": load_config.model_loader_extra_config.compression,
                "chunk_size": load_config.model_loader_extra_config.chunk_size,
            }
        
        # Validate required fields
        if not redis_config_dict.get("model_name"):
            raise ValueError("model_name is required in Redis configuration")
        
        # Create Redis configuration
        self.redis_config = RedisConfig(**redis_config_dict)
        
        # Initialize Redis storage
        self.redis_storage = RedisModelStorage(
            redis_host=self.redis_config.redis_host,
            redis_port=self.redis_config.redis_port,
            redis_db=self.redis_config.redis_db,
            redis_password=self.redis_config.redis_password,
            redis_ssl=self.redis_config.redis_ssl,
            compression=self.redis_config.compression,
            chunk_size=self.redis_config.chunk_size
        )
        
        # Performance tracking
        self.counter_before_loading_weights: float = 0.0
        self.counter_after_loading_weights: float = 0.0
    
    def download_model(self, model_config: ModelConfig) -> None:
        """Download a model so that it can be immediately loaded.
        
        For Redis loader, this checks if the model exists in Redis.
        """
        model_name = self.redis_config.model_name
        metadata = self.redis_storage.get_model_metadata(model_name)
        
        if metadata is None:
            raise ValueError(
                f"Model '{model_name}' not found in Redis. "
                f"Available models: {self.redis_storage.list_stored_models()}"
            )
        
        logger.info(f"Found model '{model_name}' in Redis")
        logger.info(f"Model source: {metadata.get('source_path', 'unknown')}")
        logger.info(f"Total weights: {len(metadata.get('weights', {}))}")
        logger.info(f"Created at: {metadata.get('created_at', 'unknown')}")
    
    def get_weights_iterator(
        self, model_config: ModelConfig
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Get an iterator for model weights from Redis."""
        model_name = self.redis_config.model_name
        
        # Check if model exists
        metadata = self.redis_storage.get_model_metadata(model_name)
        if metadata is None:
            raise ValueError(f"Model '{model_name}' not found in Redis")
        
        # Get weights iterator
        weights_iterator = self.redis_storage.get_weights_iterator(model_name)
        
        # Track performance
        if self.counter_before_loading_weights == 0.0:
            self.counter_before_loading_weights = time.perf_counter()
        
        return weights_iterator
    
    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        """Load weights into a model from Redis."""
        weights_to_load = {name for name, _ in model.named_parameters()}
        
        # Load weights using the model's load_weights method
        loaded_weights = model.load_weights(self.get_weights_iterator(model_config))
        
        self.counter_after_loading_weights = time.perf_counter()
        
        logger.info(
            "Loading weights from Redis took %.2f seconds",
            self.counter_after_loading_weights - self.counter_before_loading_weights
        )
        
        # Verify all weights were loaded
        if loaded_weights is not None:
            weights_not_loaded = weights_to_load - loaded_weights
            if weights_not_loaded:
                raise ValueError(
                    f"Following weights were not initialized from Redis: {weights_not_loaded}"
                )
    
    def close(self):
        """Close Redis connection."""
        if hasattr(self, 'redis_storage'):
            self.redis_storage.close()


def create_redis_loader_config(
    model_name: str,
    redis_host: str = "localhost",
    redis_port: int = 6379,
    redis_db: int = 0,
    redis_password: Optional[str] = None,
    redis_ssl: bool = False,
    compression: bool = True,
    chunk_size: int = 1024 * 1024 * 500
) -> Dict[str, Any]:
    """Create Redis loader configuration dictionary.
    
    Args:
        model_name: Name of the model stored in Redis
        redis_host: Redis server host
        redis_port: Redis server port
        redis_db: Redis database number
        redis_password: Redis password (if required)
        redis_ssl: Whether to use SSL connection
        compression: Whether model weights are compressed
        chunk_size: Maximum size of each chunk in bytes
    
    Returns:
        Configuration dictionary for Redis model loader
    """
    return {
        "model_name": model_name,
        "redis_host": redis_host,
        "redis_port": redis_port,
        "redis_db": redis_db,
        "redis_password": redis_password,
        "redis_ssl": redis_ssl,
        "compression": compression,
        "chunk_size": chunk_size
    }


def list_redis_models(
    redis_host: str = "localhost",
    redis_port: int = 6379,
    redis_db: int = 0,
    redis_password: Optional[str] = None,
    redis_ssl: bool = False
) -> list[str]:
    """List all models stored in Redis.
    
    Args:
        redis_host: Redis server host
        redis_port: Redis server port
        redis_db: Redis database number
        redis_password: Redis password (if required)
        redis_ssl: Whether to use SSL connection
    
    Returns:
        List of model names stored in Redis
    """
    storage = RedisModelStorage(
        redis_host=redis_host,
        redis_port=redis_port,
        redis_db=redis_db,
        redis_password=redis_password,
        redis_ssl=redis_ssl
    )
    
    try:
        return storage.list_stored_models()
    finally:
        storage.close()


def get_redis_model_info(
    model_name: str,
    redis_host: str = "localhost",
    redis_port: int = 6379,
    redis_db: int = 0,
    redis_password: Optional[str] = None,
    redis_ssl: bool = False
) -> Optional[Dict[str, Any]]:
    """Get information about a model stored in Redis.
    
    Args:
        model_name: Name of the model stored in Redis
        redis_host: Redis server host
        redis_port: Redis server port
        redis_db: Redis database number
        redis_password: Redis password (if required)
        redis_ssl: Whether to use SSL connection
    
    Returns:
        Model metadata dictionary or None if not found
    """
    storage = RedisModelStorage(
        redis_host=redis_host,
        redis_port=redis_port,
        redis_db=redis_db,
        redis_password=redis_password,
        redis_ssl=redis_ssl
    )
    
    try:
        return storage.get_model_metadata(model_name)
    finally:
        storage.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Redis model loader utilities")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # List models command
    list_parser = subparsers.add_parser("list", help="List models in Redis")
    list_parser.add_argument("--redis-host", default="localhost", help="Redis host")
    list_parser.add_argument("--redis-port", type=int, default=6379, help="Redis port")
    list_parser.add_argument("--redis-db", type=int, default=0, help="Redis database")
    list_parser.add_argument("--redis-password", help="Redis password")
    list_parser.add_argument("--redis-ssl", action="store_true", help="Use SSL connection")
    
    # Info command
    info_parser = subparsers.add_parser("info", help="Get model information")
    info_parser.add_argument("model_name", help="Name of the model")
    info_parser.add_argument("--redis-host", default="localhost", help="Redis host")
    info_parser.add_argument("--redis-port", type=int, default=6379, help="Redis port")
    info_parser.add_argument("--redis-db", type=int, default=0, help="Redis database")
    info_parser.add_argument("--redis-password", help="Redis password")
    info_parser.add_argument("--redis-ssl", action="store_true", help="Use SSL connection")
    
    args = parser.parse_args()
    
    if args.command == "list":
        models = list_redis_models(
            redis_host=args.redis_host,
            redis_port=args.redis_port,
            redis_db=args.redis_db,
            redis_password=args.redis_password,
            redis_ssl=args.redis_ssl
        )
        
        if models:
            print("Models stored in Redis:")
            for model in models:
                print(f"  - {model}")
        else:
            print("No models found in Redis")
    
    elif args.command == "info":
        info = get_redis_model_info(
            args.model_name,
            redis_host=args.redis_host,
            redis_port=args.redis_port,
            redis_db=args.redis_db,
            redis_password=args.redis_password,
            redis_ssl=args.redis_ssl
        )
        
        if info:
            print(f"Model: {info['model_name']}")
            print(f"Source: {info.get('source_path', 'unknown')}")
            print(f"Created: {info.get('created_at', 'unknown')}")
            print(f"Total weights: {len(info.get('weights', {}))}")
            print(f"Compression: {info.get('compression', 'unknown')}")
            print(f"Chunk size: {info.get('chunk_size', 'unknown')}")
        else:
            print(f"Model '{args.model_name}' not found in Redis")
    
    else:
        parser.print_help()

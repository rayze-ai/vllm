# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Tests for Redis model loader functionality.
"""

import pytest
import torch
import tempfile
import os
from unittest.mock import Mock, patch

from vllm.config import LoadConfig, LoadFormat
from vllm.model_executor.model_loader.redis_loader import (
    RedisModelLoader, RedisConfig, create_redis_loader_config
)
from vllm.model_executor.model_loader.redis_put import RedisModelStorage


class TestRedisConfig:
    """Test Redis configuration."""
    
    def test_redis_config_defaults(self):
        """Test RedisConfig default values."""
        config = RedisConfig()
        assert config.redis_host == "localhost"
        assert config.redis_port == 6379
        assert config.redis_db == 0
        assert config.redis_password is None
        assert config.redis_ssl is False
        assert config.model_name == ""
        assert config.compression is True
        assert config.chunk_size == 1024 * 1024 * 100
    
    def test_redis_config_custom(self):
        """Test RedisConfig with custom values."""
        config = RedisConfig(
            redis_host="test-host",
            redis_port=6380,
            redis_db=1,
            redis_password="test-pass",
            redis_ssl=True,
            model_name="test-model",
            compression=False,
            chunk_size=1024 * 1024 * 50
        )
        assert config.redis_host == "test-host"
        assert config.redis_port == 6380
        assert config.redis_db == 1
        assert config.redis_password == "test-pass"
        assert config.redis_ssl is True
        assert config.model_name == "test-model"
        assert config.compression is False
        assert config.chunk_size == 1024 * 1024 * 50


class TestRedisLoaderConfig:
    """Test Redis loader configuration utilities."""
    
    def test_create_redis_loader_config(self):
        """Test create_redis_loader_config function."""
        config = create_redis_loader_config(
            model_name="test-model",
            redis_host="test-host",
            redis_port=6380,
            redis_db=1,
            redis_password="test-pass",
            redis_ssl=True,
            compression=False,
            chunk_size=1024 * 1024 * 50
        )
        
        assert config["model_name"] == "test-model"
        assert config["redis_host"] == "test-host"
        assert config["redis_port"] == 6380
        assert config["redis_db"] == 1
        assert config["redis_password"] == "test-pass"
        assert config["redis_ssl"] is True
        assert config["compression"] is False
        assert config["chunk_size"] == 1024 * 1024 * 50


class TestRedisModelLoader:
    """Test Redis model loader."""
    
    def test_redis_loader_init_missing_config(self):
        """Test RedisModelLoader initialization with missing config."""
        load_config = LoadConfig(load_format=LoadFormat.REDIS)
        
        with pytest.raises(ValueError, match="Redis configuration is required"):
            RedisModelLoader(load_config)
    
    def test_redis_loader_init_missing_model_name(self):
        """Test RedisModelLoader initialization with missing model name."""
        load_config = LoadConfig(
            load_format=LoadFormat.REDIS,
            model_loader_extra_config={}
        )
        
        with pytest.raises(ValueError, match="model_name is required"):
            RedisModelLoader(load_config)
    
    @patch('vllm.model_executor.model_loader.redis_loader.RedisModelStorage')
    def test_redis_loader_init_success(self, mock_storage_class):
        """Test successful RedisModelLoader initialization."""
        mock_storage = Mock()
        mock_storage_class.return_value = mock_storage
        
        load_config = LoadConfig(
            load_format=LoadFormat.REDIS,
            model_loader_extra_config={
                "model_name": "test-model",
                "redis_host": "test-host",
                "redis_port": 6380
            }
        )
        
        loader = RedisModelLoader(load_config)
        
        assert loader.redis_config.model_name == "test-model"
        assert loader.redis_config.redis_host == "test-host"
        assert loader.redis_config.redis_port == 6380
        mock_storage_class.assert_called_once()
    
    @patch('vllm.model_executor.model_loader.redis_loader.RedisModelStorage')
    def test_redis_loader_download_model(self, mock_storage_class):
        """Test download_model method."""
        mock_storage = Mock()
        mock_storage.get_model_metadata.return_value = {
            "model_name": "test-model",
            "source_path": "/test/path",
            "weights": {"weight1": {}, "weight2": {}},
            "created_at": 1234567890
        }
        mock_storage.list_stored_models.return_value = ["test-model"]
        mock_storage_class.return_value = mock_storage
        
        load_config = LoadConfig(
            load_format=LoadFormat.REDIS,
            model_loader_extra_config={"model_name": "test-model"}
        )
        
        loader = RedisModelLoader(load_config)
        model_config = Mock()
        
        # Should not raise an exception
        loader.download_model(model_config)
        
        mock_storage.get_model_metadata.assert_called_once_with("test-model")
    
    @patch('vllm.model_executor.model_loader.redis_loader.RedisModelStorage')
    def test_redis_loader_download_model_not_found(self, mock_storage_class):
        """Test download_model method when model not found."""
        mock_storage = Mock()
        mock_storage.get_model_metadata.return_value = None
        mock_storage.list_stored_models.return_value = ["other-model"]
        mock_storage_class.return_value = mock_storage
        
        load_config = LoadConfig(
            load_format=LoadFormat.REDIS,
            model_loader_extra_config={"model_name": "test-model"}
        )
        
        loader = RedisModelLoader(load_config)
        model_config = Mock()
        
        with pytest.raises(ValueError, match="Model 'test-model' not found in Redis"):
            loader.download_model(model_config)


class TestRedisModelStorage:
    """Test Redis model storage functionality."""
    
    def test_serialize_deserialize_tensor(self):
        """Test tensor serialization and deserialization."""
        storage = RedisModelStorage(compression=True)
        
        # Create a test tensor
        original_tensor = torch.randn(10, 20)
        
        # Serialize
        serialized = storage._serialize_tensor(original_tensor)
        assert isinstance(serialized, bytes)
        assert len(serialized) > 0
        
        # Deserialize
        deserialized_tensor = storage._deserialize_tensor(serialized)
        
        # Check that tensors are equal
        assert torch.equal(original_tensor, deserialized_tensor)
    
    def test_chunk_data(self):
        """Test data chunking functionality."""
        storage = RedisModelStorage(chunk_size=100)
        
        # Create test data
        data = b"x" * 250  # 250 bytes
        
        chunks = storage._chunk_data(data)
        
        assert len(chunks) == 3
        assert len(chunks[0]) == 100
        assert len(chunks[1]) == 100
        assert len(chunks[2]) == 50
        assert b''.join(chunks) == data
    
    def test_generate_keys(self):
        """Test Redis key generation."""
        storage = RedisModelStorage()
        
        # Test model key
        model_key = storage._get_model_key("test-model", "test-weight")
        assert model_key == "vllm:model:test-model:weight:test-weight"
        
        # Test metadata key
        metadata_key = storage._get_model_metadata_key("test-model")
        assert metadata_key == "vllm:model:test-model:metadata"
        
        # Test chunk key
        chunk_key = storage._get_model_chunk_key("test-model", "test-weight", 0)
        assert chunk_key == "vllm:model:test-model:weight:test-weight:chunk:0"


if __name__ == "__main__":
    pytest.main([__file__]) 
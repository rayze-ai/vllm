#!/usr/bin/env python3
"""
Redis Model Storage and Loading Example for vLLM

This example demonstrates how to:
1. Store a model to Redis
2. Load a model from Redis
3. Use the model for inference

Requirements:
- Redis server running (version 7.0+ recommended)
- vLLM installed
- redis-py installed: pip install redis
"""

import argparse
import json
import time
from typing import Dict, Any

from vllm import LLM, SamplingParams
from vllm.config import LoadConfig, LoadFormat
from vllm.model_executor.model_loader.redis_put import store_model_to_redis
from vllm.model_executor.model_loader.redis_loader import (
    create_redis_loader_config, list_redis_models, get_redis_model_info
)


def store_model_example(model_path: str, model_name: str, redis_config: Dict[str, Any]):
    """Example: Store a model to Redis."""
    print(f"Storing model '{model_path}' to Redis as '{model_name}'...")
    
    store_model_to_redis(
        model_path=model_path,
        model_name=model_name,
        redis_host=redis_config["redis_host"],
        redis_port=redis_config["redis_port"],
        redis_db=redis_config["redis_db"],
        redis_password=redis_config.get("redis_password"),
        redis_ssl=redis_config.get("redis_ssl", False),
        show_progress=True
    )
    
    print(f"Successfully stored model '{model_name}' to Redis")


def load_model_example(model_name: str, redis_config: Dict[str, Any]):
    """Example: Load a model from Redis and run inference."""
    print(f"Loading model '{model_name}' from Redis...")
    
    # Create Redis loader configuration
    loader_config = create_redis_loader_config(
        model_name=model_name,
        redis_host=redis_config["redis_host"],
        redis_port=redis_config["redis_port"],
        redis_db=redis_config["redis_db"],
        redis_password=redis_config.get("redis_password"),
        redis_ssl=redis_config.get("redis_ssl", False)
    )
    
    # Create load config with Redis format
    load_config = LoadConfig(
        load_format=LoadFormat.REDIS,
        model_loader_extra_config=loader_config
    )
    
    # Load the model
    start_time = time.time()
    llm = LLM(
        model="dummy",  # This will be overridden by the Redis loader
        load_config=load_config,
        trust_remote_code=True
    )
    load_time = time.time() - start_time
    
    print(f"Model loaded in {load_time:.2f} seconds")
    
    # Run inference
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=100)
    
    prompts = [
        "Hello, how are you?",
        "What is the capital of France?",
        "Explain quantum computing in simple terms."
    ]
    
    print("\nRunning inference...")
    outputs = llm.generate(prompts, sampling_params)
    
    for i, output in enumerate(outputs):
        print(f"\nPrompt {i+1}: {prompts[i]}")
        print(f"Response: {output.outputs[0].text}")
    
    return llm


def list_models_example(redis_config: Dict[str, Any]):
    """Example: List all models stored in Redis."""
    print("Listing models stored in Redis...")
    
    models = list_redis_models(
        redis_host=redis_config["redis_host"],
        redis_port=redis_config["redis_port"],
        redis_db=redis_config["redis_db"],
        redis_password=redis_config.get("redis_password"),
        redis_ssl=redis_config.get("redis_ssl", False)
    )
    
    if models:
        print("Models found:")
        for model in models:
            print(f"  - {model}")
            
            # Get model info
            info = get_redis_model_info(
                model,
                redis_host=redis_config["redis_host"],
                redis_port=redis_config["redis_port"],
                redis_db=redis_config["redis_db"],
                redis_password=redis_config.get("redis_password"),
                redis_ssl=redis_config.get("redis_ssl", False)
            )
            
            if info:
                print(f"    Source: {info.get('source_path', 'unknown')}")
                print(f"    Weights: {len(info.get('weights', {}))}")
                print(f"    Created: {info.get('created_at', 'unknown')}")
    else:
        print("No models found in Redis")


def main():
    parser = argparse.ArgumentParser(description="Redis Model Storage and Loading Example")
    parser.add_argument("command", choices=["store", "load", "list"], 
                       help="Command to execute")
    parser.add_argument("--model-path", help="Path to model or Hugging Face model ID (for store)")
    parser.add_argument("--model-name", help="Name for the model in Redis")
    parser.add_argument("--redis-host", default="localhost", help="Redis host")
    parser.add_argument("--redis-port", type=int, default=6379, help="Redis port")
    parser.add_argument("--redis-db", type=int, default=0, help="Redis database")
    parser.add_argument("--redis-password", help="Redis password")
    parser.add_argument("--redis-ssl", action="store_true", help="Use SSL connection")
    
    args = parser.parse_args()
    
    # Redis configuration
    redis_config = {
        "redis_host": args.redis_host,
        "redis_port": args.redis_port,
        "redis_db": args.redis_db,
        "redis_password": args.redis_password,
        "redis_ssl": args.redis_ssl
    }
    
    try:
        if args.command == "store":
            if not args.model_path or not args.model_name:
                parser.error("--model-path and --model-name are required for store command")
            
            store_model_example(args.model_path, args.model_name, redis_config)
        
        elif args.command == "load":
            if not args.model_name:
                parser.error("--model-name is required for load command")
            
            load_model_example(args.model_name, redis_config)
        
        elif args.command == "list":
            list_models_example(redis_config)
    
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main()) 
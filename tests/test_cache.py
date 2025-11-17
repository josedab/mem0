"""Tests for mem0 caching layer.

This module contains comprehensive tests for the caching layer including:
- Cache configuration
- In-memory cache operations
- Cache manager functionality
- Cache integration with Memory class
"""

import pytest
import time
from unittest.mock import MagicMock, patch

from mem0.cache import CacheManager, MemoryCache
from mem0.cache.factory import CacheFactory
from mem0.configs.cache import (
    CacheConfig,
    CacheProvider,
    EvictionPolicy,
    RedisCacheConfig,
)
from mem0.exceptions import CacheError


class TestCacheConfig:
    """Tests for cache configuration classes."""

    def test_default_cache_config(self):
        """Test default cache configuration."""
        config = CacheConfig()
        assert config.provider == CacheProvider.MEMORY
        assert config.enabled is True
        assert config.ttl == 3600
        assert config.max_size == 1000
        assert config.eviction_policy == EvictionPolicy.LRU
        assert config.cache_embeddings is True
        assert config.cache_search_results is True
        assert config.cache_llm_responses is False

    def test_custom_cache_config(self):
        """Test custom cache configuration."""
        config = CacheConfig(
            provider=CacheProvider.REDIS,
            ttl=7200,
            max_size=5000,
            eviction_policy=EvictionPolicy.LFU,
            cache_llm_responses=True,
        )
        assert config.provider == CacheProvider.REDIS
        assert config.ttl == 7200
        assert config.max_size == 5000
        assert config.eviction_policy == EvictionPolicy.LFU
        assert config.cache_llm_responses is True

    def test_invalid_ttl(self):
        """Test that invalid TTL raises error."""
        with pytest.raises(ValueError, match="TTL must be positive"):
            CacheConfig(ttl=-1)

    def test_invalid_max_size(self):
        """Test that invalid max_size raises error."""
        with pytest.raises(ValueError, match="max_size must be positive"):
            CacheConfig(max_size=0)

    def test_redis_config(self):
        """Test Redis cache configuration."""
        redis_config = RedisCacheConfig(
            host="redis.example.com",
            port=6380,
            password="secret",
            db=1,
        )
        assert redis_config.host == "redis.example.com"
        assert redis_config.port == 6380
        assert redis_config.password == "secret"
        assert redis_config.db == 1

    def test_redis_config_invalid_port(self):
        """Test that invalid Redis port raises error."""
        with pytest.raises(ValueError, match="Port must be between"):
            RedisCacheConfig(port=99999)


class TestMemoryCache:
    """Tests for in-memory cache implementation."""

    def test_cache_initialization(self):
        """Test cache initialization."""
        config = CacheConfig(max_size=100, ttl=60)
        cache = MemoryCache(config)
        assert cache.config == config
        stats = cache.get_stats()
        assert stats["size"] == 0
        assert stats["hits"] == 0
        assert stats["misses"] == 0

    def test_cache_set_and_get(self):
        """Test basic cache set and get operations."""
        config = CacheConfig()
        cache = MemoryCache(config)

        # Set a value
        cache.set("key1", "value1")
        assert cache.get("key1") == "value1"

        # Set another value
        cache.set("key2", {"data": "test"})
        result = cache.get("key2")
        assert result["data"] == "test"

    def test_cache_miss(self):
        """Test cache miss returns None."""
        config = CacheConfig()
        cache = MemoryCache(config)

        result = cache.get("nonexistent")
        assert result is None

        stats = cache.get_stats()
        assert stats["misses"] == 1

    def test_cache_ttl_expiration(self):
        """Test that cache entries expire after TTL."""
        config = CacheConfig(ttl=1)  # 1 second TTL
        cache = MemoryCache(config)

        cache.set("key1", "value1")
        assert cache.get("key1") == "value1"

        # Wait for expiration
        time.sleep(1.1)

        result = cache.get("key1")
        assert result is None

    def test_cache_delete(self):
        """Test cache delete operation."""
        config = CacheConfig()
        cache = MemoryCache(config)

        cache.set("key1", "value1")
        assert cache.get("key1") == "value1"

        cache.delete("key1")
        assert cache.get("key1") is None

    def test_cache_exists(self):
        """Test cache exists check."""
        config = CacheConfig()
        cache = MemoryCache(config)

        cache.set("key1", "value1")
        assert cache.exists("key1") is True
        assert cache.exists("nonexistent") is False

        cache.delete("key1")
        assert cache.exists("key1") is False

    def test_cache_clear(self):
        """Test cache clear operation."""
        config = CacheConfig()
        cache = MemoryCache(config)

        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.set("key3", "value3")

        cache.clear()

        assert cache.get("key1") is None
        assert cache.get("key2") is None
        assert cache.get("key3") is None

        stats = cache.get_stats()
        assert stats["size"] == 0

    def test_cache_lru_eviction(self):
        """Test LRU eviction policy."""
        config = CacheConfig(max_size=3, eviction_policy=EvictionPolicy.LRU)
        cache = MemoryCache(config)

        # Fill cache
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.set("key3", "value3")

        # Access key1 to make it recently used
        cache.get("key1")

        # Add new item, should evict key2 (least recently used)
        cache.set("key4", "value4")

        assert cache.get("key1") == "value1"
        assert cache.get("key2") is None  # Evicted
        assert cache.get("key3") == "value3"
        assert cache.get("key4") == "value4"

    def test_cache_lfu_eviction(self):
        """Test LFU eviction policy."""
        config = CacheConfig(max_size=3, eviction_policy=EvictionPolicy.LFU)
        cache = MemoryCache(config)

        # Fill cache
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.set("key3", "value3")

        # Access key1 and key3 multiple times
        cache.get("key1")
        cache.get("key1")
        cache.get("key3")
        cache.get("key3")

        # Add new item, should evict key2 (least frequently used)
        cache.set("key4", "value4")

        assert cache.get("key1") == "value1"
        assert cache.get("key2") is None  # Evicted
        assert cache.get("key3") == "value3"
        assert cache.get("key4") == "value4"

    def test_cache_fifo_eviction(self):
        """Test FIFO eviction policy."""
        config = CacheConfig(max_size=3, eviction_policy=EvictionPolicy.FIFO)
        cache = MemoryCache(config)

        # Fill cache
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.set("key3", "value3")

        # Add new item, should evict key1 (first in)
        cache.set("key4", "value4")

        assert cache.get("key1") is None  # Evicted
        assert cache.get("key2") == "value2"
        assert cache.get("key3") == "value3"
        assert cache.get("key4") == "value4"

    def test_cache_stats(self):
        """Test cache statistics."""
        config = CacheConfig()
        cache = MemoryCache(config)

        cache.set("key1", "value1")
        cache.set("key2", "value2")

        # Create some hits and misses
        cache.get("key1")  # Hit
        cache.get("key1")  # Hit
        cache.get("nonexistent")  # Miss

        stats = cache.get_stats()
        assert stats["size"] == 2
        assert stats["hits"] == 2
        assert stats["misses"] == 1
        assert stats["hit_rate"] == 66.67  # 2/3 * 100

    def test_cache_close(self):
        """Test cache close operation."""
        config = CacheConfig()
        cache = MemoryCache(config)

        cache.set("key1", "value1")
        cache.close()

        stats = cache.get_stats()
        assert stats["size"] == 0


class TestCacheFactory:
    """Tests for cache factory."""

    def test_create_memory_cache(self):
        """Test creating in-memory cache."""
        config = CacheConfig(provider=CacheProvider.MEMORY)
        cache = CacheFactory.create(config)
        assert isinstance(cache, MemoryCache)

    def test_create_disabled_cache(self):
        """Test creating disabled cache returns None."""
        config = CacheConfig(enabled=False)
        cache = CacheFactory.create(config)
        assert cache is None

    def test_create_cache_with_disabled_provider(self):
        """Test creating cache with disabled provider returns None."""
        config = CacheConfig(provider=CacheProvider.DISABLED)
        cache = CacheFactory.create(config)
        assert cache is None


class TestCacheManager:
    """Tests for cache manager."""

    def test_cache_manager_initialization(self):
        """Test cache manager initialization."""
        config = CacheConfig()
        manager = CacheManager(config)
        assert manager.enabled is True
        assert manager.config == config

    def test_cache_manager_disabled(self):
        """Test cache manager with disabled cache."""
        config = CacheConfig(enabled=False)
        manager = CacheManager(config)
        assert manager.enabled is False

    def test_cache_manager_memory_operations(self):
        """Test cache manager memory operations."""
        config = CacheConfig()
        manager = CacheManager(config)

        # Test set and get
        memory_data = {
            "id": "mem_123",
            "memory": "User likes Python",
            "hash": "abc123",
        }
        manager.set_memory("mem_123", memory_data)
        result = manager.get_memory("mem_123")
        assert result == memory_data

        # Test delete
        manager.delete_memory("mem_123")
        result = manager.get_memory("mem_123")
        assert result is None

    def test_cache_manager_search_results(self):
        """Test cache manager search result operations."""
        config = CacheConfig()
        manager = CacheManager(config)

        # Test set and get
        search_results = [
            {"id": "mem_1", "memory": "Result 1"},
            {"id": "mem_2", "memory": "Result 2"},
        ]
        manager.set_search_results("test query", search_results)
        result = manager.get_search_results("test query")
        assert result == search_results

    def test_cache_manager_embeddings(self):
        """Test cache manager embedding operations."""
        config = CacheConfig()
        manager = CacheManager(config)

        # Test set and get
        embedding = [0.1, 0.2, 0.3, 0.4]
        manager.set_embedding("test text", embedding)
        result = manager.get_embedding("test text")
        assert result == embedding

    def test_cache_manager_llm_responses(self):
        """Test cache manager LLM response operations."""
        config = CacheConfig(cache_llm_responses=True)
        manager = CacheManager(config)

        # Test set and get
        manager.set_llm_response("test prompt", "test response", model="gpt-4")
        result = manager.get_llm_response("test prompt", model="gpt-4")
        assert result == "test response"

    def test_cache_manager_llm_responses_disabled(self):
        """Test that LLM responses are not cached when disabled."""
        config = CacheConfig(cache_llm_responses=False)
        manager = CacheManager(config)

        manager.set_llm_response("test prompt", "test response")
        result = manager.get_llm_response("test prompt")
        assert result is None

    def test_cache_manager_clear(self):
        """Test cache manager clear operation."""
        config = CacheConfig()
        manager = CacheManager(config)

        # Add some data
        manager.set_memory("mem_1", {"memory": "test1"})
        manager.set_memory("mem_2", {"memory": "test2"})

        # Clear
        manager.clear()

        # Verify cleared
        assert manager.get_memory("mem_1") is None
        assert manager.get_memory("mem_2") is None

    def test_cache_manager_stats(self):
        """Test cache manager stats."""
        config = CacheConfig()
        manager = CacheManager(config)

        stats = manager.get_stats()
        assert stats["enabled"] is True
        assert stats["provider"] == "memory"
        assert "size" in stats

    def test_cache_manager_stats_disabled(self):
        """Test cache manager stats when disabled."""
        config = CacheConfig(enabled=False)
        manager = CacheManager(config)

        stats = manager.get_stats()
        assert stats["enabled"] is False
        assert stats["provider"] == "none"

    def test_cache_manager_key_generation(self):
        """Test cache manager key generation."""
        config = CacheConfig()
        manager = CacheManager(config)

        # Same inputs should generate same key
        key1 = manager._generate_key("test", "arg1", kwarg1="value1")
        key2 = manager._generate_key("test", "arg1", kwarg1="value1")
        assert key1 == key2

        # Different inputs should generate different keys
        key3 = manager._generate_key("test", "arg2", kwarg1="value1")
        assert key1 != key3


# Integration tests would go here if we had a running Redis instance
# class TestRedisCacheIntegration:
#     """Integration tests for Redis cache (requires running Redis)."""
#     pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

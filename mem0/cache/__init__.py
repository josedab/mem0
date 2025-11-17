"""Cache module for mem0.

This module provides a comprehensive caching layer for mem0, supporting
multiple backends (in-memory, Redis) with TTL, eviction policies, and
cache invalidation.

Example:
    Basic usage with in-memory cache:
        >>> from mem0.configs.cache import CacheConfig, CacheProvider
        >>> from mem0.cache import CacheManager
        >>>
        >>> config = CacheConfig(
        ...     provider=CacheProvider.MEMORY,
        ...     ttl=3600,
        ...     max_size=1000
        ... )
        >>> cache_manager = CacheManager(config)
        >>> cache_manager.set_memory("mem_123", {"content": "Hello"})
        >>> memory = cache_manager.get_memory("mem_123")

    Using Redis cache:
        >>> from mem0.configs.cache import (
        ...     CacheConfig,
        ...     CacheProvider,
        ...     RedisCacheConfig
        ... )
        >>> from mem0.cache import CacheManager
        >>>
        >>> redis_config = RedisCacheConfig(
        ...     host="localhost",
        ...     port=6379,
        ...     password="secret"
        ... )
        >>> config = CacheConfig(
        ...     provider=CacheProvider.REDIS,
        ...     ttl=3600,
        ...     redis_config=redis_config
        ... )
        >>> cache_manager = CacheManager(config)
"""

from mem0.cache.base import CacheBase
from mem0.cache.factory import CacheFactory
from mem0.cache.manager import CacheManager
from mem0.cache.memory import MemoryCache

__all__ = [
    "CacheBase",
    "CacheFactory",
    "CacheManager",
    "MemoryCache",
]

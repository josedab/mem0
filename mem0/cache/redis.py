"""Redis cache implementation for mem0.

This module provides a Redis-based cache implementation with support for
distributed caching, TTL, and connection pooling.
"""

import json
import logging
import pickle
from typing import Any, Optional

from mem0.cache.base import CacheBase
from mem0.configs.cache import CacheConfig
from mem0.exceptions import CacheError, DependencyError

logger = logging.getLogger(__name__)


class RedisCache(CacheBase):
    """Redis-based cache implementation.

    This cache uses Redis as the backend for distributed caching support.
    It provides thread-safe and process-safe caching with automatic TTL support.

    Attributes:
        config: Cache configuration
        redis_client: Redis client instance
        hits: Number of cache hits
        misses: Number of cache misses
        key_prefix: Prefix for all cache keys
    """

    def __init__(self, config: CacheConfig):
        """Initialize the Redis cache.

        Args:
            config: Cache configuration with Redis settings

        Raises:
            DependencyError: If Redis package is not installed
            CacheError: If Redis connection fails
        """
        try:
            import redis
        except ImportError as e:
            raise DependencyError(
                message="Redis package not installed",
                error_code="DEPS_REDIS_001",
                details={"package": "redis"},
                suggestion="Install Redis package: pip install redis"
            ) from e

        if not config.redis_config:
            raise CacheError(
                message="Redis configuration is required for Redis cache",
                error_code="CACHE_CONFIG_001",
                details={"provider": "redis"},
                suggestion="Provide redis_config in CacheConfig"
            )

        try:
            self.config = config
            self.redis_config = config.redis_config
            self.key_prefix = self.redis_config.key_prefix
            self.hits = 0
            self.misses = 0

            # Create Redis connection pool
            pool = redis.ConnectionPool(
                host=self.redis_config.host,
                port=self.redis_config.port,
                db=self.redis_config.db,
                password=self.redis_config.password,
                socket_timeout=self.redis_config.socket_timeout,
                socket_connect_timeout=self.redis_config.socket_connect_timeout,
                socket_keepalive=self.redis_config.socket_keepalive,
                max_connections=self.redis_config.connection_pool_max_connections,
                decode_responses=False,  # We'll handle encoding/decoding
            )

            # Create Redis client
            self.redis_client = redis.Redis(connection_pool=pool)

            # Test connection
            self.redis_client.ping()

            logger.info(
                f"Initialized Redis cache at {self.redis_config.host}:{self.redis_config.port}, "
                f"db={self.redis_config.db}, ttl={config.ttl}"
            )

        except redis.ConnectionError as e:
            raise CacheError(
                message=f"Failed to connect to Redis: {str(e)}",
                error_code="CACHE_REDIS_CONN_001",
                details={
                    "host": self.redis_config.host,
                    "port": self.redis_config.port,
                    "db": self.redis_config.db,
                },
                suggestion="Check Redis server is running and accessible"
            ) from e
        except Exception as e:
            raise CacheError(
                message=f"Failed to initialize Redis cache: {str(e)}",
                error_code="CACHE_REDIS_INIT_001",
                details={"config": str(config)},
                suggestion="Check Redis configuration and try again"
            ) from e

    def _make_key(self, key: str) -> str:
        """Create a prefixed cache key.

        Args:
            key: The original cache key

        Returns:
            Prefixed cache key
        """
        return f"{self.key_prefix}{key}"

    def _serialize(self, value: Any) -> bytes:
        """Serialize a value for storage.

        Args:
            value: The value to serialize

        Returns:
            Serialized bytes

        Raises:
            CacheError: If serialization fails
        """
        try:
            # Use pickle for Python objects
            return pickle.dumps(value)
        except Exception as e:
            raise CacheError(
                message=f"Failed to serialize value: {str(e)}",
                error_code="CACHE_SERIALIZE_001",
                details={"value_type": type(value).__name__},
                suggestion="Ensure the value is serializable"
            ) from e

    def _deserialize(self, data: bytes) -> Any:
        """Deserialize cached data.

        Args:
            data: The serialized data

        Returns:
            Deserialized value

        Raises:
            CacheError: If deserialization fails
        """
        try:
            return pickle.loads(data)
        except Exception as e:
            raise CacheError(
                message=f"Failed to deserialize value: {str(e)}",
                error_code="CACHE_DESERIALIZE_001",
                suggestion="Cache data may be corrupted"
            ) from e

    def get(self, key: str) -> Optional[Any]:
        """Retrieve a value from the cache.

        Args:
            key: The cache key to retrieve

        Returns:
            The cached value if found and not expired, None otherwise

        Raises:
            CacheError: If cache operation fails
        """
        try:
            redis_key = self._make_key(key)
            data = self.redis_client.get(redis_key)

            if data is None:
                self.misses += 1
                logger.debug(f"Cache miss for key: {key}")
                return None

            self.hits += 1
            logger.debug(f"Cache hit for key: {key}")
            return self._deserialize(data)

        except Exception as e:
            # Don't raise for cache errors, just log and return None
            logger.warning(f"Redis cache get failed for key {key}: {str(e)}")
            self.misses += 1
            return None

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """Store a value in the cache.

        Args:
            key: The cache key to store
            value: The value to cache
            ttl: Time-to-live in seconds (None uses default from config)

        Raises:
            CacheError: If cache operation fails
        """
        try:
            redis_key = self._make_key(key)
            serialized_value = self._serialize(value)

            # Use config TTL if not specified
            effective_ttl = ttl if ttl is not None else self.config.ttl

            if effective_ttl is not None:
                self.redis_client.setex(redis_key, effective_ttl, serialized_value)
            else:
                self.redis_client.set(redis_key, serialized_value)

            logger.debug(f"Cached entry for key: {key} with TTL: {effective_ttl}")

        except Exception as e:
            # Don't raise for cache errors, just log
            logger.warning(f"Redis cache set failed for key {key}: {str(e)}")

    def delete(self, key: str) -> None:
        """Delete a value from the cache.

        Args:
            key: The cache key to delete

        Raises:
            CacheError: If cache operation fails
        """
        try:
            redis_key = self._make_key(key)
            self.redis_client.delete(redis_key)
            logger.debug(f"Deleted cache entry for key: {key}")
        except Exception as e:
            # Don't raise for cache errors, just log
            logger.warning(f"Redis cache delete failed for key {key}: {str(e)}")

    def clear(self) -> None:
        """Clear all entries from the cache.

        This removes all keys with the configured prefix.

        Raises:
            CacheError: If cache operation fails
        """
        try:
            # Find all keys with our prefix
            pattern = f"{self.key_prefix}*"
            cursor = 0
            deleted_count = 0

            while True:
                cursor, keys = self.redis_client.scan(cursor, match=pattern, count=100)
                if keys:
                    self.redis_client.delete(*keys)
                    deleted_count += len(keys)
                if cursor == 0:
                    break

            # Reset stats
            self.hits = 0
            self.misses = 0

            logger.info(f"Cleared Redis cache ({deleted_count} entries)")

        except Exception as e:
            raise CacheError(
                message=f"Failed to clear Redis cache: {str(e)}",
                error_code="CACHE_REDIS_CLEAR_001",
                suggestion="Check Redis connectivity and try again"
            ) from e

    def exists(self, key: str) -> bool:
        """Check if a key exists in the cache.

        Args:
            key: The cache key to check

        Returns:
            True if key exists, False otherwise

        Raises:
            CacheError: If cache operation fails
        """
        try:
            redis_key = self._make_key(key)
            return bool(self.redis_client.exists(redis_key))
        except Exception as e:
            # Don't raise for cache errors, just log and return False
            logger.warning(f"Redis cache exists check failed for key {key}: {str(e)}")
            return False

    def get_stats(self) -> dict:
        """Get cache statistics.

        Returns:
            Dictionary containing cache statistics

        Raises:
            CacheError: If cache operation fails
        """
        try:
            # Count keys with our prefix
            pattern = f"{self.key_prefix}*"
            cursor = 0
            key_count = 0

            while True:
                cursor, keys = self.redis_client.scan(cursor, match=pattern, count=100)
                key_count += len(keys)
                if cursor == 0:
                    break

            # Get Redis info
            info = self.redis_client.info("memory")
            used_memory_mb = info.get("used_memory", 0) / (1024 * 1024)

            total_requests = self.hits + self.misses
            hit_rate = (self.hits / total_requests * 100) if total_requests > 0 else 0

            return {
                "provider": "redis",
                "size": key_count,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(hit_rate, 2),
                "ttl": self.config.ttl,
                "redis_memory_mb": round(used_memory_mb, 2),
                "host": self.redis_config.host,
                "port": self.redis_config.port,
                "db": self.redis_config.db,
            }
        except Exception as e:
            raise CacheError(
                message=f"Failed to get Redis cache stats: {str(e)}",
                error_code="CACHE_REDIS_STATS_001",
                suggestion="Check Redis connectivity and try again"
            ) from e

    def close(self) -> None:
        """Close the Redis connection and cleanup resources.

        Raises:
            CacheError: If cache operation fails
        """
        try:
            self.redis_client.close()
            logger.info("Closed Redis cache connection")
        except Exception as e:
            raise CacheError(
                message=f"Failed to close Redis cache: {str(e)}",
                error_code="CACHE_REDIS_CLOSE_001",
                suggestion="Check Redis connectivity and try again"
            ) from e

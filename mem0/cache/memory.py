"""In-memory cache implementation for mem0.

This module provides an in-memory cache implementation with support for
LRU, LFU, and FIFO eviction policies, along with TTL support.
"""

import logging
import time
from collections import OrderedDict, defaultdict
from threading import Lock
from typing import Any, Optional

from mem0.cache.base import CacheBase
from mem0.configs.cache import CacheConfig, EvictionPolicy
from mem0.exceptions import CacheError

logger = logging.getLogger(__name__)


class CacheEntry:
    """Represents a single cache entry with metadata.

    Attributes:
        value: The cached value
        expiry: Timestamp when the entry expires (None = no expiration)
        access_count: Number of times the entry has been accessed
        created_at: Timestamp when the entry was created
    """

    def __init__(self, value: Any, ttl: Optional[int] = None):
        """Initialize a cache entry.

        Args:
            value: The value to cache
            ttl: Time-to-live in seconds (None = no expiration)
        """
        self.value = value
        self.expiry = time.time() + ttl if ttl is not None else None
        self.access_count = 0
        self.created_at = time.time()

    def is_expired(self) -> bool:
        """Check if the entry has expired.

        Returns:
            True if expired, False otherwise
        """
        if self.expiry is None:
            return False
        return time.time() > self.expiry

    def access(self) -> Any:
        """Access the entry and increment access count.

        Returns:
            The cached value
        """
        self.access_count += 1
        return self.value


class MemoryCache(CacheBase):
    """In-memory cache implementation with eviction policies.

    This cache supports LRU, LFU, and FIFO eviction policies and provides
    thread-safe operations using locks.

    Attributes:
        config: Cache configuration
        cache: Internal cache storage
        lock: Thread lock for synchronized access
        hits: Number of cache hits
        misses: Number of cache misses
    """

    def __init__(self, config: CacheConfig):
        """Initialize the memory cache.

        Args:
            config: Cache configuration

        Raises:
            CacheError: If initialization fails
        """
        try:
            self.config = config
            self.cache: OrderedDict[str, CacheEntry] = OrderedDict()
            self.lock = Lock()
            self.hits = 0
            self.misses = 0
            self.access_order: OrderedDict[str, float] = OrderedDict()
            logger.info(
                f"Initialized in-memory cache with max_size={config.max_size}, "
                f"eviction_policy={config.eviction_policy}, ttl={config.ttl}"
            )
        except Exception as e:
            raise CacheError(
                message=f"Failed to initialize memory cache: {str(e)}",
                error_code="CACHE_INIT_001",
                details={"config": str(config)},
                suggestion="Check cache configuration and try again"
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
            with self.lock:
                if key not in self.cache:
                    self.misses += 1
                    logger.debug(f"Cache miss for key: {key}")
                    return None

                entry = self.cache[key]

                # Check if expired
                if entry.is_expired():
                    del self.cache[key]
                    if key in self.access_order:
                        del self.access_order[key]
                    self.misses += 1
                    logger.debug(f"Cache miss (expired) for key: {key}")
                    return None

                # Update access tracking for LRU
                if self.config.eviction_policy == EvictionPolicy.LRU:
                    self.cache.move_to_end(key)
                    self.access_order[key] = time.time()
                    self.access_order.move_to_end(key)

                self.hits += 1
                logger.debug(f"Cache hit for key: {key}")
                return entry.access()

        except Exception as e:
            raise CacheError(
                message=f"Failed to get cache entry: {str(e)}",
                error_code="CACHE_GET_001",
                details={"key": key},
                suggestion="Check cache connectivity and try again"
            ) from e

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
            with self.lock:
                # Use config TTL if not specified
                effective_ttl = ttl if ttl is not None else self.config.ttl

                # Evict if necessary
                while len(self.cache) >= self.config.max_size and key not in self.cache:
                    self._evict()

                # Create and store entry
                entry = CacheEntry(value, effective_ttl)
                self.cache[key] = entry

                # Update tracking based on eviction policy
                if self.config.eviction_policy == EvictionPolicy.LRU:
                    self.cache.move_to_end(key)
                    self.access_order[key] = time.time()
                elif self.config.eviction_policy == EvictionPolicy.FIFO:
                    # OrderedDict maintains insertion order automatically
                    pass

                logger.debug(f"Cached entry for key: {key} with TTL: {effective_ttl}")

        except Exception as e:
            raise CacheError(
                message=f"Failed to set cache entry: {str(e)}",
                error_code="CACHE_SET_001",
                details={"key": key},
                suggestion="Check cache configuration and try again"
            ) from e

    def delete(self, key: str) -> None:
        """Delete a value from the cache.

        Args:
            key: The cache key to delete

        Raises:
            CacheError: If cache operation fails
        """
        try:
            with self.lock:
                if key in self.cache:
                    del self.cache[key]
                    if key in self.access_order:
                        del self.access_order[key]
                    logger.debug(f"Deleted cache entry for key: {key}")
        except Exception as e:
            raise CacheError(
                message=f"Failed to delete cache entry: {str(e)}",
                error_code="CACHE_DELETE_001",
                details={"key": key},
                suggestion="Check cache connectivity and try again"
            ) from e

    def clear(self) -> None:
        """Clear all entries from the cache.

        Raises:
            CacheError: If cache operation fails
        """
        try:
            with self.lock:
                size = len(self.cache)
                self.cache.clear()
                self.access_order.clear()
                self.hits = 0
                self.misses = 0
                logger.info(f"Cleared cache ({size} entries)")
        except Exception as e:
            raise CacheError(
                message=f"Failed to clear cache: {str(e)}",
                error_code="CACHE_CLEAR_001",
                suggestion="Check cache state and try again"
            ) from e

    def exists(self, key: str) -> bool:
        """Check if a key exists in the cache.

        Args:
            key: The cache key to check

        Returns:
            True if key exists and is not expired, False otherwise

        Raises:
            CacheError: If cache operation fails
        """
        try:
            with self.lock:
                if key not in self.cache:
                    return False

                entry = self.cache[key]
                if entry.is_expired():
                    del self.cache[key]
                    if key in self.access_order:
                        del self.access_order[key]
                    return False

                return True
        except Exception as e:
            raise CacheError(
                message=f"Failed to check cache key existence: {str(e)}",
                error_code="CACHE_EXISTS_001",
                details={"key": key},
                suggestion="Check cache connectivity and try again"
            ) from e

    def get_stats(self) -> dict:
        """Get cache statistics.

        Returns:
            Dictionary containing cache statistics

        Raises:
            CacheError: If cache operation fails
        """
        try:
            with self.lock:
                total_requests = self.hits + self.misses
                hit_rate = (self.hits / total_requests * 100) if total_requests > 0 else 0

                return {
                    "provider": "memory",
                    "size": len(self.cache),
                    "max_size": self.config.max_size,
                    "hits": self.hits,
                    "misses": self.misses,
                    "hit_rate": round(hit_rate, 2),
                    "eviction_policy": self.config.eviction_policy.value,
                    "ttl": self.config.ttl,
                }
        except Exception as e:
            raise CacheError(
                message=f"Failed to get cache stats: {str(e)}",
                error_code="CACHE_STATS_001",
                suggestion="Check cache state and try again"
            ) from e

    def close(self) -> None:
        """Close the cache and cleanup resources.

        Raises:
            CacheError: If cache operation fails
        """
        try:
            with self.lock:
                self.cache.clear()
                self.access_order.clear()
                logger.info("Closed memory cache")
        except Exception as e:
            raise CacheError(
                message=f"Failed to close cache: {str(e)}",
                error_code="CACHE_CLOSE_001",
                suggestion="Check cache state and try again"
            ) from e

    def _evict(self) -> None:
        """Evict an entry based on the eviction policy.

        This method is called internally when the cache is full.
        It should only be called while holding the lock.
        """
        if not self.cache:
            return

        if self.config.eviction_policy == EvictionPolicy.LRU:
            # Remove least recently used (first item in OrderedDict)
            key, _ = self.cache.popitem(last=False)
            if key in self.access_order:
                del self.access_order[key]
            logger.debug(f"Evicted LRU entry: {key}")

        elif self.config.eviction_policy == EvictionPolicy.LFU:
            # Remove least frequently used
            min_key = min(self.cache.keys(), key=lambda k: self.cache[k].access_count)
            del self.cache[min_key]
            if min_key in self.access_order:
                del self.access_order[min_key]
            logger.debug(f"Evicted LFU entry: {min_key}")

        elif self.config.eviction_policy == EvictionPolicy.FIFO:
            # Remove first inserted (first item in OrderedDict)
            key, _ = self.cache.popitem(last=False)
            if key in self.access_order:
                del self.access_order[key]
            logger.debug(f"Evicted FIFO entry: {key}")

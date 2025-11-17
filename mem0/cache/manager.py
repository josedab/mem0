"""Cache manager for mem0.

This module provides a high-level cache manager that handles key generation,
cache invalidation, and coordinated caching across different memory operations.
"""

import hashlib
import json
import logging
from typing import Any, Dict, List, Optional

from mem0.cache.base import CacheBase
from mem0.cache.factory import CacheFactory
from mem0.configs.cache import CacheConfig
from mem0.exceptions import CacheError

logger = logging.getLogger(__name__)


class CacheManager:
    """High-level cache manager for memory operations.

    This manager provides convenient methods for caching memory-related data
    with automatic key generation and cache invalidation.

    Attributes:
        cache: The underlying cache implementation
        config: Cache configuration
    """

    def __init__(self, config: CacheConfig):
        """Initialize the cache manager.

        Args:
            config: Cache configuration

        Raises:
            CacheError: If cache initialization fails
        """
        self.config = config
        self.cache = CacheFactory.create(config)
        self.enabled = config.enabled and self.cache is not None

        if self.enabled:
            logger.info(f"Cache manager initialized with provider: {config.provider}")
        else:
            logger.info("Cache manager initialized (caching disabled)")

    def _generate_key(self, prefix: str, *args, **kwargs) -> str:
        """Generate a cache key from arguments.

        Args:
            prefix: Key prefix (e.g., 'memory', 'search', 'embedding')
            *args: Positional arguments to include in key
            **kwargs: Keyword arguments to include in key

        Returns:
            Generated cache key
        """
        # Create a deterministic representation of the arguments
        key_parts = [prefix]

        # Add positional arguments
        for arg in args:
            if isinstance(arg, (str, int, float, bool)):
                key_parts.append(str(arg))
            else:
                # For complex objects, use JSON hash
                try:
                    key_parts.append(hashlib.md5(
                        json.dumps(arg, sort_keys=True).encode()
                    ).hexdigest()[:16])
                except (TypeError, ValueError):
                    # Fallback to string representation
                    key_parts.append(hashlib.md5(str(arg).encode()).hexdigest()[:16])

        # Add keyword arguments
        if kwargs:
            sorted_kwargs = sorted(kwargs.items())
            for k, v in sorted_kwargs:
                if isinstance(v, (str, int, float, bool)):
                    key_parts.append(f"{k}={v}")
                else:
                    try:
                        hash_val = hashlib.md5(json.dumps(v, sort_keys=True).encode()).hexdigest()[:16]
                        key_parts.append(f"{k}={hash_val}")
                    except (TypeError, ValueError):
                        hash_val = hashlib.md5(str(v).encode()).hexdigest()[:16]
                        key_parts.append(f"{k}={hash_val}")

        return ":".join(key_parts)

    def get_memory(self, memory_id: str) -> Optional[Dict[str, Any]]:
        """Get cached memory by ID.

        Args:
            memory_id: The memory ID

        Returns:
            Cached memory dict or None if not found
        """
        if not self.enabled:
            return None

        try:
            key = self._generate_key("memory", memory_id)
            return self.cache.get(key)
        except Exception as e:
            logger.warning(f"Failed to get cached memory {memory_id}: {str(e)}")
            return None

    def set_memory(self, memory_id: str, memory_data: Dict[str, Any], ttl: Optional[int] = None) -> None:
        """Cache memory data.

        Args:
            memory_id: The memory ID
            memory_data: The memory data to cache
            ttl: Optional TTL override
        """
        if not self.enabled:
            return

        try:
            key = self._generate_key("memory", memory_id)
            self.cache.set(key, memory_data, ttl)
        except Exception as e:
            logger.warning(f"Failed to cache memory {memory_id}: {str(e)}")

    def delete_memory(self, memory_id: str) -> None:
        """Invalidate cached memory.

        Args:
            memory_id: The memory ID to invalidate
        """
        if not self.enabled:
            return

        try:
            key = self._generate_key("memory", memory_id)
            self.cache.delete(key)
        except Exception as e:
            logger.warning(f"Failed to invalidate cached memory {memory_id}: {str(e)}")

    def get_search_results(
        self,
        query: str,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 100
    ) -> Optional[List[Dict[str, Any]]]:
        """Get cached search results.

        Args:
            query: The search query
            filters: Optional filters
            limit: Result limit

        Returns:
            Cached search results or None if not found
        """
        if not self.enabled or not self.config.cache_search_results:
            return None

        try:
            key = self._generate_key("search", query, filters=filters, limit=limit)
            return self.cache.get(key)
        except Exception as e:
            logger.warning(f"Failed to get cached search results: {str(e)}")
            return None

    def set_search_results(
        self,
        query: str,
        results: List[Dict[str, Any]],
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 100,
        ttl: Optional[int] = None
    ) -> None:
        """Cache search results.

        Args:
            query: The search query
            results: The search results to cache
            filters: Optional filters
            limit: Result limit
            ttl: Optional TTL override
        """
        if not self.enabled or not self.config.cache_search_results:
            return

        try:
            key = self._generate_key("search", query, filters=filters, limit=limit)
            self.cache.set(key, results, ttl)
        except Exception as e:
            logger.warning(f"Failed to cache search results: {str(e)}")

    def get_embedding(self, text: str) -> Optional[List[float]]:
        """Get cached embedding.

        Args:
            text: The text to get embedding for

        Returns:
            Cached embedding vector or None if not found
        """
        if not self.enabled or not self.config.cache_embeddings:
            return None

        try:
            key = self._generate_key("embedding", text)
            return self.cache.get(key)
        except Exception as e:
            logger.warning(f"Failed to get cached embedding: {str(e)}")
            return None

    def set_embedding(self, text: str, embedding: List[float], ttl: Optional[int] = None) -> None:
        """Cache embedding vector.

        Args:
            text: The text
            embedding: The embedding vector to cache
            ttl: Optional TTL override
        """
        if not self.enabled or not self.config.cache_embeddings:
            return

        try:
            key = self._generate_key("embedding", text)
            self.cache.set(key, embedding, ttl)
        except Exception as e:
            logger.warning(f"Failed to cache embedding: {str(e)}")

    def get_llm_response(
        self,
        prompt: str,
        model: Optional[str] = None,
        **kwargs
    ) -> Optional[str]:
        """Get cached LLM response.

        Args:
            prompt: The LLM prompt
            model: Optional model identifier
            **kwargs: Additional LLM parameters

        Returns:
            Cached response or None if not found
        """
        if not self.enabled or not self.config.cache_llm_responses:
            return None

        try:
            key = self._generate_key("llm", prompt, model=model, **kwargs)
            return self.cache.get(key)
        except Exception as e:
            logger.warning(f"Failed to get cached LLM response: {str(e)}")
            return None

    def set_llm_response(
        self,
        prompt: str,
        response: str,
        model: Optional[str] = None,
        ttl: Optional[int] = None,
        **kwargs
    ) -> None:
        """Cache LLM response.

        Args:
            prompt: The LLM prompt
            response: The LLM response to cache
            model: Optional model identifier
            ttl: Optional TTL override
            **kwargs: Additional LLM parameters
        """
        if not self.enabled or not self.config.cache_llm_responses:
            return

        try:
            key = self._generate_key("llm", prompt, model=model, **kwargs)
            self.cache.set(key, response, ttl)
        except Exception as e:
            logger.warning(f"Failed to cache LLM response: {str(e)}")

    def clear(self) -> None:
        """Clear all cached data."""
        if not self.enabled:
            return

        try:
            self.cache.clear()
            logger.info("Cleared all cached data")
        except Exception as e:
            logger.warning(f"Failed to clear cache: {str(e)}")

    def get_stats(self) -> Optional[Dict[str, Any]]:
        """Get cache statistics.

        Returns:
            Cache statistics or None if caching is disabled
        """
        if not self.enabled:
            return {
                "enabled": False,
                "provider": "none"
            }

        try:
            stats = self.cache.get_stats()
            stats["enabled"] = True
            return stats
        except Exception as e:
            logger.warning(f"Failed to get cache stats: {str(e)}")
            return {
                "enabled": True,
                "provider": self.config.provider.value,
                "error": str(e)
            }

    def close(self) -> None:
        """Close cache connection and cleanup resources."""
        if not self.enabled:
            return

        try:
            self.cache.close()
            logger.info("Cache manager closed")
        except Exception as e:
            logger.warning(f"Failed to close cache: {str(e)}")

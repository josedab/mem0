"""Base cache interface for mem0 caching layer.

This module defines the abstract base class for cache implementations,
providing a consistent interface for all cache backends.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional


class CacheBase(ABC):
    """Abstract base class for cache implementations.

    All cache backends must implement this interface to ensure consistent
    behavior across different cache providers.
    """

    @abstractmethod
    def get(self, key: str) -> Optional[Any]:
        """Retrieve a value from the cache.

        Args:
            key: The cache key to retrieve

        Returns:
            The cached value if found and not expired, None otherwise

        Raises:
            CacheError: If cache operation fails
        """
        pass

    @abstractmethod
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """Store a value in the cache.

        Args:
            key: The cache key to store
            value: The value to cache
            ttl: Time-to-live in seconds (None uses default from config)

        Raises:
            CacheError: If cache operation fails
        """
        pass

    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete a value from the cache.

        Args:
            key: The cache key to delete

        Raises:
            CacheError: If cache operation fails
        """
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear all entries from the cache.

        Raises:
            CacheError: If cache operation fails
        """
        pass

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check if a key exists in the cache.

        Args:
            key: The cache key to check

        Returns:
            True if key exists and is not expired, False otherwise

        Raises:
            CacheError: If cache operation fails
        """
        pass

    @abstractmethod
    def get_stats(self) -> dict:
        """Get cache statistics.

        Returns:
            Dictionary containing cache statistics (hits, misses, size, etc.)

        Raises:
            CacheError: If cache operation fails
        """
        pass

    @abstractmethod
    def close(self) -> None:
        """Close the cache connection and cleanup resources.

        Raises:
            CacheError: If cache operation fails
        """
        pass

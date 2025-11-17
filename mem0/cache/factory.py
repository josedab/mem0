"""Cache factory for creating cache instances.

This module provides a factory for creating cache instances based on
the configured provider.
"""

import logging
from typing import Optional

from mem0.cache.base import CacheBase
from mem0.cache.memory import MemoryCache
from mem0.configs.cache import CacheConfig, CacheProvider
from mem0.exceptions import CacheError, ConfigurationError

logger = logging.getLogger(__name__)


class CacheFactory:
    """Factory for creating cache instances.

    This factory creates the appropriate cache implementation based on
    the configured provider (memory, redis, etc.).
    """

    @staticmethod
    def create(config: CacheConfig) -> Optional[CacheBase]:
        """Create a cache instance based on configuration.

        Args:
            config: Cache configuration

        Returns:
            Cache instance or None if caching is disabled

        Raises:
            ConfigurationError: If cache provider is invalid
            CacheError: If cache initialization fails

        Example:
            >>> config = CacheConfig(provider=CacheProvider.MEMORY)
            >>> cache = CacheFactory.create(config)
        """
        # Return None if caching is disabled
        if not config.enabled or config.provider == CacheProvider.DISABLED:
            logger.info("Caching is disabled")
            return None

        try:
            if config.provider == CacheProvider.MEMORY:
                logger.info("Creating in-memory cache")
                return MemoryCache(config)

            elif config.provider == CacheProvider.REDIS:
                logger.info("Creating Redis cache")
                from mem0.cache.redis import RedisCache
                return RedisCache(config)

            else:
                raise ConfigurationError(
                    message=f"Unsupported cache provider: {config.provider}",
                    error_code="CFG_CACHE_001",
                    details={"provider": config.provider},
                    suggestion=f"Use one of: {', '.join([p.value for p in CacheProvider])}"
                )

        except Exception as e:
            if isinstance(e, (ConfigurationError, CacheError)):
                raise
            raise CacheError(
                message=f"Failed to create cache: {str(e)}",
                error_code="CACHE_FACTORY_001",
                details={"provider": config.provider.value},
                suggestion="Check cache configuration and dependencies"
            ) from e

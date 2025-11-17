"""Cache configuration for mem0 caching layer.

This module provides configuration classes for the caching layer, supporting
multiple cache backends (in-memory, Redis, etc.) with TTL and eviction policies.
"""

from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field, field_validator


class CacheProvider(str, Enum):
    """Supported cache providers."""

    MEMORY = "memory"
    REDIS = "redis"
    DISABLED = "disabled"


class EvictionPolicy(str, Enum):
    """Cache eviction policies."""

    LRU = "lru"  # Least Recently Used
    LFU = "lfu"  # Least Frequently Used
    FIFO = "fifo"  # First In First Out


class CacheConfig(BaseModel):
    """Configuration for the caching layer.

    Attributes:
        provider: The cache backend provider to use
        enabled: Whether caching is enabled
        ttl: Time-to-live for cache entries in seconds (None = no expiration)
        max_size: Maximum number of items in cache (for memory provider)
        eviction_policy: Policy for evicting items when cache is full
        cache_embeddings: Whether to cache embedding computations
        cache_search_results: Whether to cache search results
        cache_llm_responses: Whether to cache LLM responses
        redis_config: Configuration for Redis cache (if using Redis provider)

    Example:
        >>> config = CacheConfig(
        ...     provider=CacheProvider.MEMORY,
        ...     ttl=3600,
        ...     max_size=1000
        ... )
    """

    provider: CacheProvider = Field(
        default=CacheProvider.MEMORY,
        description="The cache backend provider to use"
    )
    enabled: bool = Field(
        default=True,
        description="Whether caching is enabled"
    )
    ttl: Optional[int] = Field(
        default=3600,
        description="Time-to-live for cache entries in seconds (None = no expiration)"
    )
    max_size: int = Field(
        default=1000,
        description="Maximum number of items in cache (for memory provider)"
    )
    eviction_policy: EvictionPolicy = Field(
        default=EvictionPolicy.LRU,
        description="Policy for evicting items when cache is full"
    )
    cache_embeddings: bool = Field(
        default=True,
        description="Whether to cache embedding computations"
    )
    cache_search_results: bool = Field(
        default=True,
        description="Whether to cache search results"
    )
    cache_llm_responses: bool = Field(
        default=False,
        description="Whether to cache LLM responses"
    )
    redis_config: Optional["RedisCacheConfig"] = Field(
        default=None,
        description="Configuration for Redis cache (if using Redis provider)"
    )

    @field_validator("ttl")
    @classmethod
    def validate_ttl(cls, v):
        """Validate TTL is positive if provided."""
        if v is not None and v <= 0:
            raise ValueError("TTL must be positive if provided")
        return v

    @field_validator("max_size")
    @classmethod
    def validate_max_size(cls, v):
        """Validate max_size is positive."""
        if v <= 0:
            raise ValueError("max_size must be positive")
        return v


class RedisCacheConfig(BaseModel):
    """Configuration for Redis cache backend.

    Attributes:
        host: Redis server host
        port: Redis server port
        db: Redis database number
        password: Redis password (optional)
        socket_timeout: Socket timeout in seconds
        socket_connect_timeout: Socket connection timeout in seconds
        socket_keepalive: Enable socket keepalive
        connection_pool_max_connections: Maximum connections in pool
        decode_responses: Whether to decode responses to strings
        key_prefix: Prefix for all cache keys

    Example:
        >>> redis_config = RedisCacheConfig(
        ...     host="localhost",
        ...     port=6379,
        ...     password="secret"
        ... )
    """

    host: str = Field(
        default="localhost",
        description="Redis server host"
    )
    port: int = Field(
        default=6379,
        description="Redis server port"
    )
    db: int = Field(
        default=0,
        description="Redis database number"
    )
    password: Optional[str] = Field(
        default=None,
        description="Redis password (optional)"
    )
    socket_timeout: float = Field(
        default=5.0,
        description="Socket timeout in seconds"
    )
    socket_connect_timeout: float = Field(
        default=5.0,
        description="Socket connection timeout in seconds"
    )
    socket_keepalive: bool = Field(
        default=True,
        description="Enable socket keepalive"
    )
    connection_pool_max_connections: int = Field(
        default=50,
        description="Maximum connections in pool"
    )
    decode_responses: bool = Field(
        default=True,
        description="Whether to decode responses to strings"
    )
    key_prefix: str = Field(
        default="mem0:cache:",
        description="Prefix for all cache keys"
    )

    @field_validator("port")
    @classmethod
    def validate_port(cls, v):
        """Validate port is in valid range."""
        if not (1 <= v <= 65535):
            raise ValueError("Port must be between 1 and 65535")
        return v

    @field_validator("db")
    @classmethod
    def validate_db(cls, v):
        """Validate db number is non-negative."""
        if v < 0:
            raise ValueError("DB number must be non-negative")
        return v

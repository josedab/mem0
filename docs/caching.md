# Caching Layer

The mem0 caching layer provides high-performance caching for memory operations, significantly improving response times for frequently accessed memories and reducing load on vector stores and LLMs.

## Features

- **Multiple Cache Backends**: Support for in-memory and Redis caching
- **Automatic Cache Management**: Transparent caching with automatic invalidation
- **Configurable TTL**: Set custom time-to-live for cache entries
- **Eviction Policies**: LRU, LFU, and FIFO eviction strategies
- **Selective Caching**: Choose what to cache (memories, embeddings, search results, LLM responses)
- **Thread-Safe**: Safe for concurrent access

## Quick Start

### In-Memory Caching (Default)

By default, mem0 uses in-memory caching with sensible defaults:

```python
from mem0 import Memory

# Caching is enabled by default with in-memory backend
memory = Memory()

# All operations automatically use cache
result = memory.get(memory_id="mem_123")  # Cached on first access
result = memory.get(memory_id="mem_123")  # Retrieved from cache
```

### Custom Cache Configuration

```python
from mem0 import Memory
from mem0.configs.base import MemoryConfig
from mem0.configs.cache import CacheConfig, CacheProvider, EvictionPolicy

# Configure in-memory cache
cache_config = CacheConfig(
    provider=CacheProvider.MEMORY,
    ttl=3600,  # 1 hour TTL
    max_size=5000,  # Maximum 5000 items
    eviction_policy=EvictionPolicy.LRU,
    cache_embeddings=True,
    cache_search_results=True,
    cache_llm_responses=False,
)

config = MemoryConfig(cache=cache_config)
memory = Memory(config=config)
```

### Redis Caching

For distributed caching across multiple processes or servers:

```python
from mem0 import Memory
from mem0.configs.base import MemoryConfig
from mem0.configs.cache import (
    CacheConfig,
    CacheProvider,
    RedisCacheConfig,
)

# Configure Redis cache
redis_config = RedisCacheConfig(
    host="localhost",
    port=6379,
    db=0,
    password="your-password",  # Optional
    key_prefix="mem0:cache:",
)

cache_config = CacheConfig(
    provider=CacheProvider.REDIS,
    ttl=7200,  # 2 hours TTL
    redis_config=redis_config,
)

config = MemoryConfig(cache=cache_config)
memory = Memory(config=config)
```

### Disabling Cache

```python
from mem0 import Memory
from mem0.configs.base import MemoryConfig
from mem0.configs.cache import CacheConfig

# Disable caching
cache_config = CacheConfig(enabled=False)
config = MemoryConfig(cache=cache_config)
memory = Memory(config=config)
```

## Configuration Options

### CacheConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `provider` | `CacheProvider` | `MEMORY` | Cache backend: `MEMORY`, `REDIS`, or `DISABLED` |
| `enabled` | `bool` | `True` | Enable or disable caching |
| `ttl` | `int` | `3600` | Time-to-live for cache entries in seconds (None = no expiration) |
| `max_size` | `int` | `1000` | Maximum number of items in cache (for memory provider) |
| `eviction_policy` | `EvictionPolicy` | `LRU` | Eviction policy: `LRU`, `LFU`, or `FIFO` |
| `cache_embeddings` | `bool` | `True` | Cache embedding computations |
| `cache_search_results` | `bool` | `True` | Cache search results |
| `cache_llm_responses` | `bool` | `False` | Cache LLM responses |
| `redis_config` | `RedisCacheConfig` | `None` | Redis configuration (required for Redis provider) |

### RedisCacheConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `host` | `str` | `localhost` | Redis server host |
| `port` | `int` | `6379` | Redis server port |
| `db` | `int` | `0` | Redis database number |
| `password` | `str` | `None` | Redis password (optional) |
| `socket_timeout` | `float` | `5.0` | Socket timeout in seconds |
| `key_prefix` | `str` | `mem0:cache:` | Prefix for all cache keys |

## Eviction Policies

### LRU (Least Recently Used)

Evicts the least recently accessed items when the cache is full. Best for general-purpose caching.

```python
cache_config = CacheConfig(
    eviction_policy=EvictionPolicy.LRU,
    max_size=1000
)
```

### LFU (Least Frequently Used)

Evicts items that are accessed least often. Best when access patterns are consistent.

```python
cache_config = CacheConfig(
    eviction_policy=EvictionPolicy.LFU,
    max_size=1000
)
```

### FIFO (First In First Out)

Evicts the oldest items first. Simple and predictable behavior.

```python
cache_config = CacheConfig(
    eviction_policy=EvictionPolicy.FIFO,
    max_size=1000
)
```

## Selective Caching

Control what gets cached to optimize for your use case:

```python
# Cache only memories and embeddings, not search results
cache_config = CacheConfig(
    cache_embeddings=True,
    cache_search_results=False,
    cache_llm_responses=False,
)

# Cache everything including LLM responses
cache_config = CacheConfig(
    cache_embeddings=True,
    cache_search_results=True,
    cache_llm_responses=True,
)
```

## Cache Invalidation

The cache is automatically invalidated when:

- A memory is updated via `memory.update()`
- A memory is deleted via `memory.delete()`
- Cache entries expire based on TTL

Manual cache clearing:

```python
# Clear all cached data
memory.cache_manager.clear()
```

## Cache Statistics

Monitor cache performance:

```python
stats = memory.cache_manager.get_stats()
print(f"Cache size: {stats['size']}")
print(f"Hit rate: {stats['hit_rate']}%")
print(f"Hits: {stats['hits']}")
print(f"Misses: {stats['misses']}")
```

## Performance Tips

1. **Use Redis for production**: Redis provides better performance and scalability for production deployments
2. **Tune TTL**: Balance freshness requirements with cache hit rates
3. **Monitor hit rates**: Track cache statistics to optimize configuration
4. **Right-size cache**: Set `max_size` based on memory constraints and working set size
5. **Choose appropriate eviction policy**: LRU is usually the best choice for most workloads

## Best Practices

### Development vs Production

```python
# Development: Use in-memory cache
dev_config = CacheConfig(
    provider=CacheProvider.MEMORY,
    ttl=300,  # Short TTL for development
)

# Production: Use Redis with longer TTL
prod_config = CacheConfig(
    provider=CacheProvider.REDIS,
    ttl=3600,
    redis_config=RedisCacheConfig(
        host="redis.production.com",
        port=6379,
        password=os.getenv("REDIS_PASSWORD"),
    ),
)
```

### Security Considerations

- **Protect Redis**: Use password authentication and network security
- **Sensitive Data**: Be aware that cached data is stored in plaintext
- **Key Prefixes**: Use unique prefixes when sharing Redis instances

## Troubleshooting

### High Memory Usage

If the cache is using too much memory:

```python
# Reduce cache size
cache_config = CacheConfig(max_size=500)

# Reduce TTL
cache_config = CacheConfig(ttl=600)  # 10 minutes

# Disable caching for some operations
cache_config = CacheConfig(
    cache_search_results=False,
    cache_llm_responses=False,
)
```

### Low Hit Rate

If cache hit rate is low:

1. Increase `max_size` to hold more items
2. Increase `ttl` if data doesn't change often
3. Check if your access patterns benefit from caching
4. Consider using a different eviction policy

### Redis Connection Issues

```python
# Configure connection timeouts
redis_config = RedisCacheConfig(
    host="redis.example.com",
    socket_timeout=10.0,
    socket_connect_timeout=5.0,
)
```

## Advanced Usage

### Custom Cache Key Prefixes

Useful for multi-tenant applications:

```python
redis_config = RedisCacheConfig(
    key_prefix=f"mem0:{tenant_id}:cache:",
)
```

### Cache Warming

Pre-populate cache with frequently accessed data:

```python
# Warm up cache with common queries
common_memory_ids = ["mem_1", "mem_2", "mem_3"]
for memory_id in common_memory_ids:
    memory.get(memory_id)  # Loads into cache
```

## Examples

### Example 1: High-Performance API

```python
from mem0 import Memory
from mem0.configs.base import MemoryConfig
from mem0.configs.cache import CacheConfig, CacheProvider, RedisCacheConfig

# Configure for API with high read traffic
redis_config = RedisCacheConfig(
    host="localhost",
    port=6379,
)

cache_config = CacheConfig(
    provider=CacheProvider.REDIS,
    ttl=3600,  # 1 hour
    cache_embeddings=True,
    cache_search_results=True,
)

memory = Memory(config=MemoryConfig(cache=cache_config))

# Frequent reads will be served from cache
for _ in range(100):
    result = memory.get("popular_memory_id")  # Fast after first access
```

### Example 2: Development Setup

```python
from mem0 import Memory
from mem0.configs.base import MemoryConfig
from mem0.configs.cache import CacheConfig, EvictionPolicy

# Simple in-memory cache for development
cache_config = CacheConfig(
    provider=CacheProvider.MEMORY,
    ttl=300,  # 5 minutes
    max_size=100,
    eviction_policy=EvictionPolicy.LRU,
)

memory = Memory(config=MemoryConfig(cache=cache_config))
```

## Migration Guide

### Upgrading from No Cache

Caching is enabled by default with sensible defaults. No code changes required.

### Changing Cache Backend

```python
# From in-memory to Redis
old_config = CacheConfig(provider=CacheProvider.MEMORY)

new_config = CacheConfig(
    provider=CacheProvider.REDIS,
    redis_config=RedisCacheConfig(host="localhost", port=6379),
)
```

## FAQ

**Q: Does caching work with async operations?**
A: Yes, caching works seamlessly with both sync and async operations.

**Q: Can I use the same Redis instance for multiple applications?**
A: Yes, use different `key_prefix` values to separate cache data.

**Q: What happens if Redis is unavailable?**
A: Cache operations fail gracefully and the system continues to work, just without caching.

**Q: Can I cache custom queries?**
A: Yes, use `cache_manager.set()` and `cache_manager.get()` directly for custom caching needs.

**Q: How do I monitor cache performance?**
A: Use `memory.cache_manager.get_stats()` to get detailed statistics.

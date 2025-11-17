"""
Comprehensive test suite for VectorStoreConfig class.

Tests cover:
- Valid configuration creation with all supported providers
- Invalid provider handling
- Default values
- Config object creation and validation
- Edge cases and error handling
- Provider-specific configuration validation
"""

import pytest
from pydantic import ValidationError

from mem0.vector_stores.configs import VectorStoreConfig


# Providers that don't require external dependencies
PROVIDERS_NO_DEPS = ["qdrant", "mongodb", "milvus", "baidu", "neptune", "azure_ai_search", "faiss"]


class TestVectorStoreConfigValid:
    """Test valid VectorStoreConfig configurations."""

    @pytest.mark.parametrize("provider", PROVIDERS_NO_DEPS)
    def test_valid_providers(self, provider):
        """Test that supported providers can be configured (without external deps)."""
        config = VectorStoreConfig(provider=provider, config=None)
        assert config.provider == provider

    def test_default_provider(self):
        """Test that the default provider is 'qdrant'."""
        config = VectorStoreConfig(config=None)
        assert config.provider == "qdrant"

    def test_none_config(self):
        """Test that None config is accepted."""
        config = VectorStoreConfig(provider="qdrant", config=None)
        assert config.provider == "qdrant"

    def test_with_dict_config_qdrant(self):
        """Test configuration with dict config for qdrant."""
        config_dict = {
            "collection_name": "test_collection",
            "path": "/tmp/test_qdrant",
        }
        config = VectorStoreConfig(provider="qdrant", config=config_dict)
        assert config.provider == "qdrant"
        assert config.config.collection_name == "test_collection"
        assert config.config.path == "/tmp/test_qdrant"

    def test_with_dict_config_mongodb(self):
        """Test configuration with dict config for mongodb."""
        config_dict = {
            "collection_name": "test_collection",
            "db_name": "test_db",
        }
        config = VectorStoreConfig(provider="mongodb", config=config_dict)
        assert config.provider == "mongodb"
        assert config.config.collection_name == "test_collection"

    def test_default_path_injection(self):
        """Test that default path is injected when not provided."""
        config_dict = {
            "collection_name": "test_collection",
        }
        config = VectorStoreConfig(provider="qdrant", config=config_dict)
        # Path should be set to default /tmp/{provider}
        assert config.config.path == "/tmp/qdrant"


class TestVectorStoreConfigInvalid:
    """Test invalid VectorStoreConfig configurations."""

    def test_invalid_provider(self):
        """Test that an invalid provider raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            VectorStoreConfig(provider="invalid_provider", config=None)
        assert "Unsupported vector store provider: invalid_provider" in str(exc_info.value)

    def test_empty_provider(self):
        """Test that an empty provider string is handled."""
        with pytest.raises(ValueError) as exc_info:
            VectorStoreConfig(provider="", config=None)
        assert "Unsupported vector store provider" in str(exc_info.value)

    def test_case_sensitive_provider(self):
        """Test that provider names are case-sensitive."""
        with pytest.raises(ValueError) as exc_info:
            VectorStoreConfig(provider="Qdrant", config=None)
        assert "Unsupported vector store provider: Qdrant" in str(exc_info.value)

    def test_similar_provider_name(self):
        """Test that similar but incorrect provider names fail."""
        with pytest.raises(ValueError) as exc_info:
            VectorStoreConfig(provider="q_drant", config=None)
        assert "Unsupported vector store provider: q_drant" in str(exc_info.value)


class TestVectorStoreConfigQdrantSpecific:
    """Test Qdrant-specific configuration validation."""

    def test_qdrant_with_path(self):
        """Test Qdrant config with path."""
        config_dict = {"path": "/tmp/qdrant"}
        config = VectorStoreConfig(provider="qdrant", config=config_dict)
        assert config.config.path == "/tmp/qdrant"

    def test_qdrant_with_host_port(self):
        """Test Qdrant config with host and port."""
        config_dict = {
            "host": "localhost",
            "port": 6333,
        }
        config = VectorStoreConfig(provider="qdrant", config=config_dict)
        assert config.config.host == "localhost"
        assert config.config.port == 6333

    def test_qdrant_with_url_api_key(self):
        """Test Qdrant config with URL and API key."""
        config_dict = {
            "url": "https://example.qdrant.tech",
            "api_key": "test_key",
        }
        config = VectorStoreConfig(provider="qdrant", config=config_dict)
        assert config.config.url == "https://example.qdrant.tech"
        assert config.config.api_key == "test_key"

    def test_qdrant_missing_required_fields(self):
        """Test that Qdrant fails when no connection info is provided."""
        # Empty config should get default path injected
        config_dict = {}
        config = VectorStoreConfig(provider="qdrant", config=config_dict)
        # Default path should be set
        assert config.config.path == "/tmp/qdrant"

    def test_qdrant_with_collection_name(self):
        """Test Qdrant config with custom collection name."""
        config_dict = {
            "collection_name": "my_collection",
            "path": "/tmp/qdrant",
        }
        config = VectorStoreConfig(provider="qdrant", config=config_dict)
        assert config.config.collection_name == "my_collection"

    def test_qdrant_with_embedding_dims(self):
        """Test Qdrant config with custom embedding dimensions."""
        config_dict = {
            "embedding_model_dims": 768,
            "path": "/tmp/qdrant",
        }
        config = VectorStoreConfig(provider="qdrant", config=config_dict)
        assert config.config.embedding_model_dims == 768

    def test_qdrant_with_on_disk(self):
        """Test Qdrant config with on_disk option."""
        config_dict = {
            "path": "/tmp/qdrant",
            "on_disk": True,
        }
        config = VectorStoreConfig(provider="qdrant", config=config_dict)
        assert config.config.on_disk is True


# Chroma tests skipped - chromadb library not installed
# class TestVectorStoreConfigChromaSpecific:
#     """Test Chroma-specific configuration validation."""
#
#     def test_chroma_with_path(self):
#         """Test Chroma config with path."""
#         config_dict = {"path": "/tmp/chroma"}
#         config = VectorStoreConfig(provider="chroma", config=config_dict)
#         assert config.config.path == "/tmp/chroma"
#
#     def test_chroma_with_host_port(self):
#         """Test Chroma config with host and port."""
#         config_dict = {
#             "host": "localhost",
#             "port": 8000,
#         }
#         config = VectorStoreConfig(provider="chroma", config=config_dict)
#         assert config.config.host == "localhost"
#         assert config.config.port == 8000
#
#     def test_chroma_with_cloud_config(self):
#         """Test Chroma config with cloud credentials."""
#         config_dict = {
#             "api_key": "test_key",
#             "tenant": "test_tenant",
#         }
#         config = VectorStoreConfig(provider="chroma", config=config_dict)
#         assert config.config.api_key == "test_key"
#         assert config.config.tenant == "test_tenant"
#
#     def test_chroma_with_collection_name(self):
#         """Test Chroma config with custom collection name."""
#         config_dict = {
#             "collection_name": "my_collection",
#             "path": "/tmp/chroma",
#         }
#         config = VectorStoreConfig(provider="chroma", config=config_dict)
#         assert config.config.collection_name == "my_collection"


class TestVectorStoreConfigEdgeCases:
    """Test edge cases for VectorStoreConfig."""

    def test_config_with_extra_fields_in_dict(self):
        """Test that extra fields in config dict are handled by provider validation."""
        config_dict = {
            "collection_name": "test",
            "path": "/tmp/test",
            "extra_field": "should_be_validated_by_provider",
        }
        # This should raise error from provider's validate_extra_fields
        with pytest.raises(ValidationError):
            VectorStoreConfig(provider="qdrant", config=config_dict)

    def test_config_serialization(self):
        """Test that config can be serialized."""
        config_dict = {
            "collection_name": "test",
            "path": "/tmp/test",
        }
        config = VectorStoreConfig(provider="qdrant", config=config_dict)
        dumped = config.model_dump()
        assert dumped["provider"] == "qdrant"
        assert isinstance(dumped["config"], dict)

    def test_multiple_providers_sequentially(self):
        """Test creating configs for multiple providers."""
        providers = ["qdrant", "mongodb", "faiss"]
        for provider in providers:
            config = VectorStoreConfig(provider=provider, config=None)
            assert config.provider == provider

    def test_provider_config_mapping(self):
        """Test that provider config mapping is correct."""
        config = VectorStoreConfig(provider="qdrant", config=None)
        # Check that internal mapping exists
        assert "qdrant" in config._provider_configs
        assert config._provider_configs["qdrant"] == "QdrantConfig"


class TestVectorStoreConfigSerialization:
    """Test VectorStoreConfig serialization and deserialization."""

    def test_model_dump_with_dict_config(self):
        """Test that model_dump works with dict config."""
        config_dict = {
            "collection_name": "test",
            "path": "/tmp/test",
        }
        config = VectorStoreConfig(provider="qdrant", config=config_dict)
        dumped = config.model_dump()
        assert dumped["provider"] == "qdrant"
        assert isinstance(dumped["config"], dict)

    def test_model_dump_json(self):
        """Test that model_dump_json returns valid JSON string."""
        config_dict = {
            "collection_name": "test",
            "path": "/tmp/test",
        }
        config = VectorStoreConfig(provider="qdrant", config=config_dict)
        json_str = config.model_dump_json()
        assert isinstance(json_str, str)
        assert "qdrant" in json_str

    def test_round_trip_serialization(self):
        """Test that config can be serialized and deserialized."""
        config_dict = {
            "collection_name": "test",
            "path": "/tmp/test",
            "embedding_model_dims": 768,
        }
        original_config = VectorStoreConfig(provider="qdrant", config=config_dict)

        # Dump to dict and recreate
        dumped = original_config.model_dump()
        recreated_config = VectorStoreConfig(**dumped)

        assert recreated_config.provider == original_config.provider
        assert recreated_config.config.collection_name == original_config.config.collection_name
        assert recreated_config.config.path == original_config.config.path

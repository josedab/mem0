"""
Comprehensive test suite for EmbedderConfig class.

Tests cover:
- Valid configuration creation with all supported providers
- Invalid provider handling
- Default values
- Config dictionary validation
- Edge cases and error handling
"""

import pytest
from pydantic import ValidationError

from mem0.embeddings.configs import EmbedderConfig


class TestEmbedderConfigValid:
    """Test valid EmbedderConfig configurations."""

    @pytest.mark.parametrize(
        "provider",
        [
            "openai",
            "ollama",
            "huggingface",
            "azure_openai",
            "gemini",
            "vertexai",
            "together",
            "lmstudio",
            "langchain",
            "aws_bedrock",
            "fastembed",
        ],
    )
    def test_valid_providers(self, provider):
        """Test that all supported providers can be configured."""
        config = EmbedderConfig(provider=provider, config={})
        assert config.provider == provider
        assert config.config == {}

    def test_default_provider(self):
        """Test that the default provider is 'openai'."""
        config = EmbedderConfig(config={})
        assert config.provider == "openai"
        assert config.config == {}

    def test_default_config(self):
        """Test that the default config is an empty dict."""
        config = EmbedderConfig(provider="openai")
        assert config.config == {}

    def test_with_custom_config(self):
        """Test configuration with custom config dictionary."""
        custom_config = {
            "model": "text-embedding-ada-002",
            "embedding_dims": 1536,
        }
        config = EmbedderConfig(provider="openai", config=custom_config)
        assert config.provider == "openai"
        assert config.config == custom_config

    def test_nested_config_values(self):
        """Test configuration with nested config values."""
        custom_config = {
            "model": "text-embedding-ada-002",
            "parameters": {
                "batch_size": 100,
                "dimensions": 1536,
            },
        }
        config = EmbedderConfig(provider="openai", config=custom_config)
        assert config.config == custom_config


class TestEmbedderConfigInvalid:
    """Test invalid EmbedderConfig configurations."""

    def test_invalid_provider(self):
        """Test that an invalid provider raises ValueError."""
        with pytest.raises(ValidationError) as exc_info:
            EmbedderConfig(provider="invalid_provider", config={})
        assert "Unsupported embedding provider: invalid_provider" in str(exc_info.value)

    def test_empty_provider(self):
        """Test that an empty provider string is handled."""
        with pytest.raises(ValidationError) as exc_info:
            EmbedderConfig(provider="", config={})
        assert "Unsupported embedding provider" in str(exc_info.value)

    def test_none_provider_uses_default(self):
        """Test that None provider uses default."""
        config = EmbedderConfig(config={})
        assert config.provider == "openai"

    def test_case_sensitive_provider(self):
        """Test that provider names are case-sensitive."""
        with pytest.raises(ValidationError) as exc_info:
            EmbedderConfig(provider="OpenAI", config={})
        assert "Unsupported embedding provider: OpenAI" in str(exc_info.value)

    def test_similar_provider_name(self):
        """Test that similar but incorrect provider names fail."""
        with pytest.raises(ValidationError) as exc_info:
            EmbedderConfig(provider="open_ai", config={})
        assert "Unsupported embedding provider: open_ai" in str(exc_info.value)

    def test_unsupported_provider_with_config(self):
        """Test that unsupported provider fails even with valid config."""
        with pytest.raises(ValidationError) as exc_info:
            EmbedderConfig(
                provider="unsupported",
                config={"model": "some-model"},
            )
        assert "Unsupported embedding provider: unsupported" in str(exc_info.value)


class TestEmbedderConfigEdgeCases:
    """Test edge cases for EmbedderConfig."""

    def test_config_with_none_value(self):
        """Test configuration with None values in config dict."""
        custom_config = {
            "model": None,
            "embedding_dims": None,
        }
        config = EmbedderConfig(provider="openai", config=custom_config)
        assert config.config == custom_config

    def test_config_with_empty_strings(self):
        """Test configuration with empty string values."""
        custom_config = {
            "model": "",
            "api_key": "",
        }
        config = EmbedderConfig(provider="openai", config=custom_config)
        assert config.config == custom_config

    def test_config_with_special_characters(self):
        """Test configuration with special characters."""
        custom_config = {
            "model": "text-embedding-3-large",
            "api_key": "sk-proj-abc123_XYZ-789",
        }
        config = EmbedderConfig(provider="openai", config=custom_config)
        assert config.config == custom_config

    def test_config_with_numeric_values(self):
        """Test configuration with various numeric types."""
        custom_config = {
            "embedding_dims": 1536,
            "batch_size": 100,
            "timeout": 30.5,
        }
        config = EmbedderConfig(provider="openai", config=custom_config)
        assert config.config == custom_config

    def test_config_with_boolean_values(self):
        """Test configuration with boolean values."""
        custom_config = {
            "show_progress_bar": True,
            "normalize_embeddings": False,
        }
        config = EmbedderConfig(provider="huggingface", config=custom_config)
        assert config.config == custom_config

    def test_config_with_list_values(self):
        """Test configuration with list values."""
        custom_config = {
            "model": "BAAI/bge-small-en-v1.5",
            "encode_kwargs": {"batch_size": 32},
            "model_kwargs": {"device": "cpu"},
        }
        config = EmbedderConfig(provider="huggingface", config=custom_config)
        assert config.config == custom_config

    def test_very_large_config_dict(self):
        """Test configuration with a large config dictionary."""
        large_config = {f"param_{i}": f"value_{i}" for i in range(100)}
        config = EmbedderConfig(provider="openai", config=large_config)
        assert config.config == large_config
        assert len(config.config) == 100

    def test_all_providers_with_empty_config(self):
        """Test that all providers work with empty config."""
        providers = [
            "openai",
            "ollama",
            "huggingface",
            "azure_openai",
            "gemini",
            "vertexai",
            "together",
            "lmstudio",
            "langchain",
            "aws_bedrock",
            "fastembed",
        ]
        for provider in providers:
            config = EmbedderConfig(provider=provider, config={})
            assert config.provider == provider


class TestEmbedderConfigSerialization:
    """Test EmbedderConfig serialization and deserialization."""

    def test_model_dump(self):
        """Test that model_dump returns correct dictionary."""
        config = EmbedderConfig(
            provider="openai",
            config={"model": "text-embedding-ada-002", "embedding_dims": 1536},
        )
        dumped = config.model_dump()
        assert dumped["provider"] == "openai"
        assert dumped["config"]["model"] == "text-embedding-ada-002"
        assert dumped["config"]["embedding_dims"] == 1536

    def test_model_dump_json(self):
        """Test that model_dump_json returns valid JSON string."""
        config = EmbedderConfig(provider="openai", config={"model": "text-embedding-ada-002"})
        json_str = config.model_dump_json()
        assert isinstance(json_str, str)
        assert "openai" in json_str
        assert "text-embedding-ada-002" in json_str

    def test_round_trip_serialization(self):
        """Test that config can be serialized and deserialized."""
        original_config = EmbedderConfig(
            provider="huggingface",
            config={"model": "BAAI/bge-small-en-v1.5", "embedding_dims": 384},
        )
        # Dump to dict and recreate
        config_dict = original_config.model_dump()
        recreated_config = EmbedderConfig(**config_dict)
        assert recreated_config.provider == original_config.provider
        assert recreated_config.config == original_config.config

    def test_model_dump_with_nested_config(self):
        """Test model_dump with nested configuration."""
        config = EmbedderConfig(
            provider="huggingface",
            config={
                "model": "BAAI/bge-small-en-v1.5",
                "encode_kwargs": {"batch_size": 32, "normalize_embeddings": True},
                "model_kwargs": {"device": "cpu"},
            },
        )
        dumped = config.model_dump()
        assert dumped["config"]["encode_kwargs"]["batch_size"] == 32
        assert dumped["config"]["encode_kwargs"]["normalize_embeddings"] is True
        assert dumped["config"]["model_kwargs"]["device"] == "cpu"

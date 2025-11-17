"""
Comprehensive test suite for RerankerConfig class.

Tests cover:
- Valid configuration creation
- Default values
- Config dictionary validation
- Provider options
- Edge cases and error handling
- Serialization and deserialization
"""

import pytest
from pydantic import ValidationError

from mem0.configs.rerankers.config import RerankerConfig


class TestRerankerConfigValid:
    """Test valid RerankerConfig configurations."""

    def test_default_provider(self):
        """Test that the default provider is 'cohere'."""
        config = RerankerConfig()
        assert config.provider == "cohere"
        assert config.config is None

    def test_cohere_provider(self):
        """Test Cohere provider configuration."""
        config = RerankerConfig(provider="cohere")
        assert config.provider == "cohere"

    def test_sentence_transformer_provider(self):
        """Test Sentence Transformer provider configuration."""
        config = RerankerConfig(provider="sentence_transformer")
        assert config.provider == "sentence_transformer"

    def test_with_empty_config(self):
        """Test configuration with empty config dict."""
        config = RerankerConfig(provider="cohere", config={})
        assert config.provider == "cohere"
        assert config.config == {}

    def test_with_custom_config(self):
        """Test configuration with custom config dictionary."""
        custom_config = {
            "model": "rerank-english-v2.0",
            "api_key": "test_key",
        }
        config = RerankerConfig(provider="cohere", config=custom_config)
        assert config.provider == "cohere"
        assert config.config == custom_config

    def test_with_nested_config(self):
        """Test configuration with nested config values."""
        custom_config = {
            "model": "rerank-english-v2.0",
            "parameters": {
                "top_n": 5,
                "max_chunks_per_doc": 10,
            },
        }
        config = RerankerConfig(provider="cohere", config=custom_config)
        assert config.config == custom_config

    def test_none_config(self):
        """Test configuration with None config."""
        config = RerankerConfig(provider="cohere", config=None)
        assert config.config is None


class TestRerankerConfigEdgeCases:
    """Test edge cases for RerankerConfig."""

    def test_config_with_none_values(self):
        """Test configuration with None values in config dict."""
        custom_config = {
            "model": None,
            "api_key": None,
        }
        config = RerankerConfig(provider="cohere", config=custom_config)
        assert config.config == custom_config

    def test_config_with_empty_strings(self):
        """Test configuration with empty string values."""
        custom_config = {
            "model": "",
            "api_key": "",
        }
        config = RerankerConfig(provider="cohere", config=custom_config)
        assert config.config == custom_config

    def test_config_with_numeric_values(self):
        """Test configuration with various numeric types."""
        custom_config = {
            "top_n": 10,
            "max_chunks_per_doc": 100,
            "relevance_threshold": 0.5,
        }
        config = RerankerConfig(provider="cohere", config=custom_config)
        assert config.config == custom_config

    def test_config_with_boolean_values(self):
        """Test configuration with boolean values."""
        custom_config = {
            "return_documents": True,
            "show_progress": False,
        }
        config = RerankerConfig(provider="sentence_transformer", config=custom_config)
        assert config.config == custom_config

    def test_config_with_list_values(self):
        """Test configuration with list values."""
        custom_config = {
            "documents": ["doc1", "doc2", "doc3"],
            "queries": ["query1", "query2"],
        }
        config = RerankerConfig(provider="cohere", config=custom_config)
        assert config.config == custom_config

    def test_very_large_config_dict(self):
        """Test configuration with a large config dictionary."""
        large_config = {f"param_{i}": f"value_{i}" for i in range(100)}
        config = RerankerConfig(provider="cohere", config=large_config)
        assert config.config == large_config
        assert len(config.config) == 100

    def test_config_with_special_characters(self):
        """Test configuration with special characters in values."""
        custom_config = {
            "model": "rerank-english-v2.0",
            "api_key": "sk-proj-abc123_XYZ-789!@#",
        }
        config = RerankerConfig(provider="cohere", config=custom_config)
        assert config.config == custom_config

    def test_custom_provider_names(self):
        """Test with various custom provider names."""
        custom_providers = [
            "cohere",
            "sentence_transformer",
            "custom_reranker",
            "my-reranker",
            "reranker_v2",
        ]
        for provider in custom_providers:
            config = RerankerConfig(provider=provider)
            assert config.provider == provider

    def test_empty_provider_string(self):
        """Test with empty provider string."""
        config = RerankerConfig(provider="")
        assert config.provider == ""

    def test_provider_with_spaces(self):
        """Test provider with spaces."""
        config = RerankerConfig(provider="my reranker")
        assert config.provider == "my reranker"


class TestRerankerConfigFieldValidation:
    """Test Pydantic field validation for RerankerConfig."""

    def test_extra_fields_forbidden(self):
        """Test that extra fields are forbidden by Pydantic config."""
        with pytest.raises(ValidationError) as exc_info:
            RerankerConfig(
                provider="cohere",
                config={},
                extra_field="should_fail",  # This should be rejected
            )
        assert "extra" in str(exc_info.value).lower()

    def test_provider_field_is_required(self):
        """Test provider field behavior when not provided."""
        # Provider has a default value, so it should work
        config = RerankerConfig(config={})
        assert config.provider == "cohere"

    def test_config_field_is_optional(self):
        """Test that config field is optional."""
        config = RerankerConfig(provider="cohere")
        assert config.config is None


class TestRerankerConfigSerialization:
    """Test RerankerConfig serialization and deserialization."""

    def test_model_dump(self):
        """Test that model_dump returns correct dictionary."""
        config = RerankerConfig(
            provider="cohere",
            config={"model": "rerank-english-v2.0", "top_n": 5},
        )
        dumped = config.model_dump()
        assert dumped["provider"] == "cohere"
        assert dumped["config"]["model"] == "rerank-english-v2.0"
        assert dumped["config"]["top_n"] == 5

    def test_model_dump_with_none_config(self):
        """Test model_dump with None config."""
        config = RerankerConfig(provider="cohere", config=None)
        dumped = config.model_dump()
        assert dumped["provider"] == "cohere"
        assert dumped["config"] is None

    def test_model_dump_json(self):
        """Test that model_dump_json returns valid JSON string."""
        config = RerankerConfig(
            provider="cohere",
            config={"model": "rerank-english-v2.0"},
        )
        json_str = config.model_dump_json()
        assert isinstance(json_str, str)
        assert "cohere" in json_str
        assert "rerank-english-v2.0" in json_str

    def test_round_trip_serialization(self):
        """Test that config can be serialized and deserialized."""
        original_config = RerankerConfig(
            provider="sentence_transformer",
            config={
                "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
                "top_n": 10,
                "batch_size": 32,
            },
        )

        # Dump to dict and recreate
        config_dict = original_config.model_dump()
        recreated_config = RerankerConfig(**config_dict)

        assert recreated_config.provider == original_config.provider
        assert recreated_config.config == original_config.config

    def test_model_dump_with_nested_config(self):
        """Test model_dump with deeply nested configuration."""
        config = RerankerConfig(
            provider="cohere",
            config={
                "model": "rerank-english-v2.0",
                "parameters": {
                    "ranking": {
                        "top_n": 5,
                        "threshold": 0.5,
                    },
                    "processing": {
                        "batch_size": 32,
                        "parallel": True,
                    },
                },
            },
        )
        dumped = config.model_dump()
        assert dumped["config"]["parameters"]["ranking"]["top_n"] == 5
        assert dumped["config"]["parameters"]["processing"]["parallel"] is True

    def test_serialization_preserves_types(self):
        """Test that serialization preserves data types."""
        config = RerankerConfig(
            provider="cohere",
            config={
                "string_val": "test",
                "int_val": 42,
                "float_val": 3.14,
                "bool_val": True,
                "none_val": None,
                "list_val": [1, 2, 3],
                "dict_val": {"nested": "value"},
            },
        )
        dumped = config.model_dump()

        assert isinstance(dumped["config"]["string_val"], str)
        assert isinstance(dumped["config"]["int_val"], int)
        assert isinstance(dumped["config"]["float_val"], float)
        assert isinstance(dumped["config"]["bool_val"], bool)
        assert dumped["config"]["none_val"] is None
        assert isinstance(dumped["config"]["list_val"], list)
        assert isinstance(dumped["config"]["dict_val"], dict)


class TestRerankerConfigComparison:
    """Test RerankerConfig comparison and equality."""

    def test_equality_same_values(self):
        """Test that configs with same values are equal."""
        config1 = RerankerConfig(provider="cohere", config={"model": "rerank-english-v2.0"})
        config2 = RerankerConfig(provider="cohere", config={"model": "rerank-english-v2.0"})
        assert config1.provider == config2.provider
        assert config1.config == config2.config

    def test_inequality_different_providers(self):
        """Test that configs with different providers are not equal."""
        config1 = RerankerConfig(provider="cohere", config={})
        config2 = RerankerConfig(provider="sentence_transformer", config={})
        assert config1.provider != config2.provider

    def test_inequality_different_configs(self):
        """Test that configs with different config dicts are not equal."""
        config1 = RerankerConfig(provider="cohere", config={"model": "v1"})
        config2 = RerankerConfig(provider="cohere", config={"model": "v2"})
        assert config1.config != config2.config

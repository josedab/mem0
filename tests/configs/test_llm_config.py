"""
Comprehensive test suite for LlmConfig class.

Tests cover:
- Valid configuration creation with all supported providers
- Invalid provider handling
- Default values
- Config dictionary validation
- Edge cases and error handling
"""

import pytest
from pydantic import ValidationError

from mem0.llms.configs import LlmConfig


class TestLlmConfigValid:
    """Test valid LlmConfig configurations."""

    @pytest.mark.parametrize(
        "provider",
        [
            "openai",
            "ollama",
            "anthropic",
            "groq",
            "together",
            "aws_bedrock",
            "litellm",
            "azure_openai",
            "openai_structured",
            "azure_openai_structured",
            "gemini",
            "deepseek",
            "xai",
            "sarvam",
            "lmstudio",
            "vllm",
            "langchain",
        ],
    )
    def test_valid_providers(self, provider):
        """Test that all supported providers can be configured."""
        config = LlmConfig(provider=provider, config={})
        assert config.provider == provider
        assert config.config == {}

    def test_default_provider(self):
        """Test that the default provider is 'openai'."""
        config = LlmConfig(config={})
        assert config.provider == "openai"
        assert config.config == {}

    def test_default_config(self):
        """Test that the default config is an empty dict."""
        config = LlmConfig(provider="openai")
        assert config.config == {}

    def test_with_custom_config(self):
        """Test configuration with custom config dictionary."""
        custom_config = {
            "model": "gpt-4",
            "temperature": 0.7,
            "max_tokens": 1000,
        }
        config = LlmConfig(provider="openai", config=custom_config)
        assert config.provider == "openai"
        assert config.config == custom_config

    def test_nested_config_values(self):
        """Test configuration with nested config values."""
        custom_config = {
            "model": "gpt-4",
            "parameters": {
                "temperature": 0.7,
                "top_p": 0.9,
            },
        }
        config = LlmConfig(provider="openai", config=custom_config)
        assert config.config == custom_config


class TestLlmConfigInvalid:
    """Test invalid LlmConfig configurations."""

    def test_invalid_provider(self):
        """Test that an invalid provider raises ValueError."""
        with pytest.raises(ValidationError) as exc_info:
            LlmConfig(provider="invalid_provider", config={})
        assert "Unsupported LLM provider: invalid_provider" in str(exc_info.value)

    def test_empty_provider(self):
        """Test that an empty provider string is handled."""
        with pytest.raises(ValidationError) as exc_info:
            LlmConfig(provider="", config={})
        # Empty string should fail validation as unsupported provider
        assert "Unsupported LLM provider" in str(exc_info.value)

    def test_none_provider_uses_default(self):
        """Test that None provider uses default."""
        # When provider is not provided, it should use default
        config = LlmConfig(config={})
        assert config.provider == "openai"

    def test_case_sensitive_provider(self):
        """Test that provider names are case-sensitive."""
        with pytest.raises(ValidationError) as exc_info:
            LlmConfig(provider="OpenAI", config={})
        assert "Unsupported LLM provider: OpenAI" in str(exc_info.value)

    def test_similar_provider_name(self):
        """Test that similar but incorrect provider names fail."""
        with pytest.raises(ValidationError) as exc_info:
            LlmConfig(provider="open_ai", config={})
        assert "Unsupported LLM provider: open_ai" in str(exc_info.value)


class TestLlmConfigEdgeCases:
    """Test edge cases for LlmConfig."""

    def test_config_with_none_value(self):
        """Test configuration with None values in config dict."""
        custom_config = {
            "model": None,
            "temperature": None,
        }
        config = LlmConfig(provider="openai", config=custom_config)
        assert config.config == custom_config

    def test_config_with_empty_strings(self):
        """Test configuration with empty string values."""
        custom_config = {
            "model": "",
            "api_key": "",
        }
        config = LlmConfig(provider="openai", config=custom_config)
        assert config.config == custom_config

    def test_config_with_special_characters(self):
        """Test configuration with special characters."""
        custom_config = {
            "model": "gpt-4-turbo-preview",
            "api_key": "sk-proj-abc123_XYZ-789",
        }
        config = LlmConfig(provider="openai", config=custom_config)
        assert config.config == custom_config

    def test_config_with_numeric_values(self):
        """Test configuration with various numeric types."""
        custom_config = {
            "temperature": 0.7,
            "max_tokens": 1000,
            "top_p": 1,
            "frequency_penalty": 0.0,
        }
        config = LlmConfig(provider="openai", config=custom_config)
        assert config.config == custom_config

    def test_config_with_boolean_values(self):
        """Test configuration with boolean values."""
        custom_config = {
            "stream": True,
            "logprobs": False,
        }
        config = LlmConfig(provider="openai", config=custom_config)
        assert config.config == custom_config

    def test_config_with_list_values(self):
        """Test configuration with list values."""
        custom_config = {
            "stop_sequences": ["\\n", "END"],
            "logit_bias": [1, 2, 3],
        }
        config = LlmConfig(provider="openai", config=custom_config)
        assert config.config == custom_config

    def test_very_large_config_dict(self):
        """Test configuration with a large config dictionary."""
        large_config = {f"param_{i}": f"value_{i}" for i in range(100)}
        config = LlmConfig(provider="openai", config=large_config)
        assert config.config == large_config
        assert len(config.config) == 100


class TestLlmConfigSerialization:
    """Test LlmConfig serialization and deserialization."""

    def test_model_dump(self):
        """Test that model_dump returns correct dictionary."""
        config = LlmConfig(
            provider="anthropic",
            config={"model": "claude-3-opus-20240229", "max_tokens": 4096},
        )
        dumped = config.model_dump()
        assert dumped["provider"] == "anthropic"
        assert dumped["config"]["model"] == "claude-3-opus-20240229"
        assert dumped["config"]["max_tokens"] == 4096

    def test_model_dump_json(self):
        """Test that model_dump_json returns valid JSON string."""
        config = LlmConfig(provider="openai", config={"model": "gpt-4"})
        json_str = config.model_dump_json()
        assert isinstance(json_str, str)
        assert "openai" in json_str
        assert "gpt-4" in json_str

    def test_round_trip_serialization(self):
        """Test that config can be serialized and deserialized."""
        original_config = LlmConfig(
            provider="groq",
            config={"model": "mixtral-8x7b-32768", "temperature": 0.5},
        )
        # Dump to dict and recreate
        config_dict = original_config.model_dump()
        recreated_config = LlmConfig(**config_dict)
        assert recreated_config.provider == original_config.provider
        assert recreated_config.config == original_config.config

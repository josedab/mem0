"""
Comprehensive test suite for GraphStoreConfig class.

Tests cover:
- Valid configuration creation with all supported providers
- Invalid provider handling
- Provider-specific configuration validation
- LLM configuration integration
- Custom prompt handling
- Threshold validation
- Edge cases and error handling
"""

import pytest
from pydantic import ValidationError

from mem0.graphs.configs import GraphStoreConfig, Neo4jConfig, MemgraphConfig, NeptuneConfig, KuzuConfig
from mem0.llms.configs import LlmConfig


class TestGraphStoreConfigValid:
    """Test valid GraphStoreConfig configurations."""

    def test_default_provider(self):
        """Test that the default provider is 'neo4j'."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
        }
        config = GraphStoreConfig(config=config_dict)
        assert config.provider == "neo4j"

    def test_neo4j_provider(self):
        """Test Neo4j provider configuration."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
        }
        config = GraphStoreConfig(provider="neo4j", config=config_dict)
        assert config.provider == "neo4j"
        assert config.config.url == "bolt://localhost:7687"
        assert config.config.username == "neo4j"
        assert config.config.password == "password"

    def test_memgraph_provider(self):
        """Test Memgraph provider configuration."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "memgraph",
            "password": "password",
        }
        config = GraphStoreConfig(provider="memgraph", config=config_dict)
        assert config.provider == "memgraph"
        assert config.config.url == "bolt://localhost:7687"

    def test_neptune_provider_db(self):
        """Test Neptune DB provider configuration."""
        config_dict = {
            "endpoint": "neptune-db://my-cluster.cluster-abc.us-east-1.neptune.amazonaws.com",
        }
        config = GraphStoreConfig(provider="neptune", config=config_dict)
        assert config.provider == "neptune"
        assert "neptune-db://" in config.config.endpoint

    def test_neptune_provider_analytics(self):
        """Test Neptune Analytics provider configuration."""
        config_dict = {
            "endpoint": "neptune-graph://g-12345678",
        }
        config = GraphStoreConfig(provider="neptune", config=config_dict)
        assert config.provider == "neptune"
        # The graph_identifier is added dynamically during validation but not exposed as a field
        assert "neptune-graph://" in config.config.endpoint

    def test_kuzu_provider(self):
        """Test Kuzu provider configuration."""
        config_dict = {
            "db": "/tmp/kuzu_db",
        }
        config = GraphStoreConfig(provider="kuzu", config=config_dict)
        assert config.provider == "kuzu"
        assert config.config.db == "/tmp/kuzu_db"

    def test_kuzu_with_default_memory_db(self):
        """Test Kuzu with default in-memory database."""
        config = GraphStoreConfig(provider="kuzu", config={})
        assert config.provider == "kuzu"
        assert config.config.db == ":memory:"

    def test_with_llm_config(self):
        """Test GraphStoreConfig with LLM configuration."""
        graph_config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
        }
        llm_config = LlmConfig(provider="openai", config={"model": "gpt-4"})
        config = GraphStoreConfig(provider="neo4j", config=graph_config_dict, llm=llm_config)
        assert config.llm is not None
        assert config.llm.provider == "openai"

    def test_with_custom_prompt(self):
        """Test GraphStoreConfig with custom prompt."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
        }
        custom_prompt = "Extract entities from the following text: {text}"
        config = GraphStoreConfig(provider="neo4j", config=config_dict, custom_prompt=custom_prompt)
        assert config.custom_prompt == custom_prompt

    def test_with_custom_threshold(self):
        """Test GraphStoreConfig with custom threshold."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
        }
        config = GraphStoreConfig(provider="neo4j", config=config_dict, threshold=0.85)
        assert config.threshold == 0.85

    def test_default_threshold(self):
        """Test that default threshold is 0.7."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
        }
        config = GraphStoreConfig(provider="neo4j", config=config_dict)
        assert config.threshold == 0.7


class TestGraphStoreConfigInvalid:
    """Test invalid GraphStoreConfig configurations."""

    def test_invalid_provider(self):
        """Test that an invalid provider raises ValueError."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
        }
        with pytest.raises(ValidationError) as exc_info:
            GraphStoreConfig(provider="invalid_provider", config=config_dict)
        assert "Unsupported graph store provider: invalid_provider" in str(exc_info.value)

    def test_neo4j_missing_url(self):
        """Test that Neo4j config fails without URL."""
        config_dict = {
            "username": "neo4j",
            "password": "password",
        }
        with pytest.raises(ValidationError) as exc_info:
            GraphStoreConfig(provider="neo4j", config=config_dict)
        assert "url" in str(exc_info.value).lower()

    def test_neo4j_missing_username(self):
        """Test that Neo4j config fails without username."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "password": "password",
        }
        with pytest.raises(ValidationError) as exc_info:
            GraphStoreConfig(provider="neo4j", config=config_dict)
        assert "username" in str(exc_info.value).lower()

    def test_neo4j_missing_password(self):
        """Test that Neo4j config fails without password."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
        }
        with pytest.raises(ValidationError) as exc_info:
            GraphStoreConfig(provider="neo4j", config=config_dict)
        assert "password" in str(exc_info.value).lower()

    def test_memgraph_missing_required_fields(self):
        """Test that Memgraph config fails without required fields."""
        config_dict = {
            "url": "bolt://localhost:7687",
        }
        with pytest.raises(ValidationError) as exc_info:
            GraphStoreConfig(provider="memgraph", config=config_dict)
        assert "username" in str(exc_info.value).lower() or "password" in str(exc_info.value).lower()

    def test_neptune_missing_endpoint(self):
        """Test that Neptune config fails without endpoint."""
        with pytest.raises(ValidationError) as exc_info:
            GraphStoreConfig(provider="neptune", config={})
        assert "endpoint" in str(exc_info.value).lower()

    def test_neptune_invalid_endpoint_format(self):
        """Test that Neptune config fails with invalid endpoint format."""
        config_dict = {
            "endpoint": "https://invalid-endpoint.com",
        }
        with pytest.raises(ValidationError) as exc_info:
            GraphStoreConfig(provider="neptune", config=config_dict)
        assert "neptune-db://" in str(exc_info.value) or "neptune-graph://" in str(exc_info.value)

    def test_neptune_invalid_graph_identifier(self):
        """Test that Neptune config fails with invalid graph identifier."""
        config_dict = {
            "endpoint": "neptune-graph://invalid-id",
        }
        with pytest.raises(ValidationError) as exc_info:
            GraphStoreConfig(provider="neptune", config=config_dict)
        # Check that the error is related to the endpoint format
        assert "neptune" in str(exc_info.value).lower() or "endpoint" in str(exc_info.value).lower()

    def test_threshold_below_minimum(self):
        """Test that threshold below 0.0 fails."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
        }
        with pytest.raises(ValidationError):
            GraphStoreConfig(provider="neo4j", config=config_dict, threshold=-0.1)

    def test_threshold_above_maximum(self):
        """Test that threshold above 1.0 fails."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
        }
        with pytest.raises(ValidationError):
            GraphStoreConfig(provider="neo4j", config=config_dict, threshold=1.1)


class TestGraphStoreConfigNeo4jSpecific:
    """Test Neo4j-specific configuration options."""

    def test_neo4j_with_database(self):
        """Test Neo4j config with database parameter."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
            "database": "my_database",
        }
        config = GraphStoreConfig(provider="neo4j", config=config_dict)
        assert config.config.database == "my_database"

    def test_neo4j_with_base_label(self):
        """Test Neo4j config with base_label parameter."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
            "base_label": True,
        }
        config = GraphStoreConfig(provider="neo4j", config=config_dict)
        assert config.config.base_label is True


class TestGraphStoreConfigNeptuneSpecific:
    """Test Neptune-specific configuration options."""

    def test_neptune_with_app_id(self):
        """Test Neptune config with custom app_id."""
        config_dict = {
            "endpoint": "neptune-db://my-cluster.cluster-abc.us-east-1.neptune.amazonaws.com",
            "app_id": "MyApp",
        }
        config = GraphStoreConfig(provider="neptune", config=config_dict)
        assert config.config.app_id == "MyApp"

    def test_neptune_default_app_id(self):
        """Test Neptune config with default app_id."""
        config_dict = {
            "endpoint": "neptune-db://my-cluster.cluster-abc.us-east-1.neptune.amazonaws.com",
        }
        config = GraphStoreConfig(provider="neptune", config=config_dict)
        assert config.config.app_id == "Mem0"

    def test_neptune_with_base_label(self):
        """Test Neptune config with base_label parameter."""
        config_dict = {
            "endpoint": "neptune-db://my-cluster.cluster-abc.us-east-1.neptune.amazonaws.com",
            "base_label": True,
        }
        config = GraphStoreConfig(provider="neptune", config=config_dict)
        assert config.config.base_label is True

    def test_neptune_with_collection_name(self):
        """Test Neptune config with collection_name for vector storage."""
        config_dict = {
            "endpoint": "neptune-db://my-cluster.cluster-abc.us-east-1.neptune.amazonaws.com",
            "collection_name": "my_vectors",
        }
        config = GraphStoreConfig(provider="neptune", config=config_dict)
        assert config.config.collection_name == "my_vectors"


class TestGraphStoreConfigEdgeCases:
    """Test edge cases for GraphStoreConfig."""

    def test_threshold_boundary_values(self):
        """Test threshold with boundary values."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
        }
        # Test minimum
        config_min = GraphStoreConfig(provider="neo4j", config=config_dict, threshold=0.0)
        assert config_min.threshold == 0.0

        # Test maximum
        config_max = GraphStoreConfig(provider="neo4j", config=config_dict, threshold=1.0)
        assert config_max.threshold == 1.0

    def test_empty_custom_prompt(self):
        """Test with empty custom prompt."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
        }
        config = GraphStoreConfig(provider="neo4j", config=config_dict, custom_prompt="")
        assert config.custom_prompt == ""

    def test_none_llm_config(self):
        """Test with None LLM config."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
        }
        config = GraphStoreConfig(provider="neo4j", config=config_dict, llm=None)
        assert config.llm is None


class TestGraphStoreConfigSerialization:
    """Test GraphStoreConfig serialization and deserialization."""

    def test_model_dump(self):
        """Test that model_dump returns correct dictionary."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
        }
        config = GraphStoreConfig(provider="neo4j", config=config_dict, threshold=0.85)
        dumped = config.model_dump()
        assert dumped["provider"] == "neo4j"
        assert dumped["threshold"] == 0.85

    def test_model_dump_json(self):
        """Test that model_dump_json returns valid JSON string."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
        }
        config = GraphStoreConfig(provider="neo4j", config=config_dict)
        json_str = config.model_dump_json()
        assert isinstance(json_str, str)
        assert "neo4j" in json_str

    def test_round_trip_serialization(self):
        """Test that config can be serialized and deserialized."""
        config_dict = {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "password",
            "database": "test_db",
        }
        llm_config = LlmConfig(provider="openai", config={"model": "gpt-4"})
        original_config = GraphStoreConfig(
            provider="neo4j",
            config=config_dict,
            llm=llm_config,
            threshold=0.85,
        )

        # Dump to dict and recreate
        dumped = original_config.model_dump()
        recreated_config = GraphStoreConfig(**dumped)

        assert recreated_config.provider == original_config.provider
        assert recreated_config.threshold == original_config.threshold
        assert recreated_config.config.url == original_config.config.url

import pytest

from mcp_server_qdrant.embeddings.types import EmbeddingProviderType
from mcp_server_qdrant.settings import EmbeddingProviderSettings


class TestVoyageEmbeddingProviderSettings:
    """Tests for Voyage AI embedding provider settings."""

    def test_voyage_provider_without_api_key_fails(self, monkeypatch):
        """Test that Voyage provider requires VOYAGE_API_KEY."""
        # Clear all environment variables that might interfere
        monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
        monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
        monkeypatch.delenv("EMBEDDING_MODEL", raising=False)

        monkeypatch.setenv("EMBEDDING_PROVIDER", "voyage")
        monkeypatch.setenv("EMBEDDING_MODEL", "voyage-code-3")

        with pytest.raises(ValueError, match="VOYAGE_API_KEY is required"):
            EmbeddingProviderSettings()

    def test_voyage_provider_with_api_key_succeeds(self, monkeypatch):
        """Test that Voyage provider works with VOYAGE_API_KEY set."""
        # Clear all environment variables that might interfere
        monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
        monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
        monkeypatch.delenv("EMBEDDING_MODEL", raising=False)

        monkeypatch.setenv("EMBEDDING_PROVIDER", "voyage")
        monkeypatch.setenv("EMBEDDING_MODEL", "voyage-code-3")
        monkeypatch.setenv("VOYAGE_API_KEY", "pa-test-api-key")

        settings = EmbeddingProviderSettings()
        assert settings.provider_type == EmbeddingProviderType.VOYAGE
        assert settings.model_name == "voyage-code-3"
        assert settings.voyage_api_key == "pa-test-api-key"

    def test_voyage_provider_with_voyage_3(self, monkeypatch):
        """Test Voyage provider with voyage-3 model."""
        # Clear all environment variables that might interfere
        monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
        monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
        monkeypatch.delenv("EMBEDDING_MODEL", raising=False)

        monkeypatch.setenv("EMBEDDING_PROVIDER", "voyage")
        monkeypatch.setenv("EMBEDDING_MODEL", "voyage-3")
        monkeypatch.setenv("VOYAGE_API_KEY", "pa-test-key")

        settings = EmbeddingProviderSettings()
        assert settings.provider_type == EmbeddingProviderType.VOYAGE
        assert settings.model_name == "voyage-3"

    def test_fastembed_does_not_require_voyage_api_key(self, monkeypatch):
        """Test that FastEmbed provider doesn't require VOYAGE_API_KEY."""
        # Clear all environment variables that might interfere
        monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
        monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
        monkeypatch.delenv("EMBEDDING_MODEL", raising=False)

        monkeypatch.setenv("EMBEDDING_PROVIDER", "fastembed")
        monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

        # Should not raise an error
        settings = EmbeddingProviderSettings()
        assert settings.provider_type == EmbeddingProviderType.FASTEMBED
        assert settings.voyage_api_key is None

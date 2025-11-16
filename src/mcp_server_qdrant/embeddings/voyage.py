import asyncio
from typing import Optional

try:
    import voyageai
except ImportError:
    raise ImportError(
        "The 'voyageai' package is required for VoyageEmbedProvider. "
        "Install it with: pip install voyageai"
    )

from mcp_server_qdrant.embeddings.base import EmbeddingProvider


class VoyageEmbedProvider(EmbeddingProvider):
    """
    Voyage AI implementation of the embedding provider.
    :param model_name: The name of the Voyage AI model to use (e.g., 'voyage-code-3', 'voyage-3').
    :param api_key: The Voyage AI API key.
    """

    # Model dimension mapping
    MODEL_DIMENSIONS = {
        "voyage-3": 1024,
        "voyage-3-lite": 512,
        "voyage-code-3": 1024,
        "voyage-finance-2": 1024,
        "voyage-law-2": 1024,
        "voyage-multilingual-2": 1024,
        "voyage-2": 1024,
        "voyage-large-2": 1536,
        "voyage-code-2": 1536,
        "voyage-large-2-instruct": 1024,
    }

    def __init__(self, model_name: str, api_key: str):
        self.model_name = model_name
        self.client = voyageai.Client(api_key=api_key)
        self._vector_size: Optional[int] = None

    async def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Embed a list of documents into vectors."""
        # Run in a thread pool since Voyage AI client is synchronous
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: self.client.embed(
                documents, model=self.model_name, input_type="document"
            ),
        )
        return result.embeddings

    async def embed_query(self, query: str) -> list[float]:
        """Embed a query into a vector."""
        # Run in a thread pool since Voyage AI client is synchronous
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: self.client.embed(
                [query], model=self.model_name, input_type="query"
            ),
        )
        return result.embeddings[0]

    def get_vector_name(self) -> str:
        """
        Return the name of the vector for the Qdrant collection.
        """
        model_name = self.model_name.replace("-", "_").lower()
        return f"voyage-{model_name}"

    def get_vector_size(self) -> int:
        """Get the size of the vector for the Qdrant collection."""
        if self._vector_size is not None:
            return self._vector_size

        # Try to get dimension from known models
        if self.model_name in self.MODEL_DIMENSIONS:
            self._vector_size = self.MODEL_DIMENSIONS[self.model_name]
            return self._vector_size

        # If model is unknown, make a test embedding to get the dimension
        try:
            test_result = self.client.embed(
                ["test"], model=self.model_name, input_type="query"
            )
            self._vector_size = len(test_result.embeddings[0])
            return self._vector_size
        except Exception as e:
            raise ValueError(
                f"Unable to determine vector size for model '{self.model_name}'. "
                f"Error: {e}"
            )

from functools import lru_cache

from langchain_core.embeddings import Embeddings

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from ..config import settings


class FastEmbedWrapper(Embeddings):
    def __init__(
        self,
        model_name: str
    ):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts)]

    def embed_query(
        self,
        text: str
    ) -> list[float]:
        return next(iter(self.model.embed([text]))).tolist()


@lru_cache
def get_embeddings() -> Embeddings:
    if settings.embedding_backend == "gemini":
        return GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            google_api_key=settings.google_api_key,
        )
    return FastEmbedWrapper(settings.fastembed_model)
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_api_key: str = ""
    groq_api_key: str = ""
    langsmith_api_key: str = ""
    pinecone_api_key: str = ""
    
    embedding_backend: str = "fastembed"
    gemini_embedding_model: str = "models/gemini-embedding-001"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    chroma_dir: str = "data/chroma"
    pinecone_index: str = "docintel"

    router_model: str = "llama-3.1-8b-instant"
    answer_model: str = "gemini-2.5-flash"
    relevance_threshold: float = 0.5
    vector_backend: str = "chroma"

settings = Settings()
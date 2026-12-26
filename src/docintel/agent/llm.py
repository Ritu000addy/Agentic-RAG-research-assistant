from statistics import mode
from operator import mod
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_groq import ChatGroq

from ..config import settings

from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache

set_llm_cache(InMemoryCache())

def router_llm():
    return ChatGroq(
        model=settings.router_model,
        api_key=settings.groq_api_key,
        temperature=0
    )

def answer_llm():
    return ChatGoogleGenerativeAI(
        model=settings.answer_model,
        google_api_key=settings.google_api_key,
    )

def judge_llm():
    return ChatGroq(
        model="openai/gpt-oss-120b", 
        api_key=settings.groq_api_key, 
        temperature=0
    )

def answer_llm_with_fallback():
    primary = answer_llm()
    backup = ChatGroq(model="openai/gpt/oss/120b", api_key=settings.groq_api_key, temperature=0.2)
    return primary.with_fallbacks([backup])
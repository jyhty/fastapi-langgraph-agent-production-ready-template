"""Long-term memory service using mem0 and pgvector with optional cache layer."""

import asyncio
import time

from mem0 import AsyncMemory
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from app.core.cache import (
    cache_key,
    cache_service,
)
from app.core.config import settings
from app.core.logging import logger


# Qwen summarization prompt for student profile generation
_STUDENT_PROFILE_PROMPT = """你是一个学生画像生成器。请根据以下学生的学习记录，用中文总结一段学生画像。

总结要求：
- 控制在 200 字以内
- 包含：学生称呼、学习阶段、已掌握的知识点、薄弱环节、编程语言偏好、学习风格
- 只陈述事实，不编造
- 用"学生"作为主语

学习记录：
{memories}

学生画像："""


class MemoryService:
    """Service for managing long-term memory using mem0 and pgvector."""

    def __init__(self):
        """Initialize the memory service."""
        self._memory: AsyncMemory = None

    async def _get_memory(self) -> AsyncMemory:
        if self._memory is None:
            try:
                self._memory = AsyncMemory.from_config(
                    config_dict={
                        "vector_store": {
                            "provider": "pgvector",
                            "config": {
                                "collection_name": settings.LONG_TERM_MEMORY_COLLECTION_NAME,
                                "dbname": settings.POSTGRES_DB,
                                "user": settings.POSTGRES_USER,
                                "password": settings.POSTGRES_PASSWORD,
                                "host": settings.POSTGRES_HOST,
                                "port": settings.POSTGRES_PORT,
                            },
                        },
                        "llm": {
                            "provider": "vllm",
                            "config": {
                                "model": "/home/xingjian_yuan/langgraph/Qwen2.5-Coder-7B-Instruct-AWQ",
                                "vllm_base_url": "http://localhost:8002/v1",
                                "api_key": "not-needed",
                                "temperature": 0.1,
                                "max_tokens": 2000,
                            },
                        },
                        "embedder": {
                            "provider": "huggingface",
                            "config": {
                                "model": "BAAI/bge-small-zh-v1.5",
                            },
                        },
                    }
                )
            except Exception as e:
                logger.warning("memory_service_init_skipped", error=str(e))
                self._memory = None
        return self._memory

    async def initialize(self) -> None:
        """Pre-warm the mem0 AsyncMemory instance and its pgvector connection pool.

        Call once at startup so the first search() or add() doesn't pay the
        ~130ms from_config + pgvector.list_cols() cold-init cost.
        """
        await self._get_memory()
        logger.info("memory_service_initialized")

    async def search(self, user_id: str, query: str) -> str:
        """Search relevant memories for a user or return empty string when unavailable."""
        try:
            key = cache_key("memory", str(user_id), query)
            cached = await cache_service.get(key)
            if cached is not None:
                logger.debug("memory_search_cache_hit", user_id=user_id)
                return cached

            memory = await self._get_memory()
            if memory is None:
                return ""

            results = await memory.search(query=query, filters={"user_id": str(user_id)})
            result = "\n".join([f"* {r['memory']}" for r in results["results"]])

            # Cache successful results
            if result:
                await cache_service.set(key, result)

            return result
        except Exception as e:
            logger.error("failed_to_get_relevant_memory", error=str(e), user_id=user_id, query=query)
            return ""

    async def add(self, user_id: str, messages: list[dict], metadata: dict = None) -> None:
        """Add messages to long-term memory for a user."""
        try:
            memory = await self._get_memory()
            await memory.add(messages, user_id=str(user_id), metadata=metadata)
            logger.info("long_term_memory_updated_successfully", user_id=user_id)
        except Exception as e:
            logger.exception("failed_to_update_long_term_memory", user_id=user_id, error=str(e))

    # ==================================================================
    # Student Profile — 学生核心画像，定期由 Qwen 总结生成
    # ==================================================================

    async def get_profile(self, user_id: str) -> str:
        """Return cached student profile or empty string, triggering background regeneration if needed."""
        try:
            cached = await cache_service.get(cache_key("profile", user_id))
            if cached:
                return cached
            await self._maybe_regenerate(user_id)
        except Exception as e:
            logger.error("get_profile_failed", error=str(e), user_id=user_id)
        return ""

    async def _maybe_regenerate(self, user_id: str) -> None:
        """Decide whether to regenerate profile: first time / ≥5 new memories / >1 hour stale."""
        try:
            last_ts = await cache_service.get(cache_key("profile_ts", user_id))
            last_cnt = await cache_service.get(cache_key("profile_cnt", user_id))
            last_time = float(last_ts) if last_ts else 0
            last_count = int(last_cnt) if last_cnt else 0

            current_count = await self._count_memories(user_id)
            if current_count == 0:
                return

            need = False
            if last_time == 0:
                need = True
            elif current_count - last_count >= 5:
                need = True
            elif time.time() - last_time > 3600:
                need = True

            if need:
                logger.info("profile_regenerate_triggered", user_id=user_id, memory_count=current_count)
                asyncio.create_task(self._regenerate_profile(user_id, current_count))
            else:
                logger.debug("profile_regenerate_skipped", user_id=user_id, last_count=last_count, current_count=current_count)
        except Exception as e:
            logger.error("maybe_regenerate_failed", error=str(e), user_id=user_id)

    async def _count_memories(self, user_id: str) -> int:
        """Count stored memories for a user via direct pgvector query."""
        try:
            import psycopg2
            conn = psycopg2.connect(
                host=settings.POSTGRES_HOST, port=settings.POSTGRES_PORT,
                user=settings.POSTGRES_USER, password=settings.POSTGRES_PASSWORD,
                dbname=settings.POSTGRES_DB,
            )
            cur = conn.cursor()
            cur.execute(
                "SELECT COUNT(*) FROM longterm_memory WHERE payload->>'user_id' = %s",
                (str(user_id),),
            )
            count = cur.fetchone()[0]
            cur.close()
            conn.close()
            return count
        except Exception as e:
            logger.error("count_memories_failed", error=str(e), user_id=user_id)
            return 0

    async def _regenerate_profile(self, user_id: str, memory_count: int) -> None:
        """Background task: fetch all memories -> Qwen summarize -> cache result."""
        try:
            texts = await self._get_all_memories_texts(user_id)
            if not texts:
                logger.warning("profile_regenerate_no_memories", user_id=user_id)
                return

            summary = await self._call_qwen_summarize(texts)
            if not summary:
                return

            await cache_service.set(cache_key("profile", user_id), summary)
            await cache_service.set(cache_key("profile_ts", user_id), str(time.time()))
            await cache_service.set(cache_key("profile_cnt", user_id), str(memory_count))
            logger.info("profile_regenerate_done", user_id=user_id, memory_count=memory_count, profile_len=len(summary))
        except Exception as e:
            logger.exception("profile_regenerate_failed", error=str(e), user_id=user_id)

    async def _get_all_memories_texts(self, user_id: str) -> list[str]:
        """Fetch all memory texts for a user from pgvector."""
        try:
            import psycopg2
            conn = psycopg2.connect(
                host=settings.POSTGRES_HOST, port=settings.POSTGRES_PORT,
                user=settings.POSTGRES_USER, password=settings.POSTGRES_PASSWORD,
                dbname=settings.POSTGRES_DB,
            )
            cur = conn.cursor()
            cur.execute(
                "SELECT payload->>'data' FROM longterm_memory WHERE payload->>'user_id' = %s ORDER BY payload->>'created_at'",
                (str(user_id),),
            )
            texts = [row[0] for row in cur.fetchall()]
            cur.close()
            conn.close()
            return texts
        except Exception as e:
            logger.error("get_all_memories_texts_failed", error=str(e), user_id=user_id)
            return []

    async def _call_qwen_summarize(self, texts: list[str]) -> str:
        """Call local Qwen vLLM to summarize memories into a student profile."""
        try:
            memories_str = "\n".join(f"- {t}" for t in texts)
            qwen = ChatOpenAI(
                model="/home/xingjian_yuan/langgraph/Qwen2.5-Coder-7B-Instruct-AWQ",
                base_url=settings.LOCAL_LLM_BASE_URL,
                api_key=settings.LOCAL_LLM_API_KEY,
                temperature=0.2,
                max_tokens=400,
            )
            response = await qwen.ainvoke([
                HumanMessage(content=_STUDENT_PROFILE_PROMPT.format(memories=memories_str))
            ])
            return response.content.strip()
        except Exception as e:
            logger.error("qwen_summarize_failed", error=str(e))
            return ""


memory_service = MemoryService()

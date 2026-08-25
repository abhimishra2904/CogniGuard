from contextlib import asynccontextmanager
import redis.asyncio as redis
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from app.config import settings
from app.database import engine
from app.routers.documents import router as documents_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Verify Database Connection
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))

    # Verify Redis Connection
    r = redis.from_url(settings.REDIS_URL)
    await r.ping()
    await r.aclose()

    yield

    await engine.dispose()


app = FastAPI(
    title="CogniGuard API",
    description="Enterprise RAG Knowledge Base with Hallucination Guardrails",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Include the Documents router here ---
app.include_router(documents_router)


@app.get("/health", tags=["System"])
async def health_check():
    db_status = "healthy"
    redis_status = "healthy"

    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception as e:
        db_status = f"unhealthy: {str(e)}"

    try:
        r = redis.from_url(settings.REDIS_URL)
        await r.ping()
        await r.aclose()
    except Exception as e:
        redis_status = f"unhealthy: {str(e)}"

    return {
        "status": "healthy" if db_status == "healthy" and redis_status == "healthy" else "degraded",
        "postgres_pgvector": db_status,
        "redis": redis_status,
        "environment": settings.ENVIRONMENT,
    }
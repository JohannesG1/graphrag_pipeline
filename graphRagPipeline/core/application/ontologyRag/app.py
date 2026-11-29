from contextlib import asynccontextmanager

from fastapi import FastAPI

from .api import ontologyRagRouter
from .runtime import clear_runtime, get_runtime


@asynccontextmanager
async def lifespan(app):
    get_runtime()
    try:
        yield
    finally:
        clear_runtime()


def create_app() -> FastAPI:
    app = FastAPI(title="Ontology document retrieval", lifespan=lifespan)
    app.include_router(ontologyRagRouter)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    return app

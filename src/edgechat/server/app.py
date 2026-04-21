from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from edgechat.observability.logging import get_logger, setup_logging
from edgechat.observability.metrics import start_metrics_server
from edgechat.observability.tracing import setup_tracing
from edgechat.server.routes import router

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def create_app() -> FastAPI:
    setup_logging()
    logger = get_logger("edgechat.server")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info("starting_edgechat_server")
        setup_tracing(service_name="edgechat-slm")
        start_metrics_server(port=9090)
        yield
        logger.info("stopping_edgechat_server")

    app = FastAPI(
        title="EdgeChat-SLM",
        description="1.5B decoder-only instruct model for production chat serving",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    return app


app = create_app()

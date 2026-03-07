from fastapi import FastAPI
from fastapi.responses import JSONResponse

from web.routes.robokassa import robokassa_router


def create_fastapi_app() -> FastAPI:
    app = FastAPI(title="LoveCall Bot", version="1.0.0")

    app.include_router(robokassa_router)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error"},
        )

    return app

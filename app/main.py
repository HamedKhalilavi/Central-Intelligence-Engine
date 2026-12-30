"""FastAPI application entry point for the Market Intelligence dashboard."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.routes.api import router
from app.schemas import Config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title='Market Intelligence Research MVP')
app.include_router(router)


@app.get('/')
def index():
    return FileResponse(PROJECT_ROOT / 'static' / 'index.html')

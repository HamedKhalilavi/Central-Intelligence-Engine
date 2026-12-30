"""HTTP endpoints for analysis and profile management."""

import json

from fastapi import APIRouter, HTTPException

from app.schemas import Config
from services.analysis import analyze_market
from storage.profiles import database

router = APIRouter()


@router.post('/api/analyze')
def analyze(config: Config):
    try:
        return analyze_market(config)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@router.get('/api/profiles')
def profiles():
    with database() as connection:
        return {name: json.loads(config) for name, config in connection.execute('SELECT name, config FROM profiles ORDER BY name')}


@router.put('/api/profiles/{name}')
def save_profile(name: str, config: Config):
    if not name.strip() or len(name) > 60:
        raise HTTPException(422, 'Invalid profile name')
    with database() as connection:
        connection.execute('INSERT OR REPLACE INTO profiles VALUES (?, ?)', (name, config.model_dump_json(exclude={'image', 'fundamental_text'})))
    return {'saved': name}

"""AWS Lambda entry point for the existing FastAPI application."""

from mangum import Mangum

from summarizer_api.main import app

handler = Mangum(app, lifespan="off")

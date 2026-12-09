"""HTTP API for property valuation.

Run: uvicorn house_price.api:app --host 0.0.0.0 --port 8000
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from . import config
from .predict import InvalidPropertyError, load_model_assets, model_metadata, predict_batch, predict_house_price
from .schemas import Property

log = logging.getLogger("house_price.api")
logging.basicConfig(level=logging.INFO, format='{"ts":"%(asctime)s","level":"%(levelname)s","msg":%(message)s}')


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model_assets()  # fail at startup, not on the first request
    yield


app = FastAPI(title="Property Valuation Engine", version="1.0.0", lifespan=lifespan)


class ValuationRequest(BaseModel):
    property: Property


class ValuationResponse(BaseModel):
    predicted_price_lakhs: float
    low_estimate_lakhs: float
    high_estimate_lakhs: float
    interval_coverage: float | None
    price_per_sqft: float
    formatted_price: str
    warnings: list[str]
    model_version: str


class BatchRequest(BaseModel):
    properties: list[Property] = Field(min_length=1, max_length=config.MAX_BATCH_ROWS)


class BatchItem(BaseModel):
    predicted_price_lakhs: float
    low_estimate_lakhs: float
    high_estimate_lakhs: float
    extrapolated: bool


class BatchResponse(BaseModel):
    results: list[BatchItem]
    model_version: str


@app.middleware("http")
async def access_log(request: Request, call_next):
    # Logs method, path, status and latency only: never property records.
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["x-request-id"] = rid
    log.info('"%s %s %d %.1fms rid=%s"', request.method, request.url.path, response.status_code, ms, rid)
    return response


def _version() -> str:
    return model_metadata().get("model_version", "unversioned")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/model")
def model_info():
    _, metrics, _ = load_model_assets()
    m = metrics or {}
    return {
        "model_version": _version(),
        "test_metrics": m.get("test_metrics"),
        "interval": m.get("interval"),
        "training_ranges": m.get("training_ranges"),
        "metadata": model_metadata(),
    }


@app.post("/v1/valuate", response_model=ValuationResponse)
def valuate(req: ValuationRequest):
    try:
        res = predict_house_price(req.property.model_dump())
    except InvalidPropertyError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return ValuationResponse(**res, model_version=_version())


@app.post("/v1/valuate/batch", response_model=BatchResponse)
def valuate_many(req: BatchRequest):
    df = pd.DataFrame([p.model_dump() for p in req.properties])
    try:
        out = predict_batch(df)
    except InvalidPropertyError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return BatchResponse(
        results=[
            BatchItem(predicted_price_lakhs=p, low_estimate_lakhs=lo, high_estimate_lakhs=hi, extrapolated=x)
            for p, lo, hi, x in zip(
                out["Predicted_Price_Lakhs"], out["Low_Estimate_Lakhs"], out["High_Estimate_Lakhs"], out["Extrapolated"], strict=True
            )
        ],
        model_version=_version(),
    )

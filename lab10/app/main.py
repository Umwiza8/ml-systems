import time
import numpy as np

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.model import FashionMNISTModel
from app.schemas import PredictionRequest, PredictionResponse

from app.monitoring import (
    log_prediction,
    record_image_for_drift,
    monitor_recent_drift,
)


CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = FashionMNISTModel()
    yield


app = FastAPI(
    title="FashionMNIST Inference API",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=400,
        content={
            "detail": (
                "Invalid input. Check image dimensions "
                "and ensure pixel values are between 0 and 1."
            )
        },
    )


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "FashionMNIST ONNX",
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest, http_request: Request):

    start_time = time.perf_counter()

    try:
        image = np.array(
            request.image,
            dtype=np.float32,
        )

        image = np.expand_dims(image, axis=0)

        model = http_request.app.state.model

        probabilities = model.predict(image)[0]

        predicted_class = int(np.argmax(probabilities))

        confidence = float(probabilities[predicted_class])

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # Log successful prediction
        log_prediction(
            image,
            predicted_class,
            confidence,
            latency_ms,
        )

        # Store image for drift monitoring
        record_image_for_drift(image)

        return PredictionResponse(
            predicted_class=predicted_class,
            class_name=CLASS_NAMES[predicted_class],
            confidence=confidence,
            probabilities=probabilities.tolist(),
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )


@app.get("/monitor/drift")
def check_drift():

    try:
        return monitor_recent_drift()

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )
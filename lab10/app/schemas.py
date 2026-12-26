from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    image: list[list[list[float]]] = Field(
        ...,
        description="A normalized 28x28 grayscale image",
    )

    @field_validator("image")
    @classmethod
    def validate_image(cls, image):
        if len(image) != 1:
            raise ValueError("Image must have exactly 1 channel")

        if len(image[0]) != 28:
            raise ValueError("Image must have exactly 28 rows")

        for row in image[0]:
            if len(row) != 28:
                raise ValueError("Each image row must contain 28 pixels")

        for row in image[0]:
            for pixel in row:
                if not 0.0 <= pixel <= 1.0:
                    raise ValueError("Pixel values must be between 0 and 1")

        return image


class PredictionResponse(BaseModel):
    predicted_class: int
    class_name: str
    confidence: float
    probabilities: list[float]
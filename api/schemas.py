
from typing import Literal

from pydantic import BaseModel, Field, constr


class PredictionRequest(BaseModel):
    """
    Format input untuk prediksi sentimen.
    Review wajib diisi dan tidak boleh hanya berisi spasi.
    """

    review: constr(
        strip_whitespace=True,
        min_length=1
    ) = Field(
        ...,
        description="Teks ulasan film yang akan diprediksi."
    )

class PredictionResponse(BaseModel):
    """
    Format hasil prediksi sentimen.
    """

    label: Literal["positive", "negative"] = Field(
        ...,
        description="Hasil klasifikasi sentimen."
    )

    probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probabilitas prediksi model dalam rentang 0 sampai 1."
    )

    model_version: str = Field(
        ...,
        min_length=1,
        description="Versi model yang digunakan untuk prediksi."
    )
from typing import Literal
from pydantic import BaseModel, Field, FiniteFloat


class TimeSeriesData(BaseModel):
    lags: list[FiniteFloat] = Field(min_length=1, max_length=28)
    horizon: Literal[7, 14, 21, 28] = 7
    target: Literal['Close', 'Volatility'] = 'Close'


class Forecast(BaseModel):
    horizon: int
    target: str
    prediction: list[float]

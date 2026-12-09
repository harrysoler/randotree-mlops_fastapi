from pydantic import BaseModel, ConfigDict, Annotated

from enum import Enum

class PlantSpecies(str, Enum):
    SETOSA = "setosa"
    VERSICOLOR = "versicolor"
    VIRGINICA = "virginica"
    
class PlantFeatures(PlantInputFeatures):
    species: PlantSpecies

class PlantInputFeatures(BaseModel):
    sepal_length: float = Field(ge=4.0, le=8.0, description="Longitud del sépalo en centímetros.")
    sepal_width: float = Field(ge=2.0, le=4.5, description="Ancho del sépalo en centímetros.")
    petal_length: float = Field(ge=1.0, le=7.0, description="Longitud del pétalo en centímetros.")
    petal_width: float = Field(ge=0.1, le=2.5, description="Ancho del pétalo en centímetros.")

    model_config = ConfigDict(frozen=True, strict=True, extra='forbid')

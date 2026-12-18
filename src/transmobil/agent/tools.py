from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError


# ---------------------------------------------------------------------------
# Schémas Pydantic stricts pour les arguments des 7 outils
# ---------------------------------------------------------------------------
class PredictTripArgs(BaseModel):
    mode: Literal["bus", "brt", "minibus"]
    hour: int = Field(..., ge=0, le=23)
    weekday: int = Field(0, ge=0, le=6)
    weather: str = Field("clear")
    traffic_index: float | None = Field(None, ge=0)
    is_peak: int | None = Field(None, ge=0, le=1)
    line_id: str | None = None
    stop_id: str | None = None


class CoverageSummaryArgs(BaseModel):
    limit: int = Field(500, ge=1, le=5000)


class ConditionalCoverageArgs(BaseModel):
    segment_cols: list[str] = Field(default_factory=lambda: ["mode"])


class ACIStateArgs(BaseModel):
    pass


class ModelInfoArgs(BaseModel):
    pass


class ContextInfoArgs(BaseModel):
    hour: int | None = Field(None, ge=0, le=23)


class SendFeedbackArgs(BaseModel):
    y_true: float = Field(..., ge=0)
    lower: float = Field(..., ge=0)
    upper: float = Field(..., ge=0)
    lo_raw: float | None = None
    hi_raw: float | None = None


# ---------------------------------------------------------------------------
# Correspondance outil -> fonction de contexte exposée par l'API
# ---------------------------------------------------------------------------
TOOL_MAPPING: dict[str, str] = {
    "predict_trip_duration": "predict",
    "get_coverage_summary": "coverage",
    "get_conditional_coverage": "conditional_coverage",
    "get_aci_state": "aci_state",
    "get_model_info": "model_info",
    "send_feedback": "feedback",
    "get_context_info": "context_info",
}

ARG_MODELS: dict[str, type[BaseModel]] = {
    "predict_trip_duration": PredictTripArgs,
    "get_coverage_summary": CoverageSummaryArgs,
    "get_conditional_coverage": ConditionalCoverageArgs,
    "get_aci_state": ACIStateArgs,
    "get_model_info": ModelInfoArgs,
    "send_feedback": SendFeedbackArgs,
    "get_context_info": ContextInfoArgs,
}


# ---------------------------------------------------------------------------
# Définitions JSON Schema (format function calling)
# ---------------------------------------------------------------------------
TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "predict_trip_duration",
            "description": "Prédit la durée d'un trajet et son intervalle de prédiction conforme à 90 %.",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["bus", "brt", "minibus"]},
                    "hour": {"type": "integer", "minimum": 0, "maximum": 23},
                    "weekday": {"type": "integer", "minimum": 0, "maximum": 6},
                    "weather": {"type": "string"},
                    "traffic_index": {"type": "number", "minimum": 0},
                    "is_peak": {"type": "integer", "enum": [0, 1]},
                    "line_id": {"type": "string"},
                    "stop_id": {"type": "string"},
                },
                "required": ["mode", "hour"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_coverage_summary",
            "description": "Retourne la couverture empirique, la largeur moyenne et le Winkler score sur les feedbacks récents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "minimum": 1, "maximum": 5000},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_conditional_coverage",
            "description": "Couverture conditionnelle par segment (mode, is_peak, weather_group).",
            "parameters": {
                "type": "object",
                "properties": {
                    "segment_cols": {
                        "type": "array",
                        "items": {"type": "string"},
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_aci_state",
            "description": "État courant de l'ACI (alpha_t, qhat, alpha_target, gamma).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_model_info",
            "description": "Version du modèle, features utilisées et alpha.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_feedback",
            "description": "Enregistre une observation réelle et met à jour l'ACI.",
            "parameters": {
                "type": "object",
                "properties": {
                    "y_true": {"type": "number", "minimum": 0},
                    "lower": {"type": "number", "minimum": 0},
                    "upper": {"type": "number", "minimum": 0},
                    "lo_raw": {"type": "number"},
                    "hi_raw": {"type": "number"},
                },
                "required": ["y_true", "lower", "upper"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_context_info",
            "description": "Trafic moyen et météo dominante pour une heure donnée.",
            "parameters": {
                "type": "object",
                "properties": {
                    "hour": {"type": "integer", "minimum": 0, "maximum": 23},
                },
                "required": [],
            },
        },
    },
]

TOOLS_BY_NAME: dict[str, dict[str, Any]] = {
    t["function"]["name"]: t for t in TOOL_DEFINITIONS
}


def validate_tool_args(tool_name: str, raw_args: dict[str, Any] | None) -> tuple[dict[str, Any] | None, str | None]:
    """
    Valide et nettoie les arguments d'un outil via Pydantic.
    Retourne (args_valides, message_erreur).
    """
    if tool_name not in ARG_MODELS:
        return None, f"Outil inconnu : {tool_name}"

    model = ARG_MODELS[tool_name]
    try:
        parsed = model(**(raw_args or {}))
        return parsed.model_dump(exclude_none=True), None
    except ValidationError as e:
        return None, f"Arguments invalides pour {tool_name} : {e.errors()}"
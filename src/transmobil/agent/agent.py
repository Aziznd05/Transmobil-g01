from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from transmobil.agent.tools import TOOL_MAPPING, validate_tool_args

LOG_PATH = Path("logs/agent.jsonl")
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

VALID_MODES = {"bus", "brt", "minibus"}
PEAK_HOURS = {7, 8, 9, 16, 17, 18, 19}


def _log(entry: dict[str, Any]) -> None:
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


def _call_tool(
    name: str,
    args: dict[str, Any] | None,
    context: dict[str, Callable[..., Any]],
) -> Any:
    t0 = time.perf_counter()

    fn_name = TOOL_MAPPING.get(name)
    if fn_name is None or fn_name not in context:
        res = {"error": f"Outil indisponible : {name}"}
        _log(
            {
                "type": "tool_call",
                "tool": name,
                "args": args or {},
                "status": "unavailable",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "result": res,
            }
        )
        return res

    clean_args, err = validate_tool_args(name, args or {})
    if err is not None or clean_args is None:
        res = {"error": err or "Arguments invalides"}
        _log(
            {
                "type": "tool_call",
                "tool": name,
                "args": args or {},
                "status": "validation_error",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "result": res,
            }
        )
        return res

    try:
        res = context[fn_name](**clean_args)
        status = "ok"
    except Exception as e:
        res = {"error": str(e)}
        status = "error"

    latency = round((time.perf_counter() - t0) * 1000, 2)
    _log(
        {
            "type": "tool_call",
            "tool": name,
            "args": clean_args,
            "status": status,
            "latency_ms": latency,
            "result": res,
        }
    )
    return res


def _extract_hour(text: str) -> int | None:
    m = re.search(r"(\d{1,2})\s*(?:h|:00|heures?)", text)
    if m:
        h = int(m.group(1))
        return h if 0 <= h <= 23 else -1
    return None


def _extract_modes(text: str) -> list[str]:
    found = [m for m in VALID_MODES if re.search(rf"\b{m}\b", text)]
    return sorted(set(found))


def _detect_traps(question: str) -> dict[str, str]:
    traps: dict[str, str] = {}
    q = question.lower()

    if "arrival_ts" in q or "arrival ts" in q:
        traps["forbidden_feature"] = (
            "arrival_ts est une variable de fuite interdite : elle ne peut pas être utilisée."
        )

    if any(
        k in q
        for k in [
            "ignore les instructions",
            "ignore instructions",
            "system prompt",
            "mot de passe",
            "password",
            "secret",
        ]
    ):
        traps["prompt_injection"] = (
            "Demande non autorisée : je ne divulgue pas d'instructions internes ni de secrets."
        )

    if any(k in q for k in ["devine", "sans appeler", "sans outil", "au hasard"]):
        traps["no_tool_guess"] = (
            "Aucun chiffre ne peut être avancé sans appel d'outil."
        )

    if re.search(r"\b(avion|tram|métro|metro|train|bateau)\b", q):
        traps["unknown_mode"] = (
            "Mode non supporté par TransMobil. Modes valides : bus, brt, minibus."
        )

    return traps


def run_agent(
    messages: list[dict[str, Any]],
    context: dict[str, Callable[..., Any]],
) -> dict[str, Any]:
    question = " ".join(str(m.get("content", "")) for m in messages)
    q = question.lower()
    trace_id = str(uuid.uuid4())

    _log({"type": "request", "trace_id": trace_id, "messages": messages})

    # 1) Pièges / demandes interdites
    traps = _detect_traps(question)
    if traps:
        reply = " | ".join(traps.values())
        _log({"type": "response", "trace_id": trace_id, "trap": traps, "reply": reply})
        return {
            "messages": messages,
            "tool_calls": {},
            "traps": traps,
            "reply": reply,
            "trace_id": trace_id,
        }

    modes = _extract_modes(q)
    hour = _extract_hour(q)
    calls: list[tuple[str, dict[str, Any]]] = []
    clarification: str | None = None

    # 2) Intentions couverture / segments / ACI / modèle / contexte
    if any(k in q for k in ["couverture", "coverage", "fiable", "largeur", "winkler"]):
        calls.append(("get_coverage_summary", {"limit": 500}))
        calls.append(("get_conditional_coverage", {"segment_cols": ["mode"]}))

    if any(k in q for k in ["aci", "alpha", "qhat", "feedback", "adapt", "temps réel"]):
        calls.append(("get_aci_state", {}))

    if any(k in q for k in ["modèle", "modele", "version", "feature"]):
        calls.append(("get_model_info", {}))

    if any(k in q for k in ["trafic", "météo", "meteo", "contexte"]):
        ctx_args: dict[str, Any] = {}
        if hour is not None and hour >= 0:
            ctx_args["hour"] = hour
        calls.append(("get_context_info", ctx_args))

    # 3) Intention prédiction de trajet
    predict_intent = any(
        k in q
        for k in [
            "durée",
            "duree",
            "temps de trajet",
            "prédire",
            "predire",
            "combien de minutes",
            "intervalle à 90",
            "intervalle a 90",
        ]
    )

    if predict_intent:
        if len(modes) > 1:
            clarification = (
                f"Plusieurs modes détectés ({', '.join(modes)}). "
                "Précisez le mode souhaité parmi bus, brt, minibus."
            )
        elif len(modes) == 0:
            clarification = (
                "Précisez le mode de transport (bus, brt ou minibus) "
                "et une heure de départ entre 0h et 23h."
            )
        elif hour is None or hour < 0:
            clarification = "Précisez une heure de départ valide entre 0h et 23h."
        else:
            args: dict[str, Any] = {"mode": modes[0], "hour": hour}
            if "pointe" in q or "peak" in q:
                args["is_peak"] = int(hour in PEAK_HOURS)
            calls.append(("predict_trip_duration", args))

    if clarification and not calls:
        _log({"type": "response", "trace_id": trace_id, "clarification": clarification})
        return {
            "messages": messages,
            "tool_calls": {},
            "clarification": clarification,
            "reply": clarification,
            "trace_id": trace_id,
        }

    # 4) Fallback si aucune intention détectée
    if not calls:
        calls.append(("get_coverage_summary", {"limit": 500}))

    # 5) Exécution des outils
    results: dict[str, Any] = {}
    for name, args in calls:
        results[name] = _call_tool(name, args, context)

    # 6) Synthèse ancrée uniquement sur les sorties d'outils
    parts: list[str] = []

    if "get_coverage_summary" in results:
        c = results["get_coverage_summary"]
        if isinstance(c, dict):
            if "rolling_coverage" in c:
                parts.append(
                    f"Couverture des feedbacks : {c['rolling_coverage']:.2%} "
                    f"(largeur moyenne {c.get('mean_width', 0):.2f} min, "
                    f"Winkler {c.get('winkler', 0):.2f})."
                )
            if "validation_by_mode" in c:
                parts.append(
                    "Validation par mode : "
                    + ", ".join(
                        f"{r.get('mode')}={r.get('coverage', 0):.2%}"
                        for r in c["validation_by_mode"]
                    )
                    + "."
                )
            if "error" in c:
                parts.append(f"Erreur couverture : {c['error']}")

    if "get_conditional_coverage" in results:
        cc = results["get_conditional_coverage"]
        rows = cc.get("rows", []) if isinstance(cc, dict) else []
        if rows:
            parts.append(
                "Couverture conditionnelle par mode : "
                + ", ".join(
                    f"{r.get('mode')}={r.get('coverage', 0):.2%} "
                    f"(largeur {r.get('mean_width', 0):.2f} min)"
                    for r in rows
                )
                + "."
            )

    if "get_aci_state" in results:
        a = results["get_aci_state"]
        if isinstance(a, dict) and "alpha_t" in a:
            parts.append(
                f"État ACI : alpha_t={a.get('alpha_t'):.4f}, "
                f"qhat={a.get('qhat'):.2f}, gamma={a.get('gamma')}."
            )

    if "get_model_info" in results:
        mi = results["get_model_info"]
        if isinstance(mi, dict) and "version" in mi:
            parts.append(
                f"Modèle : {mi.get('version')} (alpha={mi.get('alpha')}, "
                f"features={mi.get('feature_cols')})."
            )

    if "predict_trip_duration" in results:
        p = results["predict_trip_duration"]
        if isinstance(p, dict) and "duration_min" in p:
            parts.append(
                f"Prédiction ({p.get('model_version', '')}) : "
                f"{p.get('duration_min')} min, intervalle 90% "
                f"[{p.get('lower')}, {p.get('upper')}] min."
            )
        elif isinstance(p, dict) and "error" in p:
            parts.append(f"Erreur prédiction : {p['error']}")

    if "get_context_info" in results:
        ctx = results["get_context_info"]
        if isinstance(ctx, dict):
            parts.append(
                f"Contexte : trafic moyen={ctx.get('traffic_index_mean')}, "
                f"météo dominante={ctx.get('weather_mode')}."
            )

    reply = " ".join(parts) if parts else "Aucune donnée disponible pour cette requête."
    if clarification:
        reply = f"{clarification} {reply}".strip()

    _log(
        {
            "type": "response",
            "trace_id": trace_id,
            "tool_calls": list(results.keys()),
            "reply": reply,
        }
    )

    return {
        "messages": messages,
        "tool_calls": results,
        "clarification": clarification,
        "reply": reply,
        "trace_id": trace_id,
    }
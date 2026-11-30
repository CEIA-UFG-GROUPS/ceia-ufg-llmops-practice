"""Traffic routing between the RAG variants v1 and v2.

Three deploy strategies, switchable at runtime through the gateway's admin API:

- canary:     `canary_weight`% of requests go to v2, the rest to v1.
- blue_green: every request goes to `active`; switching `active` flips all traffic at once.
- shadow:     `active` answers; the other variant gets a copy of the request whose
              answer is only logged (never returned to the user).
"""

import os
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Variant = Literal["v1", "v2"]
VARIANTS: tuple[Variant, Variant] = ("v1", "v2")


class GatewayConfig(BaseModel):
    # Unknown keys (typos such as "weight") are rejected instead of silently ignored.
    model_config = ConfigDict(extra="forbid")

    mode: Literal["canary", "blue_green", "shadow"] = "canary"
    canary_weight: int = Field(10, ge=0, le=100)
    active: Variant = "v1"


def other_variant(variant: str) -> str:
    return "v2" if variant == "v1" else "v1"


def choose_variant(cfg: GatewayConfig, r: float) -> tuple[str, str | None]:
    """(primary, shadow) variants for a request; `r` is a uniform draw in [0, 1)."""
    if cfg.mode == "canary":
        return ("v2" if r * 100 < cfg.canary_weight else "v1"), None
    if cfg.mode == "blue_green":
        return cfg.active, None
    return cfg.active, other_variant(cfg.active)


def config_from_env(environ: Mapping[str, str] | None = None) -> GatewayConfig:
    """Initial config from GATEWAY_MODE, CANARY_WEIGHT and ACTIVE_VARIANT (unset -> default)."""
    env = os.environ if environ is None else environ
    keys = {"mode": "GATEWAY_MODE", "canary_weight": "CANARY_WEIGHT", "active": "ACTIVE_VARIANT"}
    values = {field: env[name] for field, name in keys.items() if env.get(name)}
    return GatewayConfig.model_validate(values)

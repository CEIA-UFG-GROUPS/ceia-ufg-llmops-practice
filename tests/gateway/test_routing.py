import pytest
from pydantic import ValidationError

from llmops_recap.gateway.routing import GatewayConfig, choose_variant, config_from_env


@pytest.mark.parametrize(
    "w,r,exp", [(10, 0.05, "v2"), (10, 0.5, "v1"), (0, 0.0, "v1"), (100, 0.99, "v2")]
)
def test_canary(w, r, exp):
    assert choose_variant(GatewayConfig(canary_weight=w), r)[0] == exp


def test_canary_has_no_shadow():
    assert choose_variant(GatewayConfig(canary_weight=50), 0.1)[1] is None


@pytest.mark.parametrize("active", ["v1", "v2"])
def test_blue_green_routes_everything_to_active(active):
    cfg = GatewayConfig(mode="blue_green", active=active, canary_weight=100)
    assert {choose_variant(cfg, r) for r in (0.0, 0.5, 0.99)} == {(active, None)}


def test_shadow_returns_both():
    assert choose_variant(GatewayConfig(mode="shadow", active="v1"), 0.5) == ("v1", "v2")
    assert choose_variant(GatewayConfig(mode="shadow", active="v2"), 0.5) == ("v2", "v1")


@pytest.mark.parametrize(
    "bad", [{"canary_weight": 150}, {"canary_weight": -1}, {"mode": "rolling"}, {"active": "v3"}]
)
def test_invalid_config_rejected(bad):
    with pytest.raises(ValidationError):
        GatewayConfig(**bad)


def test_config_from_env():
    env = {"GATEWAY_MODE": "shadow", "CANARY_WEIGHT": "50", "ACTIVE_VARIANT": "v2"}
    assert config_from_env(env) == GatewayConfig(mode="shadow", canary_weight=50, active="v2")
    assert config_from_env({}) == GatewayConfig()
    assert config_from_env({"CANARY_WEIGHT": ""}) == GatewayConfig()

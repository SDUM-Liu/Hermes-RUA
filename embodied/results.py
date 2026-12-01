"""JSON Schema of tool return envelopes, independent of provider tool-call schemas."""

from .tools import fields, TEXT

OBJECT = {"type": "object"}
ARRAY = {"type": "array"}
IDS = {"type": "integer", "minimum": 1}
SHAPES = {}
for kind, names in [
    (TEXT, "episode"),
    (IDS, "plan judge model_result remember skill_revise"),
    (ARRAY, "resume events compare recall skills"),
    (
        OBJECT,
        "sim_action sim_reset sim_end sim_depth stop state move grip progress observe observe_views frame project triangulate depth skill_load skill_evaluate skill_replay skill_bind skill_activate",
    ),
]:
    for name in names.split():
        SHAPES["embodied_" + name] = kind

for name in ("tcp_state", "tcp", "bimanual_tcp", "hold", "backproject", "region_stats", "project", "pixel_view"):
    SHAPES["embodied_sim_" + name] = OBJECT


def result_schema(name):
    return {
        "oneOf": [
            fields(ok={"const": True}, result=SHAPES.get(name, {})),
            fields(ok={"const": False}, code=TEXT, message=TEXT),
        ]
    }

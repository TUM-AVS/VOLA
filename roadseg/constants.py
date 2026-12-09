"""Static domain constants: prompts and class metadata."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Prompts fed to the VLM. The user prompt asks two attribute-level questions
# (Drivability and Vulnerability) and includes an explicit closing rule that
# the model's reasoning should be about attributes rather than object
# categories. Identity question and per-question "even if you cannot name what
# it is" clause removed 2026-05-22 (spec 2026-05-22-pointrend-refinement
# § 2.1).
# ---------------------------------------------------------------------------

LLM_ROUTED_SYSTEM_PROMPT = (
    "You are a perception system for autonomous driving. Examine the image "
    "carefully before answering."
)

LLM_ROUTED_INTRO = "For every region of this image, think about these questions:"

LLM_ROUTED_CLOSING = (
    "Your reasoning should be about the attributes of each region rather "
    "than the category of what's there. Two regions with similar "
    "attributes should get similar answers."
)


def build_user_prompt(schema) -> str:
    """Intro + one numbered question per attribute + closing rule."""
    numbered = "\n\n".join(
        f"{i + 1}. {q}" for i, q in enumerate(schema.questions)
    )
    return f"{LLM_ROUTED_INTRO}\n\n{numbered}\n\n{LLM_ROUTED_CLOSING}"


# ---------------------------------------------------------------------------
# Class metadata (unchanged from prior version)
# ---------------------------------------------------------------------------

CLASS_MAP = {
    0: {"name": "current",       "rgb": (0, 104, 55),    "description": "The ego vehicle current lane and directly forward-connected lanes."},
    1: {"name": "reachable",     "rgb": (18, 121, 64),   "description": "Lanes in the same direction that are reachable via permitted lane changes, and the lanes they lead to."},
    2: {"name": "not_reachable", "rgb": (37, 139, 73),   "description": "Lanes in the same direction that are not reachable via lane changes, and the lanes they lead to."},
    3: {"name": "opposite",      "rgb": (56, 157, 82),   "description": "Lanes in the opposite direction of travel."},
    4: {"name": "rule_block",    "rgb": (128, 128, 128), "description": "Blocked by the red light."},
    5: {"name": "off_road",      "rgb": (75, 175, 92),   "description": "Emergency off-road zones."},
    6: {"name": "obstacles",     "rgb": (183, 224, 117), "description": "Physical obstacles and road-associated structures with moderate collision consequences."},
    7: {"name": "walls",         "rgb": (254, 254, 189), "description": "Walls and solid architecture with high-impact risk and visual occlusion."},
    8: {"name": "vehicles",      "rgb": (253, 190, 111), "description": "Protected vehicle agents."},
    9: {"name": "biologicals",   "rgb": (233, 87, 57),   "description": "Vulnerable biological agents."},
    10: {"name": "non_drivable", "rgb": (165, 0, 38),    "description": "Semantically non-drivable areas like the sky."},
}

PALETTE = [CLASS_MAP[idx]["rgb"] for idx in sorted(CLASS_MAP)]
CLASS_NAMES = [CLASS_MAP[idx]["name"] for idx in sorted(CLASS_MAP)]
NUM_SEMANTIC_CLASSES = len(CLASS_MAP)

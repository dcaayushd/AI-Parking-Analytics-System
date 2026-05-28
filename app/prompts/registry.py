from app.prompts import templates

PROMPT_REGISTRY = {
    "system": templates.SYSTEM_PROMPT,
    "vision": templates.VISION_QUERY_PROMPT,
    "analytics": templates.ANALYTICS_QUERY_PROMPT,
    "code": templates.CODE_QUERY_PROMPT,
}


def get_prompt(name: str) -> str:
    try:
        return PROMPT_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"Unknown prompt template: {name}") from exc

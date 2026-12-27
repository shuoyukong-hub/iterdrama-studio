"""Shared public defaults. No credentials or experiment-specific routes."""

ROLE_DEFAULTS = {
    "writer": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-v4-flash",
    },
    "evaluator": {
        # A compatible API is opt-in. The desktop has a separate native CLI route.
        "base_url": "",
        "model": "gpt-6-sol",
    },
}

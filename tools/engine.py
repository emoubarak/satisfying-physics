"""Send a sound and a question to the model the owner configured. Copied from saddlery helpers/engine.py and adapted
to audio; this copy belongs to this tool. `engine` is the [engine] table of config.toml: there is no default."""
import json
import os
import urllib.error
import urllib.request


class EngineError(Exception):
    pass


def resolve(engine: dict, model: str | None, environ=os.environ) -> tuple[str, str, str]:
    """(endpoint URL, model, key). SP_LLM_URL (a full endpoint), SP_LLM_KEY and --model win over [engine]."""
    url = environ.get("SP_LLM_URL", "")
    if not url:
        kind = engine.get("type")
        if kind == "command":
            raise EngineError('this tool sends audio: a command engine cannot, set [engine] type = "openai"')
        if kind != "openai" or not engine.get("base_url"):
            raise EngineError('no engine configured: set [engine] type = "openai" with base_url and model in '
                              "config.toml, or SP_LLM_URL")
        url = engine["base_url"].rstrip("/") + "/chat/completions"
    model = model or engine.get("model", "")
    if not model:
        raise EngineError("no model: pass --model or set model in [engine]")
    variable = engine.get("api_key_env", "")
    key = environ.get("SP_LLM_KEY") or (environ.get(variable, "") if variable else "")
    if variable and not key:
        raise EngineError(f"the variable {variable} is not set")
    return url, model, key


def send(url: str, body: dict, key: str, timeout: float = 180) -> dict:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            return json.load(answer)
    except urllib.error.HTTPError as error:
        raise EngineError(f"the provider refused ({error.code}): {error.read()[:300]!r}") from error
    except (OSError, ValueError) as error:
        raise EngineError(f"{url}: {type(error).__name__}: {str(error)[:200]}") from error

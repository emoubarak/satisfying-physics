#!/usr/bin/env python3
"""Optional and billed by your provider: ask a model that takes audio what it hears in a render, without telling it
which melody was mixed in (is it recognised, from when, any clicks or harsh sounds?). Nothing calls this for you.

Usage: .venv/bin/python tools/listen_model.py <render folder> [--model <audio model>]
       The endpoint is the [engine] table of config.toml (type = "openai", base_url, model, api_key_env, and an
       optional extra_body table of provider fields). SP_LLM_URL (full chat endpoint) and SP_LLM_KEY win over it.
Output: listen_model.json in the render folder, with the cost when the provider returns it.
"""
import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import engine as llm  # noqa: E402

from sp import settings  # noqa: E402

PROMPT = """This is the soundtrack of a vertical "satisfying physics simulation" video: every collision plays a short
percussive note. Listen to the whole file and answer in JSON only:
{"melody_recognised": "<name of the well-known melody you recognize, or null>",
 "recognisable_from_s": <second from which it is clearly recognisable, or null>,
 "moments": [{"s": <second>, "heard": "<short description>"}],
 "defects": [{"s": <second>, "type": "click|distortion|harsh|volume_jump|silence|other", "detail": "..."}],
 "pleasant_1_to_10": <how pleasant / satisfying it sounds for this kind of video>,
 "texture": "<one sentence on the overall sound: instrument, density, mood>"}
Do not guess a melody you do not actually hear."""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--model")
    a = ap.parse_args(argv)
    engine = settings.load().get("engine", {})
    try:
        url, model, key = llm.resolve(engine, a.model)
    except llm.EngineError as error:
        raise SystemExit(f"listen_model: {error}") from error
    d = Path(a.folder)
    # mono 32 kb/s: enough to recognise a tune, and a small request
    mp3 = subprocess.run(["ffmpeg", "-v", "error", "-i", str(d / "video.mp4"), "-vn", "-ac", "1", "-ar", "22050",
                          "-b:a", "32k", "-f", "mp3", "-"], capture_output=True, check=True).stdout
    body = {"model": model, "max_tokens": 2500, **engine.get("extra_body", {}),
            "messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": base64.b64encode(mp3).decode(), "format": "mp3"}},
                {"type": "text", "text": PROMPT}]}]}
    try:
        r = llm.send(url, body, key)
    except llm.EngineError as error:
        raise SystemExit(f"listen_model: {error}") from error
    choice = r["choices"][0]
    if choice.get("finish_reason") == "length":
        raise SystemExit("answer cut off (finish_reason=length): rejected")
    text = choice["message"]["content"]
    try:
        answer = json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        answer = {"raw": text}
    out = {"model": model, "answer": answer, "cost_usd": (r.get("usage") or {}).get("cost"),
           "tokens": (r.get("usage") or {}).get("total_tokens")}
    (d / "listen_model.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

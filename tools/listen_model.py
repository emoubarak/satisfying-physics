#!/usr/bin/env python3
"""Optional and billed by your provider: ask a model that takes audio what it hears in a render, without telling it
which melody was mixed in (is it recognised, from when, any clicks or harsh sounds?). Nothing calls this for you.

Usage: SP_LLM_KEY=... .venv/bin/python tools/listen_model.py <render folder> --model <audio model>
       SP_LLM_URL: OpenAI-compatible chat endpoint (default: https://openrouter.ai/api/v1/chat/completions).
Output: listen_model.json in the render folder, with the cost when the provider returns it.
"""
import argparse
import base64
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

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
    ap.add_argument("--model", required=True)
    a = ap.parse_args(argv)
    key = os.environ.get("SP_LLM_KEY")
    if not key:
        raise SystemExit("set SP_LLM_KEY (the request is billed by your provider)")
    d = Path(a.folder)
    # mono 32 kb/s: enough to recognise a tune, and a small request
    mp3 = subprocess.run(["ffmpeg", "-v", "error", "-i", str(d / "video.mp4"), "-vn", "-ac", "1", "-ar", "22050",
                          "-b:a", "32k", "-f", "mp3", "-"], capture_output=True, check=True).stdout
    body = {"model": a.model, "max_tokens": 2500, "reasoning": {"effort": "low"}, "usage": {"include": True},
            "messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": base64.b64encode(mp3).decode(), "format": "mp3"}},
                {"type": "text", "text": PROMPT}]}]}
    url = os.environ.get("SP_LLM_URL") or "https://openrouter.ai/api/v1/chat/completions"
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=180))
    except urllib.error.HTTPError as e:
        raise SystemExit(f"the provider refused ({e.code}): {e.read()[:300]!r}")
    choice = r["choices"][0]
    if choice.get("finish_reason") == "length":
        raise SystemExit("answer cut off (finish_reason=length): rejected")
    text = choice["message"]["content"]
    try:
        answer = json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        answer = {"raw": text}
    out = {"model": a.model, "answer": answer, "cost_usd": (r.get("usage") or {}).get("cost"),
           "tokens": (r.get("usage") or {}).get("total_tokens")}
    (d / "listen_model.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

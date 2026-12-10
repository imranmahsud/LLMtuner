import json
import os
import urllib.request
from typing import Any, Dict, Generator, List, Optional


class LLMtunerHarness:
    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: str = "LLMtuner-local",
        timeout: int = 300,
    ):
        if base_url is None:
            ep_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "active_endpoint.json")
            base_url = "http://127.0.0.1:8080"
            if os.path.exists(ep_path):
                try:
                    with open(ep_path, "r", encoding="utf-8") as f:
                        base_url = json.load(f).get("url", base_url)
                except Exception:
                    pass
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def status(self) -> Dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/api/status")
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def configure(
        self,
        model_id: Optional[str] = None,
        mtp_mode: Optional[str] = None,
        backend: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if model_id is not None:
            payload["model_id"] = model_id
        if mtp_mode is not None:
            payload["mtp_mode"] = mtp_mode
        if backend is not None:
            payload["backend"] = backend
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/config",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(
        self,
        prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        system: Optional[str] = None,
        think: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        json_mode: bool = False,
        max_tokens: int = 4096,
    ) -> Dict[str, Any]:
        msgs: List[Dict[str, Any]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        if messages:
            msgs.extend(messages)
        elif prompt:
            msgs.append({"role": "user", "content": prompt})

        body: Dict[str, Any] = {
            "messages": msgs,
            "stream": False,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": think},
        }
        if tools:
            body["tools"] = tools
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def ask(self, prompt: str, system: Optional[str] = None, think: bool = False) -> str:
        res = self.chat(prompt=prompt, system=system, think=think)
        return res["choices"][0]["message"].get("content", "")

    def stream(
        self, prompt: str, system: Optional[str] = None, think: bool = False
    ) -> Generator[str, None, None]:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        body = {
            "messages": msgs,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": think},
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                if delta.get("content"):
                    yield delta["content"]


if __name__ == "__main__":
    import sys

    client = LLMtunerHarness()
    q = " ".join(sys.argv[1:]) or "Reply with READY and your active architecture in one short line."
    for token in client.stream(q):
        print(token, end="", flush=True)
    print()

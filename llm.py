"""Pluggable LLM backends. Selected by environment variables:

  LLM_BACKEND   anthropic (default) | openai_compat | claude_cli
  LLM_MODEL     model id (default claude-opus-5-5 for anthropic / claude_cli)
  LLM_EFFORT    low | medium | high   (anthropic only; default low, latency matters here)
  LLM_BASE_URL  for openai_compat (e.g. a DeepSeek / Qwen endpoint)
  LLM_API_KEY   for openai_compat

anthropic uses the official SDK and resolves credentials itself (ANTHROPIC_API_KEY,
ANTHROPIC_AUTH_TOKEN, or an `ant auth login` profile). claude_cli shells out to the local
`claude -p` and uses the Claude Code login; meant for small smoke tests only.
"""
import os
import subprocess
import time


class LLM:
    def __init__(self):
        self.backend = os.environ.get("LLM_BACKEND", "anthropic")
        default_model = "claude-opus-5-5" if self.backend in ("anthropic", "claude_cli") else ""
        self.model = os.environ.get("LLM_MODEL", default_model)
        self.effort = os.environ.get("LLM_EFFORT", "low")
        self.calls, self.in_tok, self.out_tok, self.latency = 0, 0, 0, 0.0
        if self.backend == "anthropic":
            import anthropic
            self.anthropic = anthropic
            self.client = anthropic.Anthropic(max_retries=3)
        elif self.backend == "openai_compat":
            import openai
            self.client = openai.OpenAI(base_url=os.environ["LLM_BASE_URL"],
                                        api_key=os.environ["LLM_API_KEY"], timeout=300)
        elif self.backend == "asu":
            # ASU CreateAI gateway, OpenAI-compatible; token read from ASU_CREATEAI_TOKEN
            import openai
            self.backend = "openai_compat"
            self.model = os.environ.get("LLM_MODEL", "openai/gpt5_mini")
            self.client = openai.OpenAI(
                base_url=os.environ.get("LLM_BASE_URL", "https://api-main.aiml.asu.edu/v1"),
                api_key=os.environ["ASU_CREATEAI_TOKEN"], timeout=300)

    def __call__(self, system, user):
        t0 = time.time()
        text = getattr(self, "_" + self.backend)(system, user)
        self.calls += 1
        self.latency += time.time() - t0
        return text

    def _anthropic(self, system, user):
        kwargs = dict(model=self.model, max_tokens=16000, system=system,
                      messages=[{"role": "user", "content": user}],
                      output_config={"effort": self.effort})
        if self.model in ("claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5",
                          "claude-fable-5-1", "claude-fable-5-2"):
            # server-side refusal fallback, recommended default for these models
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], extra_body={"fallbacks": "default"},
                **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"LLM refusal: {getattr(resp, 'stop_details', None)}")
        self.in_tok += resp.usage.input_tokens
        self.out_tok += resp.usage.output_tokens
        return "".join(b.text for b in resp.content if b.type == "text")

    def _openai_compat(self, system, user):
        resp = self.client.chat.completions.create(
            model=self.model, max_tokens=8000,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        if resp.usage:
            self.in_tok += resp.usage.prompt_tokens
            self.out_tok += resp.usage.completion_tokens
        return resp.choices[0].message.content

    def _claude_cli(self, system, user):
        cmd = ["claude", "-p", "--model", self.model, "--output-format", "text",
               "--system-prompt", system, "--tools", "", "--no-session-persistence"]
        r = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"claude cli failed: {r.stderr[-500:]}")
        return r.stdout

    def usage(self):
        return dict(backend=self.backend, model=self.model, calls=self.calls,
                    input_tokens=self.in_tok, output_tokens=self.out_tok,
                    latency_s=round(self.latency, 1))

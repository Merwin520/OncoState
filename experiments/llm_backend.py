"""Model backend shared by the LLM experiments.

Every experiment script talks to a model through a single call,

    r = client.responses.create(model=..., input=..., tools=..., max_output_tokens=...)

and reads r.output / r.output_text / r.usage / r.model (OpenAI Responses API shape). make_client() returns a
client with exactly this interface for several providers. The provider is chosen per call from the model name:

    model name              provider                                   credentials
    gpt-*, o*               OpenAI Responses API                       OPENAI_API_KEY
    claude-*                Anthropic (OpenAI-compatible endpoint)     ANTHROPIC_API_KEY
    gemini-*                Google Gemini (OpenAI-compatible endpoint) GEMINI_API_KEY (or GOOGLE_API_KEY)
    anything else           OpenAI-compatible server at OPENAI_BASE_URL (e.g. a local vLLM server)

LLM_PROVIDER=openai|anthropic|gemini|chat forces one provider for every model ("chat" = any server that only
offers the Chat Completions API, at OPENAI_BASE_URL). No model is set by default: choose one with the script's
environment variable or flag. Models evaluated in the study:

    tool-using agents (EXP22B_MODEL, EXP22X_AGENT_MODEL)    GPT-4o: gpt-4o, or an open-weight model on a local server
    direct vision-language models (exp22x_vlm.py --models)    GPT-5.5: gpt-5.5   GPT-5: gpt-5   GPT-4o: gpt-4o
    response interpretation (EXP23_LLM_MODEL)                 Claude Sonnet 5: claude-sonnet-5   GPT-4.1: gpt-4.1
                                                              Gemini 3.1 Pro: gemini-3.1-pro-preview

    EXP22B_MODEL=gpt-4o                                       python exp22b_agent.py ...
    EXP22B_MODEL=<model> OPENAI_BASE_URL=<server>             python exp22b_agent.py ...     (local OpenAI-compatible server)
    EXP23_LLM_MODEL=claude-sonnet-5                           python exp23_llm_only.py
    python exp22x_vlm.py --models gpt-5.5,gpt-5,gpt-4o

For Anthropic and Gemini, Responses-style input (messages, input_text / input_image parts, function_call and
function_call_output items, function tools) is translated to Chat Completions and the reply is translated back,
so the agent loops run unchanged. Only function tools are supported there (the web_search tool is OpenAI-only).
"""
import json
import os
import threading
from types import SimpleNamespace

ENDPOINTS = {
    'anthropic': ('https://api.anthropic.com/v1/', ('ANTHROPIC_API_KEY',)),
    'gemini': ('https://generativelanguage.googleapis.com/v1beta/openai/', ('GEMINI_API_KEY', 'GOOGLE_API_KEY')),
}


def provider_of(model):
    forced = os.environ.get('LLM_PROVIDER', '').strip().lower()
    if forced:
        return forced
    m = (model or '').lower()
    if m.startswith('claude'):
        return 'anthropic'
    if m.startswith('gemini'):
        return 'gemini'
    return 'openai'


def _get(o, k, default=None):
    return o.get(k, default) if isinstance(o, dict) else getattr(o, k, default)


# ---------------------------------------------------------------- Responses input -> Chat Completions messages
def _part(p):
    t = _get(p, 'type')
    if t in ('input_text', 'output_text', 'text'):
        return {'type': 'text', 'text': _get(p, 'text', '')}
    if t == 'input_image':
        url = _get(p, 'image_url')
        url = _get(url, 'url', url) if not isinstance(url, str) else url
        return {'type': 'image_url', 'image_url': {'url': url}}
    raise ValueError(f'unsupported content part type for this provider: {t!r}')


def _content(c):
    if c is None or isinstance(c, str):
        return c or ''
    parts = [_part(p) for p in c]
    if all(p['type'] == 'text' for p in parts):
        return ''.join(p['text'] for p in parts)
    return parts


def to_chat_messages(input):
    if isinstance(input, str):
        return [{'role': 'user', 'content': input}]
    msgs = []

    def assistant():
        if not msgs or msgs[-1]['role'] != 'assistant' or msgs[-1].get('_closed'):
            msgs.append({'role': 'assistant', 'content': ''})
        return msgs[-1]

    for it in input:
        t, role = _get(it, 'type'), _get(it, 'role')
        if t == 'function_call':
            a = assistant()
            a.setdefault('tool_calls', []).append({'id': _get(it, 'call_id'), 'type': 'function', 'function': {
                'name': _get(it, 'name'), 'arguments': _get(it, 'arguments') or '{}'}})
        elif t == 'function_call_output':
            if msgs and msgs[-1]['role'] == 'assistant':
                msgs[-1]['_closed'] = True
            out = _get(it, 'output')
            msgs.append({'role': 'tool', 'tool_call_id': _get(it, 'call_id'), 'content': out if isinstance(out, str) else json.dumps(out)})
        elif t == 'reasoning':
            continue
        elif role == 'assistant' or t == 'message':
            a = assistant()
            text = _content(_get(it, 'content'))
            a['content'] = (a['content'] or '') + (text if isinstance(text, str) else ''.join(p.get('text', '') for p in text))
        elif role in ('user', 'system', 'developer'):
            msgs.append({'role': 'system' if role == 'developer' else role, 'content': _content(_get(it, 'content'))})
        else:
            raise ValueError(f'unsupported input item for this provider: {it!r}')
    for m in msgs:
        m.pop('_closed', None)
        if m['role'] == 'assistant' and m.get('tool_calls') and not m['content']:
            m['content'] = None
    return msgs


def to_chat_tools(tools):
    out = []
    for t in tools or []:
        if _get(t, 'type') != 'function':
            raise ValueError(f"tool type {_get(t, 'type')!r} is only available with the OpenAI provider")
        fn = {'name': _get(t, 'name'), 'parameters': _get(t, 'parameters') or {'type': 'object', 'properties': {}}}
        if _get(t, 'description'):
            fn['description'] = _get(t, 'description')
        out.append({'type': 'function', 'function': fn})
    return out


# ---------------------------------------------------------------- Chat Completions reply -> Responses-shaped result
def from_chat_completion(resp):
    msg = resp.choices[0].message
    output = []
    text = msg.content or ''
    if text:
        output.append(SimpleNamespace(type='message', role='assistant', content=[SimpleNamespace(type='output_text', text=text)]))
    for i, tc in enumerate(msg.tool_calls or []):
        output.append(SimpleNamespace(type='function_call', call_id=tc.id or f'call_{i}', name=tc.function.name,
                                      arguments=tc.function.arguments or '{}'))
    u = resp.usage
    usage = None
    if u is not None:
        inp, outp = u.prompt_tokens or 0, u.completion_tokens or 0
        reasoning = _get(_get(u, 'completion_tokens_details'), 'reasoning_tokens', 0) or 0
        cached = _get(_get(u, 'prompt_tokens_details'), 'cached_tokens', 0) or 0
        usage = SimpleNamespace(input_tokens=inp, output_tokens=outp, total_tokens=u.total_tokens or inp + outp,
                                input_tokens_details=SimpleNamespace(cached_tokens=cached),
                                output_tokens_details=SimpleNamespace(reasoning_tokens=reasoning))
    return SimpleNamespace(output=output, output_text=text, usage=usage, model=resp.model, id=getattr(resp, 'id', None))


class _ChatBackend:
    def __init__(self, client):
        self.client = client

    def create(self, model, input, tools=None, max_output_tokens=None, **kw):
        args = dict(model=model, messages=to_chat_messages(input))
        if tools:
            args['tools'] = to_chat_tools(tools)
        if max_output_tokens:
            args['max_tokens'] = max_output_tokens
        args.update(kw)
        return from_chat_completion(self.client.chat.completions.create(**args))


class _OpenAIBackend:
    def __init__(self, client):
        self.client = client

    def create(self, model, input, tools=None, max_output_tokens=None, **kw):
        args = dict(model=model, input=input, **kw)
        if tools:
            args['tools'] = tools
        if max_output_tokens:
            args['max_output_tokens'] = max_output_tokens
        return self.client.responses.create(**args)


class Client:
    """Drop-in for openai.OpenAI() as used by the experiment scripts (only .responses.create is needed)."""

    def __init__(self, **openai_kwargs):
        self._kw, self._backends, self._lock = openai_kwargs, {}, threading.Lock()
        self.responses = SimpleNamespace(create=self._create)

    def _backend(self, provider):
        with self._lock:
            if provider not in self._backends:
                from openai import OpenAI
                if provider == 'openai':
                    self._backends[provider] = _OpenAIBackend(OpenAI(**self._kw))
                elif provider == 'chat':
                    self._backends[provider] = _ChatBackend(OpenAI(**self._kw))
                elif provider in ENDPOINTS:
                    url, keys = ENDPOINTS[provider]
                    key = next((os.environ[k] for k in keys if os.environ.get(k)), None)
                    if not key:
                        raise RuntimeError(f'{provider}: set {" or ".join(keys)}')
                    self._backends[provider] = _ChatBackend(OpenAI(base_url=url, api_key=key))
                else:
                    raise ValueError(f'unknown LLM_PROVIDER {provider!r} (openai, anthropic, gemini, chat)')
            return self._backends[provider]

    def _create(self, model, input, tools=None, max_output_tokens=None, **kw):
        if not model:
            raise ValueError('no model set: choose one with the script\'s model variable or flag (see experiments/llm_backend.py)')
        return self._backend(provider_of(model)).create(model=model, input=input, tools=tools, max_output_tokens=max_output_tokens, **kw)


def make_client(**openai_kwargs):
    return Client(**openai_kwargs)

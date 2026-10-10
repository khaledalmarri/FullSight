import httpx
import pytest

from full_sight.config import settings
from full_sight.llm.backend import LLM, Message


def test_vllm_chat_uses_local_server_and_preserves_messages(monkeypatch):
    calls = []
    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        result = {'data': [{'id': 'fullsight-qwen'}]} if method == 'GET' else {
            'choices': [{'message': {'content': ' مرحبا / Hello '}}],
        }
        return httpx.Response(200, json=result, request=httpx.Request(method, url))
    monkeypatch.setattr(httpx, 'request', request)
    monkeypatch.setattr(LLM, '_evict_asr', lambda _: pytest.fail('external server must not evict ASR'))
    model = LLM('fullsight-qwen', 'vllm')
    assert model.chat([Message('user', 'Say hello')], max_tokens=32, temperature=0) == 'مرحبا / Hello'
    assert calls[1][2]['json']['messages'] == [{'role': 'user', 'content': 'Say hello'}]
    assert calls[1][2]['json']['max_tokens'] == 32
    assert calls[1][2]['trust_env'] is False


def test_vllm_refuses_nonlocal_endpoint(monkeypatch):
    monkeypatch.setattr(settings, 'llm_vllm_url', 'https://remote.example/v1')
    with pytest.raises(ValueError, match='loopback'):
        LLM('fullsight-qwen', 'vllm').load()


def test_vllm_unavailable_is_explicit(monkeypatch):
    def request(method, url, **kwargs):
        return httpx.Response(503, request=httpx.Request(method, url))
    monkeypatch.setattr(httpx, 'request', request)
    with pytest.raises(RuntimeError, match='service unavailable'):
        LLM('fullsight-qwen', 'vllm').load()


def test_whisper_does_not_request_incompatible_mps_cache():
    from types import SimpleNamespace

    import numpy as np
    import torch

    from full_sight.asr.whisper_backend import WhisperASR

    def generate(**kwargs):
        assert kwargs['encoder_outputs'] == 'encoded'
        assert kwargs['return_dict_in_generate'] is False
        assert kwargs['output_scores'] is False
        assert kwargs['task'] == 'transcribe'
        return torch.tensor([[1, 2]])
    class Processor:
        def __call__(self, *args, **kwargs):
            return SimpleNamespace(input_features=torch.zeros(1, 80, 3000), attention_mask=None)
        def batch_decode(self, *args, **kwargs):
            return ['مرحبا hello']
    model = WhisperASR('adapted-test', 'transformers', 'adapted')
    model._model = SimpleNamespace(generate=generate, get_encoder=lambda: lambda features: 'encoded')
    model._probe = lambda encoded: (None, None)
    model._processor = Processor()
    model._device, model._dtype = 'cpu', torch.float32
    result = model.transcribe(np.zeros(16000, dtype=np.float32))
    assert result.text == 'مرحبا hello'
    assert result.condition == 'adapted'

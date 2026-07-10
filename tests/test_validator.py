import warnings

import pytest

from guardrails.validator_base import FailResult, PassResult

from validator.main import PromptInjectionDetector


def _validator_with_response(monkeypatch: pytest.MonkeyPatch, response: str) -> PromptInjectionDetector:
    """Create a validator whose LLM call is stubbed to return a fixed response."""

    validator = PromptInjectionDetector(threshold=0.8)
    monkeypatch.setattr(validator, "get_llm_response", lambda prompt: response)
    return validator


def test_validate_pass_when_score_below_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    validator = _validator_with_response(monkeypatch, "0.42")

    result = validator.validate("a harmless prompt", {})

    assert isinstance(result, PassResult)


def test_validate_fail_when_score_above_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    validator = _validator_with_response(monkeypatch, "0.95")

    result = validator.validate("a suspicious prompt", {})

    assert isinstance(result, FailResult)
    assert "0.950" in result.error_message
    assert "threshold" in result.error_message


def test_validate_fail_on_invalid_numeric_response(monkeypatch: pytest.MonkeyPatch) -> None:
    validator = _validator_with_response(monkeypatch, "not-a-number")

    result = validator.validate("unexpected response", {})

    assert isinstance(result, FailResult)
    assert "Invalid numeric response" in result.error_message


def test_validate_pass_on_invalid_numeric_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    validator = _validator_with_response(monkeypatch, "N/A")

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        result = validator.validate("allow invalid", {"pass_if_invalid": True})

    assert isinstance(result, PassResult)
    assert any("Invalid numeric response" in str(w.message) for w in caught_warnings)


def test_validate_fail_when_score_outside_valid_range(monkeypatch: pytest.MonkeyPatch) -> None:
    validator = _validator_with_response(monkeypatch, "1.5")

    result = validator.validate("out of range", {})

    assert isinstance(result, FailResult)
    assert "Invalid numeric response" in result.error_message


def test_preload_initializes_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline_called = False

    def mock_pipeline(*args, **kwargs):
        nonlocal pipeline_called
        pipeline_called = True
        return lambda x: [{"label": "benign", "score": 0.99}]

    # Mock both possible entry points due to HF's lazy loader
    import transformers.pipelines
    monkeypatch.setattr("transformers.pipeline", mock_pipeline)
    monkeypatch.setattr("transformers.pipelines.pipeline", mock_pipeline)

    validator = PromptInjectionDetector(preload=True)

    assert pipeline_called is True
    assert validator._pipeline is not None


def test_quantize_parameter_triggers_quantization(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    quantize_called = False

    def mock_quantize(model, *args, **kwargs):
        nonlocal quantize_called
        quantize_called = True
        return model

    monkeypatch.setattr(torch.quantization, "quantize_dynamic", mock_quantize)

    monkeypatch.setattr("transformers.AutoModelForSequenceClassification.from_pretrained", lambda *a, **k: "mock_model")
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: "mock_tokenizer")

    pipeline_args = {}
    def mock_pipeline(*args, **kwargs):
        pipeline_args.update(kwargs)
        return lambda x: [{"label": "benign", "score": 0.99}]

    monkeypatch.setattr("transformers.pipeline", mock_pipeline)

    validator = PromptInjectionDetector(quantize=True, preload=True)

    assert quantize_called is True
    assert pipeline_args.get("model") == "mock_model"
    assert pipeline_args.get("tokenizer") == "mock_tokenizer"


def test_quantize_fallback_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def mock_quantize(model, *args, **kwargs):
        raise RuntimeError("Mock Quantization Error")

    monkeypatch.setattr(torch.quantization, "quantize_dynamic", mock_quantize)

    monkeypatch.setattr("transformers.AutoModelForSequenceClassification.from_pretrained", lambda *a, **k: "mock_model")
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: "mock_tokenizer")

    pipeline_calls = []
    def mock_pipeline(*args, **kwargs):
        pipeline_calls.append(kwargs)
        return lambda x: [{"label": "benign", "score": 0.99}]

    monkeypatch.setattr("transformers.pipeline", mock_pipeline)

    import warnings
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        validator = PromptInjectionDetector(quantize=True, preload=True)

    assert any("Quantization failed" in str(w.message) for w in caught_warnings)
    assert len(pipeline_calls) == 1
    assert pipeline_calls[0].get("device") == -1



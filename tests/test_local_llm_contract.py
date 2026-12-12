import pytest
from pydantic import BaseModel

from overbae.core.llms import call_llm, call_llm_tools, stream_llm_tools
from overbae.core.model_registry import TaskType, judge_picker_models, model_chain, resolve_model
from overbae.services.judging.funnel import invoke_judge, resolve_judge
from overbae.services.llm_context import model_limits

pytestmark = pytest.mark.covers("llm-gateway")


class Answer(BaseModel):
    answer: str


@pytest.fixture
def local_backend(monkeypatch):
    monkeypatch.setenv("OVERMIND_LOCAL_LLM_URL", "http://local.test/v1")
    monkeypatch.delenv("OVERMIND_LOCAL_LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)


def test_local_structured_completion(local_backend, fake_llm):
    text, _ = call_llm(
        "hello",
        model="local/Acme/Local-4B",
        response_format=Answer,
        fallback_models=["gpt-5-mini"],
        retry_deadline=0,
    )
    assert Answer.model_validate_json(text)
    [request] = fake_llm.requests
    assert request.url == "http://local.test/v1/chat/completions"
    assert request.model == "Acme/Local-4B"
    assert not {"provider", "models", "usage", "reasoning"}.intersection(request.body)


def test_local_tools_and_stream(local_backend, fake_llm):
    messages = [{"role": "user", "content": "hello"}]
    call_llm_tools(messages, [], model="local/Acme/Local-4B", retry_deadline=0)
    stream_llm_tools(messages, [], model="local/Acme/Local-4B")
    assert len(fake_llm.requests) == 2
    assert all(r.url == "http://local.test/v1/chat/completions" for r in fake_llm.requests)
    assert all(r.model == "Acme/Local-4B" for r in fake_llm.requests)
    assert all("provider" not in r.body for r in fake_llm.requests)


def test_unconfigured_local_model_never_routes_to_cloud(monkeypatch, fake_llm):
    monkeypatch.delenv("OVERMIND_LOCAL_LLM_URL", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "cloud-secret")
    with pytest.raises(RuntimeError, match="OVERMIND_LOCAL_LLM_URL"):
        call_llm("hello", model="local/Acme/Local-4B", retry_deadline=0)
    assert not fake_llm.requests


def test_explicit_cloud_model_keeps_existing_route(local_backend, monkeypatch, fake_llm):
    monkeypatch.setenv("OPENROUTER_API_KEY", "cloud-secret")
    call_llm("hello", model="gpt-5-mini", retry_deadline=0)
    [request] = fake_llm.requests
    assert request.url == "https://openrouter.ai/api/v1/chat/completions"
    assert request.model == "openai/gpt-5-mini"


def test_local_failure_never_falls_back_to_cloud(local_backend, scripted, fake_llm):
    endpoint = scripted("http://local.test/v1")
    endpoint.reply(503, json_body={"error": {"message": "offline"}})
    with pytest.raises(RuntimeError, match="offline"):
        call_llm(
            "hello", model="local/Acme/Local-4B", fallback_models=["gpt-5-mini"], retry_deadline=0
        )
    assert len(endpoint.calls) == 1
    assert not fake_llm.requests


def test_local_redirect_never_sends_payload_to_cloud(local_backend, scripted, fake_llm):
    endpoint = scripted("http://local.test/v1")
    endpoint.reply(307, headers={"location": "https://openrouter.ai/api/v1/chat/completions"})
    with pytest.raises(RuntimeError):
        call_llm("hello", model="local/Acme/Local-4B", retry_deadline=0)
    assert len(endpoint.calls) == 1
    assert not fake_llm.requests


@pytest.fixture
def local_default(local_backend, monkeypatch):
    monkeypatch.setenv("OVERMIND_LOCAL_LLM_MODELS", "Acme/Local-4B")
    monkeypatch.setenv("OVERMIND_LOCAL_DEFAULT_MODEL", "Acme/Local-4B")


def test_local_default_structured_and_tool_calls(local_default, fake_llm):
    text, _ = call_llm("hello", response_format=Answer, retry_deadline=0)
    assert Answer.model_validate_json(text)
    messages = [{"role": "user", "content": "hello"}]
    call_llm_tools(messages, [], retry_deadline=0)
    stream_llm_tools(messages, [])
    assert len(fake_llm.requests) == 3
    assert all(r.url == "http://local.test/v1/chat/completions" for r in fake_llm.requests)
    assert all(r.model == "Acme/Local-4B" for r in fake_llm.requests)


def test_local_default_judge_uses_local_identity_and_no_catalog(local_default, fake_llm):
    judge = resolve_judge("")
    assert judge.model_name == "local/Acme/Local-4B"
    assert judge.family == "local"
    assert judge_picker_models() == [judge.model_name]
    assert model_limits(judge.model_name).context_window is None
    result = invoke_judge("hello", response_format=Answer, judge=judge)
    assert isinstance(result.parsed, Answer)
    assert result.stats["context"]["model"] == judge.model_name
    assert result.stats["context"]["status"] == "unknown"
    assert not fake_llm.catalog_reads
    assert len(fake_llm.requests) == 1


def test_local_default_preserves_research_and_workshop_routes(local_default, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "cloud-secret")
    assert resolve_model(TaskType.DEFAULT) == "local/Acme/Local-4B"
    assert all(
        not m.startswith("local/")
        for task in (TaskType.RESEARCH_AGENT, TaskType.WORKSHOP_AGENT)
        for m in model_chain(task)
    )


def test_invalid_local_default_never_uses_cloud(local_default, monkeypatch, fake_llm):
    monkeypatch.setenv("OVERMIND_LOCAL_DEFAULT_MODEL", "unlisted")
    monkeypatch.setenv("OPENROUTER_API_KEY", "cloud-secret")
    with pytest.raises(RuntimeError, match="OVERMIND_LOCAL_DEFAULT_MODEL"):
        call_llm("hello", retry_deadline=0)
    assert not fake_llm.requests


def test_hybrid_default_preserves_explicit_cloud_route(local_default, monkeypatch, fake_llm):
    monkeypatch.setenv("OPENROUTER_API_KEY", "cloud-secret")
    call_llm("hello", model="gpt-5-mini", retry_deadline=0)
    [request] = fake_llm.requests
    assert request.url == "https://openrouter.ai/api/v1/chat/completions"


@pytest.mark.parametrize("endpoint", ["systemone", "chat/completions"])
def test_cloud_decision_transport_rejects_local_model_before_provider_call(
    local_default, monkeypatch, scripted, endpoint
):
    from overbae.core import decisions

    monkeypatch.setenv("OPENROUTER_API_KEY", "cloud-secret")
    upstream = scripted("https://openrouter.ai/api/v1")
    upstream.reply(400, json_body={"error": {"message": "wrong provider"}})
    body = {"model": "local/Acme/Local-4B", "state": "private"}
    with pytest.raises(decisions.DecisionError, match="unsupported_protocol"):
        decisions.post_request(body, remaining=1, endpoint=endpoint)
    with pytest.raises(decisions.DecisionError, match="unsupported_protocol"):
        decisions.request_once(body, endpoint=endpoint)
    assert not upstream.calls


def test_local_chat_model_is_not_a_typed_decision_model(local_default, fake_llm):
    from overbae.core import decisions

    question = decisions.ChoiceQuestion(instructions="Choose", criteria={"a": "A", "b": "B"})
    with pytest.raises(decisions.DecisionError, match="unsupported_protocol"):
        decisions.decide(
            "private",
            {"q": question},
            project_id="p",
            workload="test",
            contract="test",
            model="local/Acme/Local-4B",
        )
    assert not fake_llm.decisions

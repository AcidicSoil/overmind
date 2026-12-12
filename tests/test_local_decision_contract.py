import asyncio
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest
from conftest import frozen_dataset
from factories import make_matrix_row, make_project, make_user

from overbae.core.decisions import ChoiceQuestion, DecisionError, decide
from overbae.core.model_registry import TaskType, decision_model, model_chain
from overbae.innermind import generation, runs
from overbae.innermind.trajectory import PathJudgeEvaluator
from overbae.models import EvalRun, EvalSet, Span
from overbae.services import experiment_assets
from overbae.services.codebase import task_type

pytestmark = pytest.mark.covers("llm-gateway")


@pytest.fixture
def decision_wire(monkeypatch):
    calls, replies = [], []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers.get("Authorization"), body))
            status, payload = replies.pop(0)
            if callable(payload):
                payload = payload(body)
            data = json.dumps(payload).encode()
            self.send_response(status)
            if status == 307:
                self.send_header("Location", payload["location"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setenv("OVERMIND_LOCAL_DECISION_URL", url)
    monkeypatch.setenv("OVERMIND_LOCAL_DECISION_MODELS", "native-fixture")
    monkeypatch.setenv("OVERMIND_LOCAL_DECISION_API_KEY", "local-fixture-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    try:
        yield calls, replies, url
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def payload(**changes):
    return {
        "model": "native-fixture",
        "id": "fixture-id",
        "answers": {
            "q": {
                "type": "choice",
                "choice": "yes",
                "probabilities": {"yes": 0.8, "no": 0.2},
                "confidence": 0.6,
            }
        },
        "usage": {"input_tokens": 12, "output_tokens": 2},
        **changes,
    }


def ask(**kwargs):
    return decide(
        "Evidence",
        {
            "q": ChoiceQuestion(
                instructions="Is this supported?",
                criteria={"yes": "Supported", "no": "Not supported"},
            )
        },
        project_id="local-contract",
        workload="test",
        contract="test",
        model="local/native-fixture",
        **kwargs,
    )


def test_native_decision_returns_provider_probabilities_and_identity(decision_wire):
    calls, replies, _ = decision_wire
    replies.append((200, payload()))
    result = ask(use_cache=False)
    assert result.answers["q"].probabilities == {"yes": 0.8, "no": 0.2}
    assert result.answers["q"].confidence == 0.6
    assert result.stats["served_model"] == "local/native-fixture"
    assert result.stats["attempts"][0]["provider"] == "local"
    assert result.stats["response_cost"] is None
    assert result.stats["prompt_tokens"] == 12
    assert calls == [
        (
            "/v1/systemone",
            "Bearer local-fixture-key",
            {
                "model": "native-fixture",
                "state": "Evidence",
                "questions": {
                    "q": {
                        "type": "choice",
                        "instructions": "Is this supported?",
                        "criteria": {"yes": "Supported", "no": "Not supported"},
                    }
                },
            },
        )
    ]


@pytest.mark.parametrize("fault", ["model", "probabilities", "coverage", "redirect", "unavailable"])
def test_native_decision_rejects_invalid_or_failed_provider_without_fallback(
    decision_wire, monkeypatch, fault
):
    calls, replies, url = decision_wire
    monkeypatch.setenv("OPENROUTER_API_KEY", "cloud-fixture-key")
    answer = payload()
    status = 200
    if fault == "model":
        answer["model"] = "native-fixture-other"
    elif fault == "probabilities":
        answer["answers"]["q"]["probabilities"]["yes"] = 0.9
    elif fault == "coverage":
        answer["answers"] = {}
    elif fault == "redirect":
        status, answer = 307, {"location": url + "/unexpected"}
    else:
        status, answer = 503, {}
    replies.append((status, answer))
    with pytest.raises(DecisionError) as error:
        ask(use_cache=False)
    assert error.value.reason == (
        "invalid_response" if status == 200 else f"provider_http_{status}"
    )
    assert not error.value.answers
    assert len(calls) == 1


def test_native_decision_is_not_enabled_by_chat_configuration(decision_wire, monkeypatch):
    calls, _, _ = decision_wire
    monkeypatch.delenv("OVERMIND_LOCAL_DECISION_MODELS")
    monkeypatch.setenv("OVERMIND_LOCAL_LLM_MODELS", "native-fixture")
    with pytest.raises(DecisionError, match="unsupported_protocol"):
        ask(use_cache=False)
    assert not calls


def test_native_decisions_do_not_reuse_unpinned_local_results_or_invent_usage(decision_wire):
    calls, replies, _ = decision_wire
    first = payload(usage={})
    second = payload(usage={})
    second["answers"]["q"].update(
        choice="no", probabilities={"yes": 0.1, "no": 0.9}, confidence=0.8
    )
    replies.extend([(200, first), (200, second)])
    result = ask()
    next_result = ask()
    assert result.answers["q"].choice == "yes"
    assert next_result.answers["q"].choice == "no"
    assert len(calls) == 2
    for item in (result, next_result):
        assert item.stats["prompt_tokens"] is None
        assert item.stats["completion_tokens"] is None
        assert item.stats["response_cost"] is None


@pytest.fixture
def selected_local_decision(decision_wire, monkeypatch):
    monkeypatch.setenv("OVERMIND_LOCAL_DEFAULT_DECISION_MODEL", "native-fixture")
    monkeypatch.setenv("OPENROUTER_API_KEY", "cloud-fixture-key")
    return decision_wire


def native_answer(body, choice, confidence=0.95):
    return payload(
        answers={
            key: {
                "type": "choice",
                "choice": choice,
                "confidence": confidence,
                "probabilities": {
                    option: float(option == choice) for option in question["criteria"]
                },
            }
            for key, question in body["questions"].items()
        }
    )


@pytest.mark.covers("recommendations")
@pytest.mark.parametrize("fault", ["low-confidence", "unavailable", "revoked"])
def test_local_capability_judge_never_resolves_uncertainty_in_cloud(
    selected_local_decision, monkeypatch, fake_llm, fault
):
    calls, replies, _ = selected_local_decision
    capability = SimpleNamespace(
        id="local-capability",
        project_id="local-project",
        description="Route support requests",
        decision_logic="Choose a queue",
        policy_markdown="",
        model="",
        input_schema={},
        output_fields={},
        improvement_metadata={
            "system_prompt": "Classify requests",
            "capability_card": {"task": "Route requests"},
        },
    )
    if fault == "low-confidence":
        replies.append((200, lambda body: native_answer(body, "classification", 0.2)))
    elif fault == "unavailable":
        replies.append((503, {}))
    else:
        monkeypatch.delenv("OVERMIND_LOCAL_DECISION_MODELS")
    assert task_type.classify_capability_task(capability) == "unknown"
    assert len(calls) == (0 if fault == "revoked" else 1)
    assert not fake_llm.requests and not fake_llm.decisions


@pytest.mark.covers("recommendations")
def test_local_capability_judge_uses_native_decisions_without_stale_cache(
    selected_local_decision, fake_llm
):
    calls, replies, _ = selected_local_decision
    capability = SimpleNamespace(
        id="local-capability-success",
        project_id="local-project",
        description="Route support requests",
        decision_logic="Choose a queue",
        policy_markdown="",
        model="",
        input_schema={},
        output_fields={},
        improvement_metadata={
            "system_prompt": "Classify requests",
            "capability_card": {"task": "Route requests"},
        },
    )
    replies.extend(
        [
            (200, lambda body: native_answer(body, "classification")),
            (200, lambda body: native_answer(body, "summarization")),
        ]
    )
    assert task_type.classify_capability_task(capability) == "classification"
    assert task_type.classify_capability_task(capability) == "summarization"
    assert len(calls) == 2
    assert not fake_llm.requests and not fake_llm.decisions


@pytest.mark.django_db(transaction=True)
@pytest.mark.covers("metrics-math")
def test_local_eval_run_pins_decision_and_never_sends_low_score_to_cloud(
    selected_local_decision, monkeypatch, fake_llm
):
    calls, replies, _ = selected_local_decision
    project = make_project()
    dataset = frozen_dataset(project, [{"input": "question", "expected_output": "wrong answer"}])
    run = runs.create_run(
        project=project,
        name="local pinned",
        cell=dataset.active_cell,
        mode=EvalRun.Mode.RECORDED,
        matrix=[make_matrix_row(project).snapshot()],
        judge_model="claude-haiku-4-5",
    )
    assert run.judge_context["decision_model"] == "local/native-fixture"
    monkeypatch.delenv("OVERMIND_LOCAL_DEFAULT_DECISION_MODEL")
    replies.append((200, lambda body: native_answer(body, "no")))
    assert runs.start(run.pk) == "score"
    published = []
    generation.dispatch(lambda *_: None, lambda run_id, token: published.append(token))
    assert runs.score(run.pk, published[-1])
    score = run.scores.get()
    assert score.score == 0
    assert score.metrics["Answers the question"]["verdict"] == "no"
    decision = score.metrics["Answers the question"]["decision"]
    assert decision["model"] == "local/native-fixture"
    assert decision["probabilities"] == {"yes": 0.0, "partial": 0.0, "no": 1.0}
    assert decision["confidence"] == 0.95
    assert decision["usage"]["attempts"][0]["request_id"] == "fixture-id"
    assert calls[0][2]["model"] == "native-fixture"
    assert len(calls) == 1
    assert not fake_llm.requests and not fake_llm.decisions
    run.refresh_from_db()
    assert run.judge_context["decision_model"] == "local/native-fixture"


@pytest.mark.covers("metrics-math")
def test_low_local_trajectory_score_does_not_call_cloud(selected_local_decision, fake_llm):
    calls, replies, _ = selected_local_decision
    root = Span(
        span_id="root",
        project_id="local-project",
        attributes={"output": "wrong"},
        eval_attributes={"intent": "answer the question"},
    )
    step = Span(
        span_id="step",
        parent_span_id="root",
        name="answer",
        attributes={"input": "question", "output": "wrong"},
    )
    replies.append((200, lambda body: native_answer(body, "no")))
    metric = asyncio.run(PathJudgeEvaluator().score([root, step]))
    assert metric.score == 0
    assert len(calls) == 1
    assert not fake_llm.requests and not fake_llm.decisions


@pytest.mark.django_db
@pytest.mark.covers("state-machines")
def test_benchmark_suite_pins_local_decision_without_changing_cloud_explanations(
    selected_local_decision, monkeypatch
):
    user = make_user()
    project = make_project(member=user)
    suite = EvalSet.objects.create(project=project, name="suite")
    suite.rows.add(make_matrix_row(project))
    spec = {"eval_set": str(suite.pk), "judge_model": "claude-haiku-4-5"}
    local = experiment_assets.publish(
        project, user, kind="suite", name="local", specification=spec, request_key="local-suite"
    )
    assert local.definition["decision_model"] == "local/native-fixture"
    assert local.definition["explanation_models"] == []
    monkeypatch.delenv("OVERMIND_LOCAL_DEFAULT_DECISION_MODEL")
    same = experiment_assets.publish(
        project, user, kind="suite", name="local", specification=spec, request_key="local-suite"
    )
    assert same.pk == local.pk
    assert same.definition["decision_model"] == "local/native-fixture"
    cloud = experiment_assets.publish(
        project, user, kind="suite", name="cloud", specification=spec, request_key="cloud-suite"
    )
    assert cloud.definition["decision_model"] == decision_model().slug
    assert cloud.definition["explanation_models"] == model_chain(TaskType.EVAL_EXPLANATION)

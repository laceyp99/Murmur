import hashlib
import json
from math import ceil
from types import SimpleNamespace

import pytest
from httpx import ConnectTimeout, ReadTimeout

from src import llm_postprocess
from src.config import DEFAULT_OLLAMA_MODEL_NAME, DEFAULT_OLLAMA_TIMEOUT_SECONDS
from src.llm_postprocess import (
    CLEANUP_VERSION,
    CONTEXT_SIZE,
    DEFAULT_SYSTEM_PROMPT,
    FEW_SHOT_MESSAGES,
    OLLAMA_CONNECT_TIMEOUT_SECONDS,
    OLLAMA_UNREACHABLE_RETRY_SECONDS,
    OLLAMA_WARMUP_TIMEOUT_SECONDS,
    VOCABULARY_HEADER,
    CleanupResult,
    LLMPostProcessor,
    OllamaClient,
    check_ollama_connection,
    strip_invented_greeting,
)
from src.observations import observe_transcription

MODEL_NAME = DEFAULT_OLLAMA_MODEL_NAME
TIMEOUT_SECONDS = float(DEFAULT_OLLAMA_TIMEOUT_SECONDS)


@pytest.mark.parametrize(
    ("response", "text", "expected_code"),
    [
        ("Private sentence.", "Private sentence.", "cleanup_applied"),
        ("", "Private sentence.", "cleanup_output_rejected"),
        (
            RuntimeError("Private sentence."),
            "Private sentence.",
            "cleanup_request_failed",
        ),
        (TimeoutError("Private sentence."), "Private sentence.", "cleanup_timeout"),
        ("unused", " ", "cleanup_empty"),
        ("unused", "private " * 20000, "cleanup_context_skip"),
    ],
    ids=["unchanged", "rejected", "failed", "timeout", "empty", "context"],
)
def test_cleanup_observes_source_outcomes_without_content(
    response, text, expected_code
):
    class Client:
        model_name = "actual-model"

        def chat(self, *args, **kwargs):
            if isinstance(response, Exception):
                raise response
            return response

    processor = LLMPostProcessor(Client())
    events = []
    with observe_transcription(events.append):
        result = processor.process(text)
    assert result.text == text.strip()
    assert len(events) == 1
    event = events[0]
    assert result.status == event["outcome"]
    assert event["code"] == expected_code
    assert event["stage"] == "llm_cleanup"
    assert event["seconds"] >= 0
    assert event["metadata"] == {
        "cleanup_model": "actual-model",
        "cleanup_enabled": True,
    }
    assert "private" not in repr(event).lower()


def test_cleanup_transport_timeout_is_classified_without_exception_message():
    from httpx import ReadTimeout

    class Client:
        def chat(self, *args, **kwargs):
            raise ReadTimeout("secret text")

    events = []
    with observe_transcription(events.append):
        assert LLMPostProcessor(Client()).process("Secret text.").text == "Secret text."
    assert events[0]["category"] == "error"
    assert events[0]["code"] == "cleanup_timeout"
    assert "secret" not in repr(events).lower()


class ScriptedClient:
    """Raise or return each scripted response in turn, counting chat calls."""

    model_name = "actual-model"

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = 0

    def chat(self, *args, **kwargs):
        self.calls += 1
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.mark.parametrize(
    "error",
    [ConnectionError("refused"), ConnectTimeout("no answer")],
    ids=["refused", "connect-timeout"],
)
def test_unreachable_host_skips_cleanup_until_retry_window_passes(monkeypatch, error):
    now = [100.0]
    monkeypatch.setattr(llm_postprocess.time, "monotonic", lambda: now[0])
    client = ScriptedClient(error, "Cleaned.")
    processor = LLMPostProcessor(client)

    events = []
    with observe_transcription(events.append):
        first = processor.process("Private text.")
        now[0] += OLLAMA_UNREACHABLE_RETRY_SECONDS - 1
        second = processor.process("Private text.")
        now[0] += 1
        third = processor.process("Private text.")

    assert [first.status, second.status, third.status] == [
        "failed",
        "failed",
        "success",
    ]
    assert second.text == "Private text."
    assert client.calls == 2
    assert [event["code"] for event in events] == [
        "cleanup_unreachable",
        "cleanup_unreachable_skip",
        "cleanup_applied",
    ]
    assert "private" not in repr(events).lower()


def test_slow_response_is_not_remembered_as_unreachable():
    client = ScriptedClient(ReadTimeout("slow"), "Cleaned.")
    processor = LLMPostProcessor(client)

    assert processor.process("Text.").status == "failed"
    assert processor.process("Text.").status == "success"
    assert client.calls == 2


def test_cleanup_observer_failure_preserves_accepted_output():
    class Client:
        def chat(self, *args, **kwargs):
            return "Edited sentence."

    def broken(event):
        raise RuntimeError("observer failure")

    with observe_transcription(broken):
        assert (
            LLMPostProcessor(Client()).process("Original sentence.").text
            == "Edited sentence."
        )


def test_baseline_messages_match_evaluated_prompt_artifact_exactly():
    # Pins the prompt without user vocabulary; personal lines come from
    # user_vocab.json and are rendered under VOCABULARY_HEADER at runtime.
    processor = LLMPostProcessor(client=object())
    messages = processor.build_messages("{{input}}")
    serialized = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))

    assert hashlib.sha256(serialized.encode()).hexdigest() == (
        "c059ca4ccb772a5367e04ff1816dd797aaa64fc8b3db35c58895bfa736e5a95a"
    )


@pytest.mark.parametrize(
    ("dictation", "output", "expected"),
    [
        (
            "My name is Jordan and I teach the evening class",
            "Hi Pat,\n\nMy name is Jordan and I teach the evening class.",
            "My name is Jordan and I teach the evening class.",
        ),
        (
            "Hey Pat thanks for the notes",
            "Hey Pat,\n\nThanks for the notes.",
            "Hey Pat,\n\nThanks for the notes.",
        ),
        (
            "I saw you handed in your work",
            "Hi,\n\nI saw you handed in your work.",
            "I saw you handed in your work.",
        ),
        (
            "High trainees just following up",
            "Hi trainees,\n\nJust following up.",
            "Hi trainees,\n\nJust following up.",
        ),
        (
            "Pete Salina just following up",
            "Hey Selena,\n\nJust following up.",
            "Hey Selena,\n\nJust following up.",
        ),
        (
            "I think this is funny",
            "Hi Pat, I think this is funny.",
            "I think this is funny.",
        ),
        (
            "My name is Pat Lacey",
            "Hi Pat Lacey,\n\nMy name is Pat Lacey.",
            "Hi Pat Lacey,\n\nMy name is Pat Lacey.",
        ),
        (
            "Um hey Pat can you check the build",
            "Hey Pat,\n\nCan you check the build?",
            "Hey Pat,\n\nCan you check the build?",
        ),
        (
            "Hey uh Pat thanks",
            "Hey Pat,\n\nThanks.",
            "Hey Pat,\n\nThanks.",
        ),
        (
            "Hey chat I'm Pat and I run the Tuesday group",
            "Hey Pat,\n\nI'm Pat and I run the Tuesday group.",
            "I'm Pat and I run the Tuesday group.",
        ),
        (
            "High Pat quick note",
            "Hi Pat,\n\nQuick note.",
            "Hi Pat,\n\nQuick note.",
        ),
        (
            "Good morning Pat quick note",
            "Good morning Pat,\n\nQuick note.",
            "Good morning Pat,\n\nQuick note.",
        ),
        (
            "Good, Pat here, just confirming Tuesday",
            "Hi Pat,\n\nGood, Pat here, just confirming Tuesday.",
            "Good, Pat here, just confirming Tuesday.",
        ),
        (
            "I told him the plan is fine",
            "Hi,\n\nI told him the plan is fine.",
            "I told him the plan is fine.",
        ),
        (
            "That is a good idea let's go",
            "Hi,\n\nThat is a good idea. Let's go.",
            "That is a good idea. Let's go.",
        ),
        (
            "Um hi just checking in",
            "Hi,\n\nJust checking in.",
            "Hi,\n\nJust checking in.",
        ),
        ("Hi pat", "Hi Pat,", "Hi Pat,"),
        ("Thanks again", "Hi Pat,", "Hi Pat,"),
        (
            "Patricia thanks again",
            "Hi Patricia,\n\nThanks again.",
            "Hi Patricia,\n\nThanks again.",
        ),
    ],
    ids=[
        "self-intro",
        "dictated",
        "bare",
        "misheard-greeting",
        "other-name",
        "inline",
        "unlisted-full-name",
        "dictated-after-filler",
        "dictated-filler-before-name",
        "assistant-kickoff",
        "dictated-misheard",
        "dictated-good-morning",
        "lone-good-is-not-a-greeting",
        "bare-with-him-later",
        "bare-with-good-later",
        "bare-dictated-after-filler",
        "only-greeting-dictated",
        "only-greeting",
        "longer-name",
    ],
)
def test_strip_invented_greeting(dictation, output, expected):
    assert strip_invented_greeting(dictation, output, ["Pat"]) == expected


@pytest.mark.parametrize("filler", ["hmm", "yeah", "like", "um", "uh", "uhm"])
@pytest.mark.parametrize("greeting", ["Hey Pat", "Hi"])
def test_strip_invented_greeting_preserves_greeting_after_filler(filler, greeting):
    dictation = f"{filler}, {greeting} just checking in"
    output = f"{greeting},\n\nJust checking in."

    assert strip_invented_greeting(dictation, output, ["Pat"]) == output


def test_strip_invented_greeting_non_latin_name_does_not_match_any_word():
    output = "Hi Pat,\n\nHi everyone, I am new."

    assert strip_invented_greeting("Hi everyone I am new", output, ["Pat", "张伟"]) == (
        "Hi everyone, I am new."
    )


def test_llm_post_processor_strips_invented_greeting_to_speaker():
    fake_client = FakeOllamaPackageClient({"response": "ignored"})
    fake_client.chat_response = {
        "message": {"content": "Hi Pat,\n\nMy name is Jordan."},
        "done": True,
        "done_reason": "stop",
    }
    processor = LLMPostProcessor(
        client=OllamaClient(
            endpoint="http://localhost:11434",
            model_name=MODEL_NAME,
            client=fake_client,
        ),
        speaker_names=["Pat"],
    )

    assert processor.process("my name is Jordan").text == "My name is Jordan."


class FakeOllamaPackageClient:
    def __init__(self, response):
        self.response = response
        self.calls = []
        self.list_response = {"models": []}
        self.chat_response = {
            "message": {"content": ""},
            "done": True,
            "done_reason": "stop",
        }

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return self.response

    def list(self):
        return self.list_response

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return self.chat_response


def test_ollama_client_uses_short_connect_timeout_and_configured_read_timeout():
    client = OllamaClient(
        endpoint="http://localhost:11434",
        model_name=MODEL_NAME,
        timeout=10.0,
    )

    timeout = client._client._client.timeout
    assert timeout.connect == OLLAMA_CONNECT_TIMEOUT_SECONDS
    assert timeout.read == 10.0
    # A cold model load in the background must outlive a short dictation limit.
    warmup_timeout = client._warmup_client._client.timeout
    assert warmup_timeout.connect == OLLAMA_WARMUP_TIMEOUT_SECONDS
    assert warmup_timeout.read == OLLAMA_WARMUP_TIMEOUT_SECONDS


def test_ollama_client_warm_uses_warmup_client():
    class FailingClient:
        def list(self):
            raise AssertionError("warmup must not use the dictation client")

        def chat(self, **kwargs):
            raise AssertionError("warmup must not use the dictation client")

    client = OllamaClient(
        endpoint="http://localhost:11434",
        model_name=MODEL_NAME,
        timeout=TIMEOUT_SECONDS,
    )
    warmup_client = FakeOllamaPackageClient(None)
    warmup_client.list_response = {"models": [{"name": MODEL_NAME}]}
    client._client = FailingClient()
    client._warmup_client = warmup_client

    assert client.warm() is True
    assert warmup_client.calls[0]["keep_alive"] == "10m"


def test_ollama_warmup_loads_the_context_size_cleanup_requests():
    # A context size mismatch makes Ollama reload the model on the next call.
    warmup_client = FakeOllamaPackageClient(None)
    warmup_client.list_response = {"models": [{"name": MODEL_NAME}]}
    dictation_client = FakeOllamaPackageClient(None)
    dictation_client.chat_response = {
        "message": {"content": "Cleaned."},
        "done": True,
        "done_reason": "stop",
    }
    client = OllamaClient(
        endpoint="http://localhost:11434",
        model_name=MODEL_NAME,
        timeout=TIMEOUT_SECONDS,
    )
    client._warmup_client = warmup_client
    client._client = dictation_client

    client.warm()
    client.chat([{"role": "user", "content": "hi"}])

    [warm_call] = warmup_client.calls
    [cleanup_call] = dictation_client.calls
    assert warm_call["options"]["num_ctx"] == cleanup_call["options"]["num_ctx"]


def test_ollama_client_generate_uses_model_and_options():
    fake_client = FakeOllamaPackageClient({"response": "Cleaned output."})
    client = OllamaClient(
        endpoint="http://localhost:11434",
        model_name=MODEL_NAME,
        timeout=TIMEOUT_SECONDS,
        client=fake_client,
    )

    result = client.generate(
        "input text", max_tokens=42, temperature=0.0, system="system"
    )

    assert result == "Cleaned output."
    assert fake_client.calls == [
        {
            "model": MODEL_NAME,
            "prompt": "input text",
            "system": "system",
            "options": {
                "temperature": 0.0,
                "num_predict": 42,
            },
        }
    ]


def test_ollama_client_generate_extracts_object_response():
    fake_client = FakeOllamaPackageClient(SimpleNamespace(response="Object response."))
    client = OllamaClient(
        endpoint="http://localhost:11434",
        model_name=MODEL_NAME,
        client=fake_client,
    )

    assert client.generate("input text") == "Object response."


def test_ollama_client_chat_uses_messages_and_options():
    fake_client = FakeOllamaPackageClient({"response": "ignored"})
    fake_client.chat_response = {
        "message": {"content": "Cleaned output."},
        "done": True,
        "done_reason": "stop",
    }
    client = OllamaClient(
        endpoint="http://localhost:11434",
        model_name=MODEL_NAME,
        timeout=TIMEOUT_SECONDS,
        client=fake_client,
    )

    result = client.chat(
        [{"role": "user", "content": "input text"}],
        max_tokens=42,
        temperature=0.0,
    )

    assert result == "Cleaned output."
    assert fake_client.calls == [
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "input text"}],
            "stream": False,
            "think": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.0,
                "num_predict": 42,
                "num_ctx": CONTEXT_SIZE,
            },
        }
    ]


def test_llm_post_processor_builds_exact_evaluated_messages_and_returns_cleaned_text():
    fake_client = FakeOllamaPackageClient({"response": "ignored"})
    fake_client.chat_response = {
        "message": {"content": "The report is ready. Please review it tomorrow."},
        "done": True,
        "done_reason": "stop",
    }
    processor = LLMPostProcessor(
        client=OllamaClient(
            endpoint="http://localhost:11434",
            model_name=MODEL_NAME,
            client=fake_client,
        ),
    )

    raw_transcript = "  The report is ready. Please review it tomorrow.  "
    result = processor.process(raw_transcript)

    assert result == CleanupResult(
        "The report is ready. Please review it tomorrow.", "success"
    )
    messages = fake_client.calls[0]["messages"]
    assert hashlib.sha256(messages[0]["content"].encode()).hexdigest() == (
        "28fde1a6051a6b9ae82d6970bf6502d2e7833084147bc6ddd055111487d089c6"
    )
    assert messages[1:-1] == FEW_SHOT_MESSAGES
    assert messages[-1] == {
        "role": "user",
        "content": "The report is ready. Please review it tomorrow.",
    }


def test_cleanup_prompt_changes_require_cleanup_version_bump():
    # If this fails after a prompt edit, bump CLEANUP_VERSION and pin both here.
    prompt_hash = hashlib.sha256(
        json.dumps([DEFAULT_SYSTEM_PROMPT, FEW_SHOT_MESSAGES]).encode("utf-8")
    ).hexdigest()[:12]
    assert (CLEANUP_VERSION, prompt_hash) == ("v4", "bff965774328")


def test_llm_post_processor_renders_vocab_under_header_in_system_message():
    processor = LLMPostProcessor(
        client=object(),
        user_vocab=["People: Nora (Norah).", "Tools: Murmur (murmer)."],
    )

    messages = processor.build_messages("  raw transcript  ")

    assert DEFAULT_SYSTEM_PROMPT.endswith(f"\n\n{VOCABULARY_HEADER}")
    assert messages[0]["content"] == (
        f"{DEFAULT_SYSTEM_PROMPT}\n- People: Nora (Norah).\n- Tools: Murmur (murmer)."
    )
    assert messages[1:-1] == FEW_SHOT_MESSAGES
    assert messages[-1] == {"role": "user", "content": "raw transcript"}


def test_llm_post_processor_drops_vocab_header_without_vocab():
    messages = LLMPostProcessor(client=object()).build_messages("raw transcript")

    assert VOCABULARY_HEADER not in messages[0]["content"]
    assert DEFAULT_SYSTEM_PROMPT.startswith(messages[0]["content"])
    assert not messages[0]["content"].endswith("\n")


def test_llm_post_processor_context_budget_boundary():
    max_tokens = 256
    at_limit = [{"role": "user", "content": "a" * ((3686 - max_tokens) * 4)}]
    over_limit = [{"role": "user", "content": at_limit[0]["content"] + "a"}]

    assert LLMPostProcessor._estimate_tokens(at_limit) == 3686 - max_tokens
    assert LLMPostProcessor._fits_context(at_limit, max_tokens) is True
    assert LLMPostProcessor._fits_context(over_limit, max_tokens) is False


@pytest.mark.parametrize("response_kind", ["dict", "sdk"])
@pytest.mark.parametrize(
    ("done", "done_reason"),
    [
        (True, "stop"),
        (True, "length"),
        (True, "unknown"),
        (True, None),
        (False, "stop"),
        (False, "length"),
        (False, None),
    ],
)
def test_llm_post_processor_requires_a_normal_completion(
    response_kind, done, done_reason, capsys
):
    original = "Invoice is $100, due May 5."
    content = "Invoice is $100."
    if response_kind == "dict":
        response = {
            "message": {"content": content},
            "done": done,
            "done_reason": done_reason,
        }
    else:
        from ollama import ChatResponse, Message

        response = ChatResponse(
            message=Message(role="assistant", content=content),
            done=done,
            done_reason=done_reason,
        )

    class ResponseClient:
        def __init__(self):
            self.calls = []

        def chat(self, **kwargs):
            self.calls.append(kwargs)
            return response

    client = ResponseClient()
    processor = LLMPostProcessor(
        OllamaClient("http://localhost:11434", MODEL_NAME, client=client)
    )

    result = processor.process(original)

    if done is True and done_reason == "stop":
        assert result == CleanupResult(content, "success")
    else:
        assert result == CleanupResult(original, "failed")
    assert len(client.calls) == 1
    output = capsys.readouterr().out
    assert "Invoice" not in output
    if done is not True or done_reason != "stop":
        assert "Ollama post-processing failed" in output


@pytest.mark.parametrize("response_kind", ["dict", "object-mapping", "sdk"])
@pytest.mark.parametrize(
    "content",
    [None, 0, False, 1.5, {"private": "response"}, ["private response"], b"private"],
    ids=["null", "integer", "boolean", "float", "mapping", "list", "bytes"],
)
def test_llm_post_processor_preserves_transcript_for_non_string_content(
    response_kind, content, capsys
):
    if response_kind == "dict":
        response = {
            "message": {"content": content},
            "done": True,
            "done_reason": "stop",
        }
    elif response_kind == "object-mapping":
        response = SimpleNamespace(
            message={"content": content}, done=True, done_reason="stop"
        )
    else:
        from ollama import ChatResponse, Message

        # Exercise malformed SDK objects without Pydantic coercing the content.
        response = ChatResponse(
            message=Message.model_construct(role="assistant", content=content),
            done=True,
            done_reason="stop",
        )

    fake_client = FakeOllamaPackageClient({"response": "ignored"})
    fake_client.chat_response = response
    processor = LLMPostProcessor(
        OllamaClient("http://localhost:11434", MODEL_NAME, client=fake_client)
    )
    original = "Invoice is $100, due May 5."

    assert processor.process(original).text == original
    assert len(fake_client.calls) == 1
    output = capsys.readouterr().out
    assert "using original transcript" in output
    assert "Invoice" not in output
    assert "private" not in output


@pytest.mark.parametrize(
    ("done", "done_reason"),
    [(True, None), (False, "stop"), (None, "stop")],
)
def test_llm_post_processor_requires_present_completion_fields(
    done, done_reason, capsys
):
    response = {"message": {"content": "Invoice is $100."}}
    if done is not None:
        response["done"] = done
    if done_reason is not None:
        response["done_reason"] = done_reason

    class ResponseClient:
        def chat(self, **kwargs):
            return response

    original = "Invoice is $100, due May 5."
    processor = LLMPostProcessor(
        OllamaClient("http://localhost:11434", MODEL_NAME, client=ResponseClient())
    )

    assert processor.process(original).text == original
    assert "Ollama post-processing failed" in capsys.readouterr().out


def test_llm_post_processor_skips_90_distinct_invoices_when_full_allowance_does_not_fit():
    class CapturingClient:
        def __init__(self):
            self.calls = []

        def chat(self, **kwargs):
            self.calls.append(kwargs)
            return "unused"

    transcript = "\n".join(
        f"Invoice {number:04d}: total $100.00, due May 5, 2026."
        for number in range(1, 91)
    )
    client = CapturingClient()
    processor = LLMPostProcessor(client=client)

    assert processor.process(transcript) == CleanupResult(transcript, "skipped")
    assert client.calls == []


@pytest.mark.parametrize(
    ("transcript", "expected_budget"),
    [("a" * 5000, 1250), ("word " * 500, 1500)],
    ids=["character-dense", "long-multiword"],
)
def test_llm_post_processor_allows_output_budget_over_1024_when_it_fits(
    transcript, expected_budget
):
    class CapturingClient:
        def __init__(self):
            self.calls = []

        def chat(self, messages, **kwargs):
            self.calls.append((messages, kwargs))
            return "Cleaned transcript."

    client = CapturingClient()
    processor = LLMPostProcessor(client=client)
    assert processor.process(transcript).text == "Cleaned transcript."

    assert client.calls[0][1]["max_tokens"] == expected_budget


def test_llm_post_processor_context_boundary_controls_request_through_process():
    class CapturingClient:
        def __init__(self):
            self.calls = []

        def chat(self, messages, **kwargs):
            self.calls.append(kwargs)
            return "A cleaned transcript."

    client = CapturingClient()
    processor = LLMPostProcessor(client=client)

    low, high = 1, 40000
    while low < high:
        middle = (low + high + 1) // 2
        if processor._fits_context(
            processor.build_messages("a" * middle), max(ceil(middle / 4), 64)
        ):
            low = middle
        else:
            high = middle - 1
    boundary_size = low
    boundary_text = "a" * boundary_size
    expected_budget = max(ceil(boundary_size / 4), 64)

    assert processor.process(boundary_text).text == "A cleaned transcript."
    assert len(client.calls) == 1
    assert client.calls[0]["max_tokens"] == expected_budget

    assert processor.process("a" * (boundary_size + 1)).text == "a" * (
        boundary_size + 1
    )
    assert len(client.calls) == 1


def test_llm_post_processor_skips_oversize_input_without_calling_client(capsys):
    private_text = "private dictated phrase " * 1000
    fake_client = FakeOllamaPackageClient({"response": "ignored"})
    processor = LLMPostProcessor(
        client=OllamaClient(
            endpoint="http://localhost:11434",
            model_name=MODEL_NAME,
            client=fake_client,
        )
    )

    assert processor.process(private_text).text == private_text.strip()
    assert fake_client.calls == []
    stdout = capsys.readouterr().out
    assert (
        "cleanup skipped because the estimated request exceeded the context budget"
        in stdout
    )
    assert "private dictated phrase" not in stdout


def test_llm_post_processor_returns_original_text_on_failure():
    class FailingClient:
        def chat(self, *args, **kwargs):
            raise RuntimeError("connection failed")

    processor = LLMPostProcessor(
        client=OllamaClient(
            endpoint="http://localhost:11434",
            model_name=MODEL_NAME,
            client=FailingClient(),
        )
    )

    assert processor.process("keep this text").text == "keep this text"


def test_llm_post_processor_failure_output_is_content_safe(capsys):
    class FailingClient:
        def chat(self, *args, **kwargs):
            raise RuntimeError("private dictated text leaked in exception")

    processor = LLMPostProcessor(
        client=OllamaClient(
            endpoint="http://localhost:11434",
            model_name=MODEL_NAME,
            client=FailingClient(),
        )
    )

    assert processor.process("private dictated text").text == "private dictated text"
    stdout = capsys.readouterr().out
    assert "Ollama post-processing failed" in stdout
    assert "private dictated text" not in stdout
    assert "leaked in exception" not in stdout


def test_llm_post_processor_normalizes_wrapped_output_before_accepting():
    fake_client = FakeOllamaPackageClient({"response": "ignored"})
    fake_client.chat_response = {
        "message": {"content": '```text\n"Hello, world."\n```'},
        "done": True,
        "done_reason": "stop",
    }
    processor = LLMPostProcessor(
        client=OllamaClient(
            endpoint="http://localhost:11434",
            model_name=MODEL_NAME,
            client=fake_client,
        )
    )

    assert processor.process("hello world").text == "Hello, world."


def test_llm_post_processor_rejects_assistant_preamble_output():
    fake_client = FakeOllamaPackageClient({"response": "ignored"})
    fake_client.chat_response = {
        "message": {
            "content": "Here's the cleaned transcript: Hello, world.",
        },
        "done": True,
        "done_reason": "stop",
    }
    processor = LLMPostProcessor(
        client=OllamaClient(
            endpoint="http://localhost:11434",
            model_name=MODEL_NAME,
            client=fake_client,
        )
    )

    assert processor.process("Hello world.").text == "Hello world."


def test_llm_post_processor_allows_transcript_text_with_meta_like_phrases():
    fake_client = FakeOllamaPackageClient({"response": "ignored"})
    fake_client.chat_response = {
        "message": {
            "content": "I corrected the deployment note as requested.",
        },
        "done": True,
        "done_reason": "stop",
    }
    processor = LLMPostProcessor(
        client=OllamaClient(
            endpoint="http://localhost:11434",
            model_name=MODEL_NAME,
            client=fake_client,
        )
    )

    assert (
        processor.process("I corrected the deployment note as requested.").text
        == "I corrected the deployment note as requested."
    )


def test_llm_post_processor_rejects_length_explosion_output():
    fake_client = FakeOllamaPackageClient({"response": "ignored"})
    fake_client.chat_response = {
        "message": {
            "content": (
                "Hello world. "
                "This transcript has been expanded with a long explanation that should not be accepted "
                "because it is much longer than the original text and clearly exceeds the allowed output size."
            ),
        },
        "done": True,
        "done_reason": "stop",
    }
    processor = LLMPostProcessor(
        client=OllamaClient(
            endpoint="http://localhost:11434",
            model_name=MODEL_NAME,
            client=fake_client,
        )
    )

    assert processor.process("Hello world.").text == "Hello world."


def test_llm_post_processor_rejects_chat_or_list_shaped_output():
    fake_client = FakeOllamaPackageClient({"response": "ignored"})
    fake_client.chat_response = {
        "message": {
            "content": "Assistant: Hello, world.\n- Fixed punctuation\n- Corrected capitalization",
        },
        "done": True,
        "done_reason": "stop",
    }
    processor = LLMPostProcessor(
        client=OllamaClient(
            endpoint="http://localhost:11434",
            model_name=MODEL_NAME,
            client=fake_client,
        )
    )

    assert processor.process("Hello world.").text == "Hello world."


def test_llm_post_processor_rejects_single_bullet_output():
    fake_client = FakeOllamaPackageClient({"response": "ignored"})
    fake_client.chat_response = {
        "message": {
            "content": "- Hello, world.",
        },
        "done": True,
        "done_reason": "stop",
    }
    processor = LLMPostProcessor(
        client=OllamaClient(
            endpoint="http://localhost:11434",
            model_name=MODEL_NAME,
            client=fake_client,
        )
    )

    assert processor.process("Hello world.").text == "Hello world."


def test_ollama_client_warm_loads_existing_model_without_generation():
    fake_client = FakeOllamaPackageClient({"response": "ignored"})
    fake_client.list_response = {"models": [{"name": MODEL_NAME}]}
    client = OllamaClient(
        endpoint="http://localhost:11434",
        model_name=MODEL_NAME,
        client=fake_client,
    )

    warmed = client.warm(keep_alive="15m")

    assert warmed is True
    assert fake_client.calls == [
        {
            "model": MODEL_NAME,
            "messages": [],
            "stream": False,
            "keep_alive": "15m",
            "options": {"num_ctx": CONTEXT_SIZE},
        }
    ]


def test_ollama_client_warm_skips_missing_model():
    fake_client = FakeOllamaPackageClient({"response": "ignored"})
    fake_client.list_response = {"models": [{"name": "other-model:latest"}]}
    client = OllamaClient(
        endpoint="http://localhost:11434",
        model_name=MODEL_NAME,
        client=fake_client,
    )

    warmed = client.warm()

    assert warmed is False
    assert fake_client.calls == []


def test_check_ollama_connection_reports_available_model():
    class FakeClient:
        def __init__(self, endpoint, model_name, timeout):
            self.endpoint = endpoint
            self.model_name = model_name
            self.timeout = timeout

        def is_model_available(self):
            return True

    result = check_ollama_connection(
        endpoint=" http://localhost:11434 ",
        model_name=MODEL_NAME,
        timeout=2,
        client_factory=FakeClient,
    )

    assert result.ok is True
    assert MODEL_NAME in result.message


def test_check_ollama_connection_reports_missing_model():
    class FakeClient:
        def __init__(self, endpoint, model_name, timeout):
            pass

        def is_model_available(self):
            return False

    result = check_ollama_connection(
        endpoint="http://localhost:11434",
        model_name="missing:latest",
        client_factory=FakeClient,
    )

    assert result.ok is False
    assert "not installed" in result.message


@pytest.mark.parametrize(
    ("dictation", "output"),
    [
        (
            "sure I can meet tomorrow at three um does that work for you",
            "Sure, I can meet tomorrow at three. Does that work for you?",
        ),
        (
            "of course let me know if you need anything else before the the meeting",
            "Of course. Let me know if you need anything else before the meeting.",
        ),
        (
            "sure thing I'll send the invoice tonight and uh copy Dana",
            "Sure, I'll send the invoice tonight and copy Dana.",
        ),
        (
            "certainly I can send the the notes tonight",
            "Certainly, I can send the notes tonight.",
        ),
        (
            "Um, uh, sure I can send the the notes tonight",
            "Sure, I can send the notes tonight.",
        ),
        (
            "of uh course I can send the the notes tonight",
            "Of course, I can send the notes tonight.",
        ),
        (
            "surely we can send the the notes tonight",
            "Surely we can send the notes tonight.",
        ),
        (
            "surefooted hikers can cross this path",
            "Surefooted hikers can cross this path.",
        ),
        ("SURE I can send the notes tonight", "Sure, I can send the notes tonight."),
    ],
)
def test_cleanup_accepts_dictated_acknowledgements(dictation, output):
    result = LLMPostProcessor(ScriptedClient(output)).process(dictation)

    assert result.status == "success"
    assert result.text == output


@pytest.mark.parametrize(
    ("dictation", "output"),
    [
        ("I can send the notes tonight", "Sure, I can send the notes tonight."),
        ("I can send the notes tonight", "Certainly, I can send the notes tonight."),
        ("I can send the notes tonight", "Of course, I can send the notes tonight."),
        ("surely I can send the notes tonight", "Sure, I can send the notes tonight."),
        (
            "I am sure I can send the notes tonight",
            "Sure, I can send the notes tonight.",
        ),
        (
            "certainly I can send the notes tonight",
            "Sure, I can send the notes tonight.",
        ),
        (
            "sure I can send the notes tonight",
            "Sure, here's the cleaned transcript: I can send the notes tonight.",
        ),
        (
            "certainly I can send the notes tonight",
            "Certainly. Here is the cleaned transcript: I can send the notes tonight.",
        ),
        (
            "of course I can send the notes tonight",
            "Of course:\n\nHere is the cleaned transcript: I can send the notes tonight.",
        ),
        (
            "sure I can send the notes tonight",
            "Here's the cleaned transcript: Sure, I can send the notes tonight.",
        ),
    ],
)
def test_cleanup_rejects_invented_acknowledgements_and_preambles(dictation, output):
    result = LLMPostProcessor(ScriptedClient(output)).process(dictation)

    assert result.status == "failed"
    assert result.text == dictation


@pytest.mark.parametrize(
    "output",
    [
        "\"Yes,\" she said, and then, \"No.\"",
        "'Yes,' she said, and then, 'No.'",
        "“Yes,” she said, and then, “No.”",
    ],
)
def test_cleanup_preserves_separate_quoted_phrases(output):
    result = LLMPostProcessor(ScriptedClient(output)).process(
        "yes she said and then no"
    )

    assert result.status == "success"
    assert result.text == output


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("\"Hello, world.\"", "Hello, world."),
        ("'Hello, world.'", "Hello, world."),
        ("“Hello, world.”", "Hello, world."),
        ("\"I'm ready.\"", "I'm ready."),
    ],
)
def test_cleanup_still_strips_unambiguous_wrapper_quotes(output, expected):
    result = LLMPostProcessor(ScriptedClient(output)).process(expected)

    assert result.status == "success"
    assert result.text == expected

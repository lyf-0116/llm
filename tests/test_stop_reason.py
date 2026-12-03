"""Per-message ``stop_reason`` propagation.

A provider's terminal finish reason (OpenAI ``finish_reason``:
``"stop"``, ``"length"``, ``"tool_calls"``, ...) is a control fact
about how an assistant message ended. It must:

- flow through the stream as a ``stop_reason`` StreamEvent (visible via
  ``stream_events()`` / ``astream_events()``) but never assemble into a
  content Part;
- be attached to the assistant Message carrying the matching
  ``message_index`` — multi-message responses can end each message for
  a different reason;
- survive ``Response.to_dict()`` / ``Response.from_dict()`` and the
  async→sync conversion;
- persist through the content-addressed log store and reload.

The truncation case (``finish_reason="length"``) is the motivating one:
without this fact the upper layer cannot tell a finished turn from a
max_tokens cutoff, and a half-streamed tool call is mistaken for a
complete one.
"""

import json

import pytest
from pytest_httpx2 import IteratorStream

import llm
from llm.logs import LogStore
from llm.parts import StreamEvent

API_KEY = "badkey"


def _sse(delta, finish_reason=None, tool_calls=None):
    chunk = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if tool_calls is not None:
        chunk["choices"][0]["delta"]["tool_calls"] = tool_calls
    return f"data: {json.dumps(chunk)}\n\n".encode()


def _truncated_text_stream():
    # Cuts off mid-JSON at max_tokens; the terminal chunk reports
    # finish_reason="length".
    yield _sse({"role": "assistant", "content": ""})
    yield _sse({"content": 'The answer is {"city": "Par'})
    yield _sse({}, finish_reason="length")
    yield b"data: [DONE]\n\n"


def _truncated_tool_call_stream():
    # Half a tool-call argument string when the token limit hits.
    yield _sse({"role": "assistant", "content": None})
    yield _sse(
        {},
        tool_calls=[
            {
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"city": "Par',
                },
            }
        ],
    )
    yield _sse({}, finish_reason="length")
    yield b"data: [DONE]\n\n"


def _multi_message_events():
    return [
        StreamEvent(type="text", chunk="first partial", message_index=0),
        StreamEvent(
            type="stop_reason",
            chunk="",
            stop_reason="length",
            message_index=0,
        ),
        StreamEvent(type="text", chunk="second complete", message_index=1),
        StreamEvent(
            type="stop_reason",
            chunk="",
            stop_reason="stop",
            message_index=1,
        ),
    ]


class TestControlEventAssembly:
    def test_truncated_stop_reason_lands_on_message_not_part(self, mock_model):
        mock_model.enqueue(
            [
                StreamEvent(type="text", chunk='The answer is {"city": "Par'),
                StreamEvent(type="stop_reason", chunk="", stop_reason="length"),
            ]
        )
        response = mock_model.prompt("give me JSON")
        assert response.text() == 'The answer is {"city": "Par'

        messages = response.messages()
        assert len(messages) == 1
        message = messages[0]
        assert message.stop_reason == "length"
        assert response.stop_reason == "length"
        assert len(message.parts) == 1
        assert isinstance(message.parts[0], llm.parts.TextPart)

    def test_stop_control_event_is_visible_in_stream_events(self, mock_model):
        mock_model.enqueue(
            [
                StreamEvent(type="text", chunk="hi"),
                StreamEvent(type="stop_reason", chunk="", stop_reason="length"),
            ]
        )
        response = mock_model.prompt("q")
        events = list(response.stream_events())
        assert [event.type for event in events] == ["text", "stop_reason"]
        stop_event = events[-1]
        assert stop_event.stop_reason == "length"
        assert stop_event.part_index is None

    def test_text_iteration_skips_control_event(self, mock_model):
        mock_model.enqueue(
            [
                StreamEvent(type="text", chunk="hi"),
                StreamEvent(type="stop_reason", chunk="", stop_reason="length"),
            ]
        )
        response = mock_model.prompt("q")
        assert list(response) == ["hi"]


class TestMultiMessageStopReasons:
    def test_each_assistant_message_keeps_its_own_reason(self, mock_model):
        mock_model.enqueue(_multi_message_events())
        response = mock_model.prompt("q")
        response.text()

        messages = response.messages()
        assert [message.stop_reason for message in messages] == [
            "length",
            "stop",
        ]
        texts = [
            "".join(
                part.text
                for part in message.parts
                if isinstance(part, llm.parts.TextPart)
            )
            for message in messages
        ]
        assert texts == ["first partial", "second complete"]
        # Response-level convenience mirrors the final message.
        assert response.stop_reason == "stop"

    def test_serialization_round_trip_preserves_per_message_reasons(self, mock_model):
        mock_model.enqueue(_multi_message_events())
        response = mock_model.prompt("q")
        response.text()

        data = response.to_dict()
        assert [message["stop_reason"] for message in data["messages"]] == [
            "length",
            "stop",
        ]
        assert data["stop_reason"] == "stop"

        restored = llm.Response.from_dict(data, model=mock_model)
        assert [message.stop_reason for message in restored.messages()] == [
            "length",
            "stop",
        ]
        assert restored.stop_reason == "stop"


class TestMessageSerialization:
    def test_message_stop_reason_dict_round_trip(self):
        message = llm.Message(
            role="assistant",
            parts=[llm.parts.TextPart(text="x")],
            stop_reason="length",
        )
        data = message.to_dict()
        assert data["stop_reason"] == "length"
        assert llm.Message.from_dict(data).stop_reason == "length"

    def test_message_without_reason_omits_key(self):
        message = llm.Message(role="assistant", parts=[llm.parts.TextPart(text="x")])
        assert "stop_reason" not in message.to_dict()
        assert llm.Message.from_dict(message.to_dict()).stop_reason is None

    def test_response_from_dict_accepts_top_level_reason_only(self, mock_model):
        # Hand-built / older payload that only carries the global key.
        data = {
            "model": "mock",
            "prompt": {"messages": [llm.user("q").to_dict()]},
            "messages": [
                llm.Message(
                    role="assistant",
                    parts=[llm.parts.TextPart(text="ok")],
                ).to_dict()
            ],
            "stop_reason": "length",
        }
        restored = llm.Response.from_dict(data, model=mock_model)
        assert restored.messages()[0].stop_reason == "length"
        assert restored.stop_reason == "length"


class TestAsyncAndSyncConversion:
    @pytest.mark.asyncio
    async def test_async_stop_reason_survives_to_sync_response(self, async_mock_model):
        async_mock_model.enqueue(
            [
                StreamEvent(type="text", chunk="async answer"),
                StreamEvent(type="stop_reason", chunk="", stop_reason="length"),
            ]
        )
        response = async_mock_model.prompt("q")
        await response.text()

        messages = await response.messages()
        assert messages[0].stop_reason == "length"

        sync_response = await response.to_sync_response()
        assert sync_response.messages()[0].stop_reason == "length"
        assert sync_response.stop_reason == "length"
        assert sync_response.to_dict()["messages"][0]["stop_reason"] == "length"

    @pytest.mark.asyncio
    async def test_async_to_dict_round_trip(self, async_mock_model):
        async_mock_model.enqueue(
            [
                StreamEvent(type="text", chunk="async answer"),
                StreamEvent(type="stop_reason", chunk="", stop_reason="tool_calls"),
            ]
        )
        response = async_mock_model.prompt("q")
        await response.text()
        data = response.to_dict()
        assert data["messages"][0]["stop_reason"] == "tool_calls"

        restored = llm.AsyncResponse.from_dict(data, model=async_mock_model)
        messages = await restored.messages()
        assert messages[0].stop_reason == "tool_calls"


class TestOpenAIFinishReasonStream:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("async_", (False, True))
    async def test_length_finish_reason_lands_on_the_message(self, httpx2_mock, async_):
        httpx2_mock.add_response(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            stream=IteratorStream(_truncated_text_stream()),
            headers={"Content-Type": "text/event-stream"},
        )
        if async_:
            model = llm.get_async_model("gpt-4o-mini")
            response = model.prompt("q", key=API_KEY)
            await response.text()
            messages = await response.messages()
        else:
            model = llm.get_model("gpt-4o-mini")
            response = model.prompt("q", key=API_KEY)
            response.text()
            messages = response.messages()

        assert len(messages) == 1
        assert messages[0].stop_reason == "length"
        assert response.stop_reason == "length"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("async_", (False, True))
    async def test_truncated_tool_call_keeps_reason_and_raw_arguments(
        self, httpx2_mock, async_
    ):
        httpx2_mock.add_response(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            stream=IteratorStream(_truncated_tool_call_stream()),
            headers={"Content-Type": "text/event-stream"},
        )
        if async_:
            model = llm.get_async_model("gpt-4o-mini")
            response = model.prompt("weather?", key=API_KEY)
            await response.text()
            messages = await response.messages()
            tool_calls = await response.tool_calls()
        else:
            model = llm.get_model("gpt-4o-mini")
            response = model.prompt("weather?", key=API_KEY)
            response.text()
            messages = response.messages()
            tool_calls = response.tool_calls()

        message = messages[0]
        assert message.stop_reason == "length"
        tool_parts = [
            part for part in message.parts if isinstance(part, llm.parts.ToolCallPart)
        ]
        assert len(tool_parts) == 1
        # The cut-off JSON is preserved as _raw instead of crashing the
        # assembly; the stop_reason tells the upper layer it is incomplete.
        assert tool_parts[0].arguments == {"_raw": '{"city": "Par'}
        assert tool_calls[0].arguments == {"_raw": '{"city": "Par'}


class TestLogStorePersistence:
    def test_stop_reason_survives_log_and_reload(self, logs_db, mock_model):
        mock_model.enqueue(
            [
                StreamEvent(type="text", chunk="logged answer"),
                StreamEvent(type="stop_reason", chunk="", stop_reason="length"),
            ]
        )
        response = mock_model.prompt("q")
        response.text()

        store = LogStore(logs_db)
        store.log(response)
        turn = next(iter(logs_db["turns"].rows))

        chain = store.load_chain(turn["tip_message_hash"])
        assert chain[-1].stop_reason == "length"
        # The content-addressed hash must still verify with the column
        # loaded back into the Message.
        assert store.verify() == []

        thread_messages = store.thread_messages(turn["thread_id"])
        assert thread_messages[-1].stop_reason == "length"

    @pytest.mark.asyncio
    async def test_async_logging_via_sync_conversion_keeps_reason(
        self, logs_db, async_mock_model
    ):
        async_mock_model.enqueue(
            [
                StreamEvent(type="text", chunk="async logged"),
                StreamEvent(type="stop_reason", chunk="", stop_reason="length"),
            ]
        )
        response = async_mock_model.prompt("q")
        await response.text()

        store = LogStore(logs_db)
        store.log(await response.to_sync_response())
        turn = next(iter(logs_db["turns"].rows))
        chain = store.load_chain(turn["tip_message_hash"])
        assert chain[-1].stop_reason == "length"
        assert store.verify() == []

"""Record the stock agent's model requests, tool executions and observations.

Each attempt shares one event writer and call counter across its model and
environment. Streaming transport exposes vLLM token IDs without changing
mini-SWE-agent's action parsing or observation formatting.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from threading import Event
from typing import Any

import httpx
from litellm import ContextWindowExceededError, ModelResponse
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.exceptions import FormatError, Submitted
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel

from capture.sandbox import docker
from common.util import JsonlWriter

SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "seed", "max_tokens")
TEMPLATE_KWARGS = {"enable_thinking": False}


def _record_choice(choice: dict[str, Any], row: dict[str, Any], parts: list[str], ids: list[int]) -> None:
    """Copy one stream choice into the journal row and text parts.

    Args:
        choice: Choice.
        row: Row.
        parts: Parts.
        ids: Ids.
    """
    if content := choice.get("delta", {}).get("content"):
        if row["t_first_token"] is None:
            row["t_first_token"] = time.monotonic_ns()
        parts.append(content)
    if choice.get("token_ids") is not None:
        ids.extend(choice["token_ids"])
        row["token_ids"] = ids

    if choice.get("finish_reason") is not None:
        row["finish_reason"] = choice["finish_reason"]


def _read_stream(response: httpx.Response, row: dict[str, Any], parts: list[str]) -> None:
    """Keep partial evidence in the journal fields if the stream fails.

    Args:
        response: Response.
        row: Row.
        parts: Parts.

    Raises:
        RuntimeError: Raised when this operation fails.
    """
    ids: list[int] = []
    for line in response.iter_lines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            if row["usage"] is not None and row["finish_reason"] is not None:
                return

            break

        chunk = json.loads(data)
        if error := chunk.get("error"):
            raise RuntimeError(f"vLLM stream error: {error}")
        if chunk.get("prompt_token_ids") is not None:
            row["prompt_token_ids"] = chunk["prompt_token_ids"]
        if chunk.get("usage") is not None:
            row["usage"] = chunk["usage"]

        for choice in chunk.get("choices", []):
            _record_choice(choice, row, parts, ids)

    raise RuntimeError("vLLM stream ended before its usage and finish records")


def message_hash(messages: list[dict[str, Any]]) -> str:
    """Hash the ordered request messages using canonical JSON.

    Args:
        messages: Messages.

    Returns:
        The computed result.
    """
    return hashlib.sha256(json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class AttemptEvents(JsonlWriter):
    """Track the current agent call and append versioned events for one attempt.

    Open the event journal before the first agent call.

    Args:
        path: Path.
    """

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.call_index = -1

    def record(self, event: str, **fields: Any) -> None:
        """Flush a versioned event to the attempt's private journal.

        Args:
            event: Event.
            **fields: Extra keyword arguments.
        """
        self.write({"event_version": 1, "event": event, **fields})


class CaptureStopped(Exception):
    """Abort the stock retry loop when the runner tears down its services."""


class InstrumentedTextModel(LitellmTextbasedModel):
    """Use vLLM's SSE response to preserve prompt and completion token IDs.

    Create the stock text model and its local vLLM transport.

    Args:
        api_base: Api base.
        events: Events.
        stopped: Stopped.
        **kwargs: Extra keyword arguments.
    """

    abort_exceptions = [*LitellmTextbasedModel.abort_exceptions, CaptureStopped]

    def __init__(self, *, api_base: str, events: AttemptEvents, stopped: Event | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.api_base = api_base
        self.events = events
        self._stopped = stopped
        self.request_attempt = 0
        self.client = httpx.Client(timeout=httpx.Timeout(900.0, connect=30.0), trust_env=False)

    def query(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        """Run the stock query and record any delivered format-error message.

        Args:
            messages: Messages.
            **kwargs: Extra keyword arguments.

        Returns:
            The computed result.

        Raises:
            FormatError: Raised when this operation fails.
        """
        self.events.call_index += 1
        self.request_attempt = 0

        try:
            return super().query(messages, **kwargs)
        except FormatError as error:
            self._observe(error.messages, "format_error")
            raise

    def _observe(self, messages: Iterable[dict[str, Any]], kind: str) -> None:
        """Observe.

        Args:
            messages: Messages.
            kind: Kind.
        """
        for message in messages:
            self.events.record(
                "observation",
                call_index=self.events.call_index,
                kind=kind,
                content=message["content"],
                t_ready=time.monotonic_ns(),
            )

    def format_observation_messages(
        self,
        message: dict[str, Any],
        outputs: list[dict[str, Any]],
        template_vars: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return the stock rendered messages and record the delivered text.

        Args:
            message: Message.
            outputs: Outputs.
            template_vars: Template vars.

        Returns:
            The computed result.
        """
        messages = super().format_observation_messages(message, outputs, template_vars)
        self._observe(messages, "tool")
        return messages

    def _query(self, messages: list[dict[str, Any]], **kwargs: Any) -> ModelResponse:
        """Query.

        Args:
            messages: Messages.
            **kwargs: Extra keyword arguments.

        Returns:
            The computed result.

        Raises:
            CaptureStopped: Raised when this operation fails.
            Exception: Raised when this operation fails.
        """
        if self._stopped is not None and self._stopped.is_set():
            raise CaptureStopped("capture stopped before the request")
        options = self.config.model_kwargs | kwargs
        extra_body = options.pop("extra_body", {})

        body = (
            options
            | extra_body
            | {
                "model": self.config.model_name.removeprefix("hosted_vllm/"),
                "messages": messages,
                "stream": True,
                "stream_options": {"include_usage": True},
                "return_token_ids": True,
            }
        )

        self.request_attempt += 1

        row: dict[str, Any] = {
            "call_index": self.events.call_index,
            "request_attempt": self.request_attempt,
            "http_status": None,
            "error": None,
            "finish_reason": None,
            "usage": None,
            "prompt_token_ids": None,
            "token_ids": None,
            "t_first_token": None,
            "messages_sha256": message_hash(messages),
            "sampling": {key: body[key] for key in SAMPLING_FIELDS if key in body},
            "chat_template_kwargs": body.get("chat_template_kwargs"),
        }

        parts: list[str] = []
        row["t_send"] = time.monotonic_ns()

        try:
            with self.client.stream("POST", f"{self.api_base}/chat/completions", json=body) as response:
                row["http_status"] = response.status_code

                self._check_response(response)
                _read_stream(response, row, parts)

            return ModelResponse(
                model=self.config.model_name,
                usage=row["usage"],
                choices=[
                    {
                        "index": 0,
                        "finish_reason": row["finish_reason"],
                        "message": {"role": "assistant", "content": "".join(parts)},
                    }
                ],
            )

        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"

            if self._stopped is not None and self._stopped.is_set():
                raise CaptureStopped("capture stopped during the request") from error
            raise

        finally:
            row["t_done"] = time.monotonic_ns()

            self.events.record("model_request", **row, content="".join(parts))

    def _check_response(self, response: httpx.Response) -> None:
        """Check response.

        Args:
            response: Response.

        Raises:
            ContextWindowExceededError: Raised when this operation fails.
            RuntimeError: Raised when this operation fails.
        """
        if not response.is_error:
            return
        detail = response.read().decode(errors="replace")
        context_errors = ("maximum context length", "max_model_len", "maximum model length")

        if response.status_code == 400 and any(term in detail.lower() for term in context_errors):
            raise ContextWindowExceededError(
                message=detail,
                model=self.config.model_name,
                llm_provider="hosted_vllm",
            )
        raise RuntimeError(f"vLLM returned HTTP {response.status_code}: {detail}")


class InstrumentedDockerEnvironment(DockerEnvironment):
    """Record combined output and execution timing around the stock Docker environment.

    Start the stock sandbox with recording enabled.

    Args:
        events: Events.
        on_tool_error: On tool error.
        **kwargs: Extra keyword arguments.
    """

    def __init__(
        self, *, events: AttemptEvents, on_tool_error: Callable[[], None] | None = None, **kwargs: Any
    ) -> None:
        self.events = events
        self.output: dict[str, Any] = {}
        self.on_tool_error = on_tool_error
        super().__init__(**kwargs)

    def _start_container(self) -> None:
        """Start container.

        Raises:
            BaseException: Raised when this operation fails.
            RuntimeError: Raised when this operation fails.
        """
        super()._start_container()

        try:
            container_id = self.container_id

            if container_id is None:
                raise RuntimeError("Docker did not return a task container ID")
            self.inspect = json.loads(docker("inspect", container_id))[0]

            self.image_env = (
                json.loads(
                    docker(
                        "image",
                        "inspect",
                        "--format",
                        "{{json .Config.Env}}",
                        self.config.image,
                    )
                )
                or []
            )

            self.events.record(
                "sandbox",
                container_id=container_id,
                inspect=self.inspect,
                image_env=self.image_env,
            )

        except BaseException:
            self.cleanup()

            raise

    def _check_finished(self, output: dict[str, Any]) -> None:
        """Check finished.

        Args:
            output: Output.
        """
        self.output = output
        super()._check_finished(output)

    def execute(self, action: dict[str, Any], cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Execute a stock action and record the result even on submission.

        Args:
            action: Action.
            cwd: Cwd.
            timeout: Timeout.

        Returns:
            The computed result.

        Raises:
            Exception: Raised when this operation fails.
            Submitted: Raised when this operation fails.
        """
        self.output = {}
        submitted = False
        error = None
        t_start = time.monotonic_ns()

        try:
            result = super().execute(action, cwd, timeout=timeout)
        except Submitted:
            submitted = True
            raise
        except Exception as exc:
            error = str(exc)
            raise

        finally:
            self.events.record(
                "tool_exec",
                call_index=self.events.call_index,
                command=action.get("command", ""),
                t_start=t_start,
                t_end=time.monotonic_ns(),
                returncode=self.output.get("returncode"),
                exception_info=self.output.get("exception_info") or error,
                timed_out=self.output.get("extra", {}).get("exception_type") == "TimeoutExpired",
                raw_output=self.output.get("output", ""),
                submitted=submitted,
            )

        if result["returncode"] and self.on_tool_error is not None:
            self.on_tool_error()
        return result

    def cleanup(self) -> None:
        """Remove the owned container synchronously before releasing host resources."""
        if self.container_id is not None:
            docker("rm", "-f", self.container_id, check=False)
            self.container_id = None

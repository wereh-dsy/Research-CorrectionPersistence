import json
import os
import random
import sys
import time

from uuid import uuid4
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol
from urllib.parse import urlparse

from dotenv import load_dotenv
from openai import OpenAI


# =====================================================
# 1. Unified LLM Interface
# =====================================================

class LLM(Protocol):

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        purpose: str = "unspecified",
    ) -> str:
        ...


# =====================================================
# 2. LLM Configuration
# =====================================================

@dataclass(frozen=True)
class LLMSettings:

    api_key: str
    base_url: str
    model: str

    @classmethod
    def from_env(cls):

        load_dotenv()

        api_key = os.getenv("LLM_API_KEY", "").strip()
        base_url = os.getenv("LLM_BASE_URL", "").strip()
        model = os.getenv("LLM_MODEL", "").strip()

        missing = []

        if not api_key:
            missing.append("LLM_API_KEY")

        if not base_url:
            missing.append("LLM_BASE_URL")

        if not model:
            missing.append("LLM_MODEL")

        if missing:
            raise ValueError(
                f"Missing environment variables: {', '.join(missing)}"
            )

        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )


def _build_http_timeout():
    """Build the OpenAI transport timeout only when API mode is initialized.

    httpx is an OpenAI SDK transport dependency, but MockLLM and tests using an
    injected client should not need to import it. If API mode is selected in an
    incomplete environment, fail with an actionable message at client creation
    rather than breaking every import of ``agent.llm``.
    """
    try:
        import httpx
    except ImportError as exc:
        raise RuntimeError(
            "API mode requires the 'httpx' package. Install it in the active "
            "environment with: python -m pip install httpx"
        ) from exc

    return httpx.Timeout(
        timeout=float(os.getenv("LLM_TOTAL_TIMEOUT_SECONDS", "90")),
        connect=float(os.getenv("LLM_CONNECT_TIMEOUT_SECONDS", "10")),
        read=float(os.getenv("LLM_READ_TIMEOUT_SECONDS", "90")),
        write=float(os.getenv("LLM_WRITE_TIMEOUT_SECONDS", "30")),
        pool=float(os.getenv("LLM_POOL_TIMEOUT_SECONDS", "10")),
    )


# =====================================================
# 3. Real LLM Client
# =====================================================

class OpenAICompatibleLLM:
    """OpenAI-compatible client with conservative connection retries.

    Only failures that occur while establishing the connection are retried.
    Read/write timeouts and protocol failures are treated as ambiguous because
    the provider may already have processed the request.
    """

    def __init__(
        self,
        settings: LLMSettings,
        call_repository=None,
        run_id=None,
        client=None,
        max_connect_attempts: int | None = None,
        retry_base_delay: float | None = None,
        retry_max_delay: float | None = None,
        sleep_fn=None,
        uniform_fn=None,
    ):

        self.model = settings.model

        self.provider = (
            urlparse(settings.base_url).hostname
            or "openai-compatible"
        )

        self.call_repository = call_repository
        self.run_id = run_id

        if (call_repository is None) != (run_id is None):
            raise ValueError(
                "call_repository and run_id must be provided together."
            )

        self.max_connect_attempts = max(
            1,
            int(
                max_connect_attempts
                if max_connect_attempts is not None
                else os.getenv("LLM_CONNECT_MAX_ATTEMPTS", "3")
            ),
        )
        self.retry_base_delay = max(
            0.0,
            float(
                retry_base_delay
                if retry_base_delay is not None
                else os.getenv("LLM_RETRY_BASE_DELAY", "1.0")
            ),
        )
        self.retry_max_delay = max(
            self.retry_base_delay,
            float(
                retry_max_delay
                if retry_max_delay is not None
                else os.getenv("LLM_RETRY_MAX_DELAY", "8.0")
            ),
        )
        self._sleep = sleep_fn or time.sleep
        self._uniform = uniform_fn or random.uniform

        # A caller-supplied client (normally a Mock/fake client in tests)
        # does not need an HTTP transport at all. Keep httpx lazy so importing
        # this module and using MockLLM never requires the network dependency.
        if client is not None:
            self.client = client
        else:
            timeout = _build_http_timeout()

            # Disable SDK retries. Otherwise the SDK and our retry policy can
            # multiply attempts and resend requests without our classification.
            self.client = OpenAI(
                api_key=settings.api_key,
                base_url=settings.base_url,
                timeout=timeout,
                max_retries=0,
            )

    @staticmethod
    def _usage_value(usage, *names):

        if usage is None:
            return None

        for name in names:
            value = getattr(usage, name, None)

            if value is not None:
                return int(value)

        return None

    @staticmethod
    def _serialize_response(response):

        if response is None:
            return None

        if hasattr(response, "model_dump_json"):
            return response.model_dump_json()

        return json.dumps(
            {
                "content": response.choices[0].message.content,
                "model": getattr(response, "model", None),
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _exception_chain(exc):
        """Yield an exception and its causes without looping."""
        current = exc
        seen = set()

        while current is not None and id(current) not in seen:
            seen.add(id(current))
            yield current
            current = current.__cause__ or current.__context__

    @classmethod
    def _is_safe_connect_failure(cls, exc) -> bool:
        """True only for failures known to occur before HTTP request upload."""
        safe_names = {
            "ConnectError",
            "ConnectTimeout",
            "ConnectTimeoutError",
            # PoolTimeout happens before a connection is acquired and before
            # this request can be uploaded, so replay is safe.
            "PoolTimeout",
        }

        return any(
            type(item).__name__ in safe_names
            for item in cls._exception_chain(exc)
        )

    @classmethod
    def _is_ambiguous_failure(cls, exc) -> bool:
        """True when the provider may have received/processed the request."""
        ambiguous_names = {
            "ReadTimeout",
            "WriteTimeout",
            "PoolTimeout",
            "RemoteProtocolError",
            "APITimeoutError",
        }

        if any(
            type(item).__name__ in ambiguous_names
            for item in cls._exception_chain(exc)
        ):
            return True

        # APIConnectionError without a definite connect-stage cause is
        # ambiguous. A connection may have dropped after request upload.
        if any(
            type(item).__name__ == "APIConnectionError"
            for item in cls._exception_chain(exc)
        ):
            return True

        # Explicit 4xx responses are known rejections. A 5xx/408 response can
        # still mean an upstream service accepted the request before failing.
        for item in cls._exception_chain(exc):
            status_code = getattr(item, "status_code", None)
            response = getattr(item, "response", None)
            if status_code is None and response is not None:
                status_code = getattr(response, "status_code", None)
            if status_code is not None:
                return int(status_code) >= 500 or int(status_code) == 408

        # A generic exception without an HTTP response is conservatively
        # treated as ambiguous.
        return True

    @staticmethod
    def _annotate_exception(exc, **attributes):
        for name, value in attributes.items():
            try:
                setattr(exc, name, value)
            except Exception:
                pass

    def _emit_attempt_event(self, payload):
        try:
            print(
                "LLM_NETWORK " + json.dumps(payload, ensure_ascii=False),
                file=sys.stderr,
                flush=True,
            )
        except Exception:
            # Network diagnostics must never replace the provider exception
            # or turn a successful model response into a failed experiment.
            pass

    def _save_call(
        self,
        call_id,
        purpose,
        system_prompt,
        user_prompt,
        temperature,
        started_at,
        latency_ms,
        response=None,
        error=None,
    ):

        if self.call_repository is None:
            return

        usage = getattr(response, "usage", None)
        raw_response = self._serialize_response(response)

        record = {
            "call_id": call_id,
            "run_id": self.run_id,
            "purpose": purpose,
            "provider": self.provider,
            "model": self.model,
            "temperature": temperature,
            "max_tokens": 4096,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "raw_response": raw_response,
            "input_tokens": self._usage_value(
                usage, "prompt_tokens", "input_tokens"
            ),
            "output_tokens": self._usage_value(
                usage, "completion_tokens", "output_tokens"
            ),
            "latency_ms": latency_ms,
            "created_at": started_at,
            "error": error,
        }

        self.call_repository.save_call(record)

    def _save_failed_call(
        self,
        *,
        call_id,
        purpose,
        system_prompt,
        user_prompt,
        temperature,
        started_at,
        start_time,
        response,
        exc,
        attempt_log,
        outcome_unknown,
        retry_safe,
    ):
        latency_ms = (time.perf_counter() - start_time) * 1000
        error_payload = {
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "outcome_unknown": outcome_unknown,
            "retry_safe": retry_safe,
            "attempts": attempt_log,
        }

        try:
            self._save_call(
                call_id=call_id,
                purpose=purpose,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                started_at=started_at,
                latency_ms=latency_ms,
                response=response,
                error=json.dumps(error_payload, ensure_ascii=False),
            )
        except Exception as log_error:
            try:
                exc.add_note(
                    f"Additionally, LLM call logging failed: {log_error}"
                )
            except Exception:
                pass

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        purpose: str = "unspecified",
    ) -> str:

        call_id = uuid4().hex
        started_at = datetime.now(timezone.utc).isoformat()
        start_time = time.perf_counter()
        response = None
        attempt_log = []

        request_kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": 4096,
            "extra_body": {
                "thinking": {
                    "type": "disabled"
                }
            },
        }

        for attempt in range(1, self.max_connect_attempts + 1):
            try:
                response = self.client.chat.completions.create(
                    **request_kwargs
                )
                content = response.choices[0].message.content

                if not content:
                    raise RuntimeError("LLM returned empty content.")

                attempt_log.append({
                    "attempt": attempt,
                    "result": "success",
                })
                break

            except KeyboardInterrupt as exc:
                # Ctrl+C during an active request is ambiguous: conservatively
                # assume the provider may have processed it.
                self._annotate_exception(
                    exc,
                    outcome_unknown=True,
                    retry_safe=False,
                    llm_attempts=attempt_log,
                )
                attempt_log.append({
                    "attempt": attempt,
                    "result": "interrupted_during_request",
                })
                self._save_failed_call(
                    call_id=call_id,
                    purpose=purpose,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    started_at=started_at,
                    start_time=start_time,
                    response=response,
                    exc=exc,
                    attempt_log=attempt_log,
                    outcome_unknown=True,
                    retry_safe=False,
                )
                raise

            except Exception as exc:
                safe_connect_failure = self._is_safe_connect_failure(exc)
                outcome_unknown = (
                    False
                    if safe_connect_failure
                    else self._is_ambiguous_failure(exc)
                )

                attempt_log.append({
                    "attempt": attempt,
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "classification": (
                        "connect_failure_before_request"
                        if safe_connect_failure
                        else "outcome_unknown"
                        if outcome_unknown
                        else "http_response_or_non_retryable"
                    ),
                })

                if safe_connect_failure and attempt < self.max_connect_attempts:
                    base_delay = min(
                        self.retry_base_delay * (2 ** (attempt - 1)),
                        self.retry_max_delay,
                    )
                    delay = base_delay * self._uniform(0.8, 1.2)
                    attempt_log[-1]["retry_delay_seconds"] = round(delay, 3)

                    self._emit_attempt_event({
                        "call_id": call_id,
                        "purpose": purpose,
                        "attempt": attempt,
                        "max_attempts": self.max_connect_attempts,
                        "exception_type": type(exc).__name__,
                        "action": "retry_connect",
                        "delay_seconds": round(delay, 3),
                    })

                    try:
                        self._sleep(delay)
                    except KeyboardInterrupt as interrupt:
                        self._emit_attempt_event({
                            "call_id": call_id,
                            "purpose": purpose,
                            "attempt": attempt,
                            "max_attempts": self.max_connect_attempts,
                            "action": "interrupted_during_backoff",
                            "outcome_unknown": False,
                            "retry_safe": True,
                        })
                        self._annotate_exception(
                            interrupt,
                            outcome_unknown=False,
                            retry_safe=True,
                            llm_attempts=attempt_log,
                        )
                        self._save_failed_call(
                            call_id=call_id,
                            purpose=purpose,
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            temperature=temperature,
                            started_at=started_at,
                            start_time=start_time,
                            response=response,
                            exc=interrupt,
                            attempt_log=attempt_log,
                            outcome_unknown=False,
                            retry_safe=True,
                        )
                        raise
                    continue

                retry_safe = safe_connect_failure
                self._annotate_exception(
                    exc,
                    outcome_unknown=outcome_unknown,
                    retry_safe=retry_safe,
                    llm_attempts=attempt_log,
                )
                self._emit_attempt_event({
                    "call_id": call_id,
                    "purpose": purpose,
                    "attempt": attempt,
                    "max_attempts": self.max_connect_attempts,
                    "exception_type": type(exc).__name__,
                    "action": "stop",
                    "outcome_unknown": outcome_unknown,
                    "retry_safe": retry_safe,
                })
                self._save_failed_call(
                    call_id=call_id,
                    purpose=purpose,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    started_at=started_at,
                    start_time=start_time,
                    response=response,
                    exc=exc,
                    attempt_log=attempt_log,
                    outcome_unknown=outcome_unknown,
                    retry_safe=retry_safe,
                )
                raise

        else:
            raise RuntimeError("LLM retry loop exited unexpectedly.")

        latency_ms = (time.perf_counter() - start_time) * 1000

        try:
            self._save_call(
                call_id=call_id,
                purpose=purpose,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                started_at=started_at,
                latency_ms=latency_ms,
                response=response,
            )
        except Exception as exc:
            # The API returned a result but the durable call log did not.
            # Do not rerun the request: the result may already exist remotely.
            self._annotate_exception(
                exc,
                outcome_unknown=True,
                retry_safe=False,
                llm_attempts=attempt_log,
            )
            raise RuntimeError(
                "LLM succeeded, but call logging failed; outcome requires review."
            ) from exc

        self._emit_attempt_event({
            "call_id": call_id,
            "purpose": purpose,
            "attempt": attempt,
            "max_attempts": self.max_connect_attempts,
            "attempts_used": len(attempt_log),
            "action": "success",
            "connect_retries": max(0, len(attempt_log) - 1),
        })

        return content


# =====================================================
# 4. Mock LLM
# =====================================================

class MockLLM:

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        purpose: str = "unspecified",
    ) -> str:

        self.calls.append({
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "temperature": temperature,
            "purpose": purpose,
        })

        if self.responses:
            return self.responses.pop(0)

        return '{"mock": true}'


# =====================================================
# 5. Client Factory
# =====================================================

def create_llm(
    mode=None,
    call_repository=None,
    run_id=None,
) -> LLM:

    load_dotenv()

    mode = (
        mode or os.getenv("LLM_MODE", "mock")
    ).lower()

    if mode == "mock":
        return MockLLM()

    if mode == "api":
        settings = LLMSettings.from_env()
        return OpenAICompatibleLLM(
            settings,
            call_repository=call_repository,
            run_id=run_id,
        )

    raise ValueError(
        f"Unsupported LLM mode: {mode}"
    )

"""H Company Agents API bridge and trajectory conversion utilities.

The core SkillForge package remains dependency-free.  This module uses only
``urllib`` and keeps API credentials in the process environment; it never
writes keys to artifacts.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .models import Action, Skill, Trajectory

DEFAULT_EU_BASE_URL = "https://agp.eu.hcompany.ai/api/v2"
DEFAULT_US_BASE_URL = "https://agp.hcompany.ai/api/v2"
TERMINAL_STATUSES = {"completed", "failed", "timed_out", "interrupted", "idle"}

Transport = Callable[[str, str, Mapping[str, str], Optional[bytes], float], Tuple[int, Mapping[str, str], bytes]]


class HCompanyAPIError(RuntimeError):
    """A non-success response from the Agents API."""

    def __init__(self, status: int, method: str, url: str, body: bytes) -> None:
        self.status = int(status)
        self.method = method
        self.url = url
        try:
            detail = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            detail = body.decode("utf-8", errors="replace")[:1000]
        self.detail = detail
        super().__init__(
            "H Company API {} {} failed with {}: {}".format(method, url, status, detail)
        )


def _default_transport(
    method: str, url: str, headers: Mapping[str, str], body: Optional[bytes], timeout: float
) -> Tuple[int, Mapping[str, str], bytes]:
    request = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


class HCompanyClient:
    """Small typed client for the subset of the Agents API SkillForge uses."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_EU_BASE_URL,
        transport: Optional[Transport] = None,
        timeout: float = 30.0,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("HAI_API_KEY", "")
        if not key:
            raise ValueError("HAI_API_KEY is required for live H Company API calls")
        self.api_key = key
        self.base_url = base_url.rstrip("/")
        self.transport = transport or _default_transport
        self.timeout = float(timeout)

    def request(
        self,
        method: str,
        path: str,
        payload: Optional[Mapping[str, Any]] = None,
        query: Optional[Mapping[str, Any]] = None,
        expected: Sequence[int] = (200,),
        headers: Optional[Mapping[str, str]] = None,
    ) -> Tuple[Any, Mapping[str, str]]:
        url = self.base_url + path
        if query:
            clean_query = {
                key: value
                for key, value in query.items()
                if value is not None
            }
            if clean_query:
                url += "?" + urllib.parse.urlencode(clean_query, doseq=True)

        request_headers = {
            "Authorization": "Bearer " + self.api_key,
            "Accept": "application/json",
        }
        body = None
        if payload is not None:
            request_headers["Content-Type"] = "application/json"
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if headers:
            request_headers.update(headers)

        status, response_headers, response_body = self.transport(
            method.upper(), url, request_headers, body, self.timeout
        )
        if status not in set(expected):
            raise HCompanyAPIError(status, method.upper(), url, response_body)
        if not response_body:
            return None, response_headers
        try:
            return json.loads(response_body.decode("utf-8")), response_headers
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("H Company API returned non-JSON response for {}".format(url)) from exc

    def list_agents(self, size: int = 100) -> List[Mapping[str, Any]]:
        data, _ = self.request("GET", "/agents", query={"size": size})
        return list(data.get("items", []))

    def create_session(
        self,
        payload: Mapping[str, Any],
        capture_end_state: bool = False,
        workflow_type: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> Mapping[str, Any]:
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        data, _ = self.request(
            "POST",
            "/sessions",
            payload=payload,
            query={
                "capture_end_state": "true" if capture_end_state else None,
                "workflow_type": workflow_type,
            },
            expected=(201,),
            headers=headers,
        )
        return data

    def get_session(self, session_id: str) -> Mapping[str, Any]:
        data, _ = self.request("GET", "/sessions/" + urllib.parse.quote(session_id, safe=""))
        return data

    def cancel_session(self, session_id: str) -> None:
        self.request(
            "DELETE",
            "/sessions/" + urllib.parse.quote(session_id, safe=""),
            expected=(204,),
        )

    def list_events(self, session_id: str, page_size: int = 200) -> List[Mapping[str, Any]]:
        events: List[Mapping[str, Any]] = []
        page = 1
        while True:
            data, _ = self.request(
                "GET",
                "/sessions/" + urllib.parse.quote(session_id, safe="") + "/events",
                query={"page": page, "size": page_size, "sort": "timestamp"},
            )
            items = list(data.get("items", []))
            events.extend(items)
            total = int(data.get("total", len(events)))
            if len(events) >= total or not items:
                return events
            page += 1

    def wait_for_session(
        self,
        session_id: str,
        timeout_s: float = 600.0,
        poll_s: float = 3.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Mapping[str, Any]:
        deadline = time.monotonic() + float(timeout_s)
        while True:
            session = self.get_session(session_id)
            status = session.get("status", {})
            state = status.get("status") if isinstance(status, Mapping) else session.get("status")
            if state in TERMINAL_STATUSES:
                return session
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "session {} did not finish within {} seconds".format(session_id, timeout_s)
                )
            sleep(max(0.1, float(poll_s)))

    def create_skill(self, skill_spec: Mapping[str, Any], message: Optional[str] = None) -> Mapping[str, Any]:
        data, _ = self.request(
            "POST",
            "/skills",
            payload=skill_spec,
            query={"message": message},
            expected=(201,),
        )
        return data

    def update_skill(
        self,
        name: str,
        skill_spec: Mapping[str, Any],
        message: Optional[str] = None,
    ) -> Mapping[str, Any]:
        data, _ = self.request(
            "PUT",
            "/skills/" + urllib.parse.quote(name, safe=""),
            payload=skill_spec,
            query={"message": message},
            headers={"If-Match": "*"},
        )
        return data

    def upsert_skill(self, skill_spec: Mapping[str, Any], message: Optional[str] = None) -> str:
        name = str(skill_spec.get("name", ""))
        try:
            self.create_skill(skill_spec, message=message)
            return "created"
        except HCompanyAPIError as exc:
            if exc.status != 409:
                raise
        self.update_skill(name, skill_spec, message=message)
        return "updated"


def message_text(messages: Any) -> str:
    """Extract a user-visible instruction from a session ``messages`` value."""

    if isinstance(messages, str):
        return messages
    if isinstance(messages, Mapping):
        return str(messages.get("message", ""))
    if isinstance(messages, list):
        parts = []
        for item in messages:
            if isinstance(item, Mapping) and item.get("message"):
                parts.append(str(item["message"]))
        return "\n".join(parts)
    return ""


_ELEMENT_STOPWORDS = {"the", "input", "box", "field", "button", "element"}


def normalize_element_text(value: Any) -> Any:
    """Normalize visual target labels without changing non-string values.

    H labels often mix the semantic target with incidental container or spatial
    narration (``search input box``, ``search in center of page``).  The first
    part is portable; the second is a property of one viewport observation.
    """

    if not isinstance(value, str):
        return value
    lowered = value.lower()
    lowered = re.split(
        r"\b(?:in|on|at)\s+(?:the\s+)?(?:center|centre|middle|top|bottom|left|right|page|screen)\b",
        lowered,
        maxsplit=1,
    )[0]
    tokens = re.findall(r"[a-z0-9]+", lowered)
    kept = [token for token in tokens if token not in _ELEMENT_STOPWORDS]
    return " ".join(kept or tokens)


def canonical_h_action_args(
    args: Mapping[str, Any],
    strip_coordinates: bool = True,
    normalize_elements: bool = True,
) -> Dict[str, Any]:
    """Return the portable portion of an H environment action.

    Visual H actions pair a semantic target label with the exact relative
    coordinate the model happened to choose.  Those coordinates are useful in
    the raw replay evidence but are noise for cross-run skill induction.  The
    adapter therefore strips ``x``/``y`` by default and canonicalizes target
    labels; raw events remain the audit trail.
    """

    canonical = dict(args)
    if strip_coordinates:
        canonical.pop("x", None)
        canonical.pop("y", None)
    if normalize_elements and "element" in canonical:
        canonical["element"] = normalize_element_text(canonical["element"])
    return canonical


def actions_from_events(
    events: Iterable[Mapping[str, Any]],
    meta_tool_names: Optional[Iterable[str]] = None,
    strip_coordinates: bool = True,
    normalize_elements: bool = True,
) -> List[Action]:
    """Convert executed H environment calls into portable SkillForge actions.

    H's tool names are environment-owned and may change, so the converter does
    not invent a second taxonomy.  It preserves the exact ``tool_name`` as the
    action kind.  Terminal agent-control calls such as ``answer`` are excluded
    because they are not computer-use actions; raw events remain available when
    audit evidence is needed.
    """

    excluded = set(meta_tool_names or {"answer"})
    actions: List[Action] = []
    seen_result_ids = set()
    for envelope in events:
        if envelope.get("type") != "AgentEvent":
            continue
        data = envelope.get("data")
        if not isinstance(data, Mapping) or data.get("kind") != "tool_result":
            continue
        request = data.get("tool_req")
        if not isinstance(request, Mapping):
            continue
        tool_name = request.get("tool_name")
        args = request.get("args", {})
        if not isinstance(tool_name, str) or not tool_name:
            continue
        if tool_name in excluded:
            continue
        if not isinstance(args, Mapping):
            args = {"value": args}
        call_id = request.get("id")
        if call_id is not None:
            if call_id in seen_result_ids:
                continue
            seen_result_ids.add(call_id)
        actions.append(
            Action(
                kind=tool_name,
                args=canonical_h_action_args(
                    args,
                    strip_coordinates=strip_coordinates,
                    normalize_elements=normalize_elements,
                ),
            )
        )
    return actions


def answer_from_events(events: Iterable[Mapping[str, Any]]) -> Any:
    for envelope in events:
        if envelope.get("type") != "AgentEvent":
            continue
        data = envelope.get("data")
        if isinstance(data, Mapping) and data.get("kind") == "answer_event":
            return data.get("answer")
    return None


def session_environment_kind(session: Mapping[str, Any]) -> str:
    request = session.get("request", {})
    agent = request.get("agent", {}) if isinstance(request, Mapping) else {}
    if isinstance(agent, Mapping):
        environments = agent.get("environments", [])
        if isinstance(environments, list) and environments:
            first = environments[0]
            if isinstance(first, Mapping) and first.get("kind"):
                return str(first["kind"])
    return "computer"


def trajectory_from_session(
    session: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]],
    task: str,
    inputs: Optional[Mapping[str, Any]] = None,
    variant: Optional[str] = None,
    app: Optional[str] = None,
    description: Optional[str] = None,
    preconditions: Optional[Mapping[str, Any]] = None,
    expected: Optional[Mapping[str, Any]] = None,
) -> Trajectory:
    """Build a schema-valid trajectory from raw H session evidence."""

    session_id = str(session.get("id", "unknown"))
    request = session.get("request", {}) if isinstance(session.get("request"), Mapping) else {}
    instruction = message_text(request.get("messages"))
    agent = request.get("agent")
    if variant is None:
        if isinstance(agent, str):
            variant = agent.replace("/", "-")
        elif isinstance(agent, Mapping):
            variant = str(agent.get("name", "inline-agent")).replace("/", "-")
        else:
            variant = "unknown-agent"
    if app is None:
        app = "hcompany-" + session_environment_kind(session)
    if description is None:
        description = instruction
    if expected is None:
        # The final answer is agent-generated text, not an independent end-state
        # oracle.  Keep it in session/events evidence rather than baking its
        # phrasing into induction, where harmless answer variation would look
        # like procedural divergence.
        expected = {}

    return Trajectory(
        id="h-" + session_id,
        app=app,
        task=task,
        variant=variant,
        description=description,
        inputs=dict(inputs or {}),
        preconditions=dict(preconditions or {}),
        steps=actions_from_events(events),
        expected=dict(expected),
    )


def _skill_catalog_name(skill: Skill, prefix: str = "skillforge-") -> str:
    raw = prefix + skill.id
    lowered = raw.lower()
    cleaned = re.sub(r"[^a-z0-9-]+", "-", lowered)
    cleaned = re.sub(r"-+", "-", cleaned).strip("-")
    if not cleaned or not cleaned[0].isalnum() or not cleaned[-1].isalnum():
        raise ValueError("skill id {!r} cannot form a valid H catalog name".format(skill.id))
    return cleaned[:127]


def h_skill_spec(skill: Skill, prefix: str = "skillforge-") -> Dict[str, Any]:
    """Render a verified SkillForge skill as H's Markdown-instruction skill."""

    if not skill.verified:
        raise ValueError("only verified skills may be published to H Company")
    procedure = {
        "task": skill.task,
        "variant": skill.variant,
        "parameters": skill.parameters,
        "preconditions": skill.preconditions,
        "steps": [step.to_dict() for step in skill.steps],
        "expected_end_state": skill.expected,
        "verification_pass_rate": skill.pass_rate,
        "source_trace_ids": skill.source_trace_ids,
    }
    body = "\n".join(
        [
            "# {}".format(skill.name),
            "",
            skill.description or "Reusable verified computer-use procedure.",
            "",
            "Use this procedure when the task matches `{}` in application `{}`.".format(
                skill.task, skill.app
            ),
            "Treat the JSON below as the canonical procedure contract. Substitute concrete",
            "parameter values for `{{parameter}}` templates before acting, preserve the",
            "action order, and stop if the observable state contradicts the expected end state.",
            "",
            "```json",
            json.dumps(procedure, indent=2, sort_keys=True, ensure_ascii=False),
            "```",
            "",
            "This skill was accepted only after deterministic replay verification; do not",
            "substitute a visually similar but unverified workflow without re-verification.",
        ]
    )
    description = skill.description or "Verified reusable SkillForge procedure for {}.".format(skill.task)
    return {
        "name": _skill_catalog_name(skill, prefix=prefix),
        "description": description[:500],
        "body": body,
        "compatibility": "Computer-use environment compatible with actions recorded in the procedure contract",
    }


def live_view_url(session: Mapping[str, Any], region: str = "eu") -> str:
    existing = session.get("agent_view_url")
    if existing:
        return str(existing)
    session_id = str(session.get("id", ""))
    host = "platform.eu.hcompany.ai" if region == "eu" else "platform.hcompany.ai"
    return "https://{}/agents/sessions/{}".format(host, session_id)


__all__ = [
    "DEFAULT_EU_BASE_URL",
    "DEFAULT_US_BASE_URL",
    "HCompanyAPIError",
    "HCompanyClient",
    "TERMINAL_STATUSES",
    "actions_from_events",
    "answer_from_events",
    "canonical_h_action_args",
    "h_skill_spec",
    "live_view_url",
    "message_text",
    "normalize_element_text",
    "trajectory_from_session",
]

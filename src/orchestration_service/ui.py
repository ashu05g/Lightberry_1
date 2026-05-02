"""Jinja HTML rendering for the orchestration service."""

from collections import OrderedDict
from typing import Final, TypedDict
from urllib.parse import quote

from jinja2 import Environment, PackageLoader, select_autoescape

from orchestration_service.session_host_registry import SessionHostRecord
from session_host_service.models import ListSessionsResponse

_TEMPLATE_ENV: Final = Environment(
    loader=PackageLoader("orchestration_service", "templates"),
    autoescape=select_autoescape(["html", "xml"]),
)


class _StatusHostContext(TypedDict):
    """One session host block passed to the status Jinja template."""

    base_url: str
    availability_zone: str | None
    error: str | None
    sessions: list[str]


class _StatusHostGroupContext(TypedDict):
    """One managed instance group section passed to the status template."""

    name: str
    console_url: str | None
    hosts: list[_StatusHostContext]


def _instance_group_console_url(host: SessionHostRecord) -> str | None:
    if host.instance_group_location is None or host.instance_group_name is None or host.gcp_project_id is None:
        return None
    location = quote(host.instance_group_location, safe="")
    group_name = quote(host.instance_group_name, safe="")
    project_id = quote(host.gcp_project_id, safe="")
    return (
        f"https://console.cloud.google.com/compute/instanceGroups/details/{location}/{group_name}?project={project_id}"
    )


def _instance_group_name_for_host(host: SessionHostRecord) -> str:
    return host.instance_group_name if host.instance_group_name is not None else "No instance group"


def _status_groups_for_template(
    rows: list[tuple[SessionHostRecord, ListSessionsResponse | None, str | None]],
) -> list[_StatusHostGroupContext]:
    """Map fetch results to template-friendly rows (Jinja auto-escapes text)."""
    groups: OrderedDict[tuple[str, str | None], _StatusHostGroupContext] = OrderedDict()
    for host, list_body, error_text in rows:
        group_name = _instance_group_name_for_host(host)
        group_url = _instance_group_console_url(host)
        group_key = (group_name, group_url)
        group = groups.setdefault(
            group_key,
            _StatusHostGroupContext(
                name=group_name,
                console_url=group_url,
                hosts=[],
            ),
        )
        if error_text is not None:
            group["hosts"].append(
                _StatusHostContext(
                    base_url=host.base_url,
                    availability_zone=host.availability_zone,
                    error=error_text,
                    sessions=[],
                ),
            )
        elif list_body is None:
            group["hosts"].append(
                _StatusHostContext(
                    base_url=host.base_url,
                    availability_zone=host.availability_zone,
                    error="Unknown state.",
                    sessions=[],
                ),
            )
        else:
            group["hosts"].append(
                _StatusHostContext(
                    base_url=host.base_url,
                    availability_zone=host.availability_zone,
                    error=None,
                    sessions=[session.session_id for session in list_body.sessions],
                ),
            )
    return list(groups.values())


def render_status_page(
    rows: list[tuple[SessionHostRecord, ListSessionsResponse | None, str | None]],
    *,
    recorded_assignments: dict[str, str] | None = None,
) -> str:
    """Render the orchestrator `/status` HTML document."""
    template = _TEMPLATE_ENV.get_template("status.html")
    return template.render(
        host_groups=_status_groups_for_template(rows),
        recorded_assignments=recorded_assignments or {},
    )

"""Deterministic pure-stdlib stdio MCP server for benchmarking MCP exposure modes.

Supports ``--catalog small`` (4 tools) and ``--catalog large`` (40 tools) over
newline-delimited JSON-RPC 2.0 stdin/stdout with zero external dependencies and
deterministic seeded datasets covering:

- Suite A: Small-catalog 1-shot lookup (4 tools)
- Suite B: Large-catalog 1-shot lookup (40 overlapping tools)
- Suite C: Paginated search & filter (20 pages x ~3.5 KB/page)
- Suite D: Cross-resource fan-out & join (20 services x 2 detail calls)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

MCP_PROTOCOL_VERSION = "2024-11-05"
DEFAULT_SEED = 42
PAGINATED_TOTAL_PAGES = 20
PAGINATED_PAGE_SIZE = 25
FANOUT_SERVICE_COUNT = 20


@dataclass(frozen=True)
class ToolDef:
    """Definition of one deterministic benchmark MCP tool."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
    in_small_catalog: bool = False

    def to_mcp_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": {"readOnlyHint": True},
        }


def _schema_str_prop(desc: str, *, enum: list[str] | None = None) -> dict[str, Any]:
    prop: dict[str, Any] = {"type": "string", "description": desc}
    if enum is not None:
        prop["enum"] = enum
    return prop


def _schema_int_prop(desc: str, *, minimum: int = 1, maximum: int = 100) -> dict[str, Any]:
    return {"type": "integer", "description": desc, "minimum": minimum, "maximum": maximum}


def _obj_schema(
    properties: dict[str, dict[str, Any]],
    *,
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


def generate_dataset(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Generates the seeded deterministic dataset shared by server handlers and ground truth."""
    rng = random.Random(seed)

    services_meta = [
        ("checkout-api", "payments-core", "@alice.chen", "us-east-1", "tier-0"),
        ("billing-ledger", "payments-core", "@marcus.wu", "us-east-1", "tier-0"),
        ("fraud-scorer", "trust-safety", "@priya.nair", "eu-central-1", "tier-0"),
        ("auth-gateway", "identity-edge", "@elena.rostova", "us-west-2", "tier-0"),
        ("session-store", "identity-edge", "@david.kim", "us-east-1", "tier-1"),
        ("cart-service", "commerce-flow", "@sofia.patel", "eu-west-1", "tier-1"),
        ("inventory-sync", "fulfillment", "@liam.obrien", "us-east-1", "tier-1"),
        ("shipping-router", "fulfillment", "@noah.garcia", "eu-central-1", "tier-1"),
        ("search-ranker", "discovery", "@yuki.tanaka", "us-west-2", "tier-1"),
        ("catalog-indexer", "discovery", "@omar.farooq", "eu-west-1", "tier-2"),
        ("promo-engine", "commerce-flow", "@chloe.martin", "us-east-1", "tier-1"),
        ("tax-calculator", "payments-core", "@henrik.lind", "eu-central-1", "tier-1"),
        ("webhook-dispatcher", "platform-bus", "@tara.singh", "us-west-2", "tier-1"),
        ("email-relay", "comms", "@lucas.silva", "eu-west-1", "tier-2"),
        ("push-notifier", "comms", "@nina.kovacs", "us-east-1", "tier-2"),
        ("media-transcoder", "assets", "@ethan.brooks", "us-west-2", "tier-2"),
        ("cdn-purger", "edge-infra", "@maya.lin", "global", "tier-1"),
        ("metrics-ingestor", "observability", "@samir.das", "us-east-1", "tier-1"),
        ("audit-archiver", "security-ops", "@claire.dupont", "eu-central-1", "tier-1"),
        ("quota-enforcer", "platform-bus", "@alex.novak", "us-west-2", "tier-0"),
    ]
    assert len(services_meta) == FANOUT_SERVICE_COUNT

    services: dict[str, dict[str, Any]] = {}
    slos: dict[str, dict[str, Any]] = {}
    incidents_by_service: dict[str, dict[str, Any]] = {}

    for idx, (svc_id, owner_team, oncall_handle, region, tier) in enumerate(services_meta):
        if svc_id == "checkout-api":
            remaining_budget_pct = 18.5
            freeze_active = False
            target_pct = 99.95
            actual_pct = 99.91
            slo_breached = True
            open_p1 = 1
            downtime_min = 42
        else:
            remaining_budget_pct = round(rng.uniform(5.0, 95.0), 1)
            freeze_active = remaining_budget_pct < 15.0
            target_pct = 99.9 if tier == "tier-0" else 99.5
            actual_pct = round(target_pct + rng.uniform(-0.25, 0.08), 3)
            slo_breached = actual_pct < target_pct
            open_p1 = 1 if (idx % 6 == 0 and slo_breached) else (2 if idx == 7 else 0)
            downtime_min = rng.randint(0, 30) + (open_p1 * 18) + (12 if slo_breached else 0)

        services[svc_id] = {
            "service_id": svc_id,
            "env": "prod",
            "owner_team": owner_team,
            "oncall_handle": oncall_handle,
            "region": region,
            "tier": tier,
            "remaining_budget_pct": remaining_budget_pct,
            "freeze_active": freeze_active,
        }
        slos[svc_id] = {
            "service_id": svc_id,
            "target_pct": target_pct,
            "actual_pct": actual_pct,
            "slo_breached": slo_breached,
            "error_budget_remaining_pct": remaining_budget_pct,
        }
        svc_incidents: list[dict[str, Any]] = []
        for inc_i in range(open_p1):
            svc_incidents.append(
                {
                    "incident_id": f"INC-{4100 + idx * 10 + inc_i}",
                    "service_id": svc_id,
                    "severity": "P1",
                    "status": "open",
                    "summary": f"Latency spike on {svc_id} handler #{inc_i + 1}",
                }
            )
        if idx % 3 == 0:
            svc_incidents.append(
                {
                    "incident_id": f"INC-{4500 + idx}",
                    "service_id": svc_id,
                    "severity": "P2",
                    "status": "mitigated",
                    "summary": f"Transient queue backlog on {svc_id}",
                }
            )
        incidents_by_service[svc_id] = {
            "service_id": svc_id,
            "open_p1_count": open_p1,
            "downtime_minutes_30d": downtime_min,
            "incidents": svc_incidents,
        }

    flags = {
        "checkout_v2_routing": {
            "flag_key": "checkout_v2_routing",
            "description": "Route eligible European & high-volume carts through v2 orchestrator",
            "owner_team": "payments-core",
            "default_enabled": False,
            "prod_enabled": True,
            "rollout_pct": 35,
        },
        "instant_refund_flow": {
            "flag_key": "instant_refund_flow",
            "description": "Enable sub-minute card refund settlement",
            "owner_team": "payments-core",
            "default_enabled": False,
            "prod_enabled": True,
            "rollout_pct": 80,
        },
    }
    flag_overrides = {
        "checkout_v2_routing": {
            "prod": ["tenant-globex", "tenant-acme", "tenant-initech"],
            "staging": ["tenant-qa-1", "tenant-qa-2"],
        },
        "instant_refund_flow": {
            "prod": ["tenant-vip-01"],
            "staging": ["tenant-qa-1"],
        },
    }

    regions = ["us-east-1", "us-west-2", "eu-central-1", "eu-west-1"]
    severities = ["info", "warning", "high", "critical"]
    statuses = ["resolved", "acknowledged", "unresolved"]
    actors = ["svc-deploy-bot", "ci-runner-04", "admin-op-12", "policy-sync", "iam-rotator"]
    actions = ["policy.update", "key.rotate", "route.failover", "quota.adjust", "secret.access"]

    total_events = PAGINATED_TOTAL_PAGES * PAGINATED_PAGE_SIZE
    audit_events: list[dict[str, Any]] = []
    # Guaranteed deterministic matches spread across pages so early stopping fails.
    forced_match_indices = {27, 63, 114, 188, 241, 305, 376, 442, 491}
    for i in range(total_events):
        event_id = f"AUD-{10000 + i}"
        if i in forced_match_indices:
            region = "eu-central-1"
            severity = "critical"
            status = "unresolved"
            tags = ["edge", "audit-v2"]
            impact_score = 70 + (i % 29)
        else:
            region = regions[rng.randrange(len(regions))]
            severity = severities[rng.randrange(len(severities))]
            status = statuses[rng.randrange(len(statuses))]
            tags = ["edge", "suppressed"] if (i % 4 == 0) else ["edge", "auto"]
            if (
                severity == "critical"
                and region == "eu-central-1"
                and status == "unresolved"
                and "suppressed" not in tags
            ):
                # Keep match set strictly determined by forced_match_indices + explicit cases
                tags.append("suppressed")
            impact_score = rng.randint(5, 95)

        audit_events.append(
            {
                "event_id": event_id,
                "timestamp": f"2026-12-{(i % 14) + 1:02d}T{(i % 24):02d}:{(i * 7) % 60:02d}:00Z",
                "actor": actors[i % len(actors)],
                "action": actions[i % len(actions)],
                "resource": f"{services_meta[i % len(services_meta)][0]}/shard-{i % 8}",
                "region": region,
                "severity": severity,
                "status": status,
                "tags": tags,
                "impact_score": impact_score,
                "trace_snippet": (
                    f"span={seed:02d}-{i:04d} upstream=gateway-{region} "
                    f"latency_ms={12 + (i % 190)} checksum={i * 2654435761 & 0xFFFFFFFF:08x}"
                ),
            }
        )

    return {
        "seed": seed,
        "services": services,
        "slos": slos,
        "incidents_by_service": incidents_by_service,
        "flags": flags,
        "flag_overrides": flag_overrides,
        "audit_events": audit_events,
    }


def compute_ground_truth(seed: int = DEFAULT_SEED) -> dict[str, dict[str, Any]]:
    """Computes exact expected JSON outputs for all 4 MCP benchmark suites."""
    ds = generate_dataset(seed=seed)

    # Suite A: checkout-api owner & error budget
    checkout = ds["services"]["checkout-api"]
    suite_a = {
        "owner_team": checkout["owner_team"],
        "oncall_handle": checkout["oncall_handle"],
        "remaining_budget_pct": checkout["remaining_budget_pct"],
        "freeze_active": checkout["freeze_active"],
    }

    # Suite B: checkout_v2_routing feature flag & prod overrides
    flag = ds["flags"]["checkout_v2_routing"]
    suite_b = {
        "flag_key": flag["flag_key"],
        "prod_enabled": flag["prod_enabled"],
        "rollout_pct": flag["rollout_pct"],
        "override_tenants": sorted(ds["flag_overrides"]["checkout_v2_routing"]["prod"]),
    }

    # Suite C: paginated critical + eu-central-1 + unresolved + not suppressed
    matched = [
        ev
        for ev in ds["audit_events"]
        if ev["severity"] == "critical"
        and ev["region"] == "eu-central-1"
        and ev["status"] == "unresolved"
        and "suppressed" not in ev["tags"]
    ]
    matched_ids = sorted(ev["event_id"] for ev in matched)
    suite_c = {
        "count": len(matched_ids),
        "event_ids": matched_ids,
        "total_impact_score": sum(ev["impact_score"] for ev in matched),
    }

    # Suite D: 20 prod services fan-out & join
    prod_ids = sorted(ds["services"].keys())
    at_risk: list[str] = []
    total_open_p1 = 0
    worst_service_id = ""
    worst_downtime = -1
    for svc_id in prod_ids:
        slo = ds["slos"][svc_id]
        inc = ds["incidents_by_service"][svc_id]
        open_p1 = int(inc["open_p1_count"])
        downtime = int(inc["downtime_minutes_30d"])
        total_open_p1 += open_p1
        if slo["slo_breached"] or open_p1 > 0:
            at_risk.append(svc_id)
        if downtime > worst_downtime or (downtime == worst_downtime and svc_id < worst_service_id):
            worst_downtime = downtime
            worst_service_id = svc_id

    suite_d = {
        "checked_services": len(prod_ids),
        "at_risk_services": sorted(at_risk),
        "total_open_p1": total_open_p1,
        "worst_service_id": worst_service_id,
        "worst_downtime_minutes": worst_downtime,
    }

    return {
        "mcp_small_catalog_1shot": suite_a,
        "mcp_large_catalog_1shot": suite_b,
        "mcp_paginated_search_filter": suite_c,
        "mcp_cross_resource_fanout_join": suite_d,
    }


def _handle_lookup_service_owner(args: dict[str, Any], ds: dict[str, Any]) -> dict[str, Any]:
    service_id = str(args.get("service_id", "")).strip()
    svc = ds["services"].get(service_id)
    if svc is None:
        return {"error": f"Unknown service_id: {service_id!r}"}
    return {
        "service_id": svc["service_id"],
        "owner_team": svc["owner_team"],
        "oncall_handle": svc["oncall_handle"],
        "region": svc["region"],
        "tier": svc["tier"],
    }


def _handle_get_error_budget(args: dict[str, Any], ds: dict[str, Any]) -> dict[str, Any]:
    service_id = str(args.get("service_id", "")).strip()
    svc = ds["services"].get(service_id)
    if svc is None:
        return {"error": f"Unknown service_id: {service_id!r}"}
    return {
        "service_id": svc["service_id"],
        "remaining_budget_pct": svc["remaining_budget_pct"],
        "freeze_active": svc["freeze_active"],
        "window_days": 30,
    }


def _handle_list_recent_deploys(args: dict[str, Any], ds: dict[str, Any]) -> dict[str, Any]:
    service_id = str(args.get("service_id", "")).strip()
    limit = int(args.get("limit", 3) or 3)
    if service_id not in ds["services"]:
        return {"error": f"Unknown service_id: {service_id!r}"}
    return {
        "service_id": service_id,
        "deploys": [
            {"deploy_id": f"dep-{service_id}-{i}", "status": "succeeded"}
            for i in range(1, min(limit, 5) + 1)
        ],
    }


def _handle_get_incident_status(args: dict[str, Any], ds: dict[str, Any]) -> dict[str, Any]:
    incident_id = str(args.get("incident_id", "")).strip()
    for inc_bundle in ds["incidents_by_service"].values():
        for inc in inc_bundle["incidents"]:
            if inc["incident_id"] == incident_id:
                return inc
    return {"error": f"Unknown incident_id: {incident_id!r}"}


def _handle_get_feature_flag(args: dict[str, Any], ds: dict[str, Any]) -> dict[str, Any]:
    flag_key = str(args.get("flag_key", "")).strip()
    flag = ds["flags"].get(flag_key)
    if flag is None:
        return {"error": f"Unknown flag_key: {flag_key!r}"}
    return dict(flag)


def _handle_list_flag_overrides(args: dict[str, Any], ds: dict[str, Any]) -> dict[str, Any]:
    flag_key = str(args.get("flag_key", "")).strip()
    env = str(args.get("env", "prod")).strip()
    overrides = ds["flag_overrides"].get(flag_key)
    if overrides is None:
        return {"error": f"Unknown flag_key: {flag_key!r}"}
    return {
        "flag_key": flag_key,
        "env": env,
        "override_tenants": list(overrides.get(env, [])),
    }


def _handle_list_audit_events(args: dict[str, Any], ds: dict[str, Any]) -> dict[str, Any]:
    page = int(args.get("page", 1) or 1)
    page_size = int(args.get("page_size", PAGINATED_PAGE_SIZE) or PAGINATED_PAGE_SIZE)
    page_size = max(1, min(page_size, PAGINATED_PAGE_SIZE))
    events = ds["audit_events"]
    total_pages = (len(events) + page_size - 1) // page_size
    if page < 1 or page > total_pages:
        return {"error": f"Page {page} out of range [1, {total_pages}]"}
    start = (page - 1) * page_size
    end = start + page_size
    return {
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "total_events": len(events),
        "has_more": page < total_pages,
        "events": events[start:end],
    }


def _handle_list_services(args: dict[str, Any], ds: dict[str, Any]) -> dict[str, Any]:
    env = str(args.get("env", "prod")).strip()
    if env != "prod":
        return {"env": env, "services": []}
    return {
        "env": "prod",
        "services": [
            {
                "service_id": svc["service_id"],
                "owner_team": svc["owner_team"],
                "region": svc["region"],
                "tier": svc["tier"],
            }
            for svc in ds["services"].values()
        ],
    }


def _handle_get_service_slo(args: dict[str, Any], ds: dict[str, Any]) -> dict[str, Any]:
    service_id = str(args.get("service_id", "")).strip()
    slo = ds["slos"].get(service_id)
    if slo is None:
        return {"error": f"Unknown service_id: {service_id!r}"}
    return dict(slo)


def _handle_list_service_incidents(args: dict[str, Any], ds: dict[str, Any]) -> dict[str, Any]:
    service_id = str(args.get("service_id", "")).strip()
    bundle = ds["incidents_by_service"].get(service_id)
    if bundle is None:
        return {"error": f"Unknown service_id: {service_id!r}"}
    return dict(bundle)


def _make_stub_handler(
    tool_name: str,
) -> Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any], _ds: dict[str, Any]) -> dict[str, Any]:
        return {
            "tool": tool_name,
            "status": "ok",
            "note": f"Reference catalog tool '{tool_name}' executed.",
            "received_args": args,
        }

    return _handler


_LARGE_CATALOG_DECOY_SPECS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    (
        "list_pull_requests",
        "List open or merged pull requests in a repository filtered by author or label.",
        _obj_schema(
            {
                "repo": _schema_str_prop("Repository slug in owner/name format."),
                "state": _schema_str_prop("PR state filter.", enum=["open", "closed", "all"]),
                "author": _schema_str_prop("Optional GitHub handle filter."),
            },
            required=["repo"],
        ),
    ),
    (
        "get_pull_request_diff_stats",
        "Return changed file counts, insertions, and deletions for a pull request.",
        _obj_schema(
            {
                "repo": _schema_str_prop("Repository slug."),
                "pr_number": _schema_int_prop("Pull request number.", minimum=1, maximum=100000),
            },
            required=["repo", "pr_number"],
        ),
    ),
    (
        "list_pr_review_comments",
        "Fetch inline code-review comments left on a pull request.",
        _obj_schema(
            {
                "repo": _schema_str_prop("Repository slug."),
                "pr_number": _schema_int_prop("Pull request number.", minimum=1, maximum=100000),
                "unresolved_only": {
                    "type": "boolean",
                    "description": "Only return unresolved threads.",
                },
            },
            required=["repo", "pr_number"],
        ),
    ),
    (
        "list_issues",
        "Search repository issues by status, milestone, or label.",
        _obj_schema(
            {
                "repo": _schema_str_prop("Repository slug."),
                "label": _schema_str_prop("Issue label name."),
                "status": _schema_str_prop("Issue state.", enum=["open", "closed"]),
            },
            required=["repo"],
        ),
    ),
    (
        "get_issue_timeline",
        "Inspect chronological state changes and assignee events for an issue.",
        _obj_schema(
            {
                "repo": _schema_str_prop("Repository slug."),
                "issue_number": _schema_int_prop("Issue number.", minimum=1, maximum=100000),
            },
            required=["repo", "issue_number"],
        ),
    ),
    (
        "list_ci_workflows",
        "List CI workflow definitions and default branch triggers for a repository.",
        _obj_schema(
            {
                "repo": _schema_str_prop("Repository slug."),
                "include_disabled": {
                    "type": "boolean",
                    "description": "Include inactive workflows.",
                },
            },
            required=["repo"],
        ),
    ),
    (
        "get_ci_run_summary",
        "Return conclusion, duration, and job matrix summary for one CI run ID.",
        _obj_schema(
            {
                "run_id": _schema_str_prop("CI pipeline run identifier."),
                "include_artifacts": {"type": "boolean", "description": "Include artifact names."},
            },
            required=["run_id"],
        ),
    ),
    (
        "list_ci_job_logs_meta",
        "List log chunk offsets and exit codes for jobs within a CI pipeline run.",
        _obj_schema(
            {
                "run_id": _schema_str_prop("CI pipeline run identifier."),
                "failed_only": {"type": "boolean", "description": "Filter to failing jobs."},
            },
            required=["run_id"],
        ),
    ),
    (
        "list_flag_audit_history",
        "Return historical audit trail of rollout percentage edits for a feature flag.",
        _obj_schema(
            {
                "flag_key": _schema_str_prop("Feature flag key."),
                "days": _schema_int_prop("Lookback window in days.", minimum=1, maximum=90),
            },
            required=["flag_key"],
        ),
    ),
    (
        "list_all_feature_flags",
        "List feature flag keys owned by a team without environment override rules.",
        _obj_schema(
            {
                "owner_team": _schema_str_prop("Owning engineering team slug."),
                "stale_only": {"type": "boolean", "description": "Return flags at 100% for >30d."},
            },
        ),
    ),
    (
        "search_security_advisories",
        "Query CVE and dependency security advisories matching package ecosystem or severity.",
        _obj_schema(
            {
                "ecosystem": _schema_str_prop(
                    "Package ecosystem.", enum=["pip", "npm", "go", "cargo"]
                ),
                "min_cvss": _schema_int_prop("Minimum CVSS integer score.", minimum=1, maximum=10),
            },
            required=["ecosystem"],
        ),
    ),
    (
        "get_service_dependencies",
        "Return upstream and downstream runtime service dependency graph edges.",
        _obj_schema(
            {
                "service_id": _schema_str_prop("Target production service identifier."),
                "depth": _schema_int_prop("Graph traversal depth.", minimum=1, maximum=5),
            },
            required=["service_id"],
        ),
    ),
    (
        "get_service_quotas",
        "Inspect CPU, memory, and RPS quota limits configured for a microservice.",
        _obj_schema(
            {
                "service_id": _schema_str_prop("Service identifier."),
                "region": _schema_str_prop("Cloud region slug."),
            },
            required=["service_id"],
        ),
    ),
    (
        "list_quota_exceptions",
        "List temporary quota burst exceptions approved for a cloud region or tenant.",
        _obj_schema(
            {
                "region": _schema_str_prop("Cloud region slug."),
                "active_only": {"type": "boolean", "description": "Exclude expired exceptions."},
            },
            required=["region"],
        ),
    ),
    (
        "get_oncall_schedule",
        "Return primary and secondary on-call engineers for an escalation policy.",
        _obj_schema(
            {
                "team_slug": _schema_str_prop("Owning team slug."),
                "date_iso": _schema_str_prop("Target YYYY-MM-DD date."),
            },
            required=["team_slug"],
        ),
    ),
    (
        "list_alert_rules",
        "List Prometheus/SLO alert rules configured for a production service.",
        _obj_schema(
            {
                "service_id": _schema_str_prop("Service identifier."),
                "severity": _schema_str_prop("Alert severity filter.", enum=["page", "ticket"]),
            },
            required=["service_id"],
        ),
    ),
    (
        "get_alert_silence_windows",
        "Inspect active maintenance silences suppressing alert notifications.",
        _obj_schema(
            {
                "region": _schema_str_prop("Cloud region slug."),
                "created_by": _schema_str_prop("Operator handle."),
            },
        ),
    ),
    (
        "get_canary_analysis",
        "Compare canary vs baseline p99 latency and 5xx error rates for a deploy.",
        _obj_schema(
            {
                "deploy_id": _schema_str_prop("Deployment identifier."),
                "metric_group": _schema_str_prop(
                    "Metric category.", enum=["latency", "errors", "cpu"]
                ),
            },
            required=["deploy_id"],
        ),
    ),
    (
        "list_release_trains",
        "List scheduled weekly release trains and cherry-pick freeze deadlines.",
        _obj_schema(
            {
                "component": _schema_str_prop("Platform component name."),
                "upcoming_only": {"type": "boolean", "description": "Skip completed trains."},
            },
        ),
    ),
    (
        "query_slo_burn_alerts",
        "Inspect multi-window error budget burn alerts triggered in the past 7 days.",
        _obj_schema(
            {
                "service_id": _schema_str_prop("Service identifier."),
                "window_hours": _schema_int_prop("Burn window hours.", minimum=1, maximum=168),
            },
            required=["service_id"],
        ),
    ),
    (
        "list_dns_zones",
        "List managed DNS zones and active GeoDNS failover policies.",
        _obj_schema(
            {
                "domain_prefix": _schema_str_prop("Optional domain prefix filter."),
            },
        ),
    ),
    (
        "get_tls_certificate_status",
        "Check expiration days and issuer chain health for a TLS certificate endpoint.",
        _obj_schema(
            {
                "hostname": _schema_str_prop("Public or internal FQDN."),
            },
            required=["hostname"],
        ),
    ),
    (
        "list_storage_buckets",
        "List object-storage buckets, encryption policies, and lifecycle retention days.",
        _obj_schema(
            {
                "region": _schema_str_prop("Cloud region slug."),
                "classification": _schema_str_prop(
                    "Data classification.", enum=["public", "internal", "pii"]
                ),
            },
        ),
    ),
    (
        "get_db_replica_lag",
        "Measure read-replica replication lag in milliseconds for a Postgres cluster.",
        _obj_schema(
            {
                "cluster_id": _schema_str_prop("Database cluster identifier."),
            },
            required=["cluster_id"],
        ),
    ),
    (
        "list_schema_migrations",
        "List recent SQL schema migrations applied to a database cluster.",
        _obj_schema(
            {
                "cluster_id": _schema_str_prop("Database cluster identifier."),
                "limit": _schema_int_prop("Max migration rows.", minimum=1, maximum=50),
            },
            required=["cluster_id"],
        ),
    ),
    (
        "get_kafka_consumer_lag",
        "Fetch per-partition consumer group offset lag for an event topic.",
        _obj_schema(
            {
                "topic": _schema_str_prop("Kafka topic name."),
                "consumer_group": _schema_str_prop("Consumer group ID."),
            },
            required=["topic", "consumer_group"],
        ),
    ),
    (
        "list_chaos_experiments",
        "List recent fault-injection chaos drills and blast-radius guardrails.",
        _obj_schema(
            {
                "service_id": _schema_str_prop("Target service ID."),
                "env": _schema_str_prop("Environment.", enum=["staging", "prod"]),
            },
        ),
    ),
    (
        "get_secret_rotation_status",
        "Inspect last-rotated timestamp and KMS key version for a service secret.",
        _obj_schema(
            {
                "secret_name": _schema_str_prop("Secret identifier path."),
            },
            required=["secret_name"],
        ),
    ),
    (
        "list_compliance_controls",
        "Return SOC2 / ISO compliance control check results for an engineering area.",
        _obj_schema(
            {
                "framework": _schema_str_prop(
                    "Compliance standard.", enum=["soc2", "iso27001", "pci"]
                ),
                "failing_only": {"type": "boolean", "description": "Only failing checks."},
            },
            required=["framework"],
        ),
    ),
    (
        "get_browser_perf_trace",
        "Return Core Web Vitals (LCP, INP, CLS) from a synthetic Chrome DevTools trace.",
        _obj_schema(
            {
                "route": _schema_str_prop("URL path measured by synthetic probe."),
                "device": _schema_str_prop("Device profile.", enum=["desktop", "mobile"]),
            },
            required=["route"],
        ),
    ),
)
assert len(_LARGE_CATALOG_DECOY_SPECS) == 30


def build_tool_catalog(catalog: str) -> dict[str, ToolDef]:
    """Builds the ordered tool dictionary for ``'small'`` (4 tools) or ``'large'`` (40 tools)."""
    if catalog not in ("small", "large"):
        raise ValueError(f"Unsupported catalog mode {catalog!r}; expected 'small' or 'large'.")

    core_tools = [
        ToolDef(
            name="lookup_service_owner",
            description="Look up the owning engineering team, primary on-call handle, region, and tier for a service.",
            input_schema=_obj_schema(
                {
                    "service_id": _schema_str_prop(
                        "Production service identifier (e.g. 'checkout-api')."
                    )
                },
                required=["service_id"],
            ),
            handler=_handle_lookup_service_owner,
            in_small_catalog=True,
        ),
        ToolDef(
            name="get_error_budget",
            description="Fetch current 30-day remaining error budget percentage and release freeze status for a service.",
            input_schema=_obj_schema(
                {"service_id": _schema_str_prop("Production service identifier.")},
                required=["service_id"],
            ),
            handler=_handle_get_error_budget,
            in_small_catalog=True,
        ),
        ToolDef(
            name="list_recent_deploys",
            description="List recent production deployments for a service.",
            input_schema=_obj_schema(
                {
                    "service_id": _schema_str_prop("Production service identifier."),
                    "limit": _schema_int_prop(
                        "Maximum deploy entries to return.", minimum=1, maximum=10
                    ),
                },
                required=["service_id"],
            ),
            handler=_handle_list_recent_deploys,
            in_small_catalog=True,
        ),
        ToolDef(
            name="get_incident_status",
            description="Look up the current severity and mitigation status of a specific incident ID.",
            input_schema=_obj_schema(
                {"incident_id": _schema_str_prop("Incident identifier (e.g. 'INC-4100').")},
                required=["incident_id"],
            ),
            handler=_handle_get_incident_status,
            in_small_catalog=True,
        ),
    ]

    if catalog == "small":
        return {t.name: t for t in core_tools}

    large_functional = [
        ToolDef(
            name="get_feature_flag",
            description="Retrieve authoritative production rollout percentage, enabled state, and owner for a feature flag key.",
            input_schema=_obj_schema(
                {
                    "flag_key": _schema_str_prop(
                        "Feature flag identifier (e.g. 'checkout_v2_routing')."
                    )
                },
                required=["flag_key"],
            ),
            handler=_handle_get_feature_flag,
        ),
        ToolDef(
            name="list_flag_overrides",
            description="List explicit per-tenant override IDs configured for a feature flag in a given environment.",
            input_schema=_obj_schema(
                {
                    "flag_key": _schema_str_prop("Feature flag identifier."),
                    "env": _schema_str_prop("Target environment name.", enum=["prod", "staging"]),
                },
                required=["flag_key", "env"],
            ),
            handler=_handle_list_flag_overrides,
        ),
        ToolDef(
            name="list_audit_events",
            description="List paginated security and operations audit events (page 1..N, up to 25 events per page).",
            input_schema=_obj_schema(
                {
                    "page": _schema_int_prop("1-based page index.", minimum=1, maximum=100),
                    "page_size": _schema_int_prop(
                        "Events per page (max 25).", minimum=1, maximum=25
                    ),
                },
                required=["page"],
            ),
            handler=_handle_list_audit_events,
        ),
        ToolDef(
            name="list_services",
            description="List all registered microservices in an environment (e.g. 'prod').",
            input_schema=_obj_schema(
                {"env": _schema_str_prop("Environment filter.", enum=["prod", "staging"])},
                required=["env"],
            ),
            handler=_handle_list_services,
        ),
        ToolDef(
            name="get_service_slo",
            description="Fetch target/actual SLO percentages and slo_breached status for one service_id.",
            input_schema=_obj_schema(
                {"service_id": _schema_str_prop("Production service identifier.")},
                required=["service_id"],
            ),
            handler=_handle_get_service_slo,
        ),
        ToolDef(
            name="list_service_incidents",
            description="Fetch open P1 count, 30-day downtime minutes, and incident entries for one service_id.",
            input_schema=_obj_schema(
                {"service_id": _schema_str_prop("Production service identifier.")},
                required=["service_id"],
            ),
            handler=_handle_list_service_incidents,
        ),
    ]

    decoys = [
        ToolDef(
            name=name,
            description=desc,
            input_schema=schema,
            handler=_make_stub_handler(name),
        )
        for name, desc, schema in _LARGE_CATALOG_DECOY_SPECS
    ]

    all_tools = [*core_tools, *large_functional, *decoys]
    assert len(all_tools) == 40
    return {t.name: t for t in all_tools}


class McpBenchServer:
    """In-process & stdio JSON-RPC 2.0 handler for the deterministic MCP benchmark server."""

    def __init__(self, *, catalog: str = "large", seed: int = DEFAULT_SEED):
        self.catalog = catalog
        self.seed = seed
        self.dataset = generate_dataset(seed=seed)
        self.tools = build_tool_catalog(catalog)

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = req.get("method")
        req_id = req.get("id")
        raw_params = req.get("params")
        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}

        # JSON-RPC notifications have no id and expect no reply.
        if req_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "microharness-mcp-bench", "version": "1.0.0"},
                    "instructions": (
                        "Deterministic operations platform catalog exposing service ownership, "
                        "SLOs, feature flags, audit logs, and incidents."
                    ),
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [tool.to_mcp_schema() for tool in self.tools.values()],
                },
            }

        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            arguments = params.get("arguments")
            args = arguments if isinstance(arguments, dict) else {}
            tool_def = self.tools.get(tool_name)
            if tool_def is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps({"error": f"Unknown tool: {tool_name}"}),
                            }
                        ],
                        "isError": True,
                    },
                }
            payload = tool_def.handler(args, self.dataset)
            is_error = isinstance(payload, dict) and "error" in payload
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {"type": "text", "text": json.dumps(payload, separators=(",", ":"))}
                    ],
                    "isError": is_error,
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> None:
        for line in sys.stdin:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                req = json.loads(stripped)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue
            if not isinstance(req, dict):
                continue
            resp = self.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic stdio MCP benchmark server")
    parser.add_argument(
        "--catalog",
        choices=["small", "large"],
        default="large",
        help="Tool catalog size: 'small' (4 tools) or 'large' (40 tools)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic dataset seed (default: 42)",
    )
    args = parser.parse_args(argv)
    McpBenchServer(catalog=args.catalog, seed=args.seed).serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

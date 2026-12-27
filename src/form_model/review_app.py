"""Local-only, server-rendered M2.5 human review application."""

from __future__ import annotations

import html
import json
import secrets
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from form_model.reviews import REVIEW_STATUSES, ReviewRecord, ReviewStore


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _json(value: Any) -> str:
    return _e(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _layout(title: str, body: str, store: ReviewStore) -> str:
    progress = store.progress()
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(title)} · M2.5 Reviewer</title>
<style>
:root{{--ink:#25231f;--muted:#6d6a63;--paper:#f7f5ef;--panel:#fff;--line:#ddd8cc;--accent:#245b50;--warn:#8a4b22}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 system-ui,-apple-system,sans-serif}}
nav{{padding:16px 24px;background:#203e37;color:#fff;display:flex;gap:20px;align-items:center}}nav a{{color:#fff;text-decoration:none}}nav strong{{margin-right:auto}}
main{{max-width:1280px;margin:24px auto;padding:0 20px}}h1,h2,h3{{line-height:1.2}}a{{color:var(--accent)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:16px 0}}.card,.panel{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px}}
.card b{{display:block;font-size:1.6rem}}.muted{{color:var(--muted)}}.notice{{padding:12px;background:#e7f0e9;border-radius:8px;margin:12px 0}}.error{{background:#f7e7df;color:var(--warn)}}
table{{width:100%;border-collapse:collapse;background:var(--panel)}}th,td{{padding:10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}th{{font-size:.85rem;color:var(--muted)}}
.badge{{display:inline-block;padding:2px 8px;border-radius:12px;background:#e8e4da;font-size:.8rem}}.agree{{background:#dcebdc}}.disagree{{background:#f3dcd4}}.pending,.unclear{{background:#f1e8c9}}
.poetry{{font:16px/1.75 ui-monospace,SFMono-Regular,monospace;white-space:pre-wrap;margin:0}}.line{{display:grid;grid-template-columns:42px 1fr;gap:10px}}.line span:first-child{{color:var(--muted);text-align:right;user-select:none}}
.columns{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:18px}}@media(max-width:850px){{.columns{{grid-template-columns:1fr}}}}
label{{display:block;font-weight:600;margin-top:12px}}input,select,textarea{{width:100%;padding:9px;border:1px solid var(--line);border-radius:6px;background:#fff;font:inherit}}textarea{{min-height:110px}}button,.button{{display:inline-block;padding:9px 14px;border:0;border-radius:6px;background:var(--accent);color:#fff;font:inherit;cursor:pointer;text-decoration:none}}button.secondary,.button.secondary{{background:#67635b}}button.link{{background:transparent;color:var(--accent);padding:0}}
.bar{{height:8px;background:#e8e4da;border-radius:5px;overflow:hidden;min-width:90px}}.bar span{{display:block;height:100%;background:var(--accent)}}.prob{{display:grid;grid-template-columns:110px 1fr 60px;gap:8px;align-items:center}}
details{{margin-top:12px}}pre{{white-space:pre-wrap;word-break:break-word;background:#f1eee7;padding:10px;border-radius:6px}}form.filters{{display:flex;gap:10px;align-items:end;flex-wrap:wrap}}form.filters label{{min-width:140px}}
</style></head><body>
<nav><strong><a href="/">M2.5 Reviewer</a></strong><a href="/">Queue</a><a href="/decisions">Decision log</a><span>{progress["approved"]}/{progress["records"]} agreed</span></nav>
<main>{body}</main></body></html>"""


def _status_badge(status: str) -> str:
    return f'<span class="badge {_e(status)}">{_e(status)}</span>'


def _poem(text: str) -> str:
    rows = []
    number = 0
    for raw in text.splitlines():
        if not raw.strip():
            rows.append('<div style="height:16px"></div>')
            continue
        number += 1
        rows.append(
            f'<div class="line"><span>{number}</span><span>{_e(raw)}</span></div>'
        )
    return f'<div class="poetry">{"".join(rows)}</div>'


def _target(record: ReviewRecord) -> str:
    if not record.target:
        return '<p class="muted">No target distribution supplied.</p>'
    rows = []
    for identifier, probability in sorted(record.target.items()):
        rows.append(
            f'<div class="prob"><code>{_e(identifier)}</code>'
            f'<div class="bar"><span style="width:{probability * 100:.2f}%"></span></div>'
            f"<span>{probability:.2%}</span></div>"
        )
    return "".join(rows)


def _evidence(evidence: dict[str, Any]) -> str:
    if "constraints" not in evidence:
        return f"<pre>{_json(evidence)}</pre>"
    rows = [
        f"<p>Form: <strong>{_e(evidence.get('name'))}</strong> · {_status_badge(evidence.get('status', 'unknown'))}</p>",
        "<table><thead><tr><th>Constraint</th><th>Expected</th><th>Observed</th><th>Status</th></tr></thead><tbody>",
    ]
    for constraint in evidence["constraints"]:
        rows.append(
            f"<tr><td>{_e(constraint['name'])}</td><td>{_json(constraint['expected'])}</td>"
            f"<td>{_json(constraint['observed'])}</td><td>{_e(constraint['status'])}</td></tr>"
        )
    rows.append("</tbody></table>")
    if evidence.get("warnings"):
        rows.append(
            f"<details><summary>Warnings ({len(evidence['warnings'])})</summary><pre>{_json(evidence['warnings'])}</pre></details>"
        )
    return "".join(rows)


def create_app(
    store: ReviewStore,
    *,
    blind: bool = False,
    default_reviewer: str = "Doug",
    reviewer_options: tuple[str, ...] | None = None,
) -> FastAPI:
    app = FastAPI(title="M2.5 Local Reviewer", docs_url=None, redoc_url=None)
    app.state.review_token = secrets.token_urlsafe(24)
    app.state.blind = blind
    app.state.default_reviewer = default_reviewer
    app.state.reviewer_options = reviewer_options or (default_reviewer,)

    @app.get("/", response_class=HTMLResponse)
    def queue(request: Request) -> str:
        parameters = request.query_params
        status = parameters.get("status", "")
        question_type = parameters.get("type", "")
        spec = parameters.get("spec", "")
        reviewer = parameters.get("reviewer", "")
        query = parameters.get("q", "").casefold()
        records = store.records
        if status in REVIEW_STATUSES:
            records = [record for record in records if record.status == status]
        if question_type:
            records = [
                record for record in records if record.question_type == question_type
            ]
        if spec:
            records = [record for record in records if record.spec == spec]
        if reviewer:
            records = [record for record in records if record.reviewer == reviewer]
        if query:
            records = [
                record
                for record in records
                if query in record.text.casefold()
                or query in record.question.get("text", "").casefold()
            ]
        progress = store.progress()
        cards = "".join(
            f'<div class="card"><b>{value}</b><span>{_e(label)}</span></div>'
            for label, value in (
                ("Total", progress["records"]),
                ("Agree", progress["approved"]),
                ("Disagree", progress["disagreements"]),
                ("Pending", progress["pending"]),
            )
        )
        specs = sorted({record.spec for record in store.records})
        types = sorted({record.question_type for record in store.records})

        def options(values, selected):
            return "".join(
                f'<option value="{_e(value)}"{" selected" if value == selected else ""}>{_e(value or "All")}</option>'
                for value in values
            )

        rows = []
        for record in records:
            rows.append(
                f'<tr><td><a href="/review/{record.identifier}">{record.identifier}</a></td>'
                f"<td>{_e(record.spec)}</td><td>{_e(record.question_type)}</td>"
                f"<td>{_e(record.question.get('text', 'Whole-form review'))}</td>"
                f"<td>{_status_badge(record.status)}</td><td>{_e(record.reviewer or '—')}</td></tr>"
            )
        body = f"""
<h1>Review queue</h1><div class="grid">{cards}</div>
<form class="filters" method="get">
<label>Status<select name="status">{options(["", "agree", "disagree", "unclear", "pending"], status)}</select></label>
<label>Type<select name="type">{options(["", *types], question_type)}</select></label>
<label>Form<select name="spec">{options(["", *specs], spec)}</select></label>
<label>Reviewer<input name="reviewer" value="{_e(reviewer)}"></label>
<label>Search<input name="q" value="{_e(parameters.get("q", ""))}"></label>
<button>Filter</button> <a href="/">Reset</a>
</form>
<p class="muted">{len(records)} shown. Source file is never modified; decisions are appended separately.</p>
<table><thead><tr><th>Record</th><th>Form</th><th>Type</th><th>Question</th><th>Status</th><th>Reviewer</th></tr></thead>
<tbody>{"".join(rows) or '<tr><td colspan="6">No matching records.</td></tr>'}</tbody></table>
"""
        return _layout("Review queue", body, store)

    @app.get("/review/{identifier}", response_class=HTMLResponse)
    def review(identifier: str, request: Request) -> str:
        try:
            record = store.get(identifier)
        except KeyError:
            return HTMLResponse(
                _layout("Not found", "<h1>Record not found</h1>", store),
                status_code=404,
            )
        reveal = request.query_params.get("reveal") == "1"
        show_evidence = not app.state.blind or reveal
        records = store.records
        next_id = (
            records[record.index + 1].identifier
            if record.index + 1 < len(records)
            else None
        )
        saved = request.query_params.get("saved") == "1"
        question = record.question
        options = (
            "".join(
                f"<li><code>{_e(option['id'])}</code> · {_e(option.get('text', ''))}"
                f"<br><span class='muted'>{_e(option.get('criteria', ''))}</span></li>"
                for option in question.get("options", [])
            )
            or "<li>Whole-form structural review</li>"
        )
        evidence_html = _evidence(store.evidence(identifier)) if show_evidence else ""
        if not show_evidence:
            evidence_html = f'<p><a class="button" href="/review/{identifier}?reveal=1">Reveal analyzer evidence</a></p>'
        history = store.history(identifier) if show_evidence else []
        history_html = "".join(
            f"<tr><td>{_e(decision.timestamp)}</td><td>{_e(decision.reviewer)}</td>"
            f"<td>{_e(decision.previous_status)} → {_e(decision.status)}</td><td>{_e(decision.notes)}</td></tr>"
            for decision in reversed(history)
        )
        source = (
            dict(record.payload.get("source", {}))
            if show_evidence
            else {"spec": record.spec}
        )
        next_query = f"?next={next_id}" if next_id else ""
        next_input = (
            f'<input type="hidden" name="next" value="{next_id}">' if next_id else ""
        )
        next_text = "Save and next" if next_id else "Save decision"

        def selected(status):
            return " selected" if record.status == status and show_evidence else ""

        current_reviewer = record.reviewer or app.state.default_reviewer
        reviewer_names = list(app.state.reviewer_options)
        other_reviewer = current_reviewer not in reviewer_names
        reviewer_choices = "".join(
            f'<option value="{_e(name)}"{" selected" if name == current_reviewer else ""}>{_e(name)}</option>'
            for name in reviewer_names
        )
        reviewer_choices += f'<option value="__other__"{" selected" if other_reviewer else ""}>Other…</option>'

        body = f"""
<p><a href="/">← Queue</a></p><h1>{record.identifier}</h1>
<p>{_e(record.spec)} · {_e(record.question_type)} · {_status_badge(record.status if show_evidence else "pending")}</p>
{('<div class="notice">Decision saved.</div>' if saved else "")}
<div class="columns"><section class="panel"><h2>Poem</h2>{_poem(record.text)}</section>
<section class="panel"><h2>Question</h2><h3>{_e(question.get("text", "Review this poem"))}</h3>
<ul>{options}</ul><h3>Source</h3><pre>{_json(source)}</pre></section></div>
<div class="columns" style="margin-top:18px"><section class="panel"><h2>Target</h2>{_target(record) if show_evidence else '<p class="muted">Hidden for blind review.</p>'}</section>
<section class="panel"><h2>Analyzer evidence</h2>{evidence_html}</section></div>
<section class="panel" style="margin-top:18px"><h2>Your decision</h2>
<form method="post" action="/review/{identifier}{next_query}">
<input type="hidden" name="token" value="{app.state.review_token}">{next_input}
<label>Reviewer<select id="reviewer-select" name="reviewer">{reviewer_choices}</select></label>
<label id="other-reviewer-label">Other name<input id="other-reviewer" name="other_reviewer" maxlength="80" value="{_e(current_reviewer if other_reviewer else "")}" placeholder="Reviewer name"></label>
<script>
const reviewerSelect = document.getElementById('reviewer-select');
const otherLabel = document.getElementById('other-reviewer-label');
function toggleOtherReviewer() {{ otherLabel.style.display = reviewerSelect.value === '__other__' ? 'block' : 'none'; }}
reviewerSelect.addEventListener('change', toggleOtherReviewer);
toggleOtherReviewer();
</script>
<label>Status<select name="status"><option value="agree"{selected("agree")}>Agree</option><option value="disagree"{selected("disagree")}>Disagree</option><option value="unclear"{selected("unclear")}>Unclear</option><option value="pending"{selected("pending")}>Pending</option></select></label>
<label>Notes (required for disagree/unclear)<textarea name="notes" maxlength="4000">{_e(record.notes if show_evidence else "")}</textarea></label>
<p><button type="submit">{next_text}</button></p></form></section>
<section class="panel" style="margin-top:18px"><h2>Decision history</h2>
<table><thead><tr><th>Time</th><th>Reviewer</th><th>Transition</th><th>Notes</th></tr></thead>
<tbody>{history_html or '<tr><td colspan="4">No logged decisions.</td></tr>'}</tbody></table></section>
"""
        return _layout(record.identifier, body, store)

    @app.post("/review/{identifier}")
    async def decide(identifier: str, request: Request):
        form = await request.form()
        if form.get("token") != app.state.review_token:
            return HTMLResponse("Invalid review token", status_code=403)
        try:
            reviewer_name = str(form.get("reviewer", ""))
            if reviewer_name == "__other__":
                reviewer_name = str(form.get("other_reviewer", ""))
            if not reviewer_name:
                reviewer_name = app.state.default_reviewer
            store.decide(
                identifier,
                reviewer=reviewer_name,
                status=str(form.get("status", "")),
                notes=str(form.get("notes", "")),
            )
        except KeyError:
            return HTMLResponse("Record not found", status_code=404)
        except ValueError as error:
            body = f'<div class="notice error">{_e(error)}</div><p><a href="/review/{identifier}">Return to review</a></p>'
            return HTMLResponse(_layout("Review error", body, store), status_code=400)
        next_id = form.get("next") or identifier
        return RedirectResponse(f"/review/{next_id}?saved=1", status_code=303)

    @app.get("/decisions", response_class=HTMLResponse)
    def decisions() -> str:
        rows = "".join(
            f'<tr><td><a href="/review/{decision.record_id}">{decision.record_id}</a></td>'
            f"<td>{_e(decision.timestamp)}</td><td>{_e(decision.reviewer)}</td>"
            f"<td>{_e(decision.previous_status)} → {_e(decision.status)}</td><td>{_e(decision.notes)}</td></tr>"
            for decision in reversed(store.history()[-100:])
        )
        body = f"""<h1>Decision log</h1><p class="muted">Latest 100 appended decisions. The source annotation file is not rewritten.</p>
<table><thead><tr><th>Record</th><th>Time</th><th>Reviewer</th><th>Transition</th><th>Notes</th></tr></thead>
<tbody>{rows or '<tr><td colspan="5">No decisions logged yet.</td></tr>'}</tbody></table>"""
        return _layout("Decision log", body, store)

    @app.get("/health")
    def health() -> JSONResponse:
        return JSONResponse(store.progress())

    return app

"""The per-user model test pane: point the harness at your own models."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_session
from ..models import ModelTarget, utcnow
from ..packs import current
from ..providers import PROVIDERS, ProviderError, get_adapter
from ..providers.base import GenerationParams
from ..providers.catalog import list_model_entries
from ..providers.locality import dedicated_provider, is_cloud_target
from ..security import decrypt_secret, encrypt_secret, redact, secret_hint, validate_endpoint
from .deps import AuthContext, audit, require_user, templates, verify_csrf

log = logging.getLogger(__name__)

router = APIRouter()


def _owned(db: Session, context: AuthContext, target_id: int) -> ModelTarget | None:
    """Every lookup is scoped to the owner, so an id from another account 404s."""
    return db.scalar(
        select(ModelTarget).where(
            ModelTarget.id == target_id, ModelTarget.user_id == context.user.id
        )
    )


def _render(
    request: Request,
    db: Session,
    context: AuthContext,
    *,
    error: str | None = None,
    notice: str | None = None,
    form: dict | None = None,
    status_code: int = 200,
):
    targets = list(
        db.scalars(
            select(ModelTarget)
            .where(ModelTarget.user_id == context.user.id)
            .order_by(ModelTarget.created_at.desc())
        )
    )
    return templates.TemplateResponse(
        request,
        "targets.html",
        {
            "user": context.user,
            "csrf_token": context.csrf_token,
            "targets": targets,
            "providers": PROVIDERS,
            "cloud_target_ids": {t.id for t in targets if is_cloud_target(t.provider, t.endpoint)},
            "fleet": current().fleet(),
            "error": error,
            "notice": notice,
            "form": form or {},
        },
        status_code=status_code,
    )


@router.get("/models", response_class=HTMLResponse)
def list_targets(
    request: Request,
    db: Session = Depends(get_session),
    context: AuthContext = Depends(require_user),
):
    return _render(request, db, context)


@router.post("/models/available", dependencies=[Depends(verify_csrf)])
async def available_models(
    provider: str = Form(...),
    endpoint: str = Form(""),
    api_key: str = Form(""),
    context: AuthContext = Depends(require_user),
):
    """Models the entered key can use. The key is used for this one call, never stored."""
    if provider not in PROVIDERS:
        return JSONResponse({"error": "Choose a provider from the list."}, status_code=400)
    # Providers with their own fixed API never take a URL from the form.
    use_endpoint = endpoint.strip()[:400] if PROVIDERS[provider].get("endpoint") != "none" else ""
    advice = _dedicated_advice(provider, use_endpoint)
    try:
        entries = await list_model_entries(provider, api_key.strip() or None, use_endpoint or None)
    except ProviderError as exc:
        return JSONResponse({"error": " ".join(filter(None, [str(exc), advice]))}, status_code=400)
    except Exception:  # noqa: BLE001 - the page must show a reason, never a bare failure
        log.exception("listing models failed for provider %s", provider)
        return JSONResponse({"error": " ".join(filter(None, [
            "The provider could not be reached or returned something unexpected.", advice]))},
            status_code=502)
    return {"models": [e["id"] for e in entries],
            "labels": {e["id"]: e["label"] for e in entries if e["label"]},
            "notice": advice}


def _dedicated_advice(provider: str, endpoint: str) -> str:
    """A public service entered as an OpenAI-compatible URL: point at its own provider."""
    better = dedicated_provider(provider, endpoint)
    if better:
        return (f"This URL is {PROVIDERS[better]['label']}, a public cloud service: choose "
                f"\u201c{PROVIDERS[better]['label']}\u201d as the provider instead of on-prem.")
    if endpoint and is_cloud_target(provider, endpoint):
        return "This URL is on the public internet, so the model counts as public cloud."
    return ""


@router.post("/models", dependencies=[Depends(verify_csrf)])
def create_target(
    request: Request,
    label: str = Form(...),
    provider: str = Form(...),
    model_name: str = Form(...),
    endpoint: str = Form(""),
    api_key: str = Form(""),
    fleet_model_id: str = Form(""),
    db: Session = Depends(get_session),
    context: AuthContext = Depends(require_user),
):
    label = label.strip()[:120]
    model_name = model_name.strip()[:160]
    endpoint = endpoint.strip()[:400]
    api_key = api_key.strip()
    form = {
        "label": label, "provider": provider, "model_name": model_name,
        "endpoint": endpoint, "fleet_model_id": fleet_model_id,
    }

    def fail(message: str):
        return _render(request, db, context, error=message, form=form, status_code=400)

    if provider not in PROVIDERS:
        return fail("Choose a provider from the list.")
    spec = PROVIDERS[provider]
    if not label:
        return fail("Give this model a name.")
    if not model_name:
        return fail("Enter the model identifier the provider expects.")
    if spec["requires_key"] and not api_key:
        return fail("This provider requires an API key.")
    if spec["requires_endpoint"] and not endpoint:
        return fail("An on-prem model needs its endpoint URL.")
    if spec.get("endpoint") == "preset" and not endpoint:
        endpoint = spec["default_endpoint"]
        form["endpoint"] = endpoint
    if spec.get("endpoint") == "none":
        # Fireworks, OpenRouter and Anthropic are called on their own fixed API only, so a key
        # entered here can never be sent to another host.
        endpoint = ""
        form["endpoint"] = ""
    endpoint_warning = ""
    if endpoint and endpoint.rstrip("/") != spec.get("default_endpoint", "").rstrip("/"):
        check = validate_endpoint(endpoint)
        if not check.ok and not check.unresolved:
            return fail(f"Endpoint rejected: {check.reason}")
        if check.unresolved:
            # An internal DNS name may not resolve from the web tier. Saving it is
            # allowed; the same check runs again before every outbound request, and
            # that is the one that decides.
            endpoint_warning = (
                " The host does not resolve from this server yet, so test the "
                "connection before relying on it."
            )
    if db.scalar(
        select(ModelTarget).where(
            ModelTarget.user_id == context.user.id, ModelTarget.label == label
        )
    ):
        return fail("You already have a model with that name.")

    target = ModelTarget(
        user_id=context.user.id,
        label=label,
        provider=provider,
        model_name=model_name,
        endpoint=endpoint,
        fleet_model_id=fleet_model_id[:64],
    )
    if api_key:
        # Encrypted immediately and bound to this owner. The plaintext is never
        # written to the database, a log, or a template.
        target.api_key_ciphertext = encrypt_secret(api_key, f"user:{context.user.id}")
        target.api_key_hint = secret_hint(api_key)

    db.add(target)
    db.flush()
    audit(db, "target.created", request=request, user_id=context.user.id,
          detail=f"{provider}:{model_name}")
    # A generic public URL is already tagged "public cloud" in the list; a known service
    # entered as on-prem gets a pointer to its own provider.
    advice = _dedicated_advice(provider, endpoint) if dedicated_provider(provider, endpoint) else ""
    if endpoint_warning or advice:
        return _render(request, db, context,
                       notice=" ".join(filter(None, [f"Added {label}.{endpoint_warning}", advice])))
    return RedirectResponse("/models", status_code=303)


@router.post("/models/{target_id}/key", dependencies=[Depends(verify_csrf)])
def rotate_key(
    request: Request,
    target_id: int,
    api_key: str = Form(""),
    db: Session = Depends(get_session),
    context: AuthContext = Depends(require_user),
):
    target = _owned(db, context, target_id)
    if target is None:
        return _render(request, db, context, error="That model does not exist.", status_code=404)

    api_key = api_key.strip()
    if api_key:
        target.api_key_ciphertext = encrypt_secret(api_key, f"user:{context.user.id}")
        target.api_key_hint = secret_hint(api_key)
        detail = "key replaced"
    else:
        target.api_key_ciphertext = None
        target.api_key_hint = ""
        detail = "key removed"
    target.updated_at = utcnow()
    audit(db, "target.key_rotated", request=request, user_id=context.user.id, detail=detail)
    return _render(request, db, context, notice=f"Credential updated for {target.label}.")


@router.post("/models/{target_id}/delete", dependencies=[Depends(verify_csrf)])
def delete_target(
    request: Request,
    target_id: int,
    db: Session = Depends(get_session),
    context: AuthContext = Depends(require_user),
):
    target = _owned(db, context, target_id)
    if target is None:
        return _render(request, db, context, error="That model does not exist.", status_code=404)
    label = target.label
    db.delete(target)
    audit(db, "target.deleted", request=request, user_id=context.user.id, detail=label)
    return _render(request, db, context, notice=f"Removed {label} and its runs.")


@router.post("/models/{target_id}/check", dependencies=[Depends(verify_csrf)])
async def check_target(
    request: Request,
    target_id: int,
    db: Session = Depends(get_session),
    context: AuthContext = Depends(require_user),
):
    """One minimal live call, so a user finds out here rather than mid-run."""
    target = _owned(db, context, target_id)
    if target is None:
        return _render(request, db, context, error="That model does not exist.", status_code=404)

    settings = get_settings()
    api_key = (
        decrypt_secret(target.api_key_ciphertext, f"user:{context.user.id}")
        if target.api_key_ciphertext
        else None
    )
    ok, message = False, ""
    try:
        completion = await get_adapter(target.provider).generate(
            model=target.model_name,
            prompt="Reply with the single word: ready",
            system=None,
            api_key=api_key,
            endpoint=target.endpoint or None,
            params=GenerationParams(max_tokens=16),
            timeout=min(settings.request_timeout_seconds, 30.0),
        )
        ok = True
        message = f"Responded in {completion.latency_ms} ms."
    except ProviderError as exc:
        message = redact(str(exc), api_key or "")
    except Exception as exc:  # noqa: BLE001
        message = redact(f"{type(exc).__name__}: {exc}", api_key or "")

    target.last_checked_at = utcnow()
    target.last_check_ok = ok
    target.last_check_message = message[:400]
    audit(db, "target.checked", request=request, user_id=context.user.id,
          detail=f"{target.label}: {'ok' if ok else 'failed'}")

    return _render(
        request, db, context,
        notice=f"{target.label}: {message}" if ok else None,
        error=None if ok else f"{target.label}: {message}",
    )

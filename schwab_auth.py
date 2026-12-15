"""DI-clean Schwab OAuth 2.0 callback helper using Playwright + Symantec VIP TOTP (pyotp)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyotp

from config import BrokerConfig, LoggingConfig, SchwabCredentials
from protocols import EventLoggerProtocol

logger = logging.getLogger(__name__)

_NAV_TIMEOUT_MS = 60_000
_ELEMENT_TIMEOUT_MS = 8_000
_PAGE_SETTLE_MS = 1_500
_PROBE_MS = 600


def generate_vip_code(secret: str) -> str:
    """Generate a 6-digit Symantec VIP TOTP code from a Base32 secret."""
    clean_secret = secret.strip().replace(" ", "")
    if not clean_secret:
        raise ValueError("VIP_SECRET cannot be empty.")
    totp = pyotp.TOTP(clean_secret, digits=6, interval=30)
    return totp.now()


def redact_html(html: str) -> str:
    """Redact input values, secret JSON fields, JWTs, and long opaque tokens from HTML."""
    html = re.sub(
        r'(<(?:input|option)\b[^>]*?\bvalue=)(["\']).*?\2',
        r"\1\2[REDACTED]\2",
        html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    html = re.sub(
        r'("(?:[A-Za-z_]*(?:token|secret|password|passwd|auth|session|cookie|'
        r'account|ssn)[A-Za-z_]*)"\s*:\s*)"[^"]*"',
        r'\1"[REDACTED]"',
        html,
        flags=re.IGNORECASE,
    )
    html = re.sub(
        r"\b[A-Za-z0-9_\-]{16,}(?:\.[A-Za-z0-9_\-]{8,}){1,}\b",
        "[REDACTED]",
        html,
    )
    html = re.sub(r"\b[A-Za-z0-9_\-]{40,}\b", "[REDACTED]", html)
    return html


def _save_redacted_debug(page: Any, log_dir: Path) -> None:
    try:
        content = redact_html(page.content())
        log_dir.mkdir(parents=True, exist_ok=True)
        out_path = log_dir / "schwab_auth_error.html"
        out_path.write_text(content, encoding="utf-8")
        logger.error("Redacted OAuth failure HTML saved to %s", out_path.as_posix())
    except Exception:
        pass


def _find_visible_enabled(frame: Any, selectors: list[str], description: str) -> Any:
    for idx, sel in enumerate(selectors):
        try:
            el = frame.locator(sel).first
            if el.is_visible(timeout=_ELEMENT_TIMEOUT_MS if idx == 0 else _PROBE_MS) and el.is_enabled():
                return el
        except Exception:
            continue
    raise RuntimeError(f"Could not find visible enabled {description} element.")


def _find_login_frame(page: Any) -> Any:
    for frame in page.frames:
        try:
            frame.wait_for_selector("input", timeout=_ELEMENT_TIMEOUT_MS)
            if frame.locator('input[type="password"]').count() > 0:
                return frame
        except Exception:
            continue
    return page


def _fill_login(frame: Any, username: str, password: str, cb_prefix: str) -> None:
    frame.wait_for_selector('input[type="password"]', state="visible", timeout=_ELEMENT_TIMEOUT_MS)

    login_selectors = [
        "#loginIdInput",
        'input[name="loginId"]',
        'input[id="userId"]',
        'input[name="userId"]',
        'input[autocomplete="username"]',
        'input[type="text"]',
        'input[type="email"]',
    ]
    login_field = _find_visible_enabled(frame, login_selectors, "login ID")
    login_field.click()
    login_field.fill(username)

    pw_field = frame.locator('input[type="password"]').first
    pw_field.click()
    pw_field.fill(password)

    submit_selectors = [
        "#btnLogin",
        "#loginSubmitBtn",
        'button[type="submit"]',
        'input[type="submit"]',
        'button:has-text("Log in")',
        'button:has-text("Log In")',
        'button:has-text("Sign In")',
    ]
    try:
        _find_visible_enabled(frame, submit_selectors, "login submit").click()
    except RuntimeError:
        pw_field.press("Enter")

    page = frame.page
    deadline = time.time() + 15.0
    cb_lower = cb_prefix.lower()
    while time.time() < deadline:
        try:
            url_lower = page.url.lower()
            if url_lower.startswith(cb_lower) or any(
                tok in url_lower for tok in ("placeholder", "authenticator", "otp", "authorize", "consent")
            ):
                break
            if not pw_field.is_visible(timeout=200):
                break
        except Exception:
            break
        page.wait_for_timeout(300)


def _handle_2fa(
    page: Any,
    vip_secret: str,
    cb_prefix: str,
    captured_url: dict[str, str],
) -> None:
    if page.url.startswith(cb_prefix) or captured_url.get("url"):
        return

    otp_selectors = [
        "#placeholderCode",
        'input[formcontrolname="placeholderCodeCtrl"]',
        "#securityCode",
        'input[name="securityCode"]',
        'input[name="otp"]',
        'input[name="otpCode"]',
        'input[name="code"]',
        'input[name="passcode"]',
        'input[placeholder*="Security Code"]',
        'input[aria-label*="Security Code"]',
        'input[type="tel"]',
        'input[type="number"]',
    ]
    token_link_texts = (
        "Security Token",
        "Use a security code",
        "Enter code",
        "Verify with code",
    )

    otp_field = None
    otp_frame = page
    poll_deadline = time.time() + 20.0
    tried_token_link = False

    while time.time() < poll_deadline:
        if page.url.startswith(cb_prefix) or captured_url.get("url"):
            return
        if "placeholder" not in page.url.lower():
            try:
                if page.locator('input[type="checkbox"]').first.is_visible(timeout=150):
                    return
            except Exception:
                pass

        for frame in page.frames:
            for sel in otp_selectors:
                try:
                    el = frame.locator(sel).first
                    if el.is_visible(timeout=150):
                        otp_field = el
                        otp_frame = frame
                        break
                except Exception:
                    continue
            if otp_field is not None:
                break
        if otp_field is not None:
            break

        if not tried_token_link:
            for frame in page.frames:
                for text in token_link_texts:
                    for tag in ("a", "button", "span", "div"):
                        try:
                            link = frame.locator(f'{tag}:has-text("{text}")').first
                            if link.is_visible(timeout=150) and link.is_enabled():
                                link.click()
                                tried_token_link = True
                                page.wait_for_timeout(800)
                                break
                        except Exception:
                            continue
                    if tried_token_link:
                        break
                if tried_token_link:
                    break

        page.wait_for_timeout(400)

    if otp_field is None:
        return

    submit_sels = [
        "#continueButton",
        "button.continue-button-cyi",
        'button:has-text("Continue")',
        'button:has-text("Submit")',
        'button:has-text("Verify")',
        'button[type="submit"]',
        'input[type="submit"]',
    ]

    for _attempt in range(2):
        rem_in_window = 30.0 - (time.time() % 30.0)
        if rem_in_window < 4.0:
            page.wait_for_timeout(int((rem_in_window + 0.5) * 1000))

        code = generate_vip_code(vip_secret)
        otp_field.click()
        try:
            otp_field.fill("")
        except Exception:
            pass
        try:
            otp_field.press_sequentially(code, delay=45)
        except Exception:
            otp_field.fill(code)

        page.wait_for_timeout(350)
        try:
            _find_visible_enabled(otp_frame, submit_sels, "2FA submit").click()
        except RuntimeError:
            otp_field.press("Enter")

        post_deadline = time.time() + 10.0
        transitioned = False
        while time.time() < post_deadline:
            if page.url.startswith(cb_prefix) or captured_url.get("url"):
                return
            try:
                if "placeholder" not in page.url.lower() or not otp_field.is_visible(timeout=200):
                    transitioned = True
                    break
            except Exception:
                transitioned = True
                break
            page.wait_for_timeout(400)
        if transitioned:
            break


def _handle_accept(page: Any, cb_prefix: str, captured_url: dict[str, str]) -> None:
    if page.url.startswith(cb_prefix) or captured_url.get("url"):
        return

    checkbox_selectors = ('input[type="checkbox"]', "#agree", "#consent", "#acceptTerms")
    accept_selectors = (
        'div[role="dialog"] button:has-text("Accept")',
        'button:has-text("Accept")',
        'button:has-text("Done")',
        'button:has-text("Continue")',
        'button:has-text("Allow")',
        'button:has-text("Authorize")',
        "#submit-btn",
        "#continueButton",
        'input[value="Accept"]',
        'input[value="Done"]',
        'input[value="Continue"]',
    )

    deadline = time.time() + 25.0
    while time.time() < deadline:
        if page.url.startswith(cb_prefix) or captured_url.get("url"):
            return
        if "placeholder" in page.url.lower():
            page.wait_for_timeout(400)
            continue

        for frame in page.frames:
            for sel in checkbox_selectors:
                try:
                    for cb in frame.locator(sel).all():
                        if cb.is_visible(timeout=150) and cb.is_enabled() and not cb.is_checked():
                            cb.check()
                            page.wait_for_timeout(250)
                except Exception:
                    continue

        clicked = False
        for frame in page.frames:
            for sel in accept_selectors:
                try:
                    el = frame.locator(sel).first
                    if el.is_visible(timeout=150) and el.is_enabled():
                        el.click()
                        clicked = True
                        page.wait_for_timeout(700)
                        break
                except Exception:
                    continue
            if clicked:
                break

        page.wait_for_timeout(500)


def _wait_for_callback(page: Any, cb_prefix: str, timeout_s: int = 30) -> str:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            current = page.url
        except Exception:
            break
        if current.startswith(cb_prefix) and "code=" in current:
            return current
        page.wait_for_timeout(400)
    return ""


def _run_playwright_oauth(
    auth_url: str,
    *,
    credentials: SchwabCredentials,
    broker_config: BrokerConfig,
    logging_config: LoggingConfig,
) -> str:
    from playwright.sync_api import sync_playwright

    username = credentials.schwab_username.strip()
    password = credentials.schwab_password.get_secret_value().strip()
    vip_secret = credentials.vip_secret.get_secret_value().strip()
    if not username or not password or not vip_secret:
        raise RuntimeError(
            "SCHWAB_USERNAME, SCHWAB_PASSWORD, and VIP_SECRET must be set in .env for automated OAuth."
        )

    cb_prefix = credentials.schwab_callback_url.strip() or broker_config.callback_url
    profile_dir = broker_config.browser_profile_dir
    profile_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        context = pw.chromium.launch_persistent_context(
            str(profile_dir),
            headless=broker_config.headless_auth,
            viewport={"width": 1280, "height": 720},
            locale="en-US",
            timezone_id=logging_config.timezone,
        )
        page = context.new_page()
        page.set_default_timeout(_NAV_TIMEOUT_MS)
        captured_url: dict[str, str] = {}

        def _on_request(req: Any) -> None:
            if req.url.startswith(cb_prefix) and "code=" in req.url:
                captured_url["url"] = req.url

        page.on("request", _on_request)
        try:
            page.goto(auth_url, wait_until="domcontentloaded", timeout=_NAV_TIMEOUT_MS)
            page.wait_for_timeout(_PAGE_SETTLE_MS)

            if "Access Denied" in page.title() or "Access Denied" in page.content()[:500]:
                raise RuntimeError(
                    "Schwab OAuth page returned Access Denied. "
                    "Complete OAuth interactively in a visible browser or reuse an active tokens.db."
                )

            frame = _find_login_frame(page)
            _fill_login(frame, username, password, cb_prefix)
            if not captured_url.get("url") and not page.url.startswith(cb_prefix):
                _handle_2fa(page, vip_secret, cb_prefix, captured_url)
            if not captured_url.get("url") and not page.url.startswith(cb_prefix):
                _handle_accept(page, cb_prefix, captured_url)

            if captured_url.get("url"):
                return captured_url["url"]
            cb_url = _wait_for_callback(page, cb_prefix)
            if cb_url:
                return cb_url
            if captured_url.get("url"):
                return captured_url["url"]
            raise RuntimeError(f"Schwab OAuth did not redirect to {cb_prefix}. Final URL: {page.url}")
        except Exception:
            _save_redacted_debug(page, logging_config.log_dir)
            raise
        finally:
            context.close()


def build_schwab_auth_callback(
    credentials: SchwabCredentials,
    broker_config: BrokerConfig,
    logging_config: LoggingConfig,
    event_logger: EventLoggerProtocol | None = None,
) -> Callable[[str], str]:
    """Create an asyncio-safe `call_on_auth(auth_url)` callback for `schwabdev.Client`."""

    def _callback(auth_url: str) -> str:
        if event_logger is not None:
            event_logger.log(
                "schwab_oauth_started",
                {"headless": broker_config.headless_auth},
            )

        def _invoke() -> str:
            return _run_playwright_oauth(
                auth_url,
                credentials=credentials,
                broker_config=broker_config,
                logging_config=logging_config,
            )

        # Avoid Playwright Sync API error if schwabdev invokes call_on_auth inside a running asyncio loop
        try:
            asyncio.get_running_loop()
            in_async_loop = True
        except RuntimeError:
            in_async_loop = False

        if in_async_loop:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(_invoke).result()
        else:
            result = _invoke()

        if event_logger is not None:
            event_logger.log("schwab_oauth_completed", {"status": "ok"})
        return result

    return _callback

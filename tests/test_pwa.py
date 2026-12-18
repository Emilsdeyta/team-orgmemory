"""The installable PWA served by the API: static files, manifest, service worker and UI contracts."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from orgmemory.app import api

WEB = Path(api.__file__).resolve().parent / "web"


@pytest.fixture(scope="module")
def client():
    return TestClient(api.app)


@pytest.fixture(scope="module")
def web_text():
    return {
        "html": (WEB / "index.html").read_text(encoding="utf-8"),
        "js": (WEB / "app.js").read_text(encoding="utf-8"),
        "css": (WEB / "styles.css").read_text(encoding="utf-8"),
        "sw": (WEB / "sw.js").read_text(encoding="utf-8"),
    }


def test_index_is_served_at_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "no-cache" in r.headers["cache-control"]
    assert '<html lang="az">' in r.text
    assert 'rel="manifest" href="/manifest.webmanifest"' in r.text
    assert '/static/styles.css' in r.text and '/static/app.js' in r.text


def test_manifest_is_served_and_describes_an_installable_app(client):
    r = client.get("/manifest.webmanifest")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/manifest+json")
    manifest = r.json()
    assert manifest["lang"] == "az"
    assert manifest["start_url"] == "/" and manifest["scope"] == "/"
    assert manifest["display"] == "standalone"
    assert manifest["theme_color"] == "#0f5c8c"
    sizes = {icon["sizes"] for icon in manifest["icons"]}
    assert {"192x192", "512x512", "any"} <= sizes
    for icon in manifest["icons"]:
        assert client.get(icon["src"]).status_code == 200


def test_service_worker_is_served_for_the_whole_origin(client):
    r = client.get("/sw.js")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/javascript")
    assert r.headers["service-worker-allowed"] == "/"
    assert "no-cache" in r.headers["cache-control"]
    assert "/static/app.js" in r.text and "/manifest.webmanifest" in r.text


def test_service_worker_precaches_only_the_shell_not_api_answers(client):
    sw = client.get("/sw.js").text
    shell = sw.split("const APP_SHELL = [", 1)[1].split("];", 1)[0]
    for api_path in ("/ask", "/timeline", "/summarize", "/personas"):
        assert api_path not in shell
    assert "request.method !== 'GET'" in sw
    assert "url.pathname.startsWith('/static/')" in sw


def test_static_assets_are_served(client):
    expected = {
        "/static/styles.css": "text/css",
        "/static/app.js": "javascript",
        "/static/icon.svg": "image/svg+xml",
        "/static/icon-192.png": "image/png",
        "/static/icon-512.png": "image/png",
    }
    for path, media_type in expected.items():
        r = client.get(path)
        assert r.status_code == 200, path
        assert media_type in r.headers["content-type"], path
        assert r.content, path
    for name in ("icon-192.png", "icon-512.png"):
        assert client.get(f"/static/{name}").content.startswith(b"\x89PNG\r\n\x1a\n")


def test_missing_static_file_is_404(client):
    assert client.get("/static/missing.js").status_code == 404


def test_pwa_routes_do_not_shadow_the_json_api(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_ui_bundle_is_built_from_ui_and_azerbaijani_by_default(web_text):
    html, js = web_text["html"], web_text["js"]
    assert '<html lang="az">' in html and '<div id="root"></div>' in html
    # Both languages ship in the bundle; examples stay in English like the corpus.
    for text in ("Soruş", "Mənbələrdə tapılmadı", "Not found in the sources", "Zaman xətti", "Timeline"):
        assert text in js, text
    assert "As of 10 July 2000" in js


def test_ui_calls_the_api_with_the_persona_header(web_text):
    js = web_text["js"]
    for path in ("/ask/stream", "/timeline", "/summarize", "/personas", "/about", "/ready"):
        assert path in js, path
    assert "X-Persona" in js and "text/event-stream" in js


def test_not_found_text_does_not_hint_at_hidden_messages(web_text):
    # The same words whether nothing matched or nothing was readable (#33, #35).
    js = web_text["js"].lower()
    for denial in ("access denied", "icazəniz yoxdur", "no permission to"):
        assert denial not in js


def test_pwa_install_hooks_and_theme_are_present(web_text):
    html, js = web_text["html"], web_text["js"]
    assert 'name="theme-color"' in html and "apple-touch-icon" in html
    assert "serviceWorker.register" in js and "/sw.js" in js
    assert "beforeinstallprompt" in js

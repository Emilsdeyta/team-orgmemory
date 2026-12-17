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


def test_ui_is_azerbaijani_while_questions_stay_english(web_text):
    html = web_text["html"]
    assert '<html lang="az">' in html
    for label in ("Soruş", "Zaman xətti", "Xülasə", "Persona", "Mənbələr"):
        assert label in html
    assert "(ingiliscə)" in html


def test_persona_selector_sends_header_and_accessible_banner_is_exact(web_text):
    html, js = web_text["html"], web_text["js"]
    assert 'id="persona-select"' in html
    assert "Yalnız icazəniz olan mənbələr əsasında" in html
    assert "X-Persona" in js
    assert "apiRequest('/personas')" in js
    assert "scope === 'accessible'" in js
    assert "banner.hidden = state.scope !== 'accessible'" in js


def test_ask_starts_timeline_and_ask_in_parallel(web_text):
    js = web_text["js"]
    timeline_at = js.index("const timelinePromise = apiRequest('/timeline'")
    ask_at = js.index("const askPromise = apiRequest('/ask'")
    await_at = js.index("const answer = await askPromise;")
    assert timeline_at < ask_at < await_at
    assert "await" not in js[timeline_at:ask_at]
    assert "timelinePromise.then" in js
    assert "renderPreliminary(timelineBody)" in js


def test_citations_open_the_matching_source_card(web_text):
    html, js = web_text["html"], web_text["js"]
    assert 'id="sources-list"' in html and 'id="sources-section"' in html
    assert "function makeCitationButton" in js
    assert "`[${number}]`" in js
    assert "button.dataset.docId = docId" in js
    assert "openSourceCard(docId)" in js
    assert "card.open = true" in js
    assert "make('details', 'source-card')" in js


def test_changed_answer_banner_and_not_found_contract(web_text):
    html, js = web_text["html"], web_text["js"]
    assert "Qərar dəyişib." in html
    assert "Məlumat tapılmadı" in html
    assert "resolution.changed === true" in js
    assert "changedBanner.hidden = !changed" in js
    assert "answer.found === false" in js

    not_found_branch = js.split("if (!answer || answer.found === false)", 1)[1].split("return;", 1)[0]
    assert "notFound.hidden = false" in not_found_branch
    assert "icazə" not in not_found_branch.lower()

    ui = (html + "\n" + js).lower()
    for denial in ("icazəniz yoxdur", "icazən yoxdur", "giriş qadağandır", "access denied", "forbidden"):
        assert denial not in ui


def test_timeline_shows_oldest_first_with_as_of_and_current_flags(web_text):
    html, js = web_text["html"], web_text["js"]
    assert 'id="timeline-list"' in html
    assert "localeCompare" in js
    assert "is_as_of" in js and "is_current" in js
    assert "Sorğu anı (as_of)" in js
    assert "Cari (current)" in js


def test_summarize_tab_is_connected_to_the_endpoint(web_text):
    html, js = web_text["html"], web_text["js"]
    for element_id in ("summarize-form", "summarize-title", "summarize-text", "summarize-result"):
        assert f'id="{element_id}"' in html
    assert "apiRequest('/summarize'" in js
    assert "{ text, title: titleInput.value.trim() }" in js
    assert "body.decisions" in js and "body.tasks" in js
    assert "supported === false" in js
    assert "Dəstəklənməyib" in js


def test_pwa_install_hooks_and_theme_are_present(web_text):
    html, js = web_text["html"], web_text["js"]
    assert 'name="theme-color"' in html
    assert "apple-touch-icon" in html
    assert "navigator.serviceWorker.register('/sw.js')" in js
    assert "beforeinstallprompt" in js
    assert "installButton.hidden = false" in js

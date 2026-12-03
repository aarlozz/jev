"""
Browser layer for JEV-lite (Playwright). No microphone, no models: it only turns
(intent, text) into page actions and reports a Result.

Text-only test without a mic:
    python browser_agent.py https://duckduckgo.com
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from urllib.parse import quote_plus, urlparse

from playwright.sync_api import BrowserContext, Page
from playwright.sync_api import Error as PWError
from playwright.sync_api import TimeoutError as PWTimeout

from commands import (decide, extract_number, extract_target, is_risky_label, pick_target,
                      site_allowed)
from sites import load_book, open_target, site_search_url, split_site_query

# Intents that must keep working even when the current page is not allow-listed
# (otherwise you could get stuck on a blocked page).
NAV_ALWAYS_OK = {"open_site", "new_tab", "close_tab", "go_back", "go_forward"}

HINTS_JS = r"""
() => {
  if (!document.body) return [];
  document.querySelectorAll('.jev-hint').forEach(e => e.remove());
  document.querySelectorAll('[data-jev]').forEach(e => e.removeAttribute('data-jev'));
  if (!window.__jevBound) {
    window.__jevBound = true;
    window.addEventListener('scroll', () => {
      if (Date.now() - (window.__jevDrawn || 0) < 400) return;
      window.__jevStale = true;
      document.querySelectorAll('.jev-hint').forEach(e => e.style.display = 'none');
    }, {passive: true});
  }
  const sel = 'a[href], button, input:not([type=hidden]), textarea, select, summary, ' +
              '[role=button], [role=link], [role=tab], [role=menuitem], [onclick]';
  const out = [];
  let n = 0;
  for (const el of document.querySelectorAll(sel)) {
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4 || r.bottom < 0 || r.top > innerHeight ||
        r.right < 0 || r.left > innerWidth) continue;
    const st = getComputedStyle(el);
    if (st.visibility === 'hidden' || st.display === 'none' || st.opacity === '0') continue;
    n += 1;
    el.setAttribute('data-jev', n);
    const label = (el.type === 'password' ? 'password' :
      (el.getAttribute('aria-label') || el.innerText || el.value || el.placeholder ||
       el.title || el.alt || '')).trim().replace(/\s+/g, ' ').slice(0, 120);
    out.push({n, label, tag: el.tagName.toLowerCase()});
    const tag = document.createElement('span');
    tag.className = 'jev-hint';
    tag.textContent = n;
    tag.style.cssText = 'position:fixed;left:' + Math.max(0, r.left) + 'px;top:' + Math.max(0, r.top) +
      'px;background:#ffd400;color:#000;font:bold 12px sans-serif;padding:1px 4px;' +
      'border-radius:3px;z-index:2147483647;pointer-events:none';
    document.body.appendChild(tag);
    if (n >= 99) break;
  }
  window.__jevStale = false;
  window.__jevDrawn = Date.now();
  return out;
}
"""

LABEL_JS = r"""el => (el.type === 'password' ? 'password' :
  (el.getAttribute('aria-label') || el.innerText || el.value || el.placeholder ||
   el.title || el.alt || '')).trim().replace(/\s+/g, ' ').slice(0, 120)"""

ALL_LABELS_JS = r"""
() => {
  document.querySelectorAll('[data-jev-all]').forEach(e => e.removeAttribute('data-jev-all'));
  const sel = 'a[href], button, [role=button], [role=link], [role=tab], [role=menuitem], summary, [onclick]';
  const out = [];
  let i = 0;
  for (const el of document.querySelectorAll(sel)) {
    const st = getComputedStyle(el);
    if (st.visibility === 'hidden' || st.display === 'none') continue;
    const label = (el.getAttribute('aria-label') || el.innerText || el.title || el.alt || '')
      .trim().replace(/\s+/g, ' ').slice(0, 120);
    if (!label) continue;
    i += 1;
    el.setAttribute('data-jev-all', i);
    out.push({i, label});
    if (i >= 600) break;
  }
  return out;
}
"""

TOAST_JS = """
(msg) => {
  if (!document.body) return;
  let t = document.getElementById('jev-toast');
  if (!t) {
    t = document.createElement('div');
    t.id = 'jev-toast';
    t.style.cssText = 'position:fixed;right:12px;bottom:12px;background:#222;color:#fff;' +
      'font:14px sans-serif;padding:8px 12px;border-radius:6px;z-index:2147483647;max-width:320px';
    document.body.appendChild(t);
  }
  t.textContent = msg;
  clearTimeout(window.__jevT);
  window.__jevT = setTimeout(() => t.remove(), 2500);
}
"""

VIDEO_JS = """
async () => {
  const vs = [...document.querySelectorAll('video')]
    .sort((a, b) => b.videoWidth * b.videoHeight - a.videoWidth * a.videoHeight);
  const v = vs[0];
  if (!v) return 'none';
  if (v.paused) { try { await v.play(); return 'playing'; } catch (e) { return 'blocked'; } }
  v.pause(); return 'paused';
}
"""

FOCUS_JS = """
() => {
  const a = document.activeElement;
  if (!a) return 'none';
  if (a.tagName === 'INPUT' && a.type === 'password') return 'password';
  return (a.isContentEditable || a.tagName === 'TEXTAREA' || a.tagName === 'INPUT') ? 'ok' : 'none';
}
"""

READ_JS = r"""
() => {
  const sel = String(window.getSelection ? window.getSelection() : '').trim();
  if (sel.length > 20) return {source: 'your selection', text: sel.slice(0, 60000)};
  const hide = [...document.querySelectorAll('.jev-hint, #jev-toast, #jev-lang-popup')];
  const prev = hide.map(e => e.style.display);
  hide.forEach(e => e.style.display = 'none');
  const root = document.querySelector('article, main, [role=main]') || document.body;
  const text = (root.innerText || '').replace(/\n{3,}/g, '\n\n').trim();
  hide.forEach((e, i) => e.style.display = prev[i]);
  return {source: root === document.body ? 'the page' : 'the main content', text: text.slice(0, 60000)};
}
"""

LANG_JS = r"""
(arg) => new Promise(resolve => {
  const old = document.getElementById('jev-lang-popup');
  if (old) old.remove();
  const box = document.createElement('div');
  box.id = 'jev-lang-popup';
  box.style.cssText = 'position:fixed;top:20px;left:50%;transform:translateX(-50%);z-index:2147483647;' +
    'background:#fff;color:#111;border:2px solid #222;border-radius:10px;padding:14px 18px;' +
    'font:15px sans-serif;box-shadow:0 6px 24px rgba(0,0,0,.35);text-align:center';
  let timer;
  const onKey = (e) => {
    const map = {n: 'ne', '1': 'ne', e: 'en', '2': 'en', escape: null};
    const k = e.key.toLowerCase();
    if (k in map) { e.preventDefault(); e.stopPropagation(); done(map[k]); }
  };
  function done(v) {
    clearTimeout(timer);
    document.removeEventListener('keydown', onKey, true);
    box.remove();
    resolve(v);
  }
  const title = document.createElement('div');
  title.textContent = 'Read aloud in which language?';
  title.style.cssText = 'font-weight:700;margin-bottom:6px';
  const mk = (label, val, key) => {
    const b = document.createElement('button');
    const hit = arg.suggested === val;
    b.textContent = label + '  [' + key + ']' + (hit ? '  (suggested)' : '');
    b.style.cssText = 'margin:6px;padding:10px 16px;font:600 15px sans-serif;border-radius:8px;cursor:pointer;' +
      'color:#111;border:2px solid ' + (hit ? '#1a7f37' : '#888') + ';background:' + (hit ? '#e6f4ea' : '#f5f5f5');
    b.onclick = () => done(val);
    return b;
  };
  const cancel = document.createElement('button');
  cancel.textContent = 'Cancel [Esc]';
  cancel.style.cssText = 'margin:6px;padding:10px 12px;font:15px sans-serif;border-radius:8px;cursor:pointer;' +
    'color:#111;border:1px solid #aaa;background:#fff';
  cancel.onclick = () => done(null);
  box.append(title, mk('नेपाली (Nepali)', 'ne', 'N'), mk('English', 'en', 'E'), cancel);
  document.body.appendChild(box);
  document.addEventListener('keydown', onKey, true);
  timer = setTimeout(() => done(null), arg.timeoutMs);
})
"""

SEARCH_BOX_SELECTORS = [
    "input[type=search]", "input[name=q]", "textarea[name=q]",
    "input[aria-label*='earch' i]", "input[placeholder*='earch' i]", "input[type=text]",
]


class BrowserGone(Exception):
    """The user closed the browser window."""


@dataclass
class Result:
    ok: bool
    message: str
    page: Page
    needs_confirm: bool = False


# ----------------------------------------------------------- page helpers
def index_page(page):
    """Draw numbered hints; return [{'n', 'label', 'tag'}]. Never raises."""
    try:
        return page.evaluate(HINTS_JS) or []
    except PWError:
        return []


def toast(page, msg):
    try:
        page.evaluate(TOAST_JS, msg)
    except PWError:
        pass


def settle(page, ms=3000):
    try:
        page.wait_for_load_state("domcontentloaded", timeout=ms)
    except PWTimeout:
        pass
    except PWError:
        pass


def ensure_page(page):
    if not page.is_closed():
        return page
    try:
        pages = [p for p in page.context.pages if not p.is_closed()]
    except PWError:
        pages = []
    if not pages:
        raise BrowserGone()
    pages[-1].bring_to_front()
    return pages[-1]


def open_browser(p, cfg):
    """Returns (context, page)."""
    if cfg.cdp:
        try:
            browser = p.chromium.connect_over_cdp(cfg.cdp_url)
        except PWError as e:
            raise SystemExit(
                f"Cannot reach Chrome at {cfg.cdp_url}: {str(e).splitlines()[0]}\n"
                "Start Chrome first, e.g. (Windows):\n"
                '  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe" '
                "--remote-debugging-port=9222 --user-data-dir=C:\\jev-chrome\n"
                "(Chrome 136+ ignores the debug port without --user-data-dir.)")
        ctx = browser.contexts[0]
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        return ctx, page
    ctx = p.chromium.launch_persistent_context(cfg.profile_dir, headless=False)
    page = ctx.pages[0] if ctx.pages else ctx.new_page()
    try:
        page.goto(cfg.url, wait_until="domcontentloaded", timeout=20000)
    except PWError as e:
        print(f"[warn] could not open {cfg.url}: {str(e).splitlines()[0]}")
    return ctx, page


# ------------------------------------------------------------- execution
def execute(page, intent, text, book=None, allowed_sites=(), confirmed=False):
    """Run one intent. Always returns a Result; never raises for browser problems."""
    book = book or load_book()
    try:
        res = _execute(page, intent, text, book, allowed_sites, confirmed)
    except PWTimeout:
        res = Result(False, "timed out waiting for the page", page)
    except PWError as e:
        res = Result(False, "browser error: " + str(e).splitlines()[0][:120], page)
    if not res.page.is_closed():
        index_page(res.page)          # numbers must always match what is on screen
    return res


def _adopt_new_page(ctx: BrowserContext, page, before):
    page.wait_for_timeout(250)
    new = [p for p in ctx.pages if p not in before and not p.is_closed()]
    if new:
        target = new[-1]
        target.bring_to_front()
        settle(target, 5000)
        return target
    settle(page, 2000)
    return page


def _click_attr(page, attr, n, confirmed, scroll=False):
    loc = page.locator(f'[{attr}="{n}"]')
    if loc.count() == 0:
        return Result(False, f"no element numbered {n}", page)
    el = loc.first
    label = el.evaluate(LABEL_JS)
    if not confirmed and is_risky_label(label):
        return Result(False, f"risky element '{label}'", page, needs_confirm=True)
    if scroll:
        el.scroll_into_view_if_needed(timeout=2000)
    ctx = page.context
    before = list(ctx.pages)
    el.click(timeout=4000)
    page = _adopt_new_page(ctx, page, before)
    return Result(True, f"clicked {'#' + str(n) if attr == 'data-jev' else ''} '{label[:40]}'".replace("  ", " "), page)


def _click_numbered(page, n, confirmed):
    return _click_attr(page, "data-jev", n, confirmed)


def _on_site(page, site):
    host = (urlparse(page.url).hostname or "").removeprefix("www.")
    return bool(site.domain) and (host == site.domain or host.endswith("." + site.domain))


def _execute(page, intent, text, book, allowed_sites, confirmed):
    ctx = page.context
    if allowed_sites and intent not in NAV_ALWAYS_OK and not site_allowed(page.url, allowed_sites):
        return Result(False, "blocked: this site is not in allowed_sites (say 'पछाडि जाउ' to leave)", page)

    if intent == "scroll_down":
        page.evaluate("window.scrollBy(0, window.innerHeight * 0.8)")
        page.wait_for_timeout(150)
        return Result(True, "scrolled down", page)
    if intent == "scroll_up":
        page.evaluate("window.scrollBy(0, -window.innerHeight * 0.8)")
        page.wait_for_timeout(150)
        return Result(True, "scrolled up", page)
    if intent == "scroll_top":
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(150)
        return Result(True, "scrolled to top", page)
    if intent == "scroll_bottom":
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_timeout(150)
        return Result(True, "scrolled to bottom", page)
    if intent == "go_back":
        page.go_back(wait_until="domcontentloaded", timeout=5000)
        return Result(True, "went back", page)
    if intent == "go_forward":
        page.go_forward(wait_until="domcontentloaded", timeout=5000)
        return Result(True, "went forward", page)
    if intent == "refresh":
        page.reload(wait_until="domcontentloaded", timeout=10000)
        return Result(True, "page refreshed", page)
    if intent == "press_enter":
        page.keyboard.press("Enter")
        settle(page, 1500)
        return Result(True, "pressed Enter", page)
    if intent == "play_pause":
        state = page.evaluate(VIDEO_JS)
        if state == "none":
            return Result(False, "no video on this page", page)
        if state == "blocked":
            return Result(False, "browser blocked autoplay - click the video once first", page)
        return Result(True, f"video {state}", page)

    if intent == "new_tab":
        newp = ctx.new_page()
        url = "https://duckduckgo.com"
        if site_allowed(url, allowed_sites):
            try:
                newp.goto(url, wait_until="domcontentloaded", timeout=8000)
            except PWError:
                pass
        newp.bring_to_front()
        return Result(True, "opened a new tab", newp)
    if intent == "close_tab":
        if len([p for p in ctx.pages if not p.is_closed()]) <= 1:
            return Result(False, "refusing to close the last tab", page)
        page.close()
        remaining = [p for p in ctx.pages if not p.is_closed()]
        remaining[-1].bring_to_front()
        return Result(True, "closed the tab", remaining[-1])

    if intent == "open_site":
        tgt = open_target(text, book)
        if not tgt:
            return Result(False, "which site? say e.g. 'युट्युब साइट खोल'", page)
        url, label = tgt
        if not site_allowed(url, allowed_sites):
            return Result(False, f"blocked: {url} is not in allowed_sites", page)
        page.goto(url, wait_until="domcontentloaded", timeout=15000)
        return Result(True, f"opened {label}", page)

    if intent == "search":
        site, q = split_site_query(text, book)
        if site and not q:
            if not site_allowed(site.url, allowed_sites):
                return Result(False, f"blocked: {site.url} is not in allowed_sites", page)
            page.goto(site.url, wait_until="domcontentloaded", timeout=15000)
            return Result(True, f"opened {site.name} (no search words heard)", page)
        if not q:
            return Result(False, "no search words heard", page)
        if site and not _on_site(page, site):
            url = site_search_url(site, q)
            if not site_allowed(url, allowed_sites):
                return Result(False, f"blocked: {url} is not in allowed_sites", page)
            page.goto(url, wait_until="domcontentloaded", timeout=15000)
            return Result(True, f"searched '{q}' on {site.name}", page)
        box = _find_search_box(page)
        if box is not None:
            box.fill(q)
            box.press("Enter")
            settle(page)
            return Result(True, f"searched '{q}'", page)
        url = "https://duckduckgo.com/?q=" + quote_plus(q)
        if not site_allowed(url, allowed_sites):
            return Result(False, "no search box here and DuckDuckGo is not in allowed_sites", page)
        page.goto(url, wait_until="domcontentloaded", timeout=15000)
        return Result(True, f"no search box on this page - searched '{q}' on DuckDuckGo", page)

    if intent == "click_number":
        n = extract_number(text)
        if n is None:
            return Result(False, "no number heard", page)
        if page.evaluate("() => !!window.__jevStale"):
            return Result(False, "page moved since the numbers were drawn - redrawn, say the number again", page)
        return _click_numbered(page, n, confirmed)

    if intent == "click":
        target = extract_target(text)
        items = index_page(page)
        idx = pick_target(target, [i["label"] for i in items])
        if idx is not None:
            return _click_numbered(page, items[idx]["n"], confirmed)
        everything = page.evaluate(ALL_LABELS_JS) or []          # not on screen: search the whole page by name
        idx = pick_target(target, [i["label"] for i in everything])
        if idx is not None:
            return _click_attr(page, "data-jev-all", everything[idx]["i"], confirmed, scroll=True)
        hit = book.find(target.split())                           # maybe they meant a website
        if hit and site_allowed(hit[0].url, allowed_sites):
            page.goto(hit[0].url, wait_until="domcontentloaded", timeout=15000)
            return Result(True, f"nothing named that on the page - opened {hit[0].name}", page)
        return Result(False, "no single clear match - say a number, e.g. '3 नम्बर खोल'", page)

    return Result(False, f"intent '{intent}' is not handled here", page)


def _find_search_box(page):
    for sel in SEARCH_BOX_SELECTORS:
        loc = page.locator(sel)
        for i in range(min(loc.count(), 5)):
            if loc.nth(i).is_visible():
                return loc.nth(i)
    return None


def dictate(page, text):
    """Type recognised speech into the focused field (insert_text handles Devanagari)."""
    state = page.evaluate(FOCUS_JS)
    if state == "password":
        return Result(False, "refusing to dictate into a password field", page)
    if state != "ok":
        return Result(False, "no text field focused - say 'N नम्बर खोल' first", page)
    page.keyboard.insert_text(text + " ")
    return Result(True, f"typed '{text}'", page)


def dictate_start(page):
    """Turn dictation on; if no field is focused, focus the page's search box automatically."""
    state = page.evaluate(FOCUS_JS)
    if state == "password":
        return Result(False, "refusing to dictate into a password field", page)
    if state == "ok":
        return Result(True, "dictation ON - speak; say 'लेख्न बन्द गर' to stop, 'इन्टर थिच' to submit", page)
    box = _find_search_box(page)
    if box is None:
        return Result(False, "no text field here - say 'N नम्बर खोल' to focus one, then 'लेख्न सुरु गर'", page)
    box.click(timeout=3000)
    return Result(True, "dictation ON (focused the search box) - speak; 'इन्टर थिच' submits", page)


def get_page_text(page):
    """(text, where_it_came_from): your selection if there is one, else the main content or page."""
    try:
        r = page.evaluate(READ_JS) or {}
    except PWError:
        return "", "the page"
    return r.get("text", ""), r.get("source", "the page")


def ask_language(page, suggested, timeout_s=20.0):
    """Show the Nepali / English popup in the page. Returns 'ne', 'en' or None (cancel / timeout)."""
    try:
        v = page.evaluate(LANG_JS, {"suggested": suggested, "timeoutMs": int(timeout_s * 1000)})
    except PWError:
        return None
    return v if v in ("ne", "en") else None


# --------------------------------------------------- text-only test mode
def _repl(url):
    from jev_lite import JEVLite
    from playwright.sync_api import sync_playwright
    from rules import apply_rules
    jev = JEVLite()
    jev.warmup()
    book = load_book()
    with sync_playwright() as p:
        ctx = p.chromium.launch(headless=False).new_context()
        page = ctx.new_page()
        page.goto(url)
        index_page(page)
        while True:
            text = input("say> ")
            t0 = time.perf_counter()
            o, _why = apply_rules(text, jev.ask(text), book)
            action = decide(o, t_complete=0.0)
            print(f"{action:7} {(time.perf_counter() - t0) * 1000:4.0f}ms {o}")
            if action in ("act", "ask"):
                res = execute(page, o["intent"], text, book=book, confirmed=(action == "ask"))
                page = res.page
                print(("  done: " if res.ok else "  failed: ") + res.message)
            print("  waiting for new input")


if __name__ == "__main__":
    _repl(sys.argv[1] if len(sys.argv) > 1 else "https://example.com")
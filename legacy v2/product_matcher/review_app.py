import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .state import MatcherState


LABEL_DECISIONS = {
    "accept_exact",
    "reject",
    "same_family",
    "related",
    "skip",
    "needs_research",
}


class ReviewApplication:
    def __init__(self, root=".", state=None):
        self.root = Path(root)
        self.state = state or MatcherState(self.root / "matcher_state.sqlite")
        self.state.init()
        self._product_lookup_cache = None

    def list_reviews(self, filters=None):
        filters = filters or {}
        reviews = self._load_reviews(filters)
        labels = self.state.load_labels()
        items = []
        for review in reviews:
            review = self._with_full_products(review)
            pair_key = review.get("pair_key") or self._pair_key(review)
            label = labels.get(pair_key)
            item = {
                **review,
                "pair_key": pair_key,
                "human_label": label["decision"] if label else None,
                "human_reason": label.get("reason") if label else None,
                "reviewer": label.get("reviewer") if label else None,
            }
            if matches_filters(item, filters):
                items.append(item)
        return items

    def save_label(self, payload):
        decision = payload.get("decision")
        if decision not in LABEL_DECISIONS:
            raise ValueError("Unsupported label decision")
        pair_key = self.state.save_label(
            payload["left_product"],
            payload["right_product"],
            decision=decision,
            reason=payload.get("reason", ""),
            reviewer=payload.get("reviewer", ""),
            run_id=payload.get("run_id"),
        )
        self.state.export_labels(self.root)
        return {"status": "ok", "pair_key": pair_key, "decision": decision}

    def render_index(self):
        return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Product Match Review</title>
  <style>
    :root {
      --bg: #eef3f5;
      --panel: #ffffff;
      --line: #d7e0e5;
      --text: #16242c;
      --muted: #60717b;
      --blue: #176b87;
      --green: #1d7a50;
      --red: #a33b3b;
      --amber: #8c6419;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: Segoe UI, Arial, sans-serif; background: var(--bg); color: var(--text); }
    header { background: #12313f; color: white; padding: 16px 22px; display: flex; justify-content: space-between; align-items: center; gap: 16px; }
    header strong { display: block; font-size: 18px; }
    header span { color: #c9d8de; font-size: 13px; }
    header a { color: white; text-decoration: none; border: 1px solid rgba(255,255,255,.35); border-radius: 6px; padding: 8px 10px; }
    .workspace { display: grid; grid-template-columns: 290px minmax(0, 1fr); gap: 14px; padding: 14px; }
    .filter-sidebar { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px; align-self: start; position: sticky; top: 12px; }
    .filter-sidebar h2 { font-size: 15px; margin: 0 0 12px; }
    label { display: block; color: var(--muted); font-size: 12px; font-weight: 700; margin: 10px 0 4px; }
    input, select, textarea, button { width: 100%; border: 1px solid #b9c7ce; border-radius: 6px; padding: 9px 10px; font: inherit; background: white; color: var(--text); }
    textarea { min-height: 72px; resize: vertical; }
    button { cursor: pointer; background: #eef4f6; font-weight: 700; }
    button.primary { background: var(--blue); color: white; border-color: var(--blue); }
    .queue-header { display: flex; justify-content: space-between; align-items: center; margin: 2px 0 12px; color: var(--muted); }
    .review-tabs { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 8px; margin: 0 0 12px; }
    .review-tabs button { min-height: 38px; }
    .review-row { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; margin-bottom: 12px; overflow: hidden; }
    .review-meta { padding: 11px 14px; border-bottom: 1px solid #e7edf0; display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    .badge { background: #e8f0f3; border: 1px solid #d6e2e7; border-radius: 999px; padding: 3px 8px; font-size: 12px; }
    .badge.ai { background: #e7f4ed; border-color: #c7e4d3; color: var(--green); }
    .badge.warn { background: #fff4dc; border-color: #f0daa4; color: var(--amber); }
    .badge.reject { background: #fae8e8; border-color: #edc5c5; color: var(--red); }
    .product-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; padding: 14px; }
    .product-card { border: 1px solid #d9e1e5; border-radius: 8px; padding: 14px; background: #fbfcfd; min-width: 0; }
    .product-card h3 { margin: 0 0 10px; font-size: 16px; line-height: 1.35; overflow-wrap: anywhere; }
    .shop { color: var(--blue); font-weight: 800; text-transform: uppercase; font-size: 12px; margin-bottom: 8px; }
    .field { color: var(--muted); margin: 5px 0; overflow-wrap: anywhere; }
    .field strong { color: var(--text); }
    .spec-list { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; margin-top: 10px; }
    .spec { background: #eef3f5; border-radius: 6px; padding: 6px 8px; color: #40525c; font-size: 12px; overflow-wrap: anywhere; }
    .ai-panel { margin: 0 14px 12px; border: 1px solid #cfe3d8; background: #f1faf5; border-radius: 8px; padding: 12px; }
    .ai-panel h4 { margin: 0 0 6px; }
    .actions { border-top: 1px solid #e7edf0; padding: 12px 14px; display: grid; grid-template-columns: repeat(5, minmax(120px, 1fr)); gap: 8px; }
    .actions button { min-height: 42px; }
    .ok { background: #e4f4ec; border-color: #b9dac8; color: var(--green); }
    .danger { background: #f7e8e8; border-color: #e5bcbc; color: var(--red); }
    .detail-drawer { position: fixed; inset: 0 0 0 auto; width: min(560px, 100vw); background: white; border-left: 1px solid var(--line); box-shadow: -12px 0 32px rgba(20,40,50,.18); transform: translateX(105%); transition: transform .18s ease; z-index: 20; display: flex; flex-direction: column; }
    .detail-drawer.open { transform: translateX(0); }
    .drawer-head { padding: 14px 16px; background: #12313f; color: white; display: flex; justify-content: space-between; align-items: center; }
    .drawer-body { padding: 16px; overflow: auto; }
    .drawer-body h3 { margin: 16px 0 8px; }
    .overview-text { white-space: pre-wrap; word-break: break-word; background: #f4f7f8; border: 1px solid #dce5e9; border-radius: 8px; padding: 10px; color: #344650; }
    .drawer-close { width: auto; background: transparent; color: white; border-color: rgba(255,255,255,.5); }
    .label-box { background: white; border: 1px solid var(--line); border-radius: 8px; padding: 14px; margin-top: 12px; }
    @media (max-width: 920px) {
      .workspace { grid-template-columns: 1fr; }
      .filter-sidebar { position: static; }
      .product-grid { grid-template-columns: 1fr; }
      .actions { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <div><strong>Manual Product Review</strong><span>Product cards, AI recommendation, evidence, and human labels</span></div>
    <a href="/dashboard">Dashboard</a>
  </header>
  <main class="workspace">
    <aside class="filter-sidebar">
      <h2>Filters</h2>
      <label for="brand">Brand</label><input id="brand" placeholder="Lenovo">
      <label for="conflict">Conflict</label><input id="conflict" placeholder="sku_mismatch">
      <label for="shop_pair">Shop pair</label><input id="shop_pair" placeholder="shopa:shopb">
      <label for="category">Category</label><input id="category" placeholder="Informatique">
      <label for="min_confidence">Min confidence</label><input id="min_confidence" placeholder="0.75">
      <label for="ai_decision">AI decision</label><select id="ai_decision"><option value="">All</option><option value="match">Match</option><option value="review">Review</option><option value="reject">Reject</option></select>
      <label for="labeled">Label state</label><select id="labeled"><option value="">All</option><option value="unlabeled">Unlabeled</option><option value="labeled">Labeled</option></select>
      <label for="include_resolved">Resolved AI matches</label><select id="include_resolved"><option value="">Hide applied exact matches</option><option value="1">Include applied exact matches</option></select>
      <button class="primary" onclick="loadReviews()">Apply filters</button>
      <div class="label-box">
        <label for="reviewer">Reviewer</label><input id="reviewer" placeholder="optional">
        <label for="reason">Reason</label><textarea id="reason" placeholder="Why did you choose this?"></textarea>
      </div>
    </aside>
    <section>
      <nav class="review-tabs">
        <button onclick="setTab('manual')">Manual Review</button>
        <button onclick="setTab('ai')">AI Reviewed</button>
        <button onclick="setTab('exact')">Exact</button>
        <button onclick="setTab('families')">Families</button>
        <button onclick="setTab('related')">Related</button>
        <button onclick="setTab('unmatched')">Unmatched</button>
        <button onclick="setTab('suspicious')">Suspicious</button>
      </nav>
      <div class="queue-header"><strong id="queue-count">0 pairs</strong><span>Ready for human review</span></div>
      <section id="queue"></section>
    </section>
  </main>
  <aside id="drawer" class="detail-drawer" aria-label="Product detail drawer">
    <div class="drawer-head"><strong>Pair details</strong><button class="drawer-close" onclick="closeDrawer()">Close</button></div>
    <div id="drawer-body" class="drawer-body"></div>
  </aside>
  <script>
    window.activeTab = 'manual';
    function setTab(tab) { window.activeTab = tab; loadReviews(); }
    async function loadReviews() {
      const params = new URLSearchParams();
      params.set('tab', window.activeTab || 'manual');
      for (const id of ['brand','conflict','shop_pair','category','min_confidence','ai_decision','labeled','include_resolved']) {
        const value = document.getElementById(id).value;
        if (value) params.set(id, value);
      }
      const response = await fetch('/api/reviews?' + params.toString());
      const items = await response.json();
      window.reviewItems = items;
      document.getElementById('queue-count').textContent = `${items.length} pairs`;
      document.getElementById('queue').innerHTML = items.map((item, index) => renderItem(item, index)).join('') || '<p>No reviews match these filters.</p>';
    }
    function field(label, value) { return `<div class="field"><strong>${label}:</strong> ${escapeHtml(value ?? '')}</div>`; }
    function specs(product) {
      const entries = Object.entries(product.specifications || {}).slice(0, 8);
      return entries.length ? `<div class="spec-list">${entries.map(([key, value]) => `<div class="spec"><strong>${escapeHtml(key)}</strong><br>${escapeHtml(value)}</div>`).join('')}</div>` : '';
    }
    function card(product) {
      return `<article class="product-card">
        <div class="shop">${escapeHtml(product.shop || '')}</div>
        <h3>${escapeHtml(product.title || '')}</h3>
        ${field('Brand', product.brand)}${field('SKU', product.sku)}${field('Price', product.price)}
        ${field('Category', product.top_category)}${field('Low category', product.low_category)}
        ${specs(product)}
        ${product.url ? `<div class="field"><a href="${product.url}" target="_blank" rel="noreferrer">Open product</a></div>` : ''}
      </article>`;
    }
    function renderItem(item, index) {
      const conflicts = (item.conflicts || []).map(c => `<span class="badge warn">${escapeHtml(c)}</span>`).join(' ');
      const ai = item.ai_decision ? `<span class="badge ai">AI ${escapeHtml(item.ai_decision)} ${escapeHtml(item.ai_confidence ?? '')}</span>` : '<span class="badge">No AI</span>';
      const label = item.human_label ? `<span class="badge ai">Human ${escapeHtml(item.human_label)}</span>` : '<span class="badge">Unlabeled</span>';
      const aiPanel = item.reason ? `<section class="ai-panel"><h4>AI recommendation</h4><div>${escapeHtml(item.reason)}</div><div class="field"><strong>Action:</strong> ${escapeHtml(item.recommended_human_action || '')}</div></section>` : '';
      return `<section class="review-row">
        <div class="review-meta">${ai}${label}<span class="badge">Confidence ${escapeHtml(item.confidence)}</span>${conflicts}</div>
        <div class="product-grid">${card(item.left_product)}${card(item.right_product)}</div>
        ${aiPanel}
        <div class="actions">
          <button class="ok" onclick='label(${index}, "accept_exact")'>Accept exact match</button>
          <button onclick='label(${index}, "same_family")'>Same family only</button>
          <button onclick='label(${index}, "related")'>Related</button>
          <button class="danger" onclick='label(${index}, "reject")'>Reject</button>
          <button onclick='label(${index}, "needs_research")'>Needs research</button>
        </div>
        <div class="actions"><button onclick="openDrawer(${index})">Open detail drawer</button></div>
      </section>`;
    }
    async function label(index, decision) {
      const item = window.reviewItems[index];
      await fetch('/api/label', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          left_product: item.left_product,
          right_product: item.right_product,
          decision,
          reviewer: document.getElementById('reviewer').value,
          reason: document.getElementById('reason').value
        })
      });
      loadReviews();
    }
    function openDrawer(index) {
      const item = window.reviewItems[index];
      document.getElementById('drawer-body').innerHTML = `
        <h3>Evidence</h3>${badgeList(item.evidence || {})}
        <h3>Conflicts</h3>${(item.conflicts || []).map(c => `<span class="badge warn">${escapeHtml(c)}</span>`).join(' ') || '<p>No conflicts</p>'}
        <h3>AI recommendation</h3><p>${escapeHtml(item.reason || 'No AI recommendation available.')}</p>
        <h3>Left overview</h3><div class="overview-text">${escapeHtml(item.left_product.overview || '')}</div>
        <h3>Right overview</h3><div class="overview-text">${escapeHtml(item.right_product.overview || '')}</div>
        <h3>Left specs</h3>${specs(item.left_product) || '<p>No specs</p>'}
        <h3>Right specs</h3>${specs(item.right_product) || '<p>No specs</p>'}`;
      document.getElementById('drawer').classList.add('open');
    }
    function closeDrawer() { document.getElementById('drawer').classList.remove('open'); }
    function badgeList(value) {
      return Object.entries(value).map(([key, val]) => `<span class="badge">${escapeHtml(key)}: ${escapeHtml(Array.isArray(val) ? val.join(', ') : val)}</span>`).join(' ');
    }
    function escapeHtml(value) { return String(value).replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[m])); }
    loadReviews();
  </script>
</body>
</html>"""

    def _load_reviews(self, filters=None):
        filters = filters or {}
        tab = filters.get("tab") or "manual"
        if tab == "exact":
            return cluster_edges(self.root / "product_clusters.json")
        if tab == "families":
            return cluster_edges(self.root / "product_families.json")
        if tab == "related":
            return load_json_list(self.root / "related_products.json")
        if tab == "unmatched":
            return unmatched_reviews(self.root / "unmatched_products.json")
        if tab == "suspicious":
            return load_json_list(self.root / "suspicious_clusters.json")
        ai_path = self.root / "manual_review_queue_ai.json"
        manual_path = self.root / "manual_review_queue.json"
        path = ai_path if tab == "ai" and ai_path.exists() else (ai_path if ai_path.exists() else manual_path)
        if not path.exists():
            return []
        reviews = json.loads(path.read_text(encoding="utf-8"))
        if path == ai_path and not reviews and manual_path.exists():
            path = manual_path
            reviews = json.loads(path.read_text(encoding="utf-8"))
        include_resolved = str(filters.get("include_resolved") or "").lower() in {"1", "true", "yes", "all"}
        if path.name == "manual_review_queue_ai.json" and not include_resolved:
            return [item for item in reviews if not item.get("ai_applied_to_cluster")]
        return reviews

    def _with_full_products(self, review):
        review = dict(review)
        lookup = self._product_lookup()
        for side in ["left_product", "right_product"]:
            product = dict(review.get(side) or {})
            full_product = lookup.get(product.get("id"))
            if full_product:
                merged = {**full_product, **{key: value for key, value in product.items() if value not in (None, "")}}
                review[side] = merged
            else:
                review[side] = product
        return review

    def _product_lookup(self):
        if self._product_lookup_cache is not None:
            return self._product_lookup_cache
        lookup = {}
        canonical_path = self.root / "canonical_products.json"
        if canonical_path.exists():
            products = json.loads(canonical_path.read_text(encoding="utf-8"))
            for product in products:
                product = dict(product)
                product_id = product.get("stable_id") or product.get("id")
                if product_id:
                    lookup[product_id] = product
        self._product_lookup_cache = lookup
        return lookup

    def _pair_key(self, review):
        from .state import pair_key_from_products

        if review.get("pair_key"):
            return review["pair_key"]
        if not review.get("right_product"):
            return "unmatched:" + str(review.get("left_product", {}).get("stable_id") or review.get("left_product", {}).get("id"))
        return pair_key_from_products(review["left_product"], review["right_product"])


def load_json_list(path):
    if not Path(path).exists():
        return []
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cluster_edges(path):
    rows = []
    for cluster in load_json_list(path):
        for edge in cluster.get("evidence") or []:
            if edge.get("left_product") and edge.get("right_product"):
                rows.append(edge)
    return rows


def unmatched_reviews(path):
    rows = []
    for product in load_json_list(path):
        rows.append(
            {
                "pair_key": "unmatched:" + str(product.get("stable_id") or product.get("id")),
                "left_id": product.get("stable_id") or product.get("id"),
                "right_id": "",
                "left_shop": product.get("shop"),
                "right_shop": "",
                "decision": "needs_research",
                "confidence": 0,
                "method": "unmatched_investigation",
                "relationship_type": "needs_human",
                "evidence": {"reason": product.get("unmatched_reason")},
                "conflicts": ["unmatched"],
                "left_product": product,
                "right_product": {
                    "shop": "No candidate",
                    "title": "No cross-shop candidate has been accepted yet",
                    "brand": "",
                    "sku": "",
                    "price": "",
                    "top_category": "",
                    "low_category": "",
                    "specifications": {},
                },
            }
        )
    return rows


def matches_filters(item, filters):
    brand = filters.get("brand")
    if brand:
        brand = brand.lower()
        left_brand = str(item.get("left_product", {}).get("brand") or "").lower()
        right_brand = str(item.get("right_product", {}).get("brand") or "").lower()
        if brand not in left_brand and brand not in right_brand:
            return False

    conflict = filters.get("conflict")
    if conflict and conflict not in (item.get("conflicts") or []):
        return False

    shop_pair = filters.get("shop_pair")
    if shop_pair:
        pair = ":".join(sorted([str(item.get("left_shop")), str(item.get("right_shop"))]))
        requested = ":".join(sorted(shop_pair.split(":")))
        if pair != requested:
            return False

    category = filters.get("category")
    if category:
        category = category.lower()
        left_category = str(item.get("left_product", {}).get("top_category") or "").lower()
        right_category = str(item.get("right_product", {}).get("top_category") or "").lower()
        if category not in left_category and category not in right_category:
            return False

    min_confidence = filters.get("min_confidence")
    if min_confidence:
        try:
            if float(item.get("confidence") or 0) < float(min_confidence):
                return False
        except ValueError:
            return False

    ai_decision = filters.get("ai_decision")
    if ai_decision and item.get("ai_decision") != ai_decision:
        return False

    labeled = filters.get("labeled")
    if labeled == "labeled" and not item.get("human_label"):
        return False
    if labeled == "unlabeled" and item.get("human_label"):
        return False
    return True


def serve_review_app(root=".", host="127.0.0.1", port=8765, open_browser=True):
    app = ReviewApplication(root)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self.respond(200, "text/html", app.render_index())
            elif parsed.path == "/dashboard":
                dashboard = Path(root) / "run_quality_dashboard.html"
                if dashboard.exists():
                    self.respond(200, "text/html", dashboard.read_text(encoding="utf-8"))
                else:
                    self.respond(404, "text/plain", "Dashboard has not been generated yet.")
            elif parsed.path == "/api/reviews":
                filters = {key: values[0] for key, values in parse_qs(parsed.query).items()}
                self.respond_json(app.list_reviews(filters))
            else:
                self.respond(404, "text/plain", "Not found")

        def do_POST(self):
            if urlparse(self.path).path != "/api/label":
                self.respond(404, "text/plain", "Not found")
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            self.respond_json(app.save_label(payload))

        def respond_json(self, value):
            self.respond(200, "application/json", json.dumps(value, ensure_ascii=False))

        def respond(self, status, content_type, body):
            body_bytes = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body_bytes)))
            self.end_headers()
            self.wfile.write(body_bytes)

    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    print(f"Review app running at {url}")
    server.serve_forever()

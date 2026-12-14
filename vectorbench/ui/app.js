"use strict";
const $ = (id) => document.getElementById(id);
const node = (tag, label, cls = "") => {
  const e = document.createElement(tag);
  e.textContent = label;
  e.className = cls;
  return e;
};
const fmt = (n) => n.toLocaleString("en-US");
const options = () =>
  Object.fromEntries(
    ["tables", "bits", "radius", "k"].map((id) => [id, Number($(id).value)]),
  );
let state,
  initial,
  serial = 0;
function labels() {
  for (const id of ["bits", "tables"]) $(id + "Out").textContent = $(id).value;
}
function fail(e) {
  $("alert").hidden = false;
  $("alert").textContent = e.message;
}
function atlas() {
  if (!state) return;
  const canvas = $("atlas"),
    n = state.index.documents,
    w = canvas.clientWidth;
  const scale = Math.min(2, window.devicePixelRatio || 1);
  const cols = Math.min(
    n,
    Math.max(1, Math.ceil(Math.sqrt((n * w) / (w < 500 ? 175 : 150)))),
  );
  const side = Math.min(18, w / cols),
    rows = Math.ceil(n / cols);
  canvas.width = Math.round(w * scale);
  canvas.height = Math.ceil(rows * side * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  const exact = new Set(state.exact.map((m) => m.index)),
    near = new Set(state.approx.map((m) => m.index)),
    pool = new Set(state.candidates);
  for (let i = 0; i < n; i++) {
    const focus = exact.has(i);
    ctx.fillStyle = focus
      ? near.has(i)
        ? "#abf46a"
        : "#ff886c"
      : pool.has(i)
        ? "#9588ff"
        : "#414c76";
    const x = (i % cols) * side,
      y = Math.floor(i / cols) * side;
    const pad = focus ? 0.1 : side * 0.15;
    ctx.fillRect(x + pad, y + pad, side - pad * 2, side - pad * 2);
  }
  canvas.setAttribute(
    "aria-label",
    n + " documents, " + pool.size + " candidates and " + $("miss").textContent,
  );
}
function inspect(item) {
  const detail = $("detail");
  detail.hidden = false;
  detail.replaceChildren(
    node("strong", item.title + " · " + item.id),
    node("p", item.text),
  );
  const best = Math.min(...item.distances);
  const status = best <= state.options.radius ? "Scored" : "Missed";
  const distances = node("div", "", "distances");
  item.distances.forEach((d, i) => {
    distances.append(
      node(
        "span",
        "T" + (i + 1) + " · " + d,
        d <= state.options.radius ? "matched" : "",
      ),
    );
  });
  detail.append(
    node(
      "p",
      status +
        " · Closest bucket differs by " +
        best +
        " bit" +
        (best === 1 ? "" : "s") +
        " at probe radius " +
        state.options.radius +
        ".",
    ),
    distances,
  );
  for (const b of document.querySelectorAll(".row"))
    b.setAttribute("aria-pressed", String(+b.dataset.index === item.index));
  detail.scrollIntoView({ block: "nearest" });
}
function draw() {
  const r = state;
  $("results").hidden = false;
  $("empty").hidden = true;
  $("alert").hidden = true;
  $("recallTitle").textContent = "Recall @ " + r.options.k;
  $("recall").textContent =
    (r.recall * 100).toFixed(1).replace(/\.0$/, "") + "%";
  $("candidates").textContent =
    fmt(r.candidates.length) + " / " + fmt(r.index.documents);
  $("exactTime").textContent = r.exact_ms.toFixed(3) + " ms";
  $("lshTime").textContent = r.approx_ms.toFixed(3) + " ms";
  const exact = new Set(r.exact.map((m) => m.index)),
    near = new Set(r.approx.map((m) => m.index));
  const missed = r.exact.filter((m) => !near.has(m.index)).length;
  $("miss").textContent = missed + " missed";
  $("keep").textContent = exact.size - missed + " recovered";
  $("all").textContent = "Exact · " + fmt(r.index.documents) + " documents";
  $("subset").textContent = "LSH · " + fmt(r.candidates.length) + " candidates";
  $("detail").hidden = true;
  $("hashes").replaceChildren();
  for (const [i, t] of r.tables.entries()) {
    const row = node("div", "", "bucket");
    for (const label of [String(i + 1).padStart(2, "0"), t.key, "+" + t.added])
      row.append(node("span", label));
    row.title = t.hits + " matches, " + t.added + " new";
    $("hashes").append(row);
  }
  for (const key of ["exact", "approx"]) {
    const list = $(key);
    list.replaceChildren();
    for (const [i, m] of r[key].entries()) {
      const kind = exact.has(m.index)
        ? near.has(m.index)
          ? "keep"
          : "miss"
        : "candidate";
      const status =
        kind === "keep"
          ? "recovered"
          : kind === "miss"
            ? "missed"
            : "outside exact top K";
      const b = node("button", "", "row " + kind);
      b.title = m.title + " · " + status;
      b.dataset.index = m.index;
      b.setAttribute("aria-label", b.title + " · " + m.score.toFixed(3));
      b.append(
        node("span", String(i + 1).padStart(2, "0")),
        node("span", m.title),
        node("i", ""),
        node("span", m.score.toFixed(3)),
      );
      b.onclick = () => inspect(m);
      list.append(b);
    }
    if (!r[key].length)
      list.append(
        node("div", "No positive matches. Try probing more buckets.", "none"),
      );
    list.scrollTop = 0;
  }
  $("export").disabled = false;
  atlas();
}
function invalidate() {
  serial++;
  state = null;
  $("hashes").replaceChildren();
  $("results").hidden = true;
  $("empty").hidden = false;
  $("alert").hidden = true;
  $("export").disabled = true;
}
async function compare() {
  const id = ++serial;
  const query = $("query").value.trim();
  if (!query) return invalidate();
  try {
    const response = await fetch("/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, options: options() }),
    });
    const data = await response.json();
    if (id !== serial) return;
    if (!response.ok) throw Error(data.error || "Local search unavailable.");
    state = data;
    draw();
  } catch (e) {
    if (id === serial) {
      invalidate();
      fail(e);
    }
  }
}
$("form").onsubmit = (e) => {
  e.preventDefault();
  compare();
};
$("query").oninput = () => {
  serial++;
  if (state) {
    $("alert").hidden = false;
    $("alert").textContent =
      "Showing the last comparison. Submit your edited search to update results.";
    $("export").disabled = true;
  }
};
for (const key of ["bits", "tables", "radius", "k"]) {
  $(key).oninput = labels;
  $(key).onchange = compare;
}
$("reset").onclick = () => {
  for (const [id, n] of Object.entries({
    bits: 9,
    tables: 6,
    radius: 1,
    k: 10,
  }))
    $(id).value = n;
  $("query").value = initial || "";
  labels();
  compare();
};
$("export").onclick = () => {
  if (!state) return;
  const a = node("a", "");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(state, null, 2)], { type: "application/json" }),
  );
  a.download = "vectorbench.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 3000);
};
window.addEventListener("resize", atlas);
async function init() {
  labels();
  $("layout").querySelector("details").open = window.innerWidth > 920;
  const res = await fetch("/info");
  if (!res.ok) throw Error("Index unavailable.");
  const info = await res.json();
  $("corpus").textContent =
    info.source +
    " · " +
    fmt(info.documents) +
    " documents · " +
    fmt(info.terms) +
    " terms";
  initial = info.examples[0] || "";
  for (const example of info.examples.slice(1)) {
    const b = node("button", example + " ↗");
    b.type = "button";
    b.onclick = () => {
      $("query").value = example;
      compare();
    };
    $("examples").append(b);
  }
  $("query").value = initial;
  if (initial) compare();
}
init().catch(fail);

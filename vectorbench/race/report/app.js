"use strict";
const $ = (id) => document.getElementById(id),
  run = JSON.parse($("data").textContent),
  cfg = run.config,
  labels = new Map(run.labels);
const pct = (x) =>
  new Intl.NumberFormat("en", {
    style: "percent",
    maximumFractionDigits: 2,
  }).format(x);
const num = (x) => x.toLocaleString("en", { maximumFractionDigits: 1 });
const score = (x) =>
  Math.abs(x) >= 10000 || (x && Math.abs(x) < 0.0001)
    ? x.toExponential(3)
    : x.toFixed(4);
const label = (id) => labels.get(id) ?? id;
const median = (a) => {
  const t = [...a].sort((a, b) => a - b);
  return (t[Math.floor((t.length - 1) / 2)] + t[Math.floor(t.length / 2)]) / 2;
};
const metric = { ip: "Dot product", l2: "Squared L2", cosine: "Cosine" }[
  cfg.metric
];
function element(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function group(cls, ...items) {
  const node = element("div", null, cls);
  node.append(...items);
  return node;
}
function button(text, cb, pressed, cls) {
  const node = element("button", text, cls);
  node.onclick = cb;
  if (pressed !== undefined) node.setAttribute("aria-pressed", pressed);
  return node;
}
function select(items, current, cb, name) {
  const input = element("select");
  input.ariaLabel = name;
  for (const [key, text] of items)
    input.add(new Option(text, key, false, current === key));
  input.onchange = () => cb(input.value);
  return input;
}
const tests = run.entries.filter((x) => x.split === "test"),
  tuning = run.entries.filter((x) => x.split === "tune");
let page, query, p, focus;
function reset() {
  page = "Inspect";
  $("search").value = "";
  p = cfg.probes[0];
  choose(tests[0]);
}
function choose(q, stay = false) {
  if (!stay && page === "Sweep") page = "Inspect";
  query = q;
  focus = null;
  render();
}
function probe(n) {
  p = n;
  render();
}
function change(name) {
  page = name;
  render();
}
function splitList() {
  return query.split === "tune" ? tuning : tests;
}
function queries() {
  const list = $("queries"),
    match = $("search").value.trim().toLowerCase();
  list.replaceChildren();
  for (const q of splitList()) {
    if (
      !q.label.toLowerCase().includes(match) &&
      !q.id.toLowerCase().includes(match)
    )
      continue;
    const b = button(null, () => choose(q), q === query, "query");
    b.dataset.query = q.id;
    b.title = q.label + " · " + q.id;
    const value = q.ivf[p].recall;
    b.append(
      element("span", q.label),
      element(
        "small",
        pct(value),
        value === 1 ? "teal" : value === 0 ? "red" : "",
      ),
    );
    list.append(b);
  }
  if (!list.childElementCount) list.append(element("p", "No queries found"));
}
function table(cols, rows) {
  const t = element("table"),
    tr = t.createTHead().insertRow();
  for (const c of cols) tr.append(element("th", c));
  const body = t.createTBody();
  for (const { cells, cls } of rows) {
    const r = body.insertRow();
    if (cls) r.className = cls;
    for (const value of cells) r.insertCell().append(value);
  }
  return group("table", t);
}
function stat(title, text) {
  return group("stat", element("span", title), element("b", text));
}
function heading(text, aside = "") {
  return group("heading", element("h2", text), element("span", aside));
}
function routeRank(h) {
  return query.routes.findIndex((r) => r.list === h.list) + 1;
}
function selectHit(h) {
  focus = h.id;
  render();
}
function ranking(data, exact, selected) {
  const title = exact ? "Exact" : "IVF",
    item = group(
      "ranking",
      heading(title, num(median(data.us)) + " µs median"),
    );
  const compare = exact ? query.ivf[p].missing : query.ivf[p].extras;
  data.hits.forEach((h, i) => {
    const outside = compare.includes(h.id);
    const b = button(
      null,
      () => {
        selectHit(h);
        document
          .querySelectorAll(".ranking")
          [exact ? 0 : 1].querySelectorAll(".rank")
          [i].focus({ preventScroll: true });
      },
      h.id === selected.id,
      "rank",
    );
    b.dataset.list = h.list;
    b.append(
      element("small", String(i + 1).padStart(2, "0")),
      element("span", label(h.id)),
      element(
        "em",
        outside ? (exact ? "Miss" : "Extra") : "Match",
        outside ? (exact ? "red" : "slate") : "teal",
      ),
      element("code", score(h.score)),
    );
    b.title =
      label(h.id) +
      " · " +
      h.id +
      " · " +
      metric +
      " " +
      h.score +
      " · List " +
      h.list;
    item.append(b);
  });
  if (data.hits.length < cfg.k)
    item.append(
      element("p", "Only " + data.hits.length + " candidates scored."),
    );
  return item;
}
function histogram(h) {
  const track = group("bars"),
    peak = run.sizes.reduce((a, b) => Math.max(a, b), 1),
    rank = routeRank(h),
    exact = new Map(),
    readout = group("readout");
  for (const hit of query.exact.hits)
    exact.set(hit.list, (exact.get(hit.list) || 0) + 1);
  track.setAttribute("role", "group");
  track.setAttribute(
    "aria-label",
    "Routing order. Use arrow keys to inspect. Press Enter to pin a list.",
  );
  readout.hidden = true;
  const legend = group(
    "legend",
    element("span", "Probed", "teal"),
    element("span", "Missed neighbors", "red"),
    element("span", "Skipped", "slate"),
  );
  const plot = group(
    "plot",
    group("heading", element("h2", "Vectors by routing rank"), legend, readout),
    track,
  );

  // One tab stop, even on an index with thousands of lists. Pointer leave
  // restores a pinned list and never changes the measured probe budget.
  let pinned, cursor;
  function preview(b) {
    cursor?.classList.remove("tracking");
    cursor = b;
    cursor?.classList.add("tracking");
    readout.hidden = !b;
    if (b) readout.textContent = b.getAttribute("aria-label");
    plot.classList.toggle("inspecting", !!b);
    for (const row of $("content").querySelectorAll(".rank"))
      row.classList.toggle(
        "related",
        !!b && row.dataset.list === b.dataset.list,
      );
  }
  function pin(b) {
    pinned?.setAttribute("aria-pressed", false);
    pinned = pinned === b ? null : b;
    pinned?.setAttribute("aria-pressed", true);
    preview(pinned);
  }
  track.onpointerleave = () => preview(pinned);
  track.onfocusout = (e) => {
    if (!track.contains(e.relatedTarget)) preview(pinned);
  };
  track.onkeydown = (e) => {
    if (e.key === "Escape") {
      pin(null);
      return;
    }
    const next = {
      ArrowLeft: e.target.previousElementSibling,
      ArrowRight: e.target.nextElementSibling,
      Home: track.firstElementChild,
      End: track.lastElementChild,
    }[e.key];
    if (next instanceof HTMLElement) {
      e.preventDefault();
      next.focus();
    }
  };
  query.routes.forEach((c, i) => {
    const count = run.sizes[c.list],
      hits = exact.get(c.list) || 0,
      title =
        "List " +
        c.list +
        " · " +
        num(count) +
        " vectors · " +
        metric +
        " " +
        score(c.score) +
        " · " +
        hits +
        " exact " +
        (hits === 1 ? "hit" : "hits");
    const line = element("span", null, "bar");
    line.style.height = (100 * count) / peak + "%";
    line.dataset.count = num(count);
    const b = button(null, () => pin(b), false, "column");
    if (i < p) b.classList.add("scanned");
    else if (hits) b.classList.add("missed");
    if (i + 1 === rank) b.classList.add("selected");
    b.tabIndex = i + 1 === rank ? 0 : -1;
    b.dataset.list = c.list;
    b.append(group("height", line), element("small", String(i + 1)));
    b.setAttribute("aria-label", title);
    b.setAttribute(
      "aria-description",
      "Rank " + (i + 1) + (i < p ? " probed" : " skipped"),
    );
    b.onpointerenter = () => preview(b);
    b.onfocus = () => {
      track.querySelector('[tabindex="0"]').tabIndex = -1;
      b.tabIndex = 0;
      preview(b);
    };
    track.append(b);
  });
  return plot;
}
function inspect(out) {
  const actual = query.ivf[p],
    missing = actual.missing;
  const h =
    [...query.exact.hits, ...actual.hits].find(
      (x) => x.id === (focus ?? missing[0]),
    ) ?? query.exact.hits[0];
  const rank = routeRank(h),
    next = cfg.probes.find((n) => n >= rank),
    miss = rank > p,
    extra = actual.extras.includes(h.id);
  const reason = element("div", null, "reason");
  const description = miss
    ? " skipped at rank " + rank
    : extra
      ? " probed at rank " + rank + " · outside exact top " + cfg.k
      : " probed at rank " + rank;
  reason.append(
    element("strong", label(h.id)),
    " · List " + h.list + description,
  );
  reason.title = h.id;
  const note = group("note " + (miss ? "miss" : ""), reason);
  if (miss && next)
    note.append(
      button(
        "Probe " + next + " →",
        () => {
          focus = h.id;
          probe(next);
        },
        undefined,
        "recover",
      ),
    );
  else if (miss) note.append(element("span", "Measure ≥ " + rank + " lists"));
  else note.append(button("See visits →", () => change("Visits")));
  const stats = group(
    "stats",
    stat("Recall@" + cfg.k, pct(actual.recall)),
    stat("Missed", num(missing.length)),
    stat("Scored", num(actual.candidates) + " / " + num(run.count)),
    stat("IVF median", num(median(actual.us)) + " µs"),
  );
  out.append(
    stats,
    histogram(h),
    note,
    group("pair", ranking(query.exact, true, h), ranking(actual, false, h)),
  );
  if (query.expected.length)
    out.append(
      element(
        "p",
        "Labeled task recall · Exact " +
          pct(query.exact.task_recall) +
          " · IVF " +
          pct(actual.task_recall) +
          " · IVF reciprocal rank " +
          actual.rr.toFixed(3),
      ),
    );
}
function sweep(out) {
  const tab = run.tables[query.split],
    rec = run.recommendation,
    g = run.gate;
  const lists = (n) => n + (n === 1 ? " list" : " lists");
  const gate = g.requested == null ? "Not requested" : g.pass ? "Pass" : "Fail";
  const tip = rec.probes
    ? rec.basis === "tune"
      ? "Tune pick"
      : "In-sample pick"
    : "No feasible IVF";
  out.append(
    group(
      "stats",
      stat(tip, rec.probes ? lists(rec.probes) : "—"),
      stat(g.checked ? "Test gate · " + lists(g.checked) : "Test gate", gate),
      stat("Index size", num(run.index_bytes / 1024) + " KiB"),
      stat("Build", num(run.build_ms) + " ms"),
    ),
  );
  const target =
    "Mean ≥ " +
    pct(cfg.min_recall) +
    " · Worst ≥ " +
    pct(cfg.min_worst) +
    (cfg.max_p95_us == null ? "" : " · p95 ≤ " + cfg.max_p95_us + " µs");
  const entries = tab.settings.map((x) => {
    const jump = button(
      x.probes + " →",
      () => {
        p = x.probes;
        page = "Inspect";
        focus = null;
        render();
      },
      undefined,
      "pick",
    );
    jump.ariaLabel = "Inspect " + x.probes + " lists";
    const line = group("meter", element("span", pct(x.recall)));
    line.style.setProperty("--value", pct(x.recall));
    return {
      cells: [
        jump,
        line,
        pct(x.worst),
        num(x.candidates),
        x.p50.toFixed(2),
        x.p95.toFixed(2),
        x.p99.toFixed(2),
        element("b", x.eligible ? "Pass" : "Fail", x.eligible ? "teal" : "red"),
      ],
      cls: x.probes === p ? "active" : "",
    };
  });
  entries.push({
    cells: [
      "Exact",
      "100%",
      "100%",
      num(run.count),
      ...["p50", "p95", "p99"].map((k) => tab.exact[k].toFixed(2)),
      "—",
    ],
  });
  out.append(
    heading("Probe budget", target),
    table(
      [
        "Lists",
        "Recall@" + cfg.k,
        "Worst",
        "Scored",
        "p50 µs",
        "p95 µs",
        "p99 µs",
        "Target",
      ],
      entries,
    ),
    element(
      "p",
      tab.count +
        " queries × " +
        cfg.repeats +
        " samples per setting · Warm searches, one thread. Select a list count to inspect.",
    ),
  );
  if (tab.settings[0].labeled)
    out.append(
      heading("Labeled subset", tab.settings[0].labeled + " queries"),
      table(
        ["Lists", "Task recall", "MRR"],
        tab.settings.map((r) => ({
          cells: [r.probes, pct(r.task_recall), r.mrr.toFixed(3)],
        })),
      ),
    );
  out.append(
    heading("Run details", "Run " + run.id.slice(0, 12) + " · " + run.schema),
    element(
      "p",
      [
        run.model ?? "No model ID",
        metric,
        run.environment.arch,
        run.environment.os,
        run.environment.compiler,
        Number.isSafeInteger(cfg.seed)
          ? "Seed " + cfg.seed
          : "See recipe for seed",
      ].join(" · "),
    ),
  );
}
function visits(out) {
  const ivf = query.ivf[p],
    seen = query.visits.slice(0, ivf.candidates),
    ranks = new Map(ivf.hits.map((h, i) => [h.id, i + 1]));
  out.append(
    group(
      "stats",
      stat("Scored", num(ivf.candidates)),
      stat("Trace prefix", num(seen.length)),
      stat("Skipped", num(run.count - ivf.candidates)),
      stat("Traced", num(ivf.trace_us) + " µs"),
    ),
  );
  out.append(
    heading(
      "Candidate order",
      "First " + num(seen.length) + " of " + num(ivf.candidates),
    ),
    table(
      ["Visit", "Document", "List", metric, "IVF rank"],
      seen.map((h, i) => ({
        cells: [
          i + 1,
          element("span", label(h.id), "wrap"),
          h.list,
          score(h.score),
          ranks.get(h.id)
            ? element("b", "#" + ranks.get(h.id), "teal")
            : "Below cutoff",
        ],
        cls: h.id === focus ? "active" : "",
      })),
    ),
  );
  out.append(
    heading("Centroid order"),
    table(
      ["Rank", "List", "Vectors", metric, "Route"],
      query.routes.map((c, i) => ({
        cells: [
          i + 1,
          c.list,
          run.sizes[c.list],
          score(c.score),
          i < p ? "Probed" : "Skipped",
        ],
      })),
    ),
  );
}
function render() {
  const active = document.activeElement,
    keys = active?.closest("button")?.textContent,
    prev = active?.parentNode?.id;
  for (const btn of document.querySelectorAll("nav button"))
    btn.setAttribute("aria-pressed", btn.dataset.page === page);
  $("splits").replaceChildren(
    ...[tests, tuning]
      .filter((x) => x.length)
      .map((group) =>
        button(
          (group === tests ? "Test" : "Tune") + "  " + group.length,
          () => {
            if (group.includes(query)) return;
            $("search").value = "";
            choose(group[0], true);
          },
          group.includes(query),
        ),
      ),
  );
  $("mobile").replaceChildren(
    ...splitList().map((q) => new Option(q.label, q.id, false, q === query)),
  );
  $("metric").textContent = "R@" + cfg.k;
  queries();
  $("dataset").replaceChildren(
    element("span", num(run.count) + " vectors · " + run.dimensions + "D"),
    element("span", metric + " · " + cfg.lists + " lists"),
  );
  $("eyebrow").textContent =
    page === "Sweep"
      ? query.split + " set"
      : page === "Visits"
        ? "Visit trace"
        : query.split + " query";
  $("title").textContent =
    page === "Sweep" ? "Recall and latency" : query.label;
  $("title").title = page === "Sweep" ? run.id : query.id;
  document.querySelector(".controls").hidden = page === "Sweep";
  $("probes").replaceChildren(
    ...(cfg.probes.length <= 6
      ? cfg.probes.map((n) => button(n, () => probe(n), n === p))
      : [
          select(
            cfg.probes.map((n) => [n, n]),
            p,
            (x) => probe(+x),
            "Lists probed",
          ),
        ]),
  );
  const out = $("content");
  out.replaceChildren();
  ({ Inspect: inspect, Visits: visits, Sweep: sweep })[page](out);
  if (prev && keys && !active.isConnected) {
    const sibling = [...$(prev).querySelectorAll("button")].find((el) =>
      prev === "queries"
        ? el.dataset.query === active.dataset.query
        : el.textContent === keys,
    );
    sibling?.focus({ preventScroll: true });
  }
}
for (const btn of document.querySelectorAll("nav button"))
  btn.onclick = () => change(btn.dataset.page);
$("mobile").onchange = (e) =>
  choose(splitList().find((q) => q.id === e.target.value));
$("search").oninput = queries;
$("search").onkeydown = (e) => {
  if (e.isComposing) return;
  const first = $("queries").querySelector(".query");
  if (e.key === "Enter" && first) {
    first.click();
    $("queries").querySelector(".query[aria-pressed=true]")?.focus();
  } else if (e.key === "ArrowDown") {
    e.preventDefault();
    first?.focus();
  }
};
$("queries").onkeydown = (e) => {
  if (!["ArrowUp", "ArrowDown"].includes(e.key)) return;
  e.preventDefault();
  if (e.key === "ArrowUp")
    (e.target.previousElementSibling || $("search")).focus();
  else e.target.nextElementSibling?.focus();
};
$("reset").onclick = reset;
$("download").onclick = () => {
  const url = URL.createObjectURL(
    new Blob([$("data").textContent], { type: "application/json" }),
  );
  const a = element("a");
  a.download = "vectorrace-" + run.id.slice(0, 12) + ".json";
  a.href = url;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
};
reset();

"use strict";
const $app = document.getElementById("app");
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const cap = s => String(s).replace(/\b\w/g, c => c.toUpperCase());
const title = s => esc(String(s).replace(/\b\w/g, c => c.toUpperCase()));
// 100 Lac reads as 1 Cr: below 100 Lac show Lac, from 100 Lac up show Cr (up to 2 decimals)
const money = v => { const r = Math.round(v); return r < 100 ? `${r} Lac` : `${+(v / 100).toFixed(2)} Cr`; };
const lac = v => v == null ? "–" : `₹ ${money(v)}`;
const num = v => Math.round(v).toLocaleString("en-IN");
const cache = {};

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = typeof j.detail === "string" ? j.detail : "Please check the values you entered."; } catch (e) {}
    throw new Error(msg);
  }
  return r.json();
}
const once = (k, p) => cache[k] || (cache[k] = api(p));
const fail = e => { $app.innerHTML = `<div class="error">Something went wrong: ${esc(e.message)}</div>`; };
const empty = (a, b) => `<div class="card empty"><b>${a}</b>${b ? `<br>${b}` : ""}</div>`;
const head = (h, s) => `<h1>${h}</h1><p class="sub">${s}</p>`;

function cardPlaces(p) {
  const e = Object.entries(p || {});
  return e.length ? `<div class="cardplaces"><b>Nearby</b>${e.map(([k, v]) => `<div>${ICONS[k] || "📍"} ${esc(v[0])}</div>`).join("")}</div>` : "";
}
function listingCard(l) {
  const deal = l.deal ? `<span class="badge ${l.deal === "Good deal" ? "good" : l.deal === "Above market" ? "above" : ""}">${esc(l.deal)}</span>` : "";
  const beds = l.bhk ? `${l.bhk} BHK · ` : "";
  return `<article class="card listing">${l.art}<div class="body"><h3>${esc(l.title)}</h3><div class="price">${lac(l.price_lac)}</div>
    <div class="meta">${beds}${num(l.area_sqft)} sq ft${l.fair_lac ? ` · fair price ${lac(l.fair_lac)}` : ""}</div>${deal}
    ${l.reason ? `<div class="meta">${esc(l.reason)}</div>` : ""}${cardPlaces(l.places)}${l.link ? `<a class="open" href="${esc(l.link)}" target="_blank" rel="noopener">Open listing →</a>` : ""}</div></article>`;
}
function bars(rows, label, value, fmt, cls = "") {
  const max = Math.max(...rows.map(r => Math.abs(value(r))), 1);
  return `<div class="bars">${rows.map(r => `<div class="row"><span>${esc(label(r))}</span><div class="track"><div class="fill ${typeof cls === "function" ? cls(r) : cls}" style="width:${Math.abs(value(r)) / max * 100}%"></div></div><b>${fmt(r)}</b></div>`).join("")}</div>`;
}

const ICONS = {Metro: "🚇", Railway: "🚆", Airport: "✈️", Mall: "🛍️", Hospital: "🏥", School: "🏫", College: "🎓", Leisure: "⛳"};
function places(l, sector) {
  const e = Object.entries(l || {});
  if (!e.length) return empty(`No landmarks listed for ${title(sector)} in our data.`, "Landmarks come from what sellers list as nearby, so some areas have none.");
  return `<div class="places">${e.map(([k, v]) => `<div class="place"><b>${ICONS[k] || "📍"} ${esc(k)}</b><ul>${v.map(p => `<li>${esc(p)}</li>`).join("")}</ul></div>`).join("")}</div>
    <p class="sub">Places sellers list as nearby. Distances aren't in the data.</p>`;
}

const near = d => Object.entries(d || {}).map(([k, v]) => `<div class="dist">${ICONS[k] || "📍"} ${esc(v.place)} <b>${esc(v.distance)}</b></div>`).join("") || "–";

/* ---------- Home ---------- */
async function home() {
  const d = await once("home", "/api/home");
  const pct = d.stats.error_pct;
  $app.innerHTML = `
  <section class="hero"><div>
    <h1>PropIQ: know what a property is really worth</h1>
    <p>Get a price estimate with a likely range and the reasons behind it, compare nearby areas, and find real listings that fit your budget.</p>
    <div class="search"><label for="q">🔎 Search a location</label><span class="icon">📍</span>
      <input id="q" type="text" autocomplete="off" placeholder="Type an area, e.g. sector 56" aria-label="Search a location">
      <ul class="suggest" id="sug" hidden></ul></div>
    <div id="areabox"></div>
  </div><div>${d.hero_art}</div></section>
  <h2>At a glance</h2>
  <div class="grid g4">
    ${[["Listings analysed", num(d.stats.listings), "flats, houses and plots"], ["Areas covered", num(d.stats.areas), "across the market"],
       ["Typical price error", pct != null ? `~${Math.round(pct * 100)}%` : "–", "of the asking price on listings the model never saw"],
       ["Range reliability", `${Math.round(d.stats.coverage * 100)}%`, "of unseen listings fell inside the shown range"]]
      .map(([l, v, t]) => `<div class="card stat-card"><div class="l">${l}</div><div class="v">${v}</div><div class="d">${t}</div></div>`).join("")}</div>
  <h2>Featured listings</h2><p class="sub">Listings priced furthest below what the model thinks they should cost. Always check the details yourself.</p>
  <div class="grid g3">${d.featured.map(listingCard).join("") || empty("No featured listings yet.")}</div>
  <h2>What you can do</h2>
  <div class="grid g3">
    <div class="card"><h3>🔮 Price estimate</h3><p>Pick an area, size and budget, then click Predict. See the price, the range, why, and nearby areas.</p><a class="btn" href="#/estimate">Estimate a price →</a></div>
    <div class="card"><h3>💡 Find listings</h3><p>Browse real listings that match your budget, with good-deal labels. New launches too.</p><a class="btn" href="#/listings">Find listings →</a></div>
    <div class="card"><h3>📊 Market insights</h3><p>See which areas cost the most, what each extra bedroom adds, and where the best value is.</p><a class="btn" href="#/market">Explore the market →</a></div>
  </div>`;
  const q = document.getElementById("q"), sug = document.getElementById("sug");
  let items = [], sel = -1;
  const show = () => {
    const t = q.value.trim().toLowerCase();
    items = d.areas.filter(a => a.sector.includes(t)).sort((a, b) => b.count - a.count).slice(0, 8);
    sug.innerHTML = items.map((a, i) => `<li data-i="${i}" class="${i === sel ? "sel" : ""}"><span>${title(a.sector)}</span><small>${a.count} listings</small></li>`).join("");
    sug.hidden = !items.length || !t && document.activeElement !== q;
  };
  q.addEventListener("input", () => { sel = -1; show(); });
  q.addEventListener("focus", show);
  q.addEventListener("keydown", e => {
    if (e.key === "ArrowDown") { sel = Math.min(sel + 1, items.length - 1); show(); e.preventDefault(); }
    else if (e.key === "ArrowUp") { sel = Math.max(sel - 1, 0); show(); e.preventDefault(); }
    else if (e.key === "Enter" && items.length) pick(items[Math.max(sel, 0)].sector);
    else if (e.key === "Escape") sug.hidden = true;
  });
  sug.addEventListener("mousedown", e => { const li = e.target.closest("li"); if (li) pick(items[li.dataset.i].sector); });
  q.addEventListener("blur", () => setTimeout(() => sug.hidden = true, 150));
  async function pick(sector) {
    sug.hidden = true; q.value = cap(sector);
    const a = await api(`/api/area?sector=${encodeURIComponent(sector)}`);
    document.getElementById("areabox").innerHTML = `<div class="area-box"><b>${title(sector)}</b>
      <div class="stats"><div class="stat"><b>${lac(a.median_price_lac)}</b><span>Typical price</span></div>
      <div class="stat"><b>₹ ${num(a.median_per_sqft)}</b><span>Typical price per sq ft</span></div>
      <div class="stat"><b>${num(a.listings)}</b><span>${Object.entries(a.by_type).map(([t, n]) => `${n} ${t}`).join(", ")}</span></div></div>
      ${Object.keys(a.landmarks).length ? `<div class="chips">${Object.entries(a.landmarks).map(([k, v]) => `<span class="chip">${ICONS[k] || "📍"} ${esc(v[0])}</span>`).join("")}</div>` : ""}
      <p></p><button id="go">🔮 Estimate a price in ${title(sector)}</button></div>`;
    document.getElementById("go").onclick = () => { sessionStorage.setItem("sector", sector); location.hash = "#/estimate"; };
  }
}

/* ---------- Estimate ---------- */
const opt = (list, sel, fmt = title) => list.map(v => `<option value="${esc(v)}" ${v == sel ? "selected" : ""}>${fmt(v)}</option>`).join("");
async function estimate() {
  const o = await once("options", "/api/options");
  const want = sessionStorage.getItem("sector"); sessionStorage.removeItem("sector");
  const L = await once("home", "/api/home");
  $app.innerHTML = head("Price estimate", "Tell us about the property, then click Predict price.") + `
  <form id="f" class="card"><strong>1. What are you looking for?</strong><div class="filters" style="margin-top:12px">
    <label class="f">City<select id="city">${opt(o.cities, o.cities[0])}</select></label>
    <label class="f">Property type<select id="ptype">${opt(o.property_types, "flat")}</select></label>
    <label class="f">Area / sector<select id="sector"></select></label>
    <label class="f">Area (sq ft)<input id="area" type="number" min="100" max="200000" step="50" value="1500"></label>
    <label class="f">Your budget (₹ Lac, 100 = 1 Cr)<input id="budget" type="number" min="10" max="50000" step="10" value="200"></label>
    <label class="f" id="bhkw">Bedrooms (BHK)<select id="bhk">${opt([1, 2, 3, 4, 5, 6], 3, v => v)}</select></label></div>
    <details><summary>More options (optional)</summary><div class="filters" id="more" style="margin-top:12px"></div></details>
    <p><button type="submit">🔮 Predict price</button></p></form><div id="out">${empty("Choose your filters above, then click <b>Predict price</b>.")}</div>`;
  const $ = id => document.getElementById(id);
  const fill = () => {
    const secs = (o.sectors[$("city").value] || {})[$("ptype").value] || [];
    const prev = want && secs.includes(want) && !fill.done ? want : $("sector").value;
    $("sector").innerHTML = opt(secs, secs.includes(prev) ? prev : secs[0]); fill.done = true;
    const plot = $("ptype").value === "plot", flat = $("ptype").value === "flat";
    $("bhkw").hidden = plot;
    $("more").innerHTML = plot ? `<label class="f">Open sides<select id="open_sides">${opt([1, 2, 3, 4], 1, v => v)}</select></label>` : `
      ${flat ? `<label class="f">Floor<input id="floor" type="number" min="0" max="60" value="5"></label>` : ""}
      <label class="f">Total floors<input id="total_floors" type="number" min="1" max="60" value="${flat ? 10 : 3}"></label>
      <label class="f">Furnishing<select id="furnishing">${opt(o.furnishing, "Unfurnished", v => v)}</select></label>
      <label class="f">Age of property<select id="age">${opt(o.ages, "1-5 yrs", v => v)}</select></label>
      <label class="f">Facing<select id="facing">${opt(o.facings, "unknown")}</select></label>
      <label class="f">Bathrooms<input id="bathrooms" type="number" min="1" max="10" value="3"></label>
      <label class="f">Balconies<input id="balconies" type="number" min="0" max="5" value="1"></label>
      <label class="f check"><input id="servant_room" type="checkbox"> Servant room</label>`;
  };
  $("city").onchange = fill; $("ptype").onchange = fill; fill();
  $("f").onsubmit = async e => {
    e.preventDefault();
    const val = id => $(id) ? ($(id).type === "checkbox" ? $(id).checked : $(id).type === "number" || id === "open_sides" ? Number($(id).value) : $(id).value) : undefined;
    const plot = $("ptype").value === "plot";
    const body = {city: $("city").value, sector: $("sector").value, property_type: $("ptype").value, area_sqft: val("area"), budget_lac: val("budget")};
    if (!plot) Object.assign(body, {bhk: val("bhk")});
    for (const k of ["open_sides", "floor", "total_floors", "furnishing", "age", "facing", "bathrooms", "balconies", "servant_room"]) if ($(k)) body[k] = val(k);
    $("out").innerHTML = `<div class="spinner">Estimating…</div>`;
    try {
      const r = await api("/api/estimate", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
      $("out").innerHTML = renderEstimate(r, body);
    } catch (err) { $("out").innerHTML = `<div class="error">Please check your inputs: ${esc(err.message)}</div>`; }
  };
}
function renderEstimate(r, b) {
  const top = r.drivers[0];
  const near = r.nearby.length ? (() => {
    const c = r.nearby.reduce((a, x) => x.diff_pct < a.diff_pct ? x : a);
    return `${c.diff_pct < -3 ? `<div class="note">${title(c.sector)} is about ${Math.abs(c.diff_pct)}% cheaper for the same property.</div>` : ""}
    <table><tr><th>Area</th><th class="num">Estimated price</th><th class="num">Compared with your area</th><th class="num">Listings</th></tr>
    ${r.nearby.map(n => `<tr><td>${title(n.sector)}</td><td class="num">${lac(n.price_lac)}</td><td class="num ${n.diff_pct > 0 ? "up" : "down"}">${n.diff_pct > 0 ? "+" : ""}${Math.round(n.diff_pct)}%</td><td class="num">${n.listings}</td></tr>`).join("")}</table>
    <p class="sub">Nearby means a close sector number. It is not exact distance.</p>`;
  })() : empty("No nearby areas to compare for this location.", "Nearby areas are found by sector number, so named localities have none.");
  return `<h2>2. Your estimate</h2><div class="grid g2">
    <div class="card"><div class="meta-label">Most likely price range</div>
      <div class="big">${lac(r.core_low_lac ?? r.low_lac)} – ${lac(r.core_high_lac ?? r.high_lac).replace("₹ ", "")}</div>
      <p class="sub">${r.core_coverage ? `About ${Math.round(r.core_coverage * 100)}% of similar listings the model had not seen priced inside a range like this.` : ""}</p>
      <p>Wider range: <b>${lac(r.low_lac)} – ${lac(r.high_lac).replace("₹ ", "")}</b> <span class="sub">(about ${Math.round(r.coverage * 100)}% of similar listings)</span></p>
      <p class="sub">Centre of the estimate: about ${lac(r.price_lac)}. Real asking prices vary a lot, so use the range, not one number.</p>
      <div class="note">${esc(r.budget_message)}</div>${r.warnings.map(w => `<div class="note warn">${esc(w)}</div>`).join("")}</div>
    <div class="card"><b>What drives this estimate</b>${bars(r.drivers, d => d.label, d => d.effect_lac, d => `${d.effect_lac > 0 ? "+" : "−"}${money(Math.abs(d.effect_lac))}`, d => d.direction === "up" ? "pos" : "neg")}
      ${top ? `<div class="note">${esc(top.label)} is the biggest factor here: it ${top.direction === "up" ? "adds about" : "takes off about"} ${lac(Math.abs(top.effect_lac))} compared with a typical property.</div>` : ""}</div></div>
    <h2>3. Listings in ${title(b.sector)} <small>(${r.area_listing_count} in this area${r.area_listing_count > r.area_listings.length ? `, closest in size shown` : ""})</small></h2>
    <div class="grid g3">${r.area_listings.map(listingCard).join("") || empty("We have no listings of this type in this area.")}</div>
    <h2>4. Nearby landmarks <small>(metro, railway, airport and more)</small></h2>${places(r.landmarks, b.sector)}
    <h2>5. Nearby areas <small>(same property, same size)</small></h2>${near}
    <h2>6. Recommended for you <small>(same filters)</small></h2>
    ${r.nothing_in_budget ? `<div class="note warn">Nothing fits this budget right now. These are the closest matches, shown above your budget.</div>` : ""}
    <div class="grid g3">${r.recommendations.map(listingCard).join("") || empty("No listings found for these filters.")}</div>
    <p class="sub">🟢 Good deal = asking price at least 10% below the model's fair price. 🔴 Above market = more than 10% above it.</p>`;
}

/* ---------- Listings ---------- */
async function listings() {
  const o = await once("options", "/api/options");
  $app.innerHTML = head("Find listings", "Real listings that fit your budget, with good-deal labels, plus new launches.") + `
  <form id="f" class="card"><div class="filters">
    <label class="f">City<select id="city">${opt(o.cities, o.cities[0])}</select></label>
    <label class="f">Property type<select id="ptype">${opt(o.property_types, "flat")}</select></label>
    <label class="f">Area / sector<select id="sector"></select></label>
    <label class="f">Budget (₹ Lac, 100 = 1 Cr)<input id="budget" type="number" min="10" max="100000" step="10" value="200"></label>
    <label class="f">BHK<select id="bhk">${opt([1, 2, 3, 4, 5, 6], 3, v => v)}</select></label>
    <label class="f check"><input id="nearby" type="checkbox"> Nearby areas only</label>
    <button type="submit">Show listings</button></div></form><div id="out"></div>`;
  const $ = id => document.getElementById(id);
  const fill = () => { const s = (o.sectors[$("city").value] || {})[$("ptype").value] || []; $("sector").innerHTML = `<option value="">Any area</option>` + opt(s, null); };
  $("city").onchange = fill; $("ptype").onchange = fill; fill();
  const run = async e => {
    e && e.preventDefault();
    const p = new URLSearchParams({city: $("city").value, property_type: $("ptype").value, budget_lac: $("budget").value, bhk: $("bhk").value, nearby_only: $("nearby").checked});
    if ($("sector").value) p.set("sector", $("sector").value);
    $("out").innerHTML = `<div class="spinner">Searching…</div>`;
    try {
      const r = await api("/api/listings?" + p);
      $("out").innerHTML = `<div class="tabs"><button type="button" class="on" data-t="l">Listings (${r.listings.length})</button><button type="button" data-t="n">New launches (${r.launches.length})</button></div>
        <div id="tl">${r.nothing_in_budget ? `<div class="note warn">Nothing fits this budget right now. These are the closest matches, shown above your budget.</div>` : ""}
        <div class="grid g3">${r.listings.map(listingCard).join("") || empty("No listings found for these filters.")}</div></div>
        <div id="tn" hidden>${r.launches.length ? `<table><tr><th>Project</th><th>Area</th><th>BHK</th><th class="num">Price range</th><th>Fit</th><th>Nearest places</th><th></th></tr>
        ${r.launches.map(l => `<tr><td>${esc(l.project)}</td><td>${title(l.sector || "")}</td><td>${l.bhk}</td><td class="num">${lac(l.min_lac)} – ${lac(l.max_lac).replace("₹ ", "")}</td><td>${esc(l.fit)}</td><td>${near(l.distances)}</td><td>${l.link ? `<a href="${esc(l.link)}" target="_blank" rel="noopener">open</a>` : ""}</td></tr>`).join("")}</table>` : empty("No new launches match this budget and BHK.")}</div>`;
      $("out").querySelectorAll(".tabs button").forEach(b => b.onclick = () => {
        $("out").querySelectorAll(".tabs button").forEach(x => x.classList.toggle("on", x === b));
        $("tl").hidden = b.dataset.t !== "l"; $("tn").hidden = b.dataset.t !== "n";
      });
    } catch (err) { $("out").innerHTML = `<div class="error">${esc(err.message)}</div>`; }
  };
  $("f").onsubmit = run; run();
}

/* ---------- Market ---------- */
async function market() {
  $app.innerHTML = head("Market insights", "Which areas cost the most, what each extra bedroom adds, and where the value is.") + `
  <label class="f" style="max-width:220px">Property type<select id="t"><option value="All">All</option><option value="flat">Flat</option><option value="house">House</option><option value="plot">Plot</option></select></label><div id="out"></div>`;
  const load = async () => {
    const m = await api("/api/market?property_type=" + document.getElementById("t").value);
    const row = (r, i) => `<tr><td>${title(r.sector)}</td><td class="num">₹ ${num(r.per_sqft)}</td><td class="num">${lac(r.price_lac)}</td><td class="num">${r.listings}</td></tr>`;
    document.getElementById("out").innerHTML = `
    <div class="grid g4" style="margin-top:16px">${[["Listings", num(m.summary.listings)], ["Typical price", lac(m.summary.median_price_lac)], ["Typical price per sq ft", "₹ " + num(m.summary.median_per_sqft)], ["Typical size", num(m.summary.median_area_sqft) + " sq ft"]]
      .map(([l, v]) => `<div class="card stat-card"><div class="l">${l}</div><div class="v">${v}</div></div>`).join("")}</div>
    ${m.takeaways.map(t => `<div class="note">${esc(t)}</div>`).join("")}
    <h2>Most expensive areas (price per sq ft)</h2><div class="card">${bars(m.expensive, r => cap(r.sector), r => r.per_sqft, r => "₹ " + num(r.per_sqft))}</div>
    <div class="grid g2"><div><h2>Best value areas</h2><table><tr><th>Area</th><th class="num">Per sq ft</th><th class="num">Typical price</th><th class="num">Listings</th></tr>${m.value.map(row).join("")}</table></div>
    <div><h2>Price by bedrooms</h2><div class="card">${bars(m.bhk, r => r.bhk + " BHK", r => r.price_lac, r => lac(r.price_lac))}</div></div></div>
    ${m.age.length ? `<h2>Price per sq ft by age</h2><div class="card">${bars(m.age, r => r.age, r => r.per_sqft, r => "₹ " + num(r.per_sqft))}</div>` : ""}`;
  };
  document.getElementById("t").onchange = () => load().catch(fail); await load();
}

/* ---------- Model ---------- */
async function modelPage() {
  const m = await once("model", "/api/model");
  const pct = v => v == null ? "–" : `~${Math.round(v * 100)}%`;
  $app.innerHTML = head("How accurate is this?", "What the estimate is based on, how far off it can be, and where to be careful.") + `
  <div class="grid g4">${[["Typical error", pct(m.typical_error_pct), "of the asking price, on listings the model never saw"], ["Simple area-average guess", pct(m.baseline_error_pct), "same measure, using only the area's average price per sq ft"],
    ["Average error", "± " + lac(m.mae_lac), `the simple guess averages ± ${lac(m.baseline_mae_lac)}`], ["Range reliability", Math.round(m.coverage * 100) + "%", `aimed for ${Math.round(m.coverage_target * 100)}%; measured on unseen listings`]]
    .map(([l, v, t]) => `<div class="card stat-card"><div class="l">${l}</div><div class="v">${v}</div><div class="d">${t}</div></div>`).join("")}</div>
  <h2>What matters most for the price</h2><div class="card">${bars(m.importance, r => r.label, r => r.importance, r => "")}</div>
  <h2>Where is it more or less accurate?</h2>${m.segments.length ? `<table><tr><th>Type</th><th>Price band</th><th class="num">Typical error</th><th class="num">Typical error (%)</th><th class="num">Listings</th></tr>
    ${m.segments.map(s => `<tr><td>${title(s.type)}</td><td>${esc(s.band)}</td><td class="num">${lac(s.mae_lac)}</td><td class="num">${Math.round(s.mape * 100)}%</td><td class="num">${s.n}</td></tr>`).join("")}</table>` : empty("Detailed accuracy isn't available yet.")}
  <h2>About the data</h2><div class="card"><ul><li><b>${num(m.data.listings)}</b> cleaned listings</li><li><b>${num(m.data.train)}</b> used to train, <b>${num(m.data.calibration)}</b> to calibrate the range, <b>${num(m.data.test)}</b> kept aside to test</li>
    ${m.data.missing.length ? `<li>Most-often-missing details: ${m.data.missing.map(x => `${esc(x.column.replace(/_/g, " "))} (${Math.round(x.pct)}%)`).join(", ")}</li>` : ""}</ul></div>
  <h2>Things to keep in mind</h2><div class="card"><ul>${m.limitations.map(l => `<li>${esc(l)}</li>`).join("")}</ul></div>`;
}

/* ---------- Router ---------- */
const routes = {"": home, estimate, listings, market, model: modelPage};
async function route() {
  const key = location.hash.replace(/^#\/?/, "");
  document.querySelectorAll("#nav a").forEach(a => a.classList.toggle("active", a.getAttribute("href") === `#/${key}`));
  $app.innerHTML = `<div class="spinner">Loading…</div>`;
  window.scrollTo(0, 0);
  try { await (routes[key] || home)(); } catch (e) { fail(e); }
}
window.addEventListener("hashchange", route);
route();

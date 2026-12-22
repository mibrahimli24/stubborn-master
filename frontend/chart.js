// Tonal balance chart: a genre's measured range, with the song before and after mastering.
const BANDS = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000];
const NAMES = ["31", "63", "125", "250", "500", "1k", "2k", "4k", "8k", "16k"];
const W = 760, H = 390, L = 44, R = 12, T = 14, B = 62;
const NS = "http://www.w3.org/2000/svg";
const { gsap } = window;
export const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const signed = new Intl.NumberFormat("en", { maximumFractionDigits: 1, minimumFractionDigits: 1, signDisplay: "exceptZero" });

function el(name, attributes, parent) {
  const node = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  parent?.append(node);
  return node;
}
export const db = value => value == null ? "–" : signed.format(value).replace("-", "−");

export class ToneChart {
  constructor(root, legend, table) {
    Object.assign(this, { root, legend, table, names: {}, shown: {}, data: {} });
    this.svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: 0, "aria-label": "Tonal balance chart" });
    root.append(this.svg);
    this.min = -42; this.max = 24;
    for (let level = this.min; level <= this.max; level += 12) {
      el("line", { x1: L, x2: W - R, y1: this.y(level), y2: this.y(level), class: level ? "grid" : "zero" }, this.svg);
      el("text", { x: L - 8, y: this.y(level) + 4, "text-anchor": "end" }, this.svg).textContent = db(level).replace(".0", "");
    }
    NAMES.forEach((name, i) => { el("text", { x: this.x(i), y: H - 38, "text-anchor": "middle" }, this.svg).textContent = name; });
    el("text", { x: W - R, y: H - 8, "text-anchor": "end" }, this.svg).textContent = "Frequency, Hz";
    el("text", { x: L, y: H - 8 }, this.svg).textContent = "Level, dB relative to the song’s average";
    this.paths = { range: el("path", { class: "range-area" }, this.svg), median: el("path", { class: "median" }, this.svg),
      before: el("path", { class: "line before" }, this.svg), after: el("path", { class: "line after" }, this.svg) };
    this.scan = el("rect", { class: "scan", x: L, y: T, width: 3, height: H - T - B }, this.svg);
    this.cursor = el("line", { class: "cursor", y1: T, y2: H - B }, this.svg);
    this.tip = Object.assign(document.createElement("div"), { className: "tip" });
    root.append(this.tip);
    this.svg.addEventListener("pointermove", e => {
      const box = this.svg.getBoundingClientRect();
      this.point(Math.round(((e.clientX - box.left) / box.width * W - L - 14) / ((W - L - R - 28) / 9)));
    });
    this.svg.addEventListener("pointerleave", () => this.point(null));
    this.svg.addEventListener("blur", () => this.point(null));
    this.svg.addEventListener("keydown", e => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (step) { e.preventDefault(); this.point((this.at ?? (step > 0 ? -1 : 10)) + step); }
    });
  }
  x(i) { return L + 14 + i * (W - L - R - 28) / 9; }
  y(level) { return T + (this.max - Math.max(this.min, Math.min(this.max, level))) / (this.max - this.min) * (H - T - B); }
  trace(values) { return values.map((v, i) => v == null ? "" : `${i && values[i - 1] != null ? "L" : "M"}${this.x(i).toFixed(1)} ${this.y(v).toFixed(1)}`).join(""); }

  draw(key) {
    const v = this.shown[key];
    if (key === "genre") {
      const up = v.slice(20), down = v.slice(10, 20);
      this.paths.range.setAttribute("d", this.trace(up) + down.map((p, i) => [i, p]).reverse().map(([i, p]) => `L${this.x(i).toFixed(1)} ${this.y(p).toFixed(1)}`).join("") + "Z");
      this.paths.median.setAttribute("d", this.trace(v.slice(0, 10)));
    } else this.paths[key].setAttribute("d", v ? this.trace(v) : "");
  }
  // Morph a series to new values; a new "after" line starts from "before" so the change is what moves.
  move(key, values, duration, from) {
    this.shown[key + "Tween"]?.kill();
    const start = this.shown[key] ?? from;
    if (!values || !start || reduced.matches || values.some((v, i) => (v == null) !== (start[i] == null))) {
      this.shown[key] = values; this.draw(key); return;
    }
    const now = this.shown[key] = [...start], state = { t: 0 };
    this.shown[key + "Tween"] = gsap.to(state, { t: 1, duration, ease: "power3.inOut", onUpdate: () => {
      values.forEach((v, i) => { now[i] = v == null ? null : start[i] + (v - start[i]) * state.t; });
      this.draw(key);
    } });
  }
  setGenre(name, profile) {
    this.names.genre = name; this.data.genre = profile?.tonal ?? null;
    const pick = k => profile.tonal.map(band => band?.[k] ?? 0);
    this.paths.range.style.display = this.paths.median.style.display = profile ? "" : "none";
    if (profile) this.move("genre", [...pick("median"), ...pick("p25"), ...pick("p75")], 0.55);
    this.describe();
  }
  setSong(before, after) {
    this.data.before = before; this.data.after = after;
    this.move("before", before, 0.7, before && Array(10).fill(0));
    this.move("after", after, 1.1, before);
    this.describe();
  }
  busy(on) {
    this.scanTween?.kill();
    gsap.set(this.scan, { opacity: on ? 0.55 : 0, x: 0 });
    if (on && !reduced.matches) this.scanTween = gsap.to(this.scan, { x: W - L - R - 3, duration: 1.8, ease: "sine.inOut", repeat: -1, yoyo: true });
  }
  rows(i) {
    const g = this.data.genre?.[i], rows = [];
    if (this.data.after) rows.push(["after", "Master", db(this.data.after[i])]);
    if (this.data.before) rows.push(["before", "Your song", db(this.data.before[i])]);
    if (g) rows.push(["range", this.names.genre, `${db(g.p25)} to ${db(g.p75)}`]);
    return rows;
  }
  point(i) {
    this.at = i == null ? null : Math.max(0, Math.min(9, i));
    const rows = this.at == null ? [] : this.rows(this.at);
    this.cursor.style.opacity = rows.length ? 0.5 : 0;
    this.tip.style.visibility = rows.length ? "visible" : "hidden";
    if (!rows.length) return;
    const x = this.x(this.at);
    this.cursor.setAttribute("x1", x); this.cursor.setAttribute("x2", x);
    this.tip.replaceChildren(...[`${BANDS[this.at].toLocaleString("en")} Hz`].map(t => Object.assign(document.createElement("div"), { textContent: t })),
      ...rows.map(([kind, name, value]) => {
        const row = document.createElement("div"), key = document.createElement("span"), strong = document.createElement("b");
        key.className = `key ${kind}`; strong.textContent = `${value} dB`; row.append(key, strong, name); return row;
      }));
    const scale = this.svg.clientWidth / W, left = x * scale + 12;
    this.tip.style.transform = `translate(${left + this.tip.offsetWidth > this.svg.clientWidth ? x * scale - 12 - this.tip.offsetWidth : left}px, 8px)`;
  }
  describe() {
    const items = this.rows(0);
    this.legend.replaceChildren(...items.reverse().map(([kind, name]) => {
      const li = document.createElement("li"), key = document.createElement("span");
      key.className = `key ${kind}`; li.append(key, kind === "range" ? `${name}, middle half of songs` : name); return li;
    }));
    const row = (tag, cells) => { const tr = document.createElement("tr"); cells.forEach(c => tr.append(Object.assign(document.createElement(tag), { textContent: c }))); return tr; };
    const head = document.createElement("thead"), body = document.createElement("tbody");
    head.append(row("th", ["Frequency", ...items.map(r => `${r[1]} (dB)`)]));
    BANDS.forEach((hz, i) => body.append(row("td", [`${hz.toLocaleString("en")} Hz`, ...this.rows(i).reverse().map(r => r[2])])));
    this.table.replaceChildren(head, body);
    this.svg.setAttribute("aria-label", `Tonal balance across ten frequency bands: ${items.map(r => r[1]).join(", ") || "no data yet"}. Use the arrow keys to read each band, or open the table below.`);
  }
}

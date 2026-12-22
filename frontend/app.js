import { ToneChart, db, reduced } from "/chart.js";
const { gsap } = window;
const $ = id => document.getElementById(id);
const chart = new ToneChart($("plot"), $("legend"), $("chart-table"));
const state = { genres: [], song: null, busy: false };
const one = new Intl.NumberFormat("en", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const percent = new Intl.NumberFormat("en", { style: "percent" });
const number = v => v == null ? "–" : one.format(v).replace("-", "−");
const make = (tag, props = {}, ...children) => { const n = Object.assign(document.createElement(tag), props); n.append(...children); return n; };
const nameOf = id => state.genres.find(g => g.id === id)?.name ?? "your reference";

async function api(path, options) {
  let response;
  try { response = await fetch(path, options); }
  catch { throw { message: "The server did not answer. Check that it is running, then try again." }; }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw body.detail?.message ? body.detail : { message: "The server could not do that. Check the file and try again." };
  return body;
}
const post = (path, json) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(json) });
function say(text, error = false) { $("status").textContent = text; $("status").classList.toggle("error", error); }

function setBusy(on, text) {
  state.busy = on; chart.busy(on);
  $("master").disabled = on; $("song").disabled = on;
  document.querySelectorAll("#genres input, input[name=loudness]").forEach(i => { i.disabled = on; });
  if (text != null) say(text);
}

// --- genres ----------------------------------------------------------------
function renderGenres(top = []) {
  const confidence = new Map(top.map(t => [t.genre, t.confidence]));
  const order = [...state.genres].sort((a, b) => (confidence.get(b.id) ?? -1) - (confidence.get(a.id) ?? -1));
  $("genres").replaceChildren(...order.map(g => {
    const input = make("input", { type: "radio", name: "genre", value: g.id, disabled: !g.profile });
    const text = make("span", {}, g.name);
    if (confidence.has(g.id)) text.append(make("small", {}, percent.format(confidence.get(g.id))));
    return make("label", { className: confidence.has(g.id) ? "likely" : "" }, input, text);
  }));
}
function pickGenre(id) {
  const genre = state.genres.find(g => g.id === id);
  const input = document.querySelector(`#genres input[value="${id}"]`);
  if (!genre || !input) return;
  input.checked = true;
  chart.setGenre(genre.name, genre.profile);
  $("genre-lufs").textContent = genre.profile ? `${number(genre.profile.loudness.median)} LUFS` : "";
}
const pickedGenre = () => document.querySelector("#genres input:checked")?.value;
$("genres").addEventListener("change", e => {
  pickGenre(e.target.value);
  if (state.song) { chart.setSong(state.song.before.tonal, null); $("master").textContent = "Master song"; }
});

// --- upload ----------------------------------------------------------------
async function upload(file) {
  if (!file || state.busy) return;
  stop(); $("result").hidden = true; $("finish").hidden = true; state.song = null; chart.setSong(null, null);
  $("drop-title").textContent = file.name;
  setBusy(true, "Listening and measuring…");
  try {
    const form = new FormData(); form.append("file", file);
    const song = state.song = await api("/api/analyze", { method: "POST", body: form });
    renderGenres(song.suggestions);
    $("genre-legend").textContent = "Choose the genre"; $("genre-help").hidden = false;
    chart.setSong(song.before.tonal, null);
    const closest = song.suggestions[0].genre;
    chart.setGenre(nameOf(closest), state.genres.find(g => g.id === closest)?.profile);
    $("genre-lufs").textContent = "";
    say(`The closest matches are ${new Intl.ListFormat("en").format(song.suggestions.map(s => nameOf(s.genre)))}. Choose one of them or any other genre.`);
    $("drop-hint").textContent = "Choose or drop another song to replace it.";
    $("finish").hidden = false;
  } catch (error) { say(error.message, true); $("drop-title").textContent = "Choose a song"; }
  finally { setBusy(false); $("song").value = ""; }
}
$("song").addEventListener("change", e => upload(e.target.files[0]));
const drop = $("drop");
["dragover", "dragleave", "drop"].forEach(type => drop.addEventListener(type, e => { e.preventDefault(); drop.classList.toggle("over", type === "dragover"); }));
drop.addEventListener("drop", e => upload(e.dataTransfer.files[0]));

// --- mastering -------------------------------------------------------------
async function runMaster(confirmed = false) {
  const genre = pickedGenre();
  if (!genre) { say("Choose a genre first.", true); document.querySelector("#genres input:not(:disabled)")?.focus(); return; }
  setBusy(true, `Fitting your song to ${nameOf(genre)}. A long song can take a minute…`);
  try {
    const loudness = document.querySelector("input[name=loudness]:checked").value;
    const result = await post("/api/master", { track_id: state.song.track_id, genre, loudness, confirm_mastered: confirmed });
    say(""); showResult(result);
  } catch (error) {
    if (error.code === "already_mastered") {
      say(""); $("confirm-text").textContent = error.message; $("confirm").returnValue = "cancel"; $("confirm").showModal();
    } else say(error.message, true);
  } finally { setBusy(false); }
}
$("master").addEventListener("click", () => runMaster());
$("confirm").addEventListener("close", () => { if ($("confirm").returnValue === "ok") runMaster(true); });

function showResult(r) {
  const { before, after, profile } = r, target = r.selected_genre ? nameOf(r.selected_genre) : "Reference";
  state.result = r;
  if (!r.selected_genre) chart.setGenre("Reference", profile);
  chart.setSong(before.tonal, after.tonal);
  $("result-title").textContent = `${r.filename} is mastered`;
  const change = r.tonal_distance.before - r.tonal_distance.after;
  $("result-summary").textContent = (r.target_met
    ? `It now plays at ${number(after.loudness)} LUFS, on target.`
    : `It reached ${number(after.loudness)} LUFS and stopped short of the ${number(r.target_loudness)} LUFS target, because going further would squash its peaks.`)
    + (change > 0.1 ? ` Its tone is ${number(change)} dB closer to ${r.selected_genre ? target : "your reference"} on average.` : " Its tone needed little change.");
  const range = s => !s ? "–" : r.selected_genre ? `${number(s.p25)} to ${number(s.p75)}` : number(s.median);
  const rows = [["Loudness (LUFS)", before.loudness, after.loudness, range(profile.loudness)],
    ["Highest true peak (dBTP)", before.true_peak, after.true_peak, `${number(r.ceiling)} or lower`],
    ["Peak above loudness (LU)", before.peak_to_loudness, after.peak_to_loudness, range(profile.peak_to_loudness)],
    ["Stereo width (dB)", before.width, after.width, range(profile.width)]];
  $("measures").replaceChildren(make("thead", {}, make("tr", {}, ...["Measurement", "Original", "Master", target].map(t => make("th", { scope: "col" }, t)))),
    make("tbody", {}, ...rows.map(([label, a, b, c]) => make("tr", {}, make("td", {}, label), make("td", {}, number(a)), make("td", {}, number(b)), make("td", {}, c)))));
  $("downloads").replaceChildren(...[["wav24", "WAV, 24-bit"], ["wav16", "WAV, 16-bit"], ["flac", "FLAC"], ["mid-side", "Mid-side WAV"]]
    .filter(([id]) => id !== "mid-side" || after.width != null)
    .map(([id, label]) => make("a", { href: `${r.master_url}?format=${id}`, download: "" }, label)));
  document.querySelectorAll(".stars button").forEach(b => b.setAttribute("aria-pressed", "false"));
  $("rating-status").textContent = "";
  const fresh = `?t=${Date.now()}`;
  players.original.src = r.original_url; players.master.src = r.master_url + fresh;
  document.querySelector("input[name=version][value=master]").checked = true;
  setLevels(); $("result").hidden = false; $("result").focus({ preventScroll: true });
  if (!reduced.matches) gsap.from("#result > *", { y: 18, autoAlpha: 0, duration: 0.45, stagger: 0.06, delay: 0.8, ease: "power2.out", clearProps: "all" });
  loadHistory();
}

// --- player ----------------------------------------------------------------
const players = { original: $("audio-original"), master: $("audio-master") };
const version = () => document.querySelector("input[name=version]:checked").value;
const current = () => players[version()];
function setLevels() {
  const r = state.result; if (!r) return;
  const quiet = Math.min(r.before.loudness, r.after.loudness), gain = l => $("match").checked ? 10 ** ((quiet - l) / 20) : 1;
  players.original.volume = gain(r.before.loudness); players.master.volume = gain(r.after.loudness);
}
function icon(playing) { $("play-icon").setAttribute("d", playing ? "M6 4h4v16H6zM14 4h4v16h-4z" : "M7 4l13 8-13 8z"); $("play").setAttribute("aria-label", playing ? "Pause" : "Play"); }
function stop() { Object.values(players).forEach(p => p.pause()); icon(false); }
$("match").addEventListener("change", setLevels);
$("play").addEventListener("click", async () => {
  if (!current().paused) return stop();
  try { await current().play(); icon(true); } catch { say("Your browser could not play this file. Download it instead.", true); }
});
document.querySelectorAll("input[name=version]").forEach(input => input.addEventListener("change", () => {
  const next = current(), previous = players[version() === "master" ? "original" : "master"], playing = !previous.paused;
  next.currentTime = previous.currentTime; previous.pause(); if (playing) next.play();
}));
Object.values(players).forEach(p => {
  p.addEventListener("ended", stop);
  p.addEventListener("timeupdate", () => {
    if (p !== current() || !p.duration) return;
    $("seek").value = p.currentTime / p.duration;
    const s = Math.floor(p.currentTime); $("clock").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  });
});
$("seek").addEventListener("input", e => { if (current().duration) current().currentTime = e.target.value * current().duration; });

// --- rating, batch, reference, history --------------------------------------
document.querySelector(".stars").append(...[1, 2, 3, 4, 5].map(n => {
  const button = make("button", { type: "button" }, String(n));
  button.setAttribute("aria-label", `${n} out of 5`); button.setAttribute("aria-pressed", "false");
  button.addEventListener("click", async () => {
    try {
      await post("/api/feedback", { track_id: state.result.track_id, rating: n });
      document.querySelectorAll(".stars button").forEach(b => b.setAttribute("aria-pressed", String(b === button)));
      $("rating-status").textContent = "Rating saved.";
    } catch (error) { $("rating-status").textContent = error.message; }
  });
  return button;
}));

function toolForm(id, path, working, done) {
  const form = $(id), button = form.querySelector("button"), outcome = form.querySelector(".outcome");
  form.addEventListener("submit", async e => {
    e.preventDefault(); button.disabled = true; outcome.textContent = working;
    try { done(await api(typeof path === "function" ? path(form) : path, { method: "POST", body: new FormData(form) }), outcome); }
    catch (error) { outcome.textContent = error.message; }
    finally { button.disabled = false; }
  });
}
toolForm("batch", form => `/api/master-batch?genre=${encodeURIComponent(form.elements.genre.value)}`, "Mastering your songs one at a time. This can take several minutes…", (body, outcome) => {
  const list = make("ul", {}, ...body.results.map(r => make("li", {}, make("b", {}, r.filename), r.status === "mastered"
    ? ` mastered as ${nameOf(r.selected_genre)}, ${number(r.loudness_reached)} LUFS` : ` not mastered. ${r.message}`)));
  outcome.replaceChildren(...(body.download_url ? [make("a", { href: body.download_url, download: "" }, "Download all masters")] : []), list);
  loadHistory();
});
toolForm("reference", "/api/match-reference", "Measuring the reference and matching your song…", (result, outcome) => {
  outcome.textContent = "Done. The result is above.";
  state.song = null; $("finish").hidden = true; stop(); showResult(result);
  $("result").scrollIntoView();
});

async function loadHistory() {
  const { history } = await api("/api/history").catch(() => ({ history: [] }));
  if (!history.length) return $("history-list").replaceChildren(make("p", {}, "Songs you master will be listed here."));
  const when = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
  $("history-list").replaceChildren(make("table", {}, make("thead", {}, make("tr", {}, ...["Song", "Target", "Before (LUFS)", "After (LUFS)", "When"].map(t => make("th", { scope: "col" }, t)))),
    make("tbody", {}, ...history.map(h => make("tr", {}, ...[h.filename, h.selected_genre ? nameOf(h.selected_genre) : "Reference", number(h.loudness_before), number(h.loudness_after), when.format(new Date(h.created_at))].map(t => make("td", {}, t)))))));
}

async function start() {
  chart.describe();
  try {
    const [{ genres }, health] = await Promise.all([api("/api/genres"), api("/health")]);
    state.genres = genres; renderGenres();
    $("batch-genre").append(...genres.filter(g => g.profile).map(g => make("option", { value: g.id }, g.name)));
    if (health.accuracy) $("genre-help").textContent = `The model only suggests. In tests on artists it had never heard, the right genre was one of its three suggestions ${percent.format(health.accuracy.top3_accuracy)} of the time.`;
    const first = genres.find(g => g.profile); if (first) pickGenre(first.id);
    if (!health.model_available) { say("No genre model is installed yet, so songs cannot be mastered. See the README to set one up.", true); $("song").disabled = true; }
  } catch (error) { say(error.message, true); }
  loadHistory();
}
start();

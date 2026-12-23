import { Player, clock } from "./player.js";

const token = document.querySelector("meta[name=lnab-token]").content;
const view = document.getElementById("view");
const $ = (id) => document.getElementById(id);

/* ---------- small helpers ---------- */
export function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else if (key in node && typeof value !== "string") node[key] = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  return fill(node, ...children);
}

/** replaceChildren that skips the empty results of `condition && element`. */
function fill(node, ...children) {
  node.replaceChildren(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

async function api(path, options = {}) {
  const init = { method: options.method || (options.body ? "POST" : "GET"), headers: { "X-Lnab-Token": token } };
  if (options.body) {
    init.body = JSON.stringify(options.body);
    init.headers["Content-Type"] = "application/json";
  }
  let response;
  try {
    response = await fetch("/api/" + path, init);
  } catch {
    throw new Error("Không kết nối được với lnab ui. Kiểm tra cửa sổ dòng lệnh đang chạy nó.");
  }
  if (options.blob && response.ok) return response.blob();
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Yêu cầu không hợp lệ (${response.status})`);
  return data;
}

let toastTimer;
function toast(message) {
  $("toast").textContent = message;
  $("toast").classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $("toast").classList.remove("show"), Math.max(3000, message.length * 60));
}

/** Runs one action from a button: blocks double clicks and always shows the failure. */
function act(label, run, props = {}) {
  return h("button", {
    type: "button", ...props, onclick: async (event) => {
      const button = event.currentTarget;
      button.disabled = true;
      try { await run(); } catch (error) { toast(error.message); } finally { button.disabled = Boolean(props.disabled); }
    },
  }, label);
}

function ask(title, body, confirmLabel) {
  const dialog = $("dialog");
  return new Promise((resolve) => {
    const form = h("form", { method: "dialog" }, h("h2", {}, title), ...[body].flat(),
      h("div", { class: "actions" }, h("button", { value: "no" }, "Huỷ"),
        h("button", { value: "yes", class: "primary" }, confirmLabel)));
    dialog.replaceChildren(form);
    dialog.returnValue = "no";
    dialog.onclose = () => resolve(dialog.returnValue === "yes");
    dialog.showModal();
  });
}

const minutes = (s) => s >= 5400 ? `${(s / 3600).toFixed(1).replace(".", ",")} giờ` : `${Math.max(1, Math.round(s / 60))} phút`;
const usd = (v) => "$" + v.toFixed(2).replace(".", ",");
const store = {
  get: (key, fallback) => { try { return JSON.parse(localStorage.getItem("lnab." + key)) ?? fallback; } catch { return fallback; } },
  set: (key, value) => localStorage.setItem("lnab." + key, JSON.stringify(value)),
};

/* ---------- state ---------- */
const state = {
  libraries: [], library: "main", bookId: null, book: null, chapter: null, number: null,
  english: store.get("english", true), follow: store.get("follow", true), onlyIssues: false,
  compare: "", other: null, selected: new Set(), activity: null, view: "read",
};
const libraryName = (id) => id === "main" ? "Thư viện chính" : id;
const base = (library = state.library, book = state.bookId) => `${encodeURIComponent(library)}/books/${encodeURIComponent(book)}`;
const chapterPath = () => `${base()}/chapters/${state.number}`;

const player = new Player({
  audio: $("audio"), root: $("player"), seek: $("seek"), play: $("play"), prev: $("prev"), next: $("next"),
  time: $("time"), line: $("line"), follow: () => state.follow,
});

/* ---------- picking a library and a book ---------- */
async function loadLibraries() {
  state.libraries = (await api("library")).libraries;
  const saved = store.get("place", {});
  if (state.libraries.some((l) => l.id === saved.library)) state.library = saved.library;
  $("pick-library").replaceChildren(...state.libraries.map((l) =>
    h("option", { value: l.id, selected: l.id === state.library }, libraryName(l.id))));
  fillBooks(saved.book);
}

function fillBooks(preferred) {
  const books = state.libraries.find((l) => l.id === state.library)?.books || [];
  const chosen = books.find((b) => b.id === preferred) || books.find((b) => b.audio || b.translated) || books[0];
  state.bookId = chosen?.id || null;
  $("pick-book").replaceChildren(...books.map((b) =>
    h("option", { value: b.id, selected: b.id === state.bookId },
      `${b.title}${b.volume ? ` · tập ${b.volume}` : ""}${b.translated ? ` (dịch ${b.translated}/${b.chapters})` : ""}`)));
}

async function openBook(number) {
  player.unload();
  state.book = state.chapter = state.other = null;
  state.compare = "";
  state.selected.clear();
  if (!state.bookId) return;
  state.book = await api(base());
  const saved = store.get("place", {});
  const chapters = state.book.chapters;
  state.number = number || (saved.book === state.bookId && saved.library === state.library && saved.number) ||
    chapters.find((c) => c.audio || c.readable || c.candidate)?.number || chapters[0]?.number || null;
  store.set("place", { library: state.library, book: state.bookId, number: state.number });
}

async function loadChapter() {
  if (!state.number) return;
  state.chapter = await api(chapterPath());
  if (state.compare) state.other = await api(`${base(state.compare)}/chapters/${state.number}`).catch(() => null);
  const audio = state.chapter.audio;
  if (audio) player.load(`/api/${chapterPath()}/audio?v=${audio.version}`, audio.cues, audio.duration_s);
  else player.unload();
}

const refreshBook = async () => { state.book = await api(base()); };

/* ---------- read ---------- */
function chapterState(c) {
  if (c.approved && c.audio_current) return `Đã có audio, ${minutes(c.duration_s)}`;
  if (c.approved) return "Đã duyệt, chưa có audio";
  if (c.readable) return "Chờ duyệt";
  if (c.candidate) return "Có bản dịch mới";
  return "Chưa dịch";
}

function renderRead() {
  if (!state.book) return view.replaceChildren(emptyLibrary());
  const list = h("aside", { class: "chapters", "aria-label": "Chương" }, state.book.chapters.map((c) =>
    h("button", {
      type: "button", "aria-current": c.number === state.number ? "true" : null, onclick: async () => {
        state.number = c.number;
        store.set("place", { library: state.library, book: state.bookId, number: c.number });
        await show(loadChapter);
        scrollTo(0, 0);
      },
    }, h("strong", {}, c.title), h("small", {}, chapterState(c)))));
  view.replaceChildren(h("div", { class: "reader" }, list, state.chapter ? renderChapter() : h("div", { class: "page" })));
  player.bind(view);
}

function emptyLibrary() {
  return h("div", { class: "empty" }, h("h1", {}, "Chưa có sách nào"),
    h("p", {}, "Thêm sách bằng lệnh lnab ingest rồi tải lại trang này."));
}

function differs(chapter) {
  return chapter.has_candidate && chapter.segments.some((s) => s.candidate && s.candidate !== s.vi.trim());
}

function renderChapter() {
  const c = state.chapter;
  const summary = state.book.chapters.find((x) => x.number === c.number);
  const hasText = c.segments.some((s) => s.vi);
  const edited = differs(c);
  const showing = hasText ? "vi" : "candidate";
  const actions = h("div", { class: "actions" });
  if (c.new_candidate) {
    actions.append(act(hasText ? "Thay bằng bản dịch mới" : "Đưa bản dịch vào để duyệt", adopt, { class: hasText ? "" : "primary" }));
  }
  if (hasText && !c.approved) actions.append(act("Duyệt chương này", approve, { class: "primary" }));
  const busy = makingAudio(c.number);
  if (busy) actions.append(h("button", { type: "button", disabled: true }, "Đang tạo audio…"));
  else if (c.approved && !summary.audio_current) {
    actions.append(act("Tạo audio", () => makeAudio([c.number]), { class: "primary" }));
  }
  if (c.audio) {
    for (const kind of ["m4b", "srt"]) {
      actions.append(h("a", { href: `/api/${base()}/download/ch${String(c.number).padStart(3, "0")}.${kind}` }, `Tải ${kind}`));
    }
  }
  const status = !hasText && !c.has_candidate ? ["state", "Chưa dịch. Sang mục Sản xuất để dịch chương này."]
    : !hasText ? ["state", "Bản dịch mới, chưa đưa vào bản đọc."]
      : c.approved ? ["good", "Đã duyệt."] : ["warn", "Chưa duyệt. Đọc xong thì duyệt để tạo audio."];

  const elsewhere = state.libraries.filter((l) => l.id !== state.library && l.books.some((b) => b.id === state.bookId && b.translated));
  const compare = [];
  const machine = c.new_candidate ? "Bản dịch mới" : "Bản dịch trước khi sửa";
  if (hasText && edited) compare.push(h("option", { value: "candidate", selected: state.compare === "candidate" }, machine));
  compare.push(...elsewhere.map((l) => h("option", { value: l.id, selected: state.compare === l.id }, libraryName(l.id))));
  const flagged = c.audio ? c.audio.cues.filter((q) => q.flags.length) : [];

  const tools = h("div", { class: "tools" },
    toggle("Hiện tiếng Anh", state.english, (on) => { state.english = on; store.set("english", on); renderRead(); }),
    c.audio && toggle("Cuộn theo giọng đọc", state.follow, (on) => { state.follow = on; store.set("follow", on); }),
    c.segments.some((s) => s.issues.length) && toggle("Chỉ hiện đoạn bị gắn cờ", state.onlyIssues, (on) => { state.onlyIssues = on; renderRead(); }),
    compare.length > 0 && h("label", {}, "So với", h("select", {
      onchange: (event) => show(async () => {
        state.compare = event.target.value;
        state.other = state.compare && state.compare !== "candidate"
          ? await api(`${base(state.compare)}/chapters/${state.number}`) : null;
      }),
    }, h("option", { value: "" }, "không so"), compare)),
    flagged.length > 0 && c.audio.current && act(`Câu cần nghe lại tiếp theo (${flagged.length})`, async () => player.nextFlag(), { class: "plain" }));

  const page = h("div", { class: "page" },
    h("div", { class: "page-head" }, h("div", {}, h("h1", {}, c.title), h("p", { class: status[0] }, status[1])), actions),
    tools);
  if (c.audio && !c.audio.current) {
    page.append(h("p", { class: "notice" }, `Audio bên dưới là của bản chữ trước, nên không tô sáng trong bài. ${busy ? "Bản mới đang được tạo." : c.approved ? "Tạo lại audio để khớp." : "Duyệt rồi tạo lại audio để khớp."}`));
  } else if (c.audio && c.audio.stale && !busy) {
    page.append(h("p", { class: "notice" }, "Cài đặt đã đổi sau lần xuất này. Bấm ", act("Xuất lại", () => makeAudio([c.number])), " để áp dụng."));
  }

  const texts = { candidate: machine };
  const other = state.compare === "candidate" ? c : state.other;
  const otherText = (s) => state.compare === "candidate" ? s.candidate
    : (() => { const o = other?.segments.find((x) => x.id === s.id); return o ? o.vi || o.candidate : ""; })();
  const columns = 1 + (state.english ? 1 : 0) + (state.compare && other ? 1 : 0);
  if (state.compare && other) {
    page.append(h("div", { class: "column-names", style: `--columns:${columns}` },
      state.english && h("span", {}, "Tiếng Anh"), h("span", {}, `${libraryName(state.library)} (đang xem)`),
      h("span", {}, texts[state.compare] || libraryName(state.compare))));
  }
  const cues = new Map();
  if (c.audio?.current) for (const cue of c.audio.cues) cues.set(cue.segment, [...(cues.get(cue.segment) || []), cue]);
  for (const s of c.segments) {
    if (state.onlyIssues && !s.issues.length && !(cues.get(s.id) || []).some((q) => q.flags.length)) continue;
    page.append(segmentRow(s, cues.get(s.id) || [], { showing, columns, other: state.compare && other ? otherText(s) : null }));
  }
  return page;
}

function toggle(label, on, change) {
  return h("label", {}, h("input", { type: "checkbox", checked: on, onchange: (e) => change(e.target.checked) }), label);
}

const ISSUES = { address: "Xưng hô có thể sai", thought_self: "Xưng hô trong suy nghĩ có thể sai", italics_or_quotes: "In nghiêng hoặc ngoặc kép lệch bản gốc" };
const HEARD = { masked_cer: "máy nghe ra khác chữ", truncated_or_silent: "có thể bị cụt hoặc im lặng", silent: "im lặng", duration_high_outlier: "đọc chậm bất thường", duration_low_outlier: "đọc nhanh bất thường" };

function segmentRow(s, cues, { showing, columns, other }) {
  const row = h("article", { class: `segment ${s.kind}`, id: s.id, style: `--columns:${columns}` });
  const body = h("div", { class: "vi" }, richText(s[showing], cues));
  const cell = h("div", {},
    s.speech.length > 0 && h("div", { class: "who" }, s.speech.map((p) => p.to ? `${p.from} nói với ${p.to}` : p.from).filter(Boolean).join("; ")),
    body,
    s.issues.map((i) => h("div", { class: "issue" }, ISSUES[i.kind] || i.kind)),
    cues.filter((q) => q.flags.length).map((q) => h("div", { class: "issue" },
      `Audio: ${q.flags.map((f) => HEARD[f] || f).join(", ")}. Máy nghe thành: “${q.heard.trim()}”`)));
  if (state.english) row.append(h("div", { class: "en", lang: "en" }, richText(s.en, [])));
  row.append(cell);
  if (other !== null) row.append(h("div", { class: "other" }, richText(other, [])));
  if (showing === "vi" && s.vi) {
    row.append(h("button", { type: "button", class: "edit", onclick: () => openEditor(row, cell, s) }, "Sửa"));
  }
  return row;
}

/** Markdown emphasis -> elements. With cues, every word also carries its time. */
function richText(text, cues) {
  const words = [];
  let strong = false, em = false;
  for (const part of (text || "").split(/(\*\*|\*|\s+)/)) {
    if (!part) continue;
    if (part === "**") strong = !strong;
    else if (part === "*") em = !em;
    else words.push({ text: part, space: /^\s+$/.test(part), strong, em });
  }
  const dress = (item, node) => {
    let result = node;
    if (item.em) result = h("em", {}, result);
    if (item.strong) result = h("strong", {}, result);
    return result;
  };
  if (!cues.length) return words.map((w) => w.space || !(w.em || w.strong) ? w.text : dress(w, w.text));

  // One displayed word can span several emphasis pieces ("*Bur*st"); match on whitespace-separated words.
  const groups = [];
  for (const w of words) {
    if (w.space) groups.push({ space: w.text });
    else if (groups.length && !groups.at(-1).space) groups.at(-1).pieces.push(w);
    else groups.push({ pieces: [w] });
  }
  const timed = cues.flatMap((cue) => cue.words.map((w, i) => ({ cue, word: w, index: i })));
  const spoken = groups.filter((g) => !g.space);
  const result = [];
  let holder = null, at = 0;
  const holderFor = (cue) => {
    if (holder?.dataset.cue !== cue.id) {
      holder = h("span", { class: "cue" + (cue.flags.length ? " flag" : ""), "data-cue": cue.id });
      result.push(holder);
    }
    return holder;
  };
  if (spoken.length !== timed.length) {
    // Text was normalised differently for speech: keep sentence timing, drop emphasis.
    for (const cue of cues) {
      cue.words.forEach((w, i) => holderFor(cue).append(h("span", { class: "word", "data-word": String(i) }, w[0]), " "));
    }
    return result;
  }
  for (const g of groups) {
    if (g.space) (holder || { append: (x) => result.push(x) }).append(g.space);
    else {
      const t = timed[at++];
      holderFor(t.cue).append(h("span", { class: "word", "data-word": String(t.index) }, g.pieces.map((p) => dress(p, p.text))));
    }
  }
  return result;
}

function openEditor(row, cell, s) {
  const saved = [...cell.childNodes];
  const area = h("textarea", { "aria-label": "Sửa bản dịch" });
  area.value = s.vi;
  const close = () => { cell.replaceChildren(...saved); row.querySelector(".edit").hidden = false; };
  const save = async () => {
    if (area.value.trim() === s.vi.trim()) return close();
    await api(`${chapterPath()}/edit`, { body: { changes: { [s.id]: area.value }, revision: state.chapter.revision } });
    toast("Đã lưu. Chương cần được duyệt lại; chỉ câu vừa sửa phải đọc lại.");
    await show(async () => { await refreshBook(); await loadChapter(); });
  };
  area.addEventListener("keydown", (e) => {
    if (e.key === "Escape") close();
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) save().catch((error) => toast(error.message));
  });
  row.querySelector(".edit").hidden = true;
  cell.replaceChildren(h("div", { class: "editor" }, area,
    h("div", { class: "actions" }, act("Lưu", save, { class: "primary" }), h("button", { type: "button", onclick: close }, "Huỷ"),
      h("span", { class: "state" }, "Dấu *…* là in nghiêng"))));
  area.focus();
}

async function adopt() {
  const c = state.chapter;
  if (c.segments.some((s) => s.vi) && !await ask("Thay bản đang đọc bằng bản dịch mới?",
    h("p", {}, "Bản cũ vẫn được giữ trong lịch sử. Chương sẽ cần duyệt lại, và audio phải tạo lại."), "Thay bản dịch")) return;
  await api(`${chapterPath()}/adopt`, { method: "POST" });
  state.compare = "";
  await show(async () => { await refreshBook(); await loadChapter(); });
  toast("Đã đưa bản dịch vào. Đọc rồi duyệt.");
}

async function approve() {
  const c = state.chapter;
  const issues = c.segments.filter((s) => s.issues.length).length;
  if (!await ask(`Duyệt ${c.title}?`, h("p", {},
    `${c.segments.length} đoạn${issues ? `, trong đó ${issues} đoạn còn bị gắn cờ` : ""}. Sau khi duyệt, chương này được phép tạo audio.`), "Duyệt")) return;
  const result = await api(`${chapterPath()}/approve`, { body: { revision: c.revision } });
  await show(async () => { await refreshBook(); await loadChapter(); });
  toast(result.stale_range ? `Đã duyệt. Chương ${result.stale_range} cần xem lại vì phụ thuộc chương này.` : "Đã duyệt.");
}

const makingAudio = (number) => (state.activity?.jobs || []).some((j) => ["RUNNING", "QUEUED"].includes(j.status) &&
  j.book === state.bookId && ["run", "tts", "export"].includes(j.action) && String(j.chapters).split(",").map(Number).includes(number));

async function makeAudio(chapters, options = {}) {
  await api(`${base()}/audio-jobs`, { body: { chapters, action: "run", ...options } });
  toast("Đã xếp hàng. Câu đã đọc rồi sẽ được dùng lại. Tiến độ ở mục Sản xuất.");
  await poll();
  if (state.view === "read") renderRead();
}

/* ---------- make ---------- */
const STAGES = {
  e1_extract: "Trích nhân vật", e1_merge: "Gộp nhân vật", e1_consolidate: "Rà nhân vật trùng", p2_analysis: "Gán người nói",
  p3_context: "Chuẩn bị ngữ cảnh", p4_draft: "Dịch", p5_refine: "Biên tập", p6_checks: "Kiểm tra và sửa", p7_memory: "Tóm tắt",
  markdown_export: "Ghi file", speech: "Chia câu", tts: "Đọc", export: "Ghép audio", asr: "Nghe kiểm tra", translate: "Dịch",
};
const JOB = { QUEUED: "Đang chờ", RUNNING: "Đang chạy", DONE: "Xong", FAILED: "Lỗi", CANCELLED: "Đã dừng" };
const ACTION = { volume_text: "Dịch", run: "Tạo audio", tts: "Đọc", export: "Xuất audio", translate: "Dịch" };
let setup = null, cap = null;

async function renderMake() {
  if (!state.book) return view.replaceChildren(emptyLibrary());
  setup = await api(`${encodeURIComponent(state.library)}/translation-setup`);
  const all = state.book.chapters.map((c) => c.number);
  const start = h("div", { class: "start" });
  const boxes = [];
  const master = h("input", {
    type: "checkbox", "aria-label": "Chọn tất cả", onchange: (e) => {
      state.selected = new Set(e.target.checked ? all : []);
      boxes.forEach((b) => { b.checked = e.target.checked; });
      renderStart(start);
    },
  });
  const table = h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, master), h("th", {}, "Chương"), h("th", { class: "num" }, "Đoạn"),
    h("th", {}, "Dịch"), h("th", {}, "Duyệt"), h("th", {}, "Audio"))),
  h("tbody", {}, state.book.chapters.map((c) => {
    const box = h("input", {
      type: "checkbox", checked: state.selected.has(c.number), "aria-label": `Chọn ${c.title}`, onchange: (e) => {
        state.selected[e.target.checked ? "add" : "delete"](c.number);
        renderStart(start);
      },
    });
    boxes.push(box);
    const outdated = Object.values(c.stages).includes("STALE");
    return h("tr", {}, h("td", {}, box), h("td", {}, h("a", { href: "#read", onclick: () => { state.number = c.number; state.chapter = null; } }, c.title)),
      h("td", { class: "num" }, String(c.segments)),
      h("td", {}, c.candidate ? "Xong" : outdated ? h("span", { class: "warn" }, "Có thể đã cũ") : c.readable ? "Bản cũ" : "Chưa"),
      h("td", {}, c.approved ? h("span", { class: "good" }, "Đã duyệt") : c.readable ? h("span", { class: "warn" }, "Chờ duyệt") : ""),
      h("td", {}, c.audio_current ? minutes(c.duration_s) : c.audio ? h("span", { class: "warn" }, "Cần tạo lại") : c.approved ? "Chưa" : ""));
  })));
  view.replaceChildren(h("div", { class: "make" },
    h("section", { id: "activity" }),
    h("section", {}, h("h1", {}, state.book.title), h("div", { class: "scroll" }, table), start)));
  renderStart(start);
  renderActivity();
}

/** [1,2,3,7] -> "1–3, 7" */
function list(numbers) {
  const parts = [];
  for (const n of numbers) {
    if (parts.length && parts.at(-1)[1] === n - 1) parts.at(-1)[1] = n; else parts.push([n, n]);
  }
  return parts.map(([a, b]) => a === b ? a : b === a + 1 ? `${a}, ${b}` : `${a}–${b}`).join(", ");
}
const chapterText = (value) => /^\d+(,\d+)*$/.test(value || "") ? list(value.split(",").map(Number)) : value || "";
async function renderStart(box) {
  const chosen = [...state.selected].sort((a, b) => a - b);
  const chapters = state.book.chapters.filter((c) => state.selected.has(c.number));
  if (!chosen.length) return box.replaceChildren(h("p", { class: "state" }, "Chọn chương để dịch hoặc tạo audio."));
  const approved = chapters.filter((c) => c.approved).map((c) => c.number);
  const waiting = chosen.filter((n) => !approved.includes(n));

  const figures = h("p", { class: "figures" }, "Đang tính…");
  const capInput = h("input", { type: "number", min: "0.1", step: "0.1", "aria-label": "Trần chi phí (USD)" });
  capInput.addEventListener("input", () => { cap = capInput.value; });
  const again = h("input", { type: "checkbox" });
  const model = setup.roles.translation;
  const remote = setup.remote;
  const blocked = remote.filter((m) => !m.allowed);
  const translate = h("div", { class: "card" }, h("h2", {}, `Dịch chương ${list(chosen)}`),
    h("p", {}, `Model: ${remote.find((m) => m.id === model)?.name || model}`), figures,
    remote.length > 0 && h("label", { class: "field-inline" }, "Trần chi phí $", capInput, h("span", { class: "state" }, "chạm trần thì tự tạm dừng")),
    h("label", { class: "field-inline" }, again, "Dịch lại cả phần đã xong"),
    blocked.map((m) => h("div", { class: "notice" }, h("p", {}, `Thư viện này chưa được phép gửi nội dung sách tới ${new URL(m.url).host}.`),
      act("Cho phép gửi", async () => {
        if (!await ask("Gửi nội dung sách ra ngoài?", [h("p", {}, `Chữ trong sách sẽ được gửi tới ${m.url}, tính tiền $${m.price.input} và $${m.price.output} cho mỗi 1 triệu token vào và ra.`),
          h("p", { class: "state" }, m.data_policy)], "Cho phép")) return;
        await api(`${encodeURIComponent(state.library)}/consent`, { body: { model: m.id, confirmed: true } });
        setup = await api(`${encodeURIComponent(state.library)}/translation-setup`);
        renderStart(box);
      }))),
    act("Bắt đầu dịch", async () => {
      const body = { chapters: chosen, regenerate: again.checked };
      if (remote.length) body.cap_usd = Number(capInput.value);
      if (again.checked && !await ask("Dịch lại phần đã xong?", h("p", {}, "Phần đã dịch của các chương này sẽ được chạy lại và tính tiền lại. Bản cũ vẫn được giữ."), "Dịch lại")) return;
      await api(`${base()}/translate`, { body });
      toast("Đã xếp hàng dịch.");
      await poll();
      scrollTo(0, 0);
    }, { class: "primary", disabled: blocked.length > 0 }));

  const ready = approved.length > 0;
  const audio = h("div", { class: "card" }, h("h2", {}, ready ? `Tạo audio chương ${list(approved)}` : "Tạo audio"),
    h("p", {}, ready ? "Mỗi chương một file. Câu đã đọc rồi được dùng lại, nên chỉ phần mới tốn thời gian." : "Các chương đang chọn chưa được duyệt."),
    waiting.length > 0 && ready && h("p", { class: "warn" }, `Bỏ qua chương ${list(waiting)} vì chưa duyệt.`),
    h("div", { class: "actions" }, act("Tạo audio", () => makeAudio(approved), { class: "primary", disabled: !ready }),
      approved.length > 1 && act("Ghép thành một file", () => makeAudio(approved, { together: true }))));
  box.replaceChildren(translate, audio);

  try {
    const e = await api(`${base()}/estimate?chapters=${chosen.join(",")}`);
    figures.textContent = e.usd === null ? `${e.segments} đoạn. Chưa có lần chạy nào để ước tính tiền và thời gian.`
      : `Khoảng ${usd(e.usd)}, ${minutes(e.seconds)} cho ${e.segments} đoạn`;
    capInput.value = cap ?? (e.usd === null ? "" : Math.max(.5, Math.ceil(e.usd * 1.5 * 10) / 10).toFixed(1));
  } catch (error) { figures.textContent = error.message; }
}

function renderActivity() {
  const box = $("activity");
  if (!box || !state.activity) return;
  const open = new Set([...box.querySelectorAll("details[open]")].map((d) => d.dataset.id));
  const { jobs, runs, worker } = state.activity;
  const recent = jobs.filter((j, i) => ["RUNNING", "QUEUED"].includes(j.status) || i < 4);
  if (!recent.length) return box.replaceChildren();
  const stuck = !worker && jobs.some((j) => j.status === "QUEUED");
  fill(box, h("h1", {}, "Việc đang chạy và gần đây"),
    stuck && h("p", { class: "notice" }, "Có việc đang chờ nhưng chưa có tiến trình xử lý. ",
      act("Chạy hàng đợi", async () => { await api(`${encodeURIComponent(state.library)}/worker`, { method: "POST" }); await poll(); })),
    h("div", {}, recent.map((j) => jobRow(j, runs.find((r) => r.id === j.run), open))));
}

function jobRow(job, run, open) {
  const ws = encodeURIComponent(state.library);
  const running = job.status === "RUNNING";
  const paused = run && job.status === "CANCELLED";
  const controls = h("div", { class: "actions" });
  if (run && running) {
    controls.append(act(run.pausing ? "Đang dừng…" : "Tạm dừng", async () => { await api(`${ws}/runs/${run.id}/pause`, { method: "POST" }); await poll(); }, { disabled: run.pausing }));
  } else if (run && (paused || job.status === "FAILED")) {
    controls.append(act("Chạy tiếp", async () => { await api(`${ws}/runs/${run.id}/resume`, { method: "POST" }); await poll(); }, { class: "primary" }));
  } else if (running || job.status === "QUEUED") {
    controls.append(act(job.cancel_requested ? "Đang dừng…" : "Dừng", async () => { await api(`${ws}/jobs/${job.id}/cancel`, { method: "POST" }); await poll(); }, { disabled: Boolean(job.cancel_requested) }));
  }
  const row = h("div", { class: "job" }, h("div", { class: "job-head" },
    h("strong", {}, `${ACTION[job.action] || job.action} chương ${chapterText(job.chapters) || "tất cả"}`),
    h("span", { class: { DONE: "good", FAILED: "bad", RUNNING: "good" }[job.status] || "state" }, paused ? "Đã tạm dừng" : JOB[job.status]),
    h("span", { class: "state" }, new Date(job.updated_at * 1000).toLocaleString("vi-VN", { dateStyle: "short", timeStyle: "short" })), controls));
  if (run) {
    const at = run.active[0];
    if (running || paused) row.append(h("progress", { max: run.segments_total || 1, value: run.segments_done, "aria-label": "Tiến độ" }));
    row.append(h("div", { class: "state" }, [
      `${run.segments_done}/${run.segments_total} đoạn`,
      run.cap_usd !== null && `đã tốn ${usd(run.spent_usd)} trên trần ${usd(run.cap_usd)}`,
      running && at && `đang ${(STAGES[at.stage] || at.stage).toLowerCase()}${at.chapter ? ` chương ${at.chapter}` : ""}`,
      running && run.eta && `xong khoảng ${run.eta.slice(11, 16)}`].filter(Boolean).join(" · ")));
    const names = Object.entries(run.stages).filter(([, v]) => v.calls);
    if (names.length) {
      row.append(h("details", { "data-id": run.id, open: open.has(run.id) }, h("summary", {}, "Chi tiết từng bước"), h("div", { class: "scroll" },
        h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Bước"), ...["Phút", "Lần gọi", "Lỗi", "Token vào", "Token ra", "Tiền"].map((t) => h("th", { class: "num" }, t)))),
          h("tbody", {}, names.map(([k, v]) => h("tr", {}, h("td", {}, STAGES[k] || k),
            [(v.wall_s / 60).toFixed(1).replace(".", ","), v.calls, v.failures, v.prompt_tokens.toLocaleString("vi-VN"), v.completion_tokens.toLocaleString("vi-VN"), usd(v.settled_usd)]
              .map((x) => h("td", { class: "num" }, String(x))))))))));
    }
  } else if (running) {
    for (const u of job.units.filter((x) => ["speech", "tts", "export"].includes(x.stage))) {
      const done = u.progress.chunks_done ?? u.progress.steps_done, total = u.progress.chunks_total ?? u.progress.steps_total;
      row.append(h("div", { class: "state" }, `${STAGES[u.stage]} ${u.unit === "book" ? "trọn bộ" : `chương ${Number(u.unit.slice(2))}`}${total ? `, ${done}/${total}` : ""}`));
      if (total) row.append(h("progress", { max: total, value: done, "aria-label": STAGES[u.stage] }));
    }
  }
  const error = job.status === "FAILED" ? run?.last_error || job.error : null;
  if (error) row.append(h("p", { class: "error" }, error));
  return row;
}

/* ---------- settings ---------- */
/* ---------- people, address and terms ---------- */
const box = (value, label, props = {}) => {
  const input = h("input", { type: "text", "aria-label": label, maxlength: "120", ...props });
  input.value = value;
  return input;
};

/** Opens the sentence where it stands in the chapter. */
async function openSegment(id) {
  state.number = Number(id.slice(1, 4));
  state.chapter = null;
  store.set("place", { library: state.library, book: state.bookId, number: state.number });
  location.hash = "read";
  for (let tries = 0; tries < 40 && !document.getElementById(id); tries++) await new Promise((r) => setTimeout(r, 100));
  document.getElementById(id)?.scrollIntoView({ block: "center" });
}

async function renderPeople() {
  if (!state.book) return view.replaceChildren(emptyLibrary());
  let data = await api(`${base()}/people`);
  const names = () => new Map(data.characters.map((c) => [c.id, c.label]));
  const decide = async (path, body, method) => { data = await api(`${base()}/${path}`, { body, method }); };
  const isApproved = (p) => p.address.some((a) => a.status === "approved");

  /* Rows replace themselves after saving, so what is being typed in other rows stays. */
  function pairRow(p) {
    const label = `${names().get(p.from)} nói với ${names().get(p.to)}`;
    const choices = p.address.length ? p.address : [{ self_term: "", other_term: "" }];
    const best = choices[0], approved = best.status === "approved", conditional = approved && (best.persona || best.condition !== "any");
    const list = `alt-${p.from}-${p.to}`;
    const self = box(best.self_term, `${label}: tự xưng`, { list: `${list}-a`, placeholder: "tự xưng" });
    const other = box(best.other_term, `${label}: gọi người kia`, { list: `${list}-b`, placeholder: "gọi người kia" });
    const options = (id, key) => h("datalist", { id }, [...new Set(choices.map((a) => a[key]).filter(Boolean))].map((v) => h("option", { value: v })));
    const refresh = () => row.replaceWith(pairRow(data.pairs.find((x) => x.from === p.from && x.to === p.to) || { ...p, address: [] }));
    const save = async () => {
      if (!self.value.trim() || !other.value.trim()) throw new Error("Điền cả hai cách gọi rồi duyệt");
      await decide("address", { from_id: p.from, to_id: p.to, id: best.id || null, self_term: self.value, other_term: other.value });
      refresh();
      toast(`Đã chốt: ${label}, ${self.value.trim()} – ${other.value.trim()}. Áp dụng từ lần dịch sau.`);
    };
    const row = h("div", { class: "decision" },
      h("div", {}, h("strong", {}, names().get(p.from), " → ", names().get(p.to)),
        h("small", {}, [p.lines ? `${p.lines} câu thoại` : "", approved ? "" : p.address.length ? "máy đề xuất, chưa chốt" : "chưa chốt",
          conditional ? "chỉ dùng trong hoàn cảnh riêng" : ""].filter(Boolean).join(" · "), approved && h("span", { class: "good" }, p.lines ? " · đã chốt" : "đã chốt")),
        p.samples.length > 0 && h("details", { open: !approved }, h("summary", {}, "Bản dịch đang gọi thế này"),
          p.samples.map((s) => h("p", { class: "sample" }, s.vi, " ", h("button", { type: "button", class: "plain", onclick: () => openSegment(s.id) }, "xem trong bài"))))),
      h("form", { class: "choice", onsubmit: (e) => { e.preventDefault(); e.target.querySelector("button").click(); } },
        self, other, options(`${list}-a`, "self_term"), options(`${list}-b`, "other_term"),
        act(approved ? "Lưu" : "Duyệt", save, { class: approved ? "" : "primary" }),
        best.id && act(approved ? "Bỏ chốt" : "Loại", async () => {
          await decide("address", { from_id: p.from, to_id: p.to, id: best.id, status: "rejected" });
          refresh();
          toast(approved ? "Đã bỏ chốt. Lần dịch sau model tự chọn." : "Đã loại đề xuất này.");
        }, { class: "plain" })));
    return row;
  }

  function addPair() {
    const people = data.characters.filter((c) => c.status !== "rejected");
    const pick = (label) => h("select", { "aria-label": label }, h("option", { value: "" }, label), people.map((c) => h("option", { value: c.id }, c.label)));
    const from = pick("Người nói"), to = pick("Người nghe");
    const self = box("", "Tự xưng", { placeholder: "tự xưng" }), other = box("", "Gọi người kia", { placeholder: "gọi người kia" });
    return h("form", { class: "choice wide", onsubmit: (e) => { e.preventDefault(); e.target.querySelector("button").click(); } }, from, to, self, other,
      act("Thêm cặp", async () => {
        if (!from.value || !to.value || from.value === to.value) throw new Error("Chọn hai người khác nhau");
        await decide("address", { from_id: from.value, to_id: to.value, self_term: self.value, other_term: other.value });
        await show();
        toast("Đã chốt cặp này. Áp dụng từ lần dịch sau.");
      }));
  }

  function personRow(c) {
    const narration = box(c.narration, `Lời kể gọi ${c.label} là`, { placeholder: "cậu, cô, anh…" });
    const inner = box(c.inner_self, `${c.label} tự xưng khi nghĩ`, { placeholder: "mình" });
    const send = async (body, message) => {
      await decide(`characters/${encodeURIComponent(c.id)}`, body);
      row.replaceWith(personRow(data.characters.find((x) => x.id === c.id)));
      toast(message);
    };
    const words = c.kind === "person" && c.status !== "rejected";
    const row = h("div", { class: "decision" },
      h("div", {}, h("strong", {}, c.label), h("small", {}, [c.lines ? `${c.lines} câu thoại` : "", { persona: "thân phận khác", group: "nhóm" }[c.kind],
        c.aliases.length ? `còn gọi: ${c.aliases.join(", ")}` : ""].filter(Boolean).join(" · ")),
      c.roles.length > 0 && h("p", { class: "sample" }, c.roles.join("; "))),
      h("form", { class: "choice", onsubmit: (e) => { e.preventDefault(); e.target.querySelector("button").click(); } },
        words && h("label", {}, "Lời kể gọi là", narration), words && h("label", {}, "Khi nghĩ tự xưng", inner),
        c.status === "rejected" ? act("Lấy lại", () => send({ status: "proposed" }, "Đã đưa lại vào danh sách."))
          : act(c.status === "approved" ? "Lưu" : "Duyệt", () => send({ status: "approved", ...(words ? { narration: narration.value, inner_self: inner.value } : {}) },
            `Đã lưu ${c.label}. Áp dụng từ lần dịch sau.`), { class: c.status === "approved" ? "" : "primary" }),
        c.status !== "rejected" && act("Loại", async () => {
          if (!await ask(`Loại ${c.label}?`, h("p", {}, "Lần dịch sau sẽ không dùng nhân vật này nữa, kể cả xưng hô đã chốt với người này. Lấy lại được ở cuối danh sách."), "Loại")) return;
          await send({ status: "rejected" }, `Đã loại ${c.label}.`);
        }, { class: "plain" })));
    return row;
  }

  function termRow(en, vi, renderings) {
    const value = box(vi, `Cách dịch ${en}`, { class: "long" });
    const row = h("div", { class: "decision" },
      h("div", {}, h("strong", {}, en), renderings && h("small", {}, `Đang dịch: ${renderings.map(([v, n]) => `${v} (${n})`).join(", ")}`)),
      h("form", { class: "choice", onsubmit: (e) => { e.preventDefault(); e.target.querySelector("button").click(); } }, value,
        act(renderings ? "Chốt" : "Lưu", async () => {
          const known = data.glossary.find((g) => g.source.includes(en));
          await decide("glossary", { source: known ? known.source : [en], vi: value.value });
          if (renderings) await show(); else toast("Đã lưu. Áp dụng từ lần dịch sau.");
        }), !renderings && act("Xoá", async () => { await decide("glossary", { source: en }, "DELETE"); await show(); }, { class: "plain" })));
    return row;
  }

  function addTerm() {
    const en = box("", "Tiếng Anh", { placeholder: "tiếng Anh" }), vi = box("", "Tiếng Việt", { class: "long", placeholder: "cách dịch, hoặc giữ tiếng Anh" });
    return h("form", { class: "choice wide", onsubmit: (e) => { e.preventDefault(); e.target.querySelector("button").click(); } }, en, vi,
      act("Thêm thuật ngữ", async () => {
        if (!en.value.trim() || !vi.value.trim()) throw new Error("Điền cả tiếng Anh và cách dịch");
        await decide("glossary", { source: [en.value], vi: vi.value });
        await show();
      }));
  }

  const more = (label, rows) => rows.length > 0 && h("details", {}, h("summary", {}, `${label} (${rows.length})`), rows);
  const open = data.pairs.filter((p) => p.ask), settled = data.pairs.filter(isApproved);
  const few = data.pairs.filter((p) => !isApproved(p) && !p.ask && p.lines), silent = data.pairs.filter((p) => !isApproved(p) && !p.lines);
  const main = data.characters.filter((c) => c.status === "approved" || (c.status === "proposed" && c.lines));
  const minor = data.characters.filter((c) => c.status === "proposed" && !c.lines), out = data.characters.filter((c) => c.status === "rejected");
  view.replaceChildren(h("div", { class: "make people" },
    h("section", {}, h("h1", {}, "Nhân vật và cách gọi"),
      h("p", { class: "state" }, "Những gì chốt ở đây được dùng từ lần dịch sau, cho cả bộ. Chương đã dịch không tự đổi.")),
    h("section", {}, h("h2", {}, "Ai gọi ai thế nào"),
      !data.analyzed && h("p", { class: "state" }, "Chưa có chương nào của tập này được phân tích, nên chưa biết ai nói với ai. Dịch một chương trước, rồi quay lại đây."),
      open.length > 0 && h("p", { class: "warn" }, `${open.length} cặp nói chuyện nhiều nhưng chưa chốt cách gọi.`),
      h("div", {}, open.map(pairRow)), more("Đã chốt", settled.map(pairRow)),
      more("Ít thoại, bản dịch tự chọn theo ngữ cảnh, không cần chốt", few.map(pairRow)), more("Máy đề xuất, chưa thấy nói chuyện trực tiếp", silent.map(pairRow)), addPair()),
    h("section", {}, h("h2", {}, "Nhân vật"), h("div", {}, main.map(personRow)), more("Nhân vật khác máy tìm thấy", minor.map(personRow)), more("Đã loại", out.map(personRow))),
    h("section", {}, h("h2", {}, "Thuật ngữ"),
      h("p", { class: "state" }, "Bản dịch phải dùng đúng cách dịch đã chốt. Muốn giữ tiếng Anh thì điền lại y tiếng Anh."),
      h("div", {}, data.glossary.map((g) => termRow(g.source[0], g.vi))), addTerm(),
      more("Từ bản dịch đang dùng, chưa chốt", data.terms.map((t) => termRow(t.en, t.renderings[0][0], t.renderings))))));
}

const APPLIES = { export: "Xuất lại audio là áp dụng, không phải đọc lại.", tts: "Phải đọc lại các chương đã có audio.", text: "Áp dụng cho lần dịch sau." };
const pending = new Map();
const previewAudio = new Audio();

async function renderSettings() {
  const [data, keys] = await Promise.all([api("settings"), api("keys")]);
  pending.clear();
  const bar = h("div", { class: "savebar", hidden: true });
  const changed = (path, value, original) => {
    if (value === original) pending.delete(path); else pending.set(path, value);
    const fields = data.groups.flatMap((g) => g.fields).filter((f) => pending.has(f.path));
    const effect = ["tts", "export", "text"].filter((k) => fields.some((f) => f.applies === k)).map((k) => APPLIES[k]);
    bar.hidden = !pending.size;
    bar.replaceChildren(h("span", {}, effect.join(" ")), h("div", { class: "actions" },
      h("button", { type: "button", onclick: () => show() }, "Bỏ thay đổi"),
      act("Lưu cài đặt", async () => { await api("settings", { body: Object.fromEntries(pending) }); await show(); toast("Đã lưu."); }, { class: "primary" })));
  };
  const groups = data.groups.map((g) => h("section", {}, h("h2", {}, g.title), h("div", {}, g.fields.map((f) => setting(f, data, changed))),
    g.fields.some((f) => f.path.startsWith("tts.rhythm.") && f.applies === "export") && previewButton()));
  view.replaceChildren(h("div", { class: "settings" }, h("h1", {}, "Cài đặt"), groups, keySection(keys), bar));
}

function setting(f, data, changed) {
  const id = "s-" + f.path.replaceAll(".", "-");
  let control;
  if (f.kind === "number") {
    const [min, max, step] = f.range;
    const number = h("input", { id, type: "number", min: String(min), max: String(max), step: String(step) });
    const range = h("input", { type: "range", min: String(min), max: String(max), step: String(step), "aria-label": f.label });
    number.value = range.value = f.value;
    range.addEventListener("input", () => { number.value = range.value; changed(f.path, Number(range.value), f.value); });
    number.addEventListener("input", () => { range.value = number.value; if (number.value !== "") changed(f.path, Number(number.value), f.value); });
    control = h("div", { class: "control" }, range, number);
  } else if (f.kind === "toggle") {
    control = h("div", { class: "control one" }, h("input", { id, type: "checkbox", checked: f.value, onchange: (e) => changed(f.path, e.target.checked, f.value) }));
  } else {
    const options = f.kind === "voice" ? data.voices : data.models;
    const select = h("select", { id, onchange: (e) => changed(f.path, e.target.value, f.value) },
      !options.some((o) => o.id === f.value) && h("option", { value: f.value || "" }, f.value || "Chưa chọn"),
      options.map((o) => h("option", { value: o.id, selected: o.id === f.value }, o.label + (o.remote ? " (gửi ra ngoài, tính tiền)" : ""))));
    control = h("div", { class: "control one" }, select, f.kind === "voice" && act("Nghe mẫu", async () => {
      previewAudio.src = `/api/voices/${encodeURIComponent(select.value)}/sample`;
      await previewAudio.play().catch(() => { throw new Error("Giọng này chưa có đoạn nghe thử"); });
    }));
  }
  const usual = f.kind === "number" && f.default !== f.value ? ` Mặc định: ${String(f.default).replace(".", ",")}.` : "";
  return h("div", { class: "setting" }, h("label", { for: id }, f.label, (f.help || usual) && h("small", {}, f.help + usual)), control);
}

function previewButton() {
  if (!state.chapter?.audio) return h("p", { class: "state" }, "Mở một chương có audio ở mục Đọc và nghe để nghe thử được tại đây.");
  return h("div", { class: "actions" }, act("Nghe thử 6 câu", async () => {
    const rhythm = {};
    for (const [path, value] of pending) if (path.startsWith("tts.rhythm.")) rhythm[path.slice(11)] = value;
    const cue = player.currentCue() || state.chapter.audio.cues[0];
    const blob = await api(`${chapterPath()}/preview`, { body: { chunk: cue.id, count: 6, rhythm }, blob: true });
    player.pause();
    URL.revokeObjectURL(previewAudio.src);
    previewAudio.src = URL.createObjectURL(blob);
    await previewAudio.play();
  }), h("button", { type: "button", class: "plain", onclick: () => previewAudio.pause() }, "Dừng"),
  h("span", { class: "state" }, `${state.chapter.title}, từ câu đang nghe, theo số vừa chỉnh`));
}

function keySection(keys) {
  return h("section", {}, h("h2", {}, "API key"), h("p", { class: "state" }, "Lưu riêng trên máy này, không hiện lại và không vào git."),
    h("div", {}, keys.map((k) => {
      const input = h("input", { type: "password", autocomplete: "off", "aria-label": `Key ${k.name}`, placeholder: k.is_set ? "Dán key mới để thay" : "Dán key vào đây" });
      return h("div", { class: "setting" }, h("div", {}, k.name, h("small", {}, k.is_set ? `Đã có (${k.masked_hint})${k.source === "env" ? ", lấy từ biến môi trường" : ""}` : "Chưa có")),
        h("form", { class: "control one", onsubmit: (e) => { e.preventDefault(); e.target.querySelector("button").click(); } }, input, h("div", { class: "actions" }, act("Lưu", async () => {
          if (!input.value.trim()) throw new Error("Chưa dán key");
          const value = input.value;
          input.value = "";
          await api(`keys/${k.name}`, { body: { value } });
          await show();
          toast("Đã lưu key.");
        }), k.source === "local_store" && act("Xoá", async () => {
          if (!await ask(`Xoá key ${k.name}?`, h("p", {}, "Các việc cần key này sẽ không chạy được cho tới khi nhập lại."), "Xoá key")) return;
          await api(`keys/${k.name}`, { method: "DELETE" });
          await show();
        }, { class: "plain" }))));
    })));
}

/* ---------- sentence speed in the player ---------- */
function speedBox() {
  const slider = h("input", { type: "range", min: "0.7", max: "1.4", step: "0.05", id: "listen-speed" });
  slider.value = store.get("rate", 1);
  const out = h("output", {}, "");
  const apply = () => { out.textContent = Number(slider.value).toFixed(2).replace(".", ",") + "×"; player.rate(Number(slider.value)); store.set("rate", Number(slider.value)); };
  slider.addEventListener("input", apply);
  apply();
  $("speed-box").replaceChildren(h("label", { for: "listen-speed" }, "Tốc độ nghe"), slider, out, act("Chỉnh câu này", sentenceSpeed));
}

async function sentenceSpeed() {
  const cue = player.currentCue();
  if (!cue) throw new Error("Bấm vào một câu trước");
  player.pause();
  const slider = h("input", { type: "range", min: "0.7", max: "1.4", step: "0.05", "aria-label": "Tốc độ của câu này" });
  slider.value = cue.tempo;
  const out = h("output", {}, "");
  const label = () => { out.textContent = Number(slider.value).toFixed(2).replace(".", ",") + "×"; };
  slider.addEventListener("input", label);
  label();
  const audition = new Audio($("audio").src);
  audition.preservesPitch = true;
  let watch;
  const stop = () => { audition.pause(); clearInterval(watch); };
  const listen = act("Nghe thử câu này", async () => {
    stop();
    audition.currentTime = cue.start;
    audition.playbackRate = Number(slider.value) * state.chapter.audio.tempo / cue.rendered;
    await audition.play();
    watch = setInterval(() => { if (audition.currentTime >= cue.end) stop(); }, 30);
  });
  const ok = await ask("Tốc độ riêng của câu này", [h("p", {}, cue.words.map((w) => w[0]).join(" ")),
    h("div", { class: "field-inline" }, slider, out, listen),
    h("p", { class: "state" }, "Nhân với tốc độ chung của sách. Có trong file sau khi xuất lại, không phải đọc lại.")], "Lưu cho câu này");
  stop();
  if (!ok) return;
  await api(`${chapterPath()}/tempo`, { body: { chunk: cue.id, tempo: Number(slider.value) } });
  cue.tempo = Number(slider.value);
  $("toast").replaceChildren();
  if (await ask("Đã lưu. Xuất lại chương ngay?", h("p", {}, "Có thể chỉnh thêm vài câu rồi xuất một lần."), "Xuất lại")) await makeAudio([state.number]);
}

/* ---------- activity polling and routing ---------- */
let pollTimer, last = "";
async function poll() {
  clearTimeout(pollTimer);
  let wait = 15000;
  try {
    state.activity = await api(`${encodeURIComponent(state.library)}/activity`);
    const running = state.activity.jobs.find((j) => j.status === "RUNNING");
    const queued = state.activity.jobs.some((j) => j.status === "QUEUED");
    if (running || queued) wait = 2500;
    $("now").hidden = !running;
    if (running) {
      const run = state.activity.runs.find((r) => r.id === running.run);
      $("now").textContent = `${ACTION[running.action]} chương ${chapterText(running.chapters)}` + (run?.segments_total ? ` · ${Math.floor(100 * run.segments_done / run.segments_total)}%` : "…");
    }
    const finished = state.activity.jobs.map((j) => j.id + j.status).join();
    if (last && finished !== last && state.book) {
      await refreshBook();
      if (state.view === "make" && !$("dialog").open) await renderMake();
      if (state.view === "read" && !document.querySelector(".editor") && $("audio").paused) { await loadChapter(); renderRead(); }
    }
    last = finished;
    if (state.view === "make") renderActivity();
  } catch { $("now").hidden = true; }
  pollTimer = setTimeout(poll, document.hidden ? 30000 : wait);
}

async function show(before) {
  try {
    if (before) await before();
    if (state.view === "read") { if (!state.chapter && state.book) await loadChapter(); renderRead(); }
    if (state.view === "people") await renderPeople();
    if (state.view === "make") await renderMake();
    if (state.view === "settings") await renderSettings();
  } catch (error) {
    toast(error.message);
    if (!view.childElementCount) view.replaceChildren(h("div", { class: "empty" }, h("h1", {}, "Chưa mở được"), h("p", {}, error.message), act("Thử lại", () => show(before))));
  }
}

function route() {
  state.view = ["read", "people", "make", "settings"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "read";
  document.querySelectorAll("nav a").forEach((a) => a.dataset.view === state.view ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  previewAudio.pause();
  scrollTo(0, 0);
  return show();
}

$("pick-library").addEventListener("change", (e) => {
  state.library = e.target.value;
  last = "";
  fillBooks(state.bookId);
  show(async () => { await poll(); await openBook(); });
});
$("pick-book").addEventListener("change", (e) => { state.bookId = e.target.value; show(openBook); });
addEventListener("hashchange", route);
document.addEventListener("visibilitychange", () => { if (!document.hidden) poll(); });
document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, textarea, select, button, dialog, a") || e.ctrlKey || e.metaKey || e.altKey || !player.ready) return;
  const key = { " ": () => player.toggle(), ArrowLeft: () => player.step(-1), ArrowRight: () => player.step(1) }[e.key];
  if (key) { e.preventDefault(); key(); }
});

try {
  await loadLibraries();
  await openBook();
  speedBox();
} catch (error) { toast(error.message); }
await poll();
await route();
export { clock };

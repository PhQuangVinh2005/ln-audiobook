/** Audio with sentence and word highlight. Times come from the exported file's own sample offsets. */
const ICON = {
  play: '<svg viewBox="0 0 16 16"><path d="M4 2.5v11L13.5 8z"/></svg>',
  pause: '<svg viewBox="0 0 16 16"><path d="M3.5 2.5h3.2v11H3.5zM9.3 2.5h3.2v11H9.3z"/></svg>',
};

export function clock(seconds) {
  const s = Math.max(0, Math.floor(seconds || 0));
  const tail = String(s % 60).padStart(2, "0");
  return s >= 3600 ? `${Math.floor(s / 3600)}:${String(Math.floor(s / 60) % 60).padStart(2, "0")}:${tail}` : `${Math.floor(s / 60)}:${tail}`;
}

/** Index of the last item starting at or before t; -1 before the first. */
export function lastStarted(items, t, start) {
  let low = 0, high = items.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (start(items[middle]) <= t) low = middle + 1; else high = middle;
  }
  return low - 1;
}

export class Player {
  constructor(ui) {
    Object.assign(this, { ui, cues: [], index: -1, nodes: new Map(), word: null, segment: null, speed: 1, ready: false, duration: 0 });
    const { audio } = ui;
    audio.preservesPitch = true;
    ui.play.innerHTML = ICON.play;
    ui.play.addEventListener("click", () => this.toggle());
    ui.prev.addEventListener("click", () => this.step(-1));
    ui.next.addEventListener("click", () => this.step(1));
    ui.seek.addEventListener("input", () => this.seek(Number(ui.seek.value)));
    audio.addEventListener("play", () => { this.icon(); this.tick(); this.reveal(); });
    audio.addEventListener("pause", () => this.icon());
    audio.addEventListener("ended", () => this.icon());
    audio.addEventListener("seeked", () => this.paint());
    audio.addEventListener("loadedmetadata", () => { audio.playbackRate = this.speed; });
  }

  icon() {
    const paused = this.ui.audio.paused;
    this.ui.play.innerHTML = paused ? ICON.play : ICON.pause;
    this.ui.play.setAttribute("aria-label", paused ? "Phát" : "Dừng");
  }

  load(url, cues, duration) {
    this.cues = cues;
    this.duration = duration;
    this.ready = true;
    this.ui.root.hidden = false;
    document.body.classList.add("with-player");
    this.ui.seek.max = duration;
    if (this.url === url) return;  // Same file: keep the listening position after an edit elsewhere.
    this.url = url;
    this.index = -1;
    this.ui.audio.src = url;
    this.ui.audio.playbackRate = this.speed;
    this.paint();
  }

  unload() {
    this.pause();
    Object.assign(this, { cues: [], index: -1, url: null, ready: false, nodes: new Map(), word: null, segment: null });
    this.ui.audio.removeAttribute("src");
    this.ui.root.hidden = true;
    document.body.classList.remove("with-player");
  }

  /** Connect cue elements rendered in the page. */
  bind(root) {
    this.nodes = new Map();
    this.word = this.segment = null;
    for (const node of root.querySelectorAll("[data-cue]")) {
      const entry = this.nodes.get(node.dataset.cue) || { words: new Map(), segment: node.closest(".segment") };
      for (const w of node.querySelectorAll("[data-word]")) entry.words.set(Number(w.dataset.word), w);
      this.nodes.set(node.dataset.cue, entry);
      node.addEventListener("click", (event) => {
        if (getSelection().toString()) return;  // Selecting text is not a request to jump.
        const cue = this.cues.find((c) => c.id === node.dataset.cue);
        const at = event.target.closest("[data-word]");
        this.seek(cue.start + (at ? cue.words[Number(at.dataset.word)][1] : 0));
        this.ui.audio.play();
      });
    }
    this.paint();
  }

  rate(value) { this.speed = value; this.ui.audio.defaultPlaybackRate = this.ui.audio.playbackRate = value; }
  pause() { this.ui.audio.pause(); }
  toggle() { if (this.ui.audio.paused) this.ui.audio.play(); else this.pause(); }
  seek(time) { this.ui.audio.currentTime = Math.min(Math.max(0, time), this.duration); this.paint(); this.reveal(); }
  currentCue() { return this.cues[this.index] || null; }

  step(direction) {
    const cue = this.currentCue();
    // "Previous" first returns to the start of a sentence already under way.
    const restart = direction < 0 && cue && this.ui.audio.currentTime - cue.start > 1.5;
    const target = this.cues[Math.min(this.cues.length - 1, Math.max(0, this.index + (restart ? 0 : direction)))];
    if (target) this.seek(target.start);
  }

  nextFlag() {
    const flagged = this.cues.filter((c) => c.flags.length);
    const target = flagged.find((c) => c.start > this.ui.audio.currentTime + .05) || flagged[0];
    if (target) { this.seek(target.start); this.ui.audio.play(); }
  }

  tick() {
    this.paint();
    if (!this.ui.audio.paused && !this.ui.audio.ended) requestAnimationFrame(() => this.tick());
  }

  paint() {
    if (!this.ready) return;
    const t = this.ui.audio.currentTime + 1e-3;
    this.ui.seek.value = t;
    this.ui.time.textContent = `${clock(t)} / ${clock(this.duration)}`;
    this.index = Math.max(0, lastStarted(this.cues, t, (c) => c.start));
    const cue = this.cues[this.index];
    if (!cue) return;
    if (this.ui.line.dataset.cue !== cue.id) {
      this.ui.line.dataset.cue = cue.id;
      this.ui.line.textContent = cue.words.map((w) => w[0]).join(" ");
    }
    const entry = this.nodes.get(cue.id);
    const local = t - cue.start;
    const word = t <= cue.end ? entry?.words.get(lastStarted(cue.words, local, (w) => w[1])) : null;
    if (word !== this.word) {
      this.word?.classList.remove("on");
      word?.classList.add("on");
      this.word = word || null;
    }
    if (entry?.segment !== this.segment) {
      this.segment?.classList.remove("now-reading");
      entry?.segment.classList.add("now-reading");
      this.segment = entry?.segment || null;
      if (!this.ui.audio.paused) this.reveal(true);
    }
  }

  /** Bring the current sentence into view; without `always`, only when it is off screen. */
  reveal(always = false) {
    if (!this.segment || !this.ui.follow()) return;
    const box = this.segment.getBoundingClientRect();
    const visible = box.top >= 60 && box.bottom <= innerHeight - 80;
    if (visible && !always) return;
    const smooth = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.segment.scrollIntoView({ block: "center", behavior: smooth ? "smooth" : "auto" });
  }
}

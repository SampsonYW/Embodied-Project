import {caseInfo} from "./conditions.js";
import {concepts, taskTitle, term} from "./vocabulary.js";
import {chartFrameAt, drawJointChart, drawPaths} from "./charts.js";
import {OrbitView} from "./orbit.js";
import {episodeConditions} from "./scene-conditions.js";
import {api, byId, element, explain, tabs, taskName} from "./ui.js";

const cameraNames = {front: "前视", right_wrist: "右腕", left_wrist: "左腕", wrist: "腕部"};
const sources = {eai: "EAI 实机示教", simulation: "仿真记录"};
const viewSources = {
  recorded: ["仿真相机原帧", "评测或采集时直接保存的各路相机画面。"],
  recorded_poses: ["仿真位姿回放", "用这一帧实测的关节角度、方块位置和朝向生成相机画面，沿用本回合的相机安装与图像设置。"],
  verified_poses: ["仿真位姿回放 · 已核对", "这次评测保存了执行指令和轨迹。补齐方块朝向时，逐帧核对了关节、夹爪和方块位置，再按本回合相机设置生成画面。"],
};
const pathNames = {red: "红块", green: "绿块", left_gripper: "左臂夹爪", right_gripper: "右臂夹爪"};
const jointNames = {
  shoulder_pan: "底座旋转", shoulder_lift: "肩部俯仰", elbow_flex: "肘部屈伸",
  wrist_flex: "腕部俯仰", wrist_roll: "腕部旋转", gripper: "夹爪开合",
};
let activePlayer = null;

function emptyMedia(message) {
  return element("p", {class: "empty-state media-empty"}, message);
}

function trajectoryUrl(id) {
  return "/api/trajectory/" + encodeURIComponent(id);
}

function nearestBaselineFrame(timeline, elapsed) {
  const times = timeline.times;
  if (!times.length) return -1;
  const timestamp = times[0] + elapsed;
  if (timestamp > times.at(-1) + 1e-6) return -1;
  const i = frameBefore(times, timestamp);
  return i + 1 < times.length && times[i + 1] - timestamp < timestamp - times[i] ? i + 1 : i;
}

function alignJointStates(timeline, baseline) {
  if (!baseline.states?.length || !baseline.joints?.length || baseline.unit !== timeline.unit) return [];
  const samples = timeline.times.map(t => baseline.states[nearestBaselineFrame(baseline, t - timeline.times[0])]);
  return (timeline.joints || []).map(name => {
    const joint = baseline.joints.indexOf(name);
    return joint < 0 ? null : samples.map(row => row?.[joint]);
  });
}

function jointLabel(field) {
  const name = String(field).replace(/\.pos$/, "");
  const side = name.startsWith("left_") ? "左臂 · " : name.startsWith("right_") ? "右臂 · " : "";
  const label = jointNames[name.replace(/^(left_|right_)/, "")];
  return label ? side + label : String(field);
}

async function readTimeline(id, signal) {
  const data = await api(trajectoryUrl(id), "GET", undefined, signal);
  if (!Array.isArray(data?.times) || data.times.some((t, i, a) =>
    !Number.isFinite(t) || (i > 0 && t < a[i - 1]))) {
    throw new Error("轨迹时间戳缺失或顺序异常");
  }
  return data;
}

function frameBefore(times, time) {
  let lo = 0;
  let hi = times.length - 1;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (times[mid] <= time + 1e-9) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

function frameImage(url, alt, signal) {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const image = new Image();
    image.alt = alt;
    image.decoding = "async";
    image.draggable = false;
    function cleanup() {
      image.onload = null;
      image.onerror = null;
      signal.removeEventListener("abort", abort);
    }
    function abort() {
      cleanup();
      image.removeAttribute("src");
      reject(new DOMException("Aborted", "AbortError"));
    }
    image.onload = async () => {
      try {
        await image.decode();
        if (!signal.aborted) resolve(image);
      } catch (error) {
        reject(error);
      } finally {
        cleanup();
      }
    };
    image.onerror = () => { cleanup(); reject(new Error(alt + "读取失败")); };
    signal.addEventListener("abort", abort, {once: true});
    image.src = url;
  });
}

// Keep the displayed bitmap alive while any camera is fetching or decoding its next frame.
function paintFrame(slot, image, width, height, label) {
  const canvas = slot.surface || document.createElement("canvas");
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  canvas.getContext("2d", {alpha:false}).drawImage(image, 0, 0);
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", label);
  if (slot.content !== canvas) slot.content.replaceWith(canvas);
  slot.content = slot.surface = canvas;
}

async function prepareImage(slot, url, alt, signal) {
  if (slot.key === url) return null;
  try {
    const image = await frameImage(url, alt, signal);
    return () => {
      paintFrame(slot, image, image.naturalWidth, image.naturalHeight, alt);
      slot.key = url;
    };
  } catch (error) {
    if (signal.aborted || slot.content === slot.surface) throw error;
    return () => setMessage(slot, error.message);
  }
}

function setMessage(slot, message) {
  if (slot.key === message) return;
  const node = emptyMedia(message);
  slot.content.replaceWith(node);
  slot.content = node;
  slot.key = message;
}

function cameraView(camera, baseline = false) {
  const tile = element(baseline ? "figure" : "button", {class: "camera-tile"});
  if (!baseline) tile.type = "button";
  const label = element("span", {class: "camera-label"}, cameraNames[camera] || camera);
  const content = emptyMedia("正在读取画面…");
  tile.append(content, label);
  return {camera, tile, label, content, key: "", video: null, start: 0};
}

function releaseVideo(view) {
  clearTimeout(view.loadTimer);
  const video = view.video;
  if (!video) return;
  view.video = null;
  video.pause();
  video.removeAttribute("src");
  video.load();
}

class Player {
  constructor(id, onAnnotation, summary) {
    this.summary=summary;
    this.id = id;
    this.onAnnotation = onAnnotation;
    this.lifetime = new AbortController();
    this.views = new Map();
    this.additions = [];
    this.index = 0;
    this.target = 0;
    this.playing = false;
    this.speed = Number(byId("player-speed").value) || 1;
    this.orbit = {open: false, az: 60, el: 25, zoom: 1};
  }

  listen(node, type, callback, options = {}) {
    node.addEventListener(type, callback, {...options, signal: this.lifetime.signal});
  }

  async load(baselineId) {
    const {signal} = this.lifetime;
    // Catch immediately, since an obsolete primary request can finish before the comparison.
    const other = baselineId && baselineId !== this.id ?
      readTimeline(baselineId, signal).then(data => ({data}), error => ({error})) : null;
    this.data = await readTimeline(this.id, signal);
    if (signal.aborted) return null;
    this.setup();
    await this.present(this.data.live ? this.data.times.length - 1 : 0);
    if (other && !signal.aborted) {
      const result = await other;
      if (signal.aborted) return null;
      if (result.data) {
        this.baseline = result.data;
        this.baselineId = baselineId;
        this.baselineJoints = alignJointStates(this.data, this.baseline);
        this.compare = true;
        this.makeComparisonControl();
        this.arrange();
        await this.present(this.target);
      } else {
        this.status("基线读取失败，" + result.error.message, true);
      }
    }
    return signal.aborted ? null : this.data;
  }

  showMetadata() {
    const d = this.data;
    const title = byId("player-title");
    const row=this.summary;
    const seed=d.seed ?? row?.seed;
    const task=term("tasks",d.task || row?.task);
    if(d.source==="simulation") title.replaceChildren(explain(task.label,task.description)," · ",
      seed==null ? "录制中" : explain("种子 "+seed,concepts.seed));
    else title.replaceChildren(explain(taskTitle(d.title,[d.task]),task.description));
    const info=d.source==="simulation" && (d.case || row?.case) ? caseInfo(d.configured_case || d.perturbation || row?.perturbation || {name:row.case}) : null;
    const method=d.policy || {label:row?.controller_label || d.controller || row?.controller};
    const view=viewSources[d.view_source];
    const meta=[sources[d.source],d.times.length+" 帧",Number.isFinite(d.fps) ? d.fps+" Hz" : null,
      method.label ? explain(method.label,method.description) : null,info ? explain(info.label,info.description) : null,
      view ? explain(...view) : null, d.live ? "录制中" : null].filter(Boolean);
    byId("player-meta").replaceChildren(...meta.flatMap((value,i)=>i ? [" · ",value] : [value]));
  }

  showConditions() {
    const panel=byId("playback-conditions");
    const series=[["本回合",this.data],...(this.compare ? [["对照回合",this.baseline]] : [])]
      .filter(([,data])=>data?.source==="simulation");
    const content=series.flatMap(([label,data])=>{
      const fields=episodeConditions(data);
      if (!fields) return [];
      const name=caseInfo(data.configured_case || data.perturbation || {name:data.case}).label;
      return [element("section",{},element("p",{class:"perturb-caption"},element("strong",{},label),
        " · "+name+(data.seed!=null ? " · 种子 "+data.seed : "")),fields)];
    });
    panel.hidden=!content.length;
    panel.replaceChildren(...(content.length ? [element("h3",{},"开局布局与扰动"),...content] : []));
  }

  setup() {
    const d = this.data;
    this.showMetadata();
    this.toolbar = element("div", {class: "toolbar"});
    document.querySelector(".player-heading").append(this.toolbar);
    this.feedback = element("div", {class: "form-feedback"});
    this.feedback.setAttribute("role", "status");
    byId("camera-grid").before(this.feedback);
    this.additions.push(this.toolbar, this.feedback);
    for (const camera of d.cameras || []) {
      const view = cameraView(camera);
      this.views.set(camera, view);
      this.listen(view.tile, "click", () => this.selectCamera(camera));
      this.setupVideo(view, d.media?.[camera]);
    }
    this.main = this.views.keys().next().value;
    if (this.views.size > 1) {
      const label = element("label", {class: "checkbox-field"}, "主视角");
      this.cameraSelect = element("select");
      this.cameraSelect.setAttribute("aria-label", "主视角");
      for (const key of this.views.keys()) {
        this.cameraSelect.add(new Option(cameraNames[key] || key, key));
      }
      this.listen(this.cameraSelect, "change", () => this.selectCamera(this.cameraSelect.value));
      label.append(this.cameraSelect);
      this.toolbar.append(label);
    }
    if (this.views.size) {
      const download = element("a", {class: "button quiet"}, "导出视频");
      download.href = "/api/trajectory/" + encodeURIComponent(this.id) + "/export.mp4";
      download.download = this.id + ".mp4";
      this.toolbar.append(download);
    }
    this.arrange();
    if (d.live) this.followRecording();
    else this.setupSignals();
    this.setupOrbit();
    this.setupAnnotation();
    this.updateInspector();
    const seek = byId("player-seek");
    seek.max = Math.max(0, d.times.length - 1);
    this.listen(seek, "input", () => this.scrub(Number(seek.value)));
    this.listen(byId("player-prev"), "click", () => this.seek(this.target - 1));
    this.listen(byId("player-next"), "click", () => this.seek(this.target + 1));
    this.listen(byId("player-play"), "click", () => this.playing ? this.pause() : this.play());
    this.listen(byId("player-speed"), "change", event => {
      if (this.playing) {
        const now = performance.now();
        this.anchorPosition = this.playTime(now);
        this.anchorClock = now;
      }
      this.speed = Number(event.target.value) || 1;
      for (const view of this.visibleViews()) if (view.video) view.video.playbackRate = this.speed;
    });
    this.listen(document, "visibilitychange", () => {
      if (document.hidden && this.playing) this.pause();
    });
    this.controls();
  }

  followRecording() {
    const check = element("input", {type: "checkbox", checked: true});
    const label = element("label", {class: "checkbox-field"}, check, "跟随最新帧");
    this.toolbar.append(label);
    this.follow = check;
    this.listen(check, "change", () => {
      if (check.checked) {
        this.pause();
        void this.present(this.data.times.length - 1);
      }
    });
    const {signal} = this.lifetime;
    const refresh = async () => {
      try {
        if (document.hidden) return;
        const next = await readTimeline(this.id, signal);
        if (signal.aborted) return;
        this.data = next;
        if (this.baseline) this.baselineJoints = alignJointStates(next, this.baseline);
        this.showMetadata();
        this.showConditions();
        byId("player-seek").max = Math.max(0, next.times.length - 1);
        if (!next.live) {
          label.remove();
          this.follow = null;
          this.setupSignals();
          this.updateInspector();
          this.status("录制已结束");
        }
        if (check.checked) await this.present(next.times.length - 1);
        else { this.controls(); this.drawSignals(); }
      } catch (error) {
        if (!signal.aborted) this.status("读取录制进度失败，" + error.message, true);
      } finally {
        if (this.data.live && !signal.aborted) this.liveTimer = setTimeout(refresh, 1000);
      }
    };
    this.liveTimer = setTimeout(refresh, 1000);
  }

  status(text, error = false) {
    this.feedback.textContent = text;
    this.feedback.classList.toggle("error", error);
  }

  setupVideo(view, media) {
    if (!media?.url || !Number.isFinite(media.start_s) || media.start_s < 0) return;
    const url = new URL(media.url, location.href);
    if (url.origin !== location.origin) return;
    const video = element("video");
    if (!video.canPlayType("video/mp4")) return;
    video.preload = "auto";
    video.muted = true;
    video.playsInline = true;
    video.disablePictureInPicture = true;
    video.draggable = false;
    video.tabIndex = -1;
    video.setAttribute("aria-label", cameraNames[view.camera] || view.camera);
    video.style.visibility = "hidden";
    view.content.replaceWith(video);
    view.content = view.video = video;
    view.start = media.start_s;
    const sync = () => {
      if (view.video === video && this.visibleViews().includes(view)) this.syncVideo(view, this.index);
    };
    this.listen(video, "loadedmetadata", sync);
    this.listen(video, "loadeddata", sync);
    this.listen(video, "seeked", sync);
    this.listen(video, "waiting", () => {
      if (this.playing && this.nativeMaster() === view) {
        for (const other of this.visibleViews()) if (other !== view) other.video?.pause();
      }
    });
    this.listen(video, "playing", () => {
      if (this.playing && this.nativeMaster() === view) {
        for (const other of this.visibleViews()) if (other !== view) this.syncVideo(other, this.index);
      }
    });
    this.listen(video, "error", () => this.videoFallback(view, video));
    view.loadTimer = setTimeout(() => {
      if (view.video === video && video.readyState < 2) this.videoFallback(view, video);
    }, 8000);
    video.src = url.href;
  }

  videoFallback(view, video) {
    if (view.video !== video || this.lifetime.signal.aborted) return;
    if (view.revealed && video.readyState >= 2) {
      paintFrame(view, video, video.videoWidth, video.videoHeight, cameraNames[view.camera] || view.camera);
    } else {
      setMessage(view, "正在读取逐帧图像…");
    }
    releaseVideo(view);
    if (this.ready && this.visibleViews().includes(view)) void this.present(this.target);
  }

  syncVideo(view, frame) {
    const video = view.video;
    if (!video || video.readyState < 1 || !this.data.times.length) return;
    // Seek just inside this frame, including for slices that start mid-shard.
    const relative = this.data.times[frame] - this.data.times[0];
    const dt = 1 / (this.data.fps || 30);
    const master = this.playing ? this.nativeMaster() : null;
    const clock = master?.video;
    const sameClock = master && master !== view && clock.readyState >= 2 &&
      !clock.seeking && clock.currentTime >= master.start;
    const at = sameClock ? view.start + (clock.currentTime - master.start) :
      view.start + relative + Math.min(0.001, dt / 4);
    if (Number.isFinite(video.duration) && at > video.duration + 0.01) {
      this.videoFallback(view, video);
      return;
    }
    const drift = Math.abs(video.currentTime - at);
    const runVideo = master && (master === view || (!clock.seeking && !clock.paused && clock.readyState >= 3));
    if (!runVideo) video.pause();
    let tolerance = Math.min(dt / 2, 0.012);
    if (master) tolerance = master === view ? Math.max(0.11, 2 * dt) : Math.max(0.045, 1.25 * dt);
    if (!video.seeking && drift > tolerance && !(master === view && view.revealed)) {
      video.currentTime = at;
    } else if (!view.revealed && !video.seeking && video.readyState >= 2) {
      video.style.visibility = "";
      view.revealed = true;
    }
    if (runVideo) {
      video.playbackRate = this.speed;
      if (video.paused && !view.starting) {
        view.starting = true;
        video.play().catch(error => {
          if (error.name !== "AbortError") this.videoFallback(view, video);
        }).finally(() => { view.starting = false; });
      }
    }
  }

  visibleViews() {
    if (!this.main) return [];
    if (this.compare) return [this.views.get(this.main)];
    return [this.views.get(this.main), ...[...this.views.values()].filter(v => v.camera !== this.main)];
  }

  nativeMaster() {
    if (!this.main || this.compare || this.orbit.open) return null;
    for (const view of this.views.values()) if (!view.video) return null;
    return this.views.get(this.main);
  }

  selectCamera(camera) {
    if (camera === this.main || !this.views.has(camera)) return;
    this.main = camera;
    if (this.cameraSelect) this.cameraSelect.value = camera;
    this.arrange();
    void this.present(this.target);
  }

  arrange() {
    this.showConditions();
    const grid = byId("camera-grid");
    const visible = this.visibleViews();
    for (const view of this.views.values()) {
      const title = cameraNames[view.camera] || view.camera;
      const primary = view.camera === this.main;
      view.label.textContent = this.compare ? "本回合 · " + title : title + (primary ? " · 主视角" : "");
      view.tile.setAttribute("aria-pressed", String(primary));
      view.tile.setAttribute("aria-label", primary ? "主视角 " + title : "将" + title + "设为主视角");
      if (!visible.includes(view)) view.video?.pause();
    }
    const tiles = visible.map(view => view.tile);
    if (this.compare && this.main) {
      this.comparison = cameraView(this.main, true);
      this.comparison.label.textContent = "基线 · " + (cameraNames[this.main] || this.main);
      tiles.push(this.comparison.tile);
    }
    grid.classList.toggle("paired", !!this.compare);
    grid.replaceChildren(...(tiles.length ? tiles : [emptyMedia("这条轨迹缺少相机帧和完整场景位姿，只能查看下方的关节与空间轨迹。")]));
    grid.hidden = false;
    this.ready = true;
  }

  makeComparisonControl() {
    const label = element("label", {class: "checkbox-field"});
    const check = element("input");
    check.type = "checkbox";
    check.checked = true;
    label.title = this.baseline.title || this.baselineId;
    label.append(check, document.createTextNode("对照基线"));
    this.toolbar.append(label);
    this.listen(check, "change", () => {
      this.compare = check.checked;
      this.arrange();
      void this.present(this.target);
    });
  }

  baselineImage(elapsed, signal) {
    const data = this.baseline;
    const slot = this.comparison;
    if (!data.cameras?.includes(this.main)) {
      return () => setMessage(slot, "基线未记录该视角");
    }
    const i = nearestBaselineFrame(data, elapsed);
    if (i < 0) return () => setMessage(slot, "基线已结束");
    const url = trajectoryUrl(this.baselineId) + "/frame/" + i + "/" + encodeURIComponent(this.main);
    return prepareImage(slot, url, "基线第 " + (i + 1) + " 帧", signal);
  }

  async present(frame) {
    const times = this.data.times;
    if (!times.length || this.lifetime.signal.aborted) return;
    frame = Math.min(times.length - 1, Math.max(0, frame));
    this.target = frame;
    this.queuedSeek = null;
    this.pending?.abort();
    const request = new AbortController();
    this.pending = request;
    const {signal} = request;
    const visible = this.visibleViews();
    const root = trajectoryUrl(this.id) + "/frame/" + frame + "/";
    const loads = visible.filter(view => !view.video).map(view =>
      prepareImage(view, root + encodeURIComponent(view.camera), (cameraNames[view.camera] || view.camera) +
        "第 " + (frame + 1) + " 帧", signal));
    if (this.compare && this.comparison) loads.push(this.baselineImage(times[frame] - times[0], signal));
    if (this.orbit.open) loads.push(this.prepareOrbit(frame, signal));
    const grid = byId("camera-grid");
    grid.setAttribute("aria-busy", "true");
    try {
      const updates = await Promise.all(loads);
      if (signal.aborted || this.lifetime.signal.aborted || (this.queuedSeek != null && this.queuedSeek !== frame)) return;
      for (const update of updates) if (update) update();
      this.index = frame;
      if (this.frameIssue) {
        this.frameIssue = false;
        this.status("");
      }
      for (const view of visible) if (view.video) this.syncVideo(view, frame);
      this.controls();
      this.drawSignals();
    } catch (error) {
      if (!signal.aborted) {
        this.frameIssue = true;
        this.status("无法显示该帧，" + error.message, true);
      }
    } finally {
      if (this.pending === request) {
        this.pending = null;
        grid.setAttribute("aria-busy", "false");
        if (this.queuedSeek != null && this.queuedSeek !== frame && !this.lifetime.signal.aborted) {
          void this.present(this.queuedSeek);
        } else if (this.orbitDirty && !this.lifetime.signal.aborted) {
          this.orbitDirty = false;
          this.refreshOrbit();
        }
      }
    }
  }

  controls() {
    const times = this.data.times;
    const last = times.length - 1;
    byId("player-prev").disabled = this.index <= 0;
    byId("player-next").disabled = this.index >= last;
    byId("player-seek").disabled = last < 1;
    byId("player-speed").disabled = last < 1;
    const play = byId("player-play");
    play.disabled = last < 1;
    play.textContent = this.playing ? "暂停" : "播放";
    play.setAttribute("aria-pressed", String(this.playing));
    if (last < 0) {
      byId("player-time").textContent = "暂无帧";
      return;
    }
    const time = (times[this.index] - times[0]).toFixed(2);
    const end = (times[last] - times[0]).toFixed(2);
    byId("player-seek").value = this.index;
    byId("player-seek").setAttribute("aria-valuetext", `第 ${this.index + 1} 帧，${time} 秒`);
    byId("player-time").textContent = `${time} / ${end} s · ${this.index + 1}/${times.length}`;
  }

  playTime(now) {
    const master = this.nativeMaster();
    if (master) {
      // Follow the actual decoded clip instead of letting charts run ahead of a buffering video.
      const video = master.video;
      this.anchorPosition = video.readyState >= 2 && !video.seeking && video.currentTime >= master.start ?
        this.data.times[0] + video.currentTime - master.start : this.data.times[this.index];
      this.anchorClock = now;
    }
    return this.anchorPosition + (now - this.anchorClock) * this.speed / 1000;
  }

  play() {
    const times = this.data.times;
    if (times.length < 2) return;
    if (this.follow) this.follow.checked = false;
    const from = this.target >= times.length - 1 ? 0 : this.target;
    for (const view of this.visibleViews()) if (view.video) this.syncVideo(view, from);
    this.playing = true;
    this.anchorClock = performance.now();
    this.anchorPosition = times[from];
    void this.present(from);
    const tick = now => {
      if (!this.playing) return;
      const time = this.playTime(now);
      const current = this.data.times;
      const frame = frameBefore(current, time);
      if (!this.pending && frame !== this.index) void this.present(frame);
      if (!this.pending && time >= current.at(-1) && this.index === current.length - 1) {
        this.pause();
        return;
      }
      this.animation = requestAnimationFrame(tick);
    };
    this.animation = requestAnimationFrame(tick);
    this.controls();
  }

  pause() {
    this.playing = false;
    cancelAnimationFrame(this.animation);
    this.queuedSeek = null;
    this.pending?.abort();
    this.target = this.index;
    for (const view of this.views.values()) view.video?.pause();
    for (const view of this.visibleViews()) if (view.video) this.syncVideo(view, this.index);
    this.controls();
  }

  seek(frame) {
    if (this.follow) this.follow.checked = false;
    this.pause();
    void this.present(frame);
  }

  scrub(frame) {
    if (this.follow) this.follow.checked = false;
    if (this.playing) this.pause();
    // Keep only the most recent drag position while a set of frames is decoding.
    if (this.pending && !this.pending.signal.aborted) {
      this.queuedSeek = this.target = frame;
    } else {
      void this.present(frame);
    }
  }

  updateInspector() {
    const entries = [];
    if (this.data.joints?.length) entries.push(["关节曲线", byId("joint-panel")]);
    if (Object.keys(this.paths || {}).length) entries.push(["空间路径", byId("path-panel")]);
    if (this.data.orbit) entries.push(["三维场景", byId("orbit-panel")]);
    entries.push(["回合标注", byId("annotation-panel")]);
    byId("inspector").hidden = false;
    tabs(byId("inspection-tabs"), entries, this.inspection || (this.data.live ? "annotation-panel" : "joint-panel"), id => {
      this.inspection = id;
      const orbit = id === "orbit-panel";
      const needsFrame = orbit !== this.orbit.open;
      this.orbit.open = orbit;
      if (needsFrame) void this.present(this.target);
      this.drawSignals();
    });
  }

  setupSignals() {
    const select = byId("joint-select");
    const joints = this.data.joints || [];
    select.replaceChildren(...joints.map((joint, i) => {
      const option = new Option(jointLabel(joint), String(i));
      option.title = String(joint);
      return option;
    }));
    select.disabled = !joints.length;
    byId("joint-chart").hidden = !joints.length;
    this.listen(select, "change", () => this.drawSignals());
    const chart = byId("joint-chart");
    if (joints.length) {
      this.jointReadout = element("p", {class: "series-legend"});
      chart.after(this.jointReadout);
      this.additions.push(this.jointReadout);
    }
    chart.style.cursor = "crosshair";
    this.listen(chart, "click", event => {
      const frame = chartFrameAt(chart, this.data.times, event.clientX);
      if (frame >= 0) this.seek(frame);
    });
    this.paths = Object.fromEntries(Object.entries(this.data.paths || {}).map(
      ([key, points]) => [pathNames[key] || key, points]));
    this.pathCanvas = byId("path-chart");
    if (typeof ResizeObserver !== "undefined") {
      this.resize = new ResizeObserver(() => this.drawSignals());
      this.resize.observe(chart);
      if (this.pathCanvas) this.resize.observe(this.pathCanvas);
    } else {
      this.listen(window, "resize", () => this.drawSignals());
    }
  }

  drawSignals() {
    if (this.lifetime.signal.aborted) return;
    if (this.inspection === "joint-panel" && this.data.joints?.length) {
      const joint = Number(byId("joint-select").value);
      const baseline = this.compare ? this.baselineJoints?.[joint] : null;
      drawJointChart(byId("joint-chart"), this.data, joint, this.index, baseline);
      const readout = [];
      for (const [key, title] of [["states", "实测"], ["actions", "指令"], ["executed", "执行"]]) {
        const value = this.data[key]?.[this.index]?.[joint];
        if (Number.isFinite(value)) readout.push(title + " " + Number(value.toPrecision(5)));
      }
      if (Number.isFinite(baseline?.[this.index])) readout.push("基线实测 " + Number(baseline[this.index].toPrecision(5)));
      if (readout.length && this.data.unit) readout.push(this.data.unit);
      const transition = this.index - 1;
      if (Number.isFinite(this.data.rewards?.[transition])) {
        readout.push("上一步奖励 " + this.data.rewards[transition]);
        if (this.data.terminated?.[transition]) readout.push("任务终止");
        if (this.data.truncated?.[transition]) readout.push("回合截断");
      }
      this.jointReadout.textContent = readout.join(" · ");
    }
    if (this.inspection === "path-panel") drawPaths(this.pathCanvas, this.paths, this.index);
  }

  setupOrbit() {
    if (!this.data.orbit) return;
    const body = byId("orbit-view");
    const port = element("div");
    port.style.touchAction = "none";
    port.style.cursor = "grab";
    port.tabIndex = 0;
    port.setAttribute("role", "group");
    port.setAttribute("aria-label", "三维观察窗，用方向键旋转，用加减号缩放");
    this.orbit.content = emptyMedia("正在读取场景…");
    port.append(this.orbit.content);
    const tools = element("div", {class: "toolbar"});
    const hint = element("span", {class: "hint"}, "拖动旋转，滚轮缩放");
    tools.append(hint);
    for (const [text, adjust] of [["放大", () => this.orbit.zoom *= 1.2],
      ["缩小", () => this.orbit.zoom /= 1.2],
      ["复位视角", () => Object.assign(this.orbit, {az: 60, el: 25, zoom: 1})]]) {
      const button = element("button", {class: "button quiet"}, text);
      button.type = "button";
      this.listen(button, "click", () => this.rotate(adjust));
      tools.append(button);
    }
    body.replaceChildren(port, tools);
    let drag = null;
    this.listen(port, "pointerdown", event => {
      if (!event.isPrimary || event.button !== 0) return;
      drag = {x: event.clientX, y: event.clientY};
      port.setPointerCapture(event.pointerId);
      port.style.cursor = "grabbing";
    });
    this.listen(port, "pointermove", event => {
      if (!drag) return;
      this.rotate(() => {
        this.orbit.az -= (event.clientX - drag.x) * 0.5;
        this.orbit.el += (event.clientY - drag.y) * 0.4;
      });
      drag = {x: event.clientX, y: event.clientY};
    });
    this.listen(port, "lostpointercapture", () => {
      drag = null;
      port.style.cursor = "grab";
    });
    this.listen(port, "wheel", event => {
      event.preventDefault();
      this.rotate(() => this.orbit.zoom *= Math.exp(-Math.sign(event.deltaY) * 0.11));
    }, {passive: false});
    this.listen(port, "keydown", event => {
      const adjustments = {
        ArrowLeft: () => this.orbit.az -= 8, ArrowRight: () => this.orbit.az += 8,
        ArrowUp: () => this.orbit.el += 5, ArrowDown: () => this.orbit.el -= 5,
        "+": () => this.orbit.zoom *= 1.2, "-": () => this.orbit.zoom /= 1.2,
      };
      if (!adjustments[event.key]) return;
      event.preventDefault();
      this.rotate(adjustments[event.key]);
    });
  }

  rotate(adjust) {
    adjust();
    this.orbit.el = Math.max(5, Math.min(85, this.orbit.el));
    this.orbit.az = (this.orbit.az % 360 + 360) % 360;
    this.orbit.zoom = Math.max(0.35, Math.min(3, this.orbit.zoom));
    this.refreshOrbit();
  }

  async prepareOrbit(frame, signal) {
    const root = trajectoryUrl(this.id);
    if (!this.meshRequest) {
      this.meshRequest = api(root + "/scene", "GET", undefined, this.lifetime.signal).then(mesh => {
        if (this.lifetime.signal.aborted) return null;
        this.mesh = new OrbitView(element("canvas"), mesh);
        return this.mesh;
      }).catch(() => null);
    }
    const mesh = await this.meshRequest;
    if (signal.aborted) return null;
    if (mesh && !mesh.gl.isContextLost()) {
      let poses;
      if (frame !== mesh.frame) {
        const response = await fetch(root + "/poses/" + frame, {signal});
        if (!response.ok) throw Error("无法读取三维位姿");
        poses = new Float32Array(await response.arrayBuffer());
      }
      return () => {
        if (poses) mesh.setFrame(frame, poses);
        mesh.draw(this.orbit);
        if (this.orbit.content !== mesh.canvas) this.orbit.content.replaceWith(mesh.canvas);
        this.orbit.content = mesh.canvas;
      };
    }
    const {az, el, zoom} = this.orbit;
    const query = new URLSearchParams({az: az.toFixed(2), el: el.toFixed(2), zoom: zoom.toFixed(3)});
    return prepareImage(this.orbit, root + "/frame/" + frame + "/orbit?" + query, "三维场景第 " + (frame + 1) + " 帧", signal);
  }

  refreshOrbit() {
    if (this.orbitAnimation || !this.orbit.open) return;
    this.orbitAnimation = requestAnimationFrame(now => {
      this.orbitAnimation = 0;
      if (this.mesh?.frame === this.index && this.orbit.content === this.mesh.canvas && this.mesh.draw(this.orbit)) return;
      if (this.pending) this.orbitDirty = true;
      else void this.present(this.playing ? frameBefore(this.data.times, this.playTime(now)) : this.index);
    });
  }

  setupAnnotation() {
    const form = byId("annotation-form");
    const favorite = byId("annotation-favorite");
    const tags = byId("annotation-tags");
    const note = byId("annotation-note");
    const submit = form.querySelector('[type="submit"]');
    for (const field of form.elements) field.disabled = false;
    favorite.checked = !!this.data.annotation?.favorite;
    tags.value = (this.data.annotation?.tags || []).join("，");
    note.value = this.data.annotation?.note || "";
    note.maxLength = 5000;
    const feedback = element("p", {class: "form-feedback"});
    feedback.setAttribute("role", "status");
    form.append(feedback);
    this.additions.push(feedback);
    this.listen(form, "submit", async event => {
      event.preventDefault();
      submit.disabled = true;
      feedback.classList.remove("error");
      feedback.textContent = "正在保存…";
      const annotation = {favorite: favorite.checked, note: note.value,
        tags: [...new Set(tags.value.split(/[,，、\n]/).map(t => t.trim()).filter(Boolean))]};
      try {
        const saved = await api(trajectoryUrl(this.id) + "/annotation", "PUT", annotation, this.lifetime.signal);
        if (this.lifetime.signal.aborted) return;
        this.data.annotation = saved || annotation;
        feedback.textContent = "标注已保存";
        try {
          await this.onAnnotation(this.id, this.data.annotation);
        } catch (error) {
          if (!this.lifetime.signal.aborted) feedback.textContent = "标注已保存，列表刷新失败，" + error.message;
        }
      } catch (error) {
        if (!this.lifetime.signal.aborted) {
          feedback.textContent = "标注保存失败，" + error.message;
          feedback.classList.add("error");
        }
      } finally {
        if (!this.lifetime.signal.aborted) submit.disabled = false;
      }
    });
  }

  destroy() {
    this.lifetime.abort();
    clearTimeout(this.liveTimer);
    this.pending?.abort();
    this.pending = null;
    cancelAnimationFrame(this.animation);
    cancelAnimationFrame(this.orbitAnimation);
    this.resize?.disconnect();
    this.mesh?.close();
    for (const view of this.views.values()) releaseVideo(view);
    for (const node of this.additions) node.remove();
  }
}

export function closePlayer() {
  activePlayer?.destroy();
  activePlayer = null;
  byId("player-title").textContent = "选择回合";
  byId("player-meta").replaceChildren();
  byId("playback-conditions").hidden = true;
  byId("playback-conditions").replaceChildren();
  byId("camera-grid").classList.remove("paired");
  byId("camera-grid").hidden = false;
  byId("camera-grid").replaceChildren(emptyMedia("选取轨迹以查看画面"));
  byId("camera-grid").setAttribute("aria-busy", "false");
  byId("player-play").textContent = "播放";
  byId("player-play").setAttribute("aria-pressed", "false");
  byId("player-time").textContent = "—";
  byId("player-seek").max = 0;
  byId("player-seek").value = 0;
  byId("player-seek").removeAttribute("aria-valuetext");
  for (const id of ["player-prev", "player-play", "player-next", "player-seek", "player-speed", "joint-select"]) {
    byId(id).disabled = true;
  }
  byId("joint-select").replaceChildren();
  byId("joint-chart").hidden = true;
  byId("inspector").hidden = true;
  byId("inspection-tabs").replaceChildren();
  for (const pane of document.querySelectorAll(".inspector-pane")) pane.hidden = true;
  byId("orbit-view").replaceChildren();
  const form = byId("annotation-form");
  form.reset();
  for (const field of form.elements) field.disabled = true;
}

/** Open a recorded timeline. A newer call or closePlayer cancels stale reads and playback. */
export async function openPlayer(id, {baseline = null, summary, onAnnotation = () => {}} = {}) {
  closePlayer();
  const player = new Player(id, onAnnotation, summary);
  activePlayer = player;
  byId("player-title").textContent = "正在读取回合…";
  byId("camera-grid").replaceChildren(emptyMedia("正在读取轨迹…"));
  try {
    return await player.load(baseline);
  } catch (error) {
    if (activePlayer === player) {
      closePlayer();
      byId("player-title").textContent = "回合读取失败";
      byId("camera-grid").replaceChildren(emptyMedia(error.message));
    }
    return null;
  }
}

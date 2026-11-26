/** Canvas views of recorded values. All coordinates below are in CSS pixels. */
const palette = ["#087969", "#b65a18", "#386cb5", "#8055a4", "#a13c68", "#5c7326"];

function numberLabel(value) {
  if (!Number.isFinite(value)) return "—";
  if (Math.abs(value) < 1e-12) return "0";
  if (Math.abs(value) >= 1e5 || Math.abs(value) < 1e-3) {
    return value.toExponential(1).replace(".0e", "e").replace("e+", "e");
  }
  return String(Number(value.toPrecision(4)));
}

function surface(canvas, summary) {
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", summary);
  const rect = canvas.getBoundingClientRect();
  const width = canvas.clientWidth || rect.width;
  const height = canvas.clientHeight || rect.height;
  if (width < 1 || height < 1) return null;
  const ratio = window.devicePixelRatio || 1;
  const bitmapWidth = Math.max(1, Math.round(width * ratio));
  const bitmapHeight = Math.max(1, Math.round(height * ratio));
  if (canvas.width !== bitmapWidth) canvas.width = bitmapWidth;
  if (canvas.height !== bitmapHeight) canvas.height = bitmapHeight;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.setTransform(bitmapWidth / width, 0, 0, bitmapHeight / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const css = getComputedStyle(canvas);
  const color = (key, fallback) => css.getPropertyValue(key).trim() || fallback;
  const font = css.fontFamily || 'system-ui, "Microsoft YaHei", sans-serif';
  ctx.font = `13px ${font}`;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  return {
    ctx, width, height, font,
    ink: color("--ink", "#172d31"),
    muted: color("--muted", "#54696b"),
    grid: color("--line", "#d8e1df"),
    colors: palette.map((value, i) => color(`--chart-${i + 1}`, value)),
  };
}

function empty(s, message) {
  s.ctx.fillStyle = s.muted;
  s.ctx.textAlign = "center";
  s.ctx.textBaseline = "middle";
  s.ctx.fillText(message, s.width / 2, s.height / 2, s.width - 10);
}

function header(s, title, series) {
  const {ctx} = s;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillStyle = s.ink;
  ctx.fillText(title, 4, 14, s.width - 8);
  let x = 4 + ctx.measureText(title).width + 20;
  let y = 14;
  for (const line of series) {
    const itemWidth = 25 + ctx.measureText(line.label).width;
    if (x + itemWidth > s.width - 4) {
      y += 20;
      x = 4;
    }
    ctx.beginPath();
    ctx.strokeStyle = line.color;
    ctx.lineWidth = 2.5;
    ctx.setLineDash(line.dash || []);
    ctx.moveTo(x, y);
    ctx.lineTo(x + 15, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = s.muted;
    ctx.fillText(line.label, x + 21, y, Math.max(1, s.width - x - 22));
    x += itemWidth + 13;
  }
  return y + 16;
}

function bounds(values, padding) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const value of values) {
    if (Number.isFinite(value)) {
      lo = Math.min(lo, value);
      hi = Math.max(hi, value);
    }
  }
  if (!Number.isFinite(lo)) return null;
  const extra = hi > lo ? (hi - lo) * padding : Math.max(Math.abs(lo) * 0.06, 0.01);
  return [lo - extra, hi + extra];
}

function ticks([lo, hi], count, integers = false) {
  const rough = (hi - lo) / Math.max(1, count);
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const factor = [1, 2, 2.5, 5, 10].find(x => x * magnitude >= rough);
  let step = factor * magnitude;
  if (integers) step = Math.max(1, Math.ceil(step));
  const result = [];
  for (let i = Math.ceil(lo / step - 1e-10); i <= Math.floor(hi / step + 1e-10); i++) {
    result.push(i * step);
  }
  return result;
}

function plotArea(s, top) {
  const left = s.width > 300 ? 54 : 43;
  return {left, top, width: Math.max(1, s.width - left - 21), height: Math.max(1, s.height - top - 27)};
}

function axes(s, area, xr, yr, suffix, integers=false, ySuffix="") {
  const {ctx} = s;
  const {left, top, width, height} = area;
  const bottom = top + height;
  const x = t => left + width * (t - xr[0]) / (xr[1] - xr[0]);
  const y = value => bottom - height * (value - yr[0]) / (yr[1] - yr[0]);
  ctx.fillStyle = s.muted;
  ctx.strokeStyle = s.grid;
  ctx.lineWidth = 1;
  ctx.setLineDash([]);
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const value of ticks(yr, Math.max(2, Math.min(5, Math.floor(height / 32))))) {
    const py = y(value);
    ctx.beginPath();
    ctx.moveTo(left, py);
    ctx.lineTo(left + width, py);
    ctx.stroke();
    ctx.fillText(numberLabel(value)+ySuffix, left - 7, py, left - 9);
  }
  ctx.beginPath();
  ctx.moveTo(left, top);
  ctx.lineTo(left, bottom);
  ctx.lineTo(left + width, bottom);
  ctx.stroke();
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const value of ticks(xr, Math.max(2, Math.min(8, Math.floor(width / 68))), integers)) {
    const px = x(value);
    ctx.beginPath();
    ctx.moveTo(px, bottom);
    ctx.lineTo(px, bottom + 4);
    ctx.stroke();
    const label = numberLabel(value) + suffix;
    const half = ctx.measureText(label).width / 2;
    const center = Math.max(half, Math.min(s.width - half - 1, px));
    ctx.fillText(label, center, bottom + 8);
  }
  return {x, y};
}

function marker(ctx, x, y, color, radius = 3) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fillStyle = color;
  ctx.fill();
}

function linePlot(s, coords, xs, ys, style) {
  const {ctx} = s;
  let previous = null;
  ctx.strokeStyle = style.color;
  ctx.lineWidth = style.width || 2;
  ctx.setLineDash(style.dash || []);
  ctx.beginPath();
  for (let i = 0; i < xs.length; i++) {
    if (!Number.isFinite(xs[i])) {
      previous = null;
      continue;
    }
    const px = coords.x(xs[i]);
    // The last action still applies until the terminal observation's timestamp.
    if (previous !== null && style.stepped) ctx.lineTo(px, previous);
    if (!Number.isFinite(ys[i])) {
      previous = null;
      continue;
    }
    const py = coords.y(ys[i]);
    if (previous === null) {
      ctx.moveTo(px, py);
    } else {
      ctx.lineTo(px, py);
    }
    previous = py;
  }
  ctx.stroke();
  ctx.setLineDash([]);
}

/** Times must be ordered. Targets are shown as zero-order holds in their recorded units. */
export function drawJointChart(canvas, timeline, jointIndex, frameIndex, baseline = null) {
  const times = timeline?.times || [];
  const active = Math.max(0, Math.min(times.length - 1, frameIndex || 0));
  const unit = timeline?.unit || "记录单位";
  const s = surface(canvas, "关节实测、指令和执行目标曲线");
  if (!s) return;
  const series = [
    {rows: timeline?.actions, label: "指令", color: s.colors[1], width: 2.8, stepped: true, dash: [7, 4]},
    {rows: timeline?.executed, label: "执行", color: s.colors[2], stepped: true, dash: [2, 4]},
    {rows: timeline?.states, label: "实测", color: s.colors[0]},
  ].map(line => ({...line, values: (line.rows || []).map(row => row?.[jointIndex])}))
    .filter(line => line.values.some(Number.isFinite));
  if (baseline?.some(Number.isFinite)) {
    series.unshift({label:"基线实测", color:s.colors[3], dash:[7, 4], values:baseline});
  }
  const xr = bounds(times, 0);
  const yr = bounds(series.flatMap(line => line.values), 0.08);
  if (!xr || !yr) {
    empty(s, "此轨迹没有对应的关节记录");
    return;
  }
  const area = plotArea(s, header(s, `关节位置（${unit}）`, [...series].reverse()));
  const coords = axes(s, area, xr, yr, " s");
  for (const line of series) linePlot(s, coords, times, line.values, line);
  if (!Number.isFinite(times[active])) return;
  const px = coords.x(times[active]);
  s.ctx.beginPath();
  s.ctx.strokeStyle = s.muted;
  s.ctx.lineWidth = 1;
  s.ctx.setLineDash([3, 4]);
  s.ctx.moveTo(px, area.top);
  s.ctx.lineTo(px, area.top + area.height);
  s.ctx.stroke();
  s.ctx.setLineDash([]);
  const details = [];
  for (const line of series) {
    const value = line.values[active];
    if (Number.isFinite(value)) {
      marker(s.ctx, px, coords.y(value), line.color);
      details.push(line.label + " " + numberLabel(value));
    }
  }
  canvas.setAttribute("aria-label", `关节曲线，${numberLabel(times[active])} 秒，${details.join("，")}，单位 ${unit}`);
}

/** Convert a browser pointer position to the closest recorded sample, including end frames. */
export function chartFrameAt(canvas, times, clientX) {
  if (!times?.length || !Number.isFinite(clientX)) return -1;
  if (times.length === 1) return 0;
  const rect = canvas.getBoundingClientRect();
  const width = canvas.clientWidth || rect.width;
  if (rect.width <= 0 || !Number.isFinite(times[0]) || !Number.isFinite(times.at(-1))) return -1;
  const area = plotArea({width, height: 1}, 0);
  const px = (clientX - rect.left) * width / rect.width;
  const fraction = Math.max(0, Math.min(1, (px - area.left) / area.width));
  const time = times[0] + fraction * (times.at(-1) - times[0]);
  let lo = 0;
  let hi = times.length - 1;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (times[mid] < time) lo = mid + 1;
    else hi = mid;
  }
  return lo > 0 && time - times[lo - 1] <= times[lo] - time ? lo - 1 : lo;
}

/** Draw a trainer-defined scalar at its original reported steps. */
export function drawMetrics(canvas, rows, name, info) {
  const label=info.label, suffix=info.format==="percent" ? "%" : "";
  const scale=suffix ? 100 : 1;
  const s = surface(canvas, name ? `训练指标 ${label}` : "训练指标");
  if (!s) return;
  const points = (rows || []).filter(row => Number.isFinite(row.step) && Number.isFinite(row.metrics?.[name]))
    .sort((a, b) => a.step - b.step);
  if (!points.length) {
    empty(s, "尚无该指标的记录");
    return;
  }
  const xs = points.map(row => row.step);
  const ys = points.map(row => scale*row.metrics[name]);
  const area = plotArea(s, header(s, label, []));
  const coords = axes(s, area, bounds(xs, 0), bounds(ys, 0.08), " 步",true,suffix);
  linePlot(s, coords, xs, ys, {color: s.colors[0]});
  const last = points.at(-1);
  const value = ys.at(-1);
  marker(s.ctx, coords.x(last.step), coords.y(value), s.colors[0]);
  canvas.setAttribute("aria-label", `${label} 曲线，第 ${last.step} 步记录值为 ${numberLabel(value)}${suffix}`);
}

/** Draw XY projections from world-space metres, using the same length scale on both axes. */
export function drawPaths(canvas, paths, frameIndex) {
  const s = surface(canvas, "世界坐标系桌面 XY 轨迹，单位米");
  if (!s) return;
  const series = Object.entries(paths || {})
    .filter(([, points]) => Array.isArray(points) &&
      points.some(p => Number.isFinite(p?.[0]) && Number.isFinite(p?.[1])))
    .map(([label, points], i) => ({label, points, color: s.colors[i % s.colors.length]}));
  if (!series.length) {
    empty(s, "此轨迹没有空间位姿记录");
    return;
  }
  const area = plotArea(s, header(s, "桌面 XY（m）", series));
  const points = series.flatMap(line => line.points)
    .filter(p => Number.isFinite(p?.[0]) && Number.isFinite(p?.[1]));
  const xr = bounds(points.map(p => p[0]), 0.08);
  const yr = bounds(points.map(p => p[1]), 0.08);
  const metresPerPixel = Math.max((xr[1] - xr[0]) / area.width, (yr[1] - yr[0]) / area.height);
  function centered(range, pixels) {
    const mid = (range[0] + range[1]) / 2;
    const extent = pixels * metresPerPixel / 2;
    return [mid - extent, mid + extent];
  }
  const coords = axes(s, area, centered(xr, area.width), centered(yr, area.height), " m");
  const details = [];
  for (const line of series) {
    const xs = line.points.map(p => p?.[0]);
    const ys = line.points.map(p => p?.[1]);
    const i = Math.min(line.points.length - 1, Math.max(0, frameIndex || 0));
    s.ctx.globalAlpha = 0.24;
    linePlot(s, coords, xs, ys, line);
    s.ctx.globalAlpha = 1;
    linePlot(s, coords, xs.slice(0, i + 1), ys.slice(0, i + 1), line);
    if (Number.isFinite(xs[i]) && Number.isFinite(ys[i])) {
      marker(s.ctx, coords.x(xs[i]), coords.y(ys[i]), line.color, 4);
      details.push(`${line.label}（${numberLabel(xs[i])}, ${numberLabel(ys[i])}）`);
    }
  }
  canvas.setAttribute("aria-label", `世界坐标 XY 轨迹，单位米，${details.join("，")}`);
}

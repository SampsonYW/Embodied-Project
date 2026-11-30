import {caseInfo} from "./conditions.js";
import {formatCell, shortId, taskTitle} from "./vocabulary.js";
import {api, byId, element as el, notice, option, revealDirectorySelection, taskName} from "./ui.js";
import {closePlayer, openPlayer} from "./player.js";

const sourceLabels = {eai:"实机示教", simulation:"仿真轨迹"};

export function createLibrary(catalog) {
  const list = byId("trajectory-list");
  const search = byId("trajectory-search"), source = byId("trajectory-source"), task = byId("trajectory-task");
  const favorite = byId("trajectory-favorite");
  const back = byId("back-to-report");
  let rows = [], selected = null, sequence = 0;
  source.append(...Object.entries(sourceLabels).map(([id, label]) => option(id, label)));
  task.append(...catalog.tasks.map(item => option(item.id, taskName(item.id))));

  function rowTitle(row) {
    return row.seed == null ? (row.source==="simulation" ? taskName(row.task)+" · 录制中" : taskTitle(row.title,[row.task])) : taskName(row.task) + " · 种子 " + row.seed;
  }
  function condition(row) {
    return row.case ? caseInfo(row.configured_case || row.perturbation || {name:row.case}) : null;
  }
  function visibleRows() {
    const query = search.value.trim().toLowerCase();
    return rows.filter(r => (!source.value || source.value === r.source) && (!task.value || task.value === r.task)
      && (!favorite.checked || r.favorite) && [rowTitle(r), r.title, r.id, r.run_title, condition(r)?.label, r.controller_label || r.controller, ...(r.tags || [])]
        .join(" ").toLowerCase().includes(query));
  }

  function draw() {
    const items = visibleRows();
    byId("trajectory-count").textContent = String(items.length);
    list.replaceChildren(...items.map(row => {
      const info=condition(row);
      const secondary = [row.run_title ? taskTitle(row.run_title,[row.task]) : sourceLabels[row.source], info?.label,
        row.grid?.some(n=>n>1) && formatCell(row.cell),row.controller_label || row.controller, row.run ? "#"+shortId(row.run) : null,
        row.frames != null ? row.frames+" 帧" : null,
        row.favorite ? "已收藏" : null].filter(Boolean);
      const link = el("a", {class:"list-item", href:"#trajectory/"+encodeURIComponent(row.id)},
        el("strong", {class:"list-title"}, rowTitle(row)), el("small", {}, secondary.join(" · ")));
      if (info) link.title = info.description;
      if (row.id === selected) link.setAttribute("aria-current", "true");
      return link;
    }));
    if (!items.length) list.append(el("p", {class:"empty-state compact"}, "没有符合条件的轨迹"));
  }

  for (const input of [source, task, favorite, search]) input.addEventListener("input", draw);
  return {
    async open(id, baseline, report, entering) {
      const current = ++sequence;
      back.hidden = !report;
      if (report) back.href = "#results/" + encodeURIComponent(report);
      if (entering || !rows.length || id && !rows.some(r => r.id === id)) {
        const fresh = await api("/api/trajectories");
        if (current !== sequence) return;
        rows = fresh;
      }
      if (entering && id && rows.some(row => row.id === id) && !visibleRows().some(row => row.id === id)) {
        search.value = source.value = task.value = "";
        favorite.checked = false;
      }
      const requested = id || selected;
      selected = rows.some(row => row.id === requested) ? requested : visibleRows()[0]?.id;
      if (id && selected !== id) {
        baseline = null;
        back.hidden = true;
        notice(selected ? "该轨迹当前不可用，已打开目录中的第一条轨迹。" : "该轨迹当前不可用。");
      }
      draw();
      revealDirectorySelection(list);
      if (!selected) { closePlayer(); return; }
      await openPlayer(selected, {baseline, summary:rows.find(row=>row.id===selected), onAnnotation:(key, annotation) => {
        const row = rows.find(r => r.id === key);
        if (row) Object.assign(row, annotation);
        draw();
      }});
    },
    close() { sequence++; closePlayer(); },
  };
}

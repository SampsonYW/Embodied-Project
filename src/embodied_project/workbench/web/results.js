import {api, byId, button, element as el, explain, field, recordingLinks, runDirectory, select, shortDate,
  stateBadge, tabs} from "./ui.js";
import {caseInfo, caseOptions, configuredCase} from "./conditions.js";
import {activeState, compactNumber, concepts, fieldInfo, formatCell, formatReading, recordedPolicy, kindName, outcomeInfo, reasonName, runTitle, shortId, taskName, term, uniq} from "./vocabulary.js";
import {evaluationMethod} from "./report-method.js";
import {pairEpisodes} from "./report-pairing.js";
import {episodeConditions, episodePreview, reportConditions} from "./scene-conditions.js";

const valid = (row) => row && (row.status === "success" || row.status === "failure");
const reportPath = (id) => `/api/runs/${encodeURIComponent(id)}`;
const percent = (wins, count) => count ? `${Number((100 * wins / count).toFixed(1))}%` : "—";

function action(label, callback, style = "quiet") {
  return button(label, (event) => callback(event.currentTarget), style);
}

function badge(value) {
  const info=outcomeInfo(value);
  return explain(info.label,info.description,"term badge "+value);
}

function selectField(caption, choices, current, onChange, description) {
  const input = select(choices, current);
  input.addEventListener("change", () => onChange(input.value));
  return field(caption, input,description);
}

function uniqueChoices(rows, key, all, format = String) {
  const values = [...new Set(rows.map((r) => r[key]).filter((v) => v != null).map(String))];
  values.sort((a, b) => a.localeCompare(b, "zh-CN", {numeric: true}));
  return [["", all], ...values.map((v) => [v, format(v)])];
}

function rowFromCells(cells) {
  return el("tr", {}, ...cells.map((cell) => el("td", {}, cell)));
}

function table(headings, records, empty = "暂无数据") {
  if (!records.length) return el("p", {class: "empty-state compact"}, empty);
  const head = el("tr");
  for (const label of headings) {
    const column = el("th", {}, label);
    column.scope = "col";
    head.append(column);
  }
  const body = el("tbody");
  for (const record of records) body.append(Array.isArray(record) ? rowFromCells(record) : record);
  return el("div", {class: "table-scroll"}, el("table", {}, el("thead", {}, head), body));
}

function disclosure(title, ...content) {
  return el("details", {class: "result-disclosure"}, el("summary", {}, title), ...content);
}

function filterDefaults() {
  return {status: "", task: "", case: "", seed: "", favorite: false};
}

export function createResults({openTrajectory, openResults, manage, notice}) {
  const directory = runDirectory("result", "results");
  const detail = byId("result-detail");
  let runs = [], run = null, activeId = null;
  let compareId = "", comparison = null, comparisonError = "";
  let loadController = null, compareController = null;
  let filters = filterDefaults(), checked = new Set(), expanded = new Set();
  let rowsLimit = 80, runSignature = "", refs = {}, activePane = "episode-pane", bulk = false;
  let rerunning = false;
  let conditionSelection = "";

  const scopeRows=()=>run.episodes.filter(row=>!filters.task || row.task===filters.task);
  const cfgCase=row=>configuredCase(run,row);
  const rowKey=row=>caseInfo(cfgCase(row)).key;
  function resetRun(id) {
    activeId = id;
    run = null;
    runSignature = "";
    compareId = "";
    comparison = null;
    comparisonError = "";
    compareController?.abort();
    checked = new Set();
    expanded = new Set();
    filters = filterDefaults();
    conditionSelection = "";
    rowsLimit = 80;
    activePane = "episode-pane";
    bulk = false;
    refs = {};
    detail.replaceChildren(el("p", {class: "panel empty-state"}, "正在读取运行记录…"));
  }

  async function refresh(id = activeId) {
    loadController?.abort();
    const controller = new AbortController();
    loadController = controller;
    if (id && id !== activeId) resetRun(id);
    detail.setAttribute("aria-busy", "true");
    try {
      const all = await api("/api/runs?scope=reports", "GET", undefined, controller.signal);
      if (controller.signal.aborted) return;
      runs = all.filter((r) => r.kind === "evaluation" || r.kind === "capture");
      if (!id) id = runs[0]?.id || null;
      if (id !== activeId) resetRun(id);
      directory(runs, id);
      if (!id) {
        detail.replaceChildren(el("div", {class:"panel empty-state"}, el("h2", {}, "还没有评测报告")));
        return;
      }
      if (!runs.some(r => r.id === id)) {
        detail.replaceChildren(el("p", {class:"panel empty-state"}, "这份报告当前不在报告目录。可从左侧选择其他报告，或在回收站查看。"));
        return;
      }
      const record = await api(reportPath(id), "GET", undefined, controller.signal);
      if (controller.signal.aborted) return;
      const signature = JSON.stringify([record.id, record.state, record.control, record.summary,
        record.title,record.error,record.report_policies,record.config,record.episodes,record.recordings,record.rerunnable,runs.map((r) => [r.id,r.title])]);
      if (signature !== runSignature) {
        runSignature = signature;
        run = record;
        const ids = new Set(run.episodes.map((row) => row.episode_id));
        checked = new Set([...checked].filter((key) => ids.has(key)));
        renderDetail();
      }
    } catch (error) {
      if (controller.signal.aborted) return;
      if (!run) detail.replaceChildren(el("p", {class: "panel empty-state"}, `读取运行失败 · ${error.message}`));
      throw error;
    } finally {
      if (loadController === controller) detail.removeAttribute("aria-busy");
    }
  }

  async function chooseComparison(id) {
    compareController?.abort();
    const controller = new AbortController();
    compareController = controller;
    compareId = id;
    comparison = null;
    comparisonError = "";
    renderEpisodes();
    if (!id) return;
    try {
      const other = await api(reportPath(id), "GET", undefined, controller.signal);
      if (!controller.signal.aborted) {
        comparison = other;
        renderEpisodes();
      }
    } catch (error) {
      if (!controller.signal.aborted) {
        comparisonError = error.message;
        renderEpisodes();
        notice(error.message, true);
      }
    }
  }

  async function rerun(payload, trigger) {
    if (!run?.rerunnable || rerunning) return;
    rerunning = true;
    trigger.disabled = true;
    try {
      const next = await api(`${reportPath(run.id)}/rerun`, "POST", payload);
      openResults(next.id);
    } catch (error) {
      notice(error.message, true);
    } finally {
      rerunning = false;
      trigger.disabled = false;
    }
  }

  function overview() {
    const rows=scopeRows(), validCount=rows.filter(valid).length;
    const wins=rows.filter(row=>row.status==="success").length;
    const actions=el("div",{class:"toolbar"});
    actions.append(...recordingLinks(run.recordings));
    if (run.rerunnable) actions.append(action("复测整次运行",trigger=>rerun({},trigger)));
    const management=action("管理报告",trigger=>manage(run,trigger,async id=>{
      if (id) await refresh(id);
      else { resetRun(null); openResults(null); await refresh(null); }
    }));
    management.disabled=activeState(run.state);
    if(management.disabled) management.title="运行结束后可管理报告";
    actions.append(management);
    const title=el("div",{class:"report-title"},
      el("div",{class:"review-run-meta"},stateBadge(run.state,true),el("span",{},kindName(run.kind)),
        el("time",{},shortDate(run.started_at)),el("span",{class:"mono"},"#"+shortId(run.id))),
      el("h2",{},runTitle(run)));
    const tasks=uniq(run.config.jobs.map(j=>j.task));
    if(tasks.length>1) title.append(selectField("报告任务范围",[["","全部任务"],...tasks.map(id=>[id,taskName(id),term("tasks",id).description])],
      filters.task,value=>{
        filters={...filterDefaults(),task:value}; checked.clear(); rowsLimit=80; bulk=false; renderDetail();
      }, "选择任务后，成功率、测试条件、分组统计与配对回合会一起筛选。"));
    const count=status=>rows.filter(row=>row.status===status).length;
    const split=[["success","成功",wins],["failure","未达成",validCount-wins],["error","异常",count("error")],
      ["interrupted","中断",count("interrupted")],["pending","待执行",filters.task ? 0 : run.summary.pending]];
    const bar = el("div", {class:"outcome-bar"});
    bar.setAttribute("aria-hidden", "true");
    const legend = el("div", {class:"outcome-legend"});
    for (const [key, label, count] of split) {
      if (count > 0) {
        const segment = el("span", {class:"segment " + key});
        segment.style.flexGrow = String(count);
        bar.append(segment);
      }
      if (count || key === "success" || key === "failure") {
        legend.append(el("span", {}, el("i", {class:"segment "+key}), label+" "+count));
      }
    }
    const totalLabel=filters.task ? "已记录 "+rows.length+" 回合" : "计划 "+run.summary.planned+" 回合";
    const summaryCard=el("div",{class:"report-score"},
      el("div",{class:"score-numeric"},explain("成功率",concepts.rate),el("strong",{},percent(wins,validCount)),
        el("small",{},wins+" 成功 / "+validCount+" 有效回合")),
      el("div",{class:"score-breakdown"},el("div",{class:"between"},el("strong",{},"回合分布"),el("small",{},totalLabel)),bar,legend));
    return el("section",{class:"panel report-overview"},el("header",{class:"panel-head"},title,actions),summaryCard,
      reportConditions(run,filters.task,conditionSelection,key=>{conditionSelection=key;}),
      evaluationMethod(run,filters.task),run.error ? el("p",{class:"notice error"},run.error) : null);
  }

  function cohortSection() {
    const include=g=>!filters.task || g.task===filters.task;
    const cases=run.summary.by_case.filter(include), regions=run.summary.by_region.filter(include);
    const hasPairs=cases.some(group => group.case !== "baseline" && group.paired > 0);
    const condition=row=>{const info=caseInfo(cfgCase(row));return explain(info.label,info.description);};
    const readings = cases.map((group) => {
      const values = [taskName(group.task), condition(group), `${group.successes} / ${group.completed}`,
        percent(group.successes, group.completed), group.errors, group.interrupted];
      if (hasPairs) values.push(group.case !== "baseline" && group.paired ? `${group.baseline_success_to_failure ?? 0} / ${group.paired}` : "—");
      if (run.rerunnable) values.push(action("复测用例", (button) => rerun({cases: [`${group.task}=${group.case}`]}, button)));
      return values;
    });
    const labels=["任务",explain("测试条件",concepts.condition),explain("成功 / 有效",concepts.valid),"成功率","异常","中断"];
    if (hasPairs) labels.push(explain("默认成功转失败 / 配对","同一布局在标称条件成功、在当前条件未达成的回合数，以及有效配对数。"));
    if (run.rerunnable) labels.push("复测");
    const byRegion = regions.map((g) => [
      taskName(g.task), condition(g), formatCell(g.cell) || "—",
      `${g.successes} / ${g.completed}`, percent(g.successes, g.completed), g.errors, g.interrupted,
    ]);
    return el("div", {class:"cohort-analysis"},
      table(labels, readings, "本次运行暂无用例汇总。"),
      new Set(regions.map(group => JSON.stringify(group.cell))).size > 1 ? disclosure(`位置分区明细 · ${byRegion.length}`,
        table(["任务", "条件", "区域 (x, y)", "成功 / 有效", "成功率", "异常", "中断"], byRegion)) : null);
  }

  function filterRows() {
    return run.episodes.filter((row) =>
      (!filters.status || row.status === filters.status) &&
      (!filters.task || row.task === filters.task) &&
      (!filters.case || rowKey(row) === filters.case) &&
      (!filters.seed || String(row.seed) === filters.seed) &&
      (!filters.favorite || row.favorite));
  }

  function createFilter(key, label, options) {
    if (!options.some(([value]) => value === filters[key])) filters[key] = "";
    return selectField(label, options, filters[key], (value) => {
      filters[key] = value;
      rowsLimit = 80;
      renderEpisodes();
    });
  }

  function episodeSection(comparing) {
    const rows = run.episodes;
    refs.exportLink = el("a", {class:"button text-button", download:""}, "导出 CSV");
    refs.actionBar = el("div", {class:"between selection-bar"});
    refs.episodeTable = el("div", {class:"episode-table"});
    refs.more = el("div", {class:"row-actions"});
    const bar = el("div", {class:"episode-controls"});
    const moreFilters = el("div", {class:"extra-filters"});
    const scope=scopeRows();
    const conditions=[["","全部条件"],...caseOptions(scope.map(cfgCase))];
    if(conditions.length>2 || filters.case) moreFilters.append(createFilter("case","测试条件",conditions));
    const seeds=uniqueChoices(scope,"seed","全部种子");
    if(seeds.length>2 || filters.seed) moreFilters.append(createFilter("seed","随机种子",seeds));
    const favorite = el("input", {type:"checkbox", checked:filters.favorite});
    favorite.onchange = () => {
      filters.favorite = favorite.checked;
      rowsLimit = 80;
      renderEpisodes();
    };
    moreFilters.append(el("label", {class:"checkbox-field"}, favorite, "只看收藏"));
    const extra = disclosure("更多筛选", moreFilters);
    bar.append(createFilter("status","回合结果",uniqueChoices(scope,"status","全部结果",s=>outcomeInfo(s).label)), extra);
    const section = el("div", {class:"panel-body stack corpus"});
    if (comparing) {
      const hasBaseline = scope.some(row => row.case === "baseline") && scope.some(row => row.case !== "baseline");
      const tasks = new Set(run.config.jobs.filter(j => !filters.task || j.task === filters.task).map(j => j.task));
      const choices = [["", hasBaseline ? "同次运行 · 标称条件" : "选择对照报告"], ...runs.filter(r => r.id !== run.id && r.task_ids.some(id => tasks.has(id)))
        .map(r => [r.id, runTitle(r)+" · "+shortDate(r.started_at)+" · "+shortId(r.id)])];
      refs.pairNote = el("p", {class:"comparison-note"});
      refs.pairNote.setAttribute("aria-live", "polite");
      section.append(el("div", {class:"compare-box"}, selectField("对照基线",choices,compareId,chooseComparison,concepts.pair), refs.pairNote));
    } else refs.pairNote = null;
    section.append(bar, refs.actionBar, refs.episodeTable, refs.more);
    return section;
  }

  function renderDetail() {
    const previous = refs.episodeTable?.querySelector(".table-scroll")?.scrollTop || 0;
    const opened = new Set([...detail.querySelectorAll("details[open]")].map(d => d.firstElementChild.textContent));
    const nav = el("div", {class:"panel-tabs"});
    nav.setAttribute("aria-label", "报告视图");
    const pages = [["回合明细", "episode-pane"], ["分组统计", "cohort-pane"], ["配对比较", "comparison-pane"]]
      .map(([caption,id]) => [caption, el("div", {id})]);
    detail.replaceChildren(overview(), el("section", {class:"panel report-analysis"}, nav, ...pages.map(([,pane])=>pane)));
    tabs(nav, pages, activePane, id => {
      activePane = id;
      const target = byId(id);
      if (id === "cohort-pane") {
        refs = {};
        target.replaceChildren(cohortSection());
      } else {
        target.replaceChildren(episodeSection(id === "comparison-pane"));
        renderEpisodes();
        const viewport = refs.episodeTable.querySelector(".table-scroll");
        if (viewport) viewport.scrollTop = previous;
      }
      target.querySelectorAll("details").forEach(node => {node.open = opened.has(node.firstElementChild.textContent);});
    });
  }

  function pairDescription(filtered, referenceFor) {
    if (comparisonError) return `读取对照失败 · ${comparisonError}`;
    if (compareId && !comparison) return "正在读取对照运行…";
    let paired = 0, currentWins = 0, referenceWins = 0, regained = 0, lost = 0;
    for (const row of filtered) {
      const ref = referenceFor(row);
      if (!valid(row) || !valid(ref)) continue;
      paired++;
      currentWins += Number(row.status === "success");
      referenceWins += Number(ref.status === "success");
      if (row.status !== ref.status) {
        if (row.status === "success") regained++;
        else lost++;
      }
    }
    if (!filtered.length) return "当前筛选没有回合。";
    if (!paired) return compareId ? "没有可唯一匹配的有效回合。需同任务、同种子、同布局，且物理初态指纹一致。缺少指纹的记录还需测试条件相同。" :
      "请选择同任务的另一份报告，以相同初始布局比较结果。";
    return `有效配对 ${paired} 组 · 当前成功 ${currentWins} / ${paired} · 对照成功 ${referenceWins} / ${paired} · 相对对照新增成功 ${regained}，新增失败 ${lost}`;
  }

  function episodeDetails(row) {
    const configured=cfgCase(row);
    const list=el("dl",{class:"episode-fields"});
    const add=(key,value)=>{if(value!=null && value!=="") list.append(el("dt",{},key),el("dd",{},value));};
    add("开局布局与扰动",episodeConditions(row,configured));
    const method=recordedPolicy(run,row.task,row.controller,row.actor_sha256);
    add("控制策略",explain(method.label,method.training || method.description));
    if (row.observation_source) {
      const source=term("observations",row.observation_source);
      add("观测来源",explain(source.label,source.description));
    }
    add("结束原因",reasonName(row.termination_reason)); add("执行异常",row.error);
    add("标签",row.tags?.join("、")); add("备注",row.note);
    const definitions={...method.diagnostics};
    for (const part of method.components?.[row.task] || []) Object.assign(definitions,part.diagnostics);
    const diagnostics=el("div",{class:"condition-list"});
    for (const [key,value] of Object.entries(row.diagnostics || {})) {
      const info=fieldInfo(definitions,key);
      diagnostics.append(el("div",{},explain(info.label,info.description),"　",formatReading(value,info)));
    }
    if (diagnostics.childElementCount) add("策略诊断",diagnostics);
    if(row.metrics) {
      const metrics=el("div",{class:"condition-list"});
      for(const [name,value] of Object.entries(row.metrics)) {
        if(value==null || typeof value==="object") continue;
        const info=term("metrics",name);
        const display=typeof value==="boolean" ? (value?"是":"否") : typeof value==="number" ? compactNumber(value) :
          ({base:"底座定位",stack:"叠放",pick:"取放",hold:"保持",lift:"举起",place:"放置"})[value] || String(value);
        metrics.append(el("div",{},explain(info.label,info.description),"　",display));
      }
      if(metrics.childElementCount) add("任务指标",metrics);
    }
    add("技术信息",disclosure("标识和原始记录",el("pre",{},JSON.stringify({episode_id:row.episode_id,region:row.region,
      initial_positions_m:row.initial_positions_m,initial_cube_yaw_deg:row.initial_cube_yaw_deg,
      initial_joint_position_rad:row.initial_joint_position_rad,perturbation:row.perturbation,actuation:row.actuation,
      metrics:row.metrics,diagnostics:row.diagnostics},null,2))));
    if (run.rerunnable) list.append(el("dt", {}, "复测"), el("dd", {},
      action("复测此回合", trigger => rerun({episode_ids:[row.episode_id]}, trigger))));
    return list;
  }

  function choiceToolbar(filtered) {
    const controls = el("div", {class:"row-actions"}, refs.exportLink);
    const left = el("span", {class:"meta"}, filtered.length+" 个回合");
    if (run.rerunnable) {
      controls.prepend(action(bulk ? "结束选择" : "批量复测", () => {
        bulk = !bulk;
        if (!bulk) checked.clear();
        renderEpisodes();
      }, "text-button"));
    }
    if (!bulk || !run.rerunnable) {
      refs.actionBar.replaceChildren(left, controls);
      return;
    }
    const all = el("input", {type:"checkbox"});
    const count = filtered.filter(row => checked.has(row.episode_id)).length;
    all.checked = filtered.length > 0 && count === filtered.length;
    all.indeterminate = count > 0 && count < filtered.length;
    all.disabled = !filtered.length;
    all.onchange = () => {
      for (const row of filtered) {
        if (all.checked) checked.add(row.episode_id);
        else checked.delete(row.episode_id);
      }
      renderEpisodes();
    };
    const submit = action("复测所选 ("+checked.size+")", trigger => rerun({episode_ids:[...checked]}, trigger), "primary");
    submit.disabled = !checked.size;
    controls.prepend(submit);
    const favorites = filtered.filter(row => row.favorite).map(row => row.episode_id);
    if (favorites.length) controls.prepend(action("复测收藏 ("+favorites.length+")", trigger => rerun({episode_ids:favorites}, trigger)));
    refs.actionBar.replaceChildren(el("label", {class:"checkbox-field"}, all, "全选当前筛选"), controls);
  }

  function episodeRow(row, reference, filtered) {
    const cells = [];
    if (bulk && run.rerunnable) {
      const checkbox = el("input");
      checkbox.type = "checkbox";
      checkbox.checked = checked.has(row.episode_id);
      checkbox.setAttribute("aria-label", `选中 ${row.episode_id}`);
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) checked.add(row.episode_id);
        else checked.delete(row.episode_id);
        choiceToolbar(filtered);
      });
      cells.push(checkbox);
    }
    const cfg=cfgCase(row), item=caseInfo(cfg);
    const identity=el("div",{class:"episode-identity"},
      el("strong",{}, !filters.task && run.config.jobs.length>1 ? taskName(row.task)+" · " : "", explain(item.label,item.description)),
      el("small",{class:"meta"},["种子 "+row.seed,run.config.jobs.find(j=>j.task===row.task)?.grid?.some(n=>n>1) && formatCell(row.cell)].filter(Boolean).join(" · ")));
    const preview=episodePreview(row);
    if(preview) identity.append(el("small",{class:"perturb-preview"},preview));
    if (row.favorite || row.tags?.length) identity.append(el("small", {class: "episode-tags"},
      [row.favorite ? "已收藏" : "", ...(row.tags || [])].filter(Boolean).join(" · ")));
    const detailToggle = action("回合详情", (trigger) => {
      const opened = expanded.has(row.episode_id);
      if (opened) expanded.delete(row.episode_id);
      else expanded.add(row.episode_id);
      trigger.setAttribute("aria-expanded", String(!opened));
      detailsRow.hidden = opened;
      if (!opened && !detailsCell.firstChild) detailsCell.append(episodeDetails(row));
    });
    const detailsCell = el("td", {class: "inline-episode-detail"});
    detailsCell.colSpan = 4 + Number(bulk && run.rerunnable) + Number(activePane === "comparison-pane");
    const detailsRow = el("tr", {class: "episode-extra"}, detailsCell);
    detailsRow.hidden = !expanded.has(row.episode_id);
    if (!detailsRow.hidden) detailsCell.append(episodeDetails(row));
    detailToggle.setAttribute("aria-expanded", String(!detailsRow.hidden));
    const tools = el("div", {class:"row-actions"});
    if (row.trajectory_id) {
      tools.append(action("相机回放", () => openTrajectory(row.trajectory_id, null, run.id), "quiet"));
      if (reference?.trajectory_id && reference.trajectory_id !== row.trajectory_id) {
        tools.append(action("对照回放", () => openTrajectory(row.trajectory_id, reference.trajectory_id, run.id), "quiet"));
      }
    }
    tools.append(detailToggle);
    cells.push(identity, el("div", {class: "episode-identity"}, badge(row.status),
      row.error ? el("small", {class: "error-text"}, row.error) : el("small", {class: "meta"}, reasonName(row.termination_reason))),
    String(row.steps ?? "—"));
    if (activePane === "comparison-pane") cells.push(reference ? badge(reference.status) : "—");
    cells.push(tools);
    return [rowFromCells(cells), detailsRow];
  }

  function renderEpisodes() {
    if (!run || !refs.episodeTable) return;
    const filtered = filterRows();
    const comparing = activePane === "comparison-pane";
    const referenceFor = comparing ? pairEpisodes(compareId ? comparison?.episodes || [] : run.episodes,Boolean(compareId)) : null;
    if (refs.pairNote) refs.pairNote.textContent = pairDescription(filtered, referenceFor);
    const search = new URLSearchParams();
    for (const key of ["status","task","seed"]) if(filters[key]) search.set(key,filters[key]);
    if(filters.case) {
      const matched=scopeRows().filter(row=>rowKey(row)===filters.case);
      const names=uniq(matched.map(row=>row.case));
      if(names.length===1 && !scopeRows().some(row=>row.case===names[0] && rowKey(row)!==filters.case)) search.set("case",names[0]);
      else for(const row of matched) search.append("episode_id",row.episode_id);
    }
    if (filters.favorite) search.set("favorite", "1");
    const query = search.toString();
    refs.exportLink.href = `${reportPath(run.id)}/csv${query ? `?${query}` : ""}`;
    choiceToolbar(filtered);
    const headings = ["任务 / 布局", "结果", "步数", ...(comparing ? ["对照"] : []), "操作"];
    if (bulk && run.rerunnable) headings.unshift("选择");
    const rendered = filtered.slice(0, rowsLimit).flatMap((row) => episodeRow(row, comparing ? referenceFor(row) : null, filtered));
    const scroll = refs.episodeTable.firstElementChild?.scrollTop || 0;
    refs.episodeTable.replaceChildren(table(headings, rendered, "当前筛选没有回合。"));
    refs.episodeTable.firstElementChild.scrollTop = scroll;
    refs.more.replaceChildren();
    if (filtered.length > rowsLimit) refs.more.append(action(`显示更多 (${rowsLimit} / ${filtered.length})`, () => {
      rowsLimit += 80;
      renderEpisodes();
    }));
  }

  return {refresh, needsRefresh: () => activeState(run?.state), close() {
    loadController?.abort();
    compareController?.abort();
  }};
}

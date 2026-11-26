import {directoryMeta, fieldInfo, formatReading, runTitle, shortId, trainerOf} from "./vocabulary.js";
import {evaluationMethod, trainingMethod} from "./method-views.js";
import {api, byId, button, element as el, fold, kindName, notice, recordingLinks,
  runDirectory, select, shortDate, stateBadge} from "./ui.js";
import {drawMetrics} from "./charts.js";

export function createMonitor(openResults, copyConfig) {
  const directory = runDirectory("job", "job");
  const detail = byId("job-detail");
  let selected = null, sequence = 0, signature = "", observer = null, metricName = "";
  function draw(run) {
    observer?.disconnect();
    const open = new Set([...detail.querySelectorAll("details[open]")].map(node => node.firstElementChild.textContent));
    const stamp = shortDate(run.started_at);
    const lead = el("div", {class:"stack tight"},
      el("div", {class:"review-run-meta"}, stateBadge(run.state,true), el("span", {}, kindName(run.kind))),
      el("h2", {}, runTitle(run)), el("small", {class:"meta"}, [directoryMeta(run),stamp,shortId(run.id)].filter(Boolean).join(" · ")));
    const trainer = trainerOf(run);
    const actions = el("div", {class:"toolbar"});
    if (run.kind !== "training") actions.append(button("查看评测报告", () => openResults(run.id), "primary"));
    if (run.rerunnable || run.kind === "training") {
      actions.append(button("复制配置", () => copyConfig(run)));
    }
    if (["running","queued"].includes(run.state) && !run.stop_requested) {
      actions.append(button("中止作业", async () => {
        try { await api("/api/runs/"+run.id+"/stop", "POST", {}); await refresh(run.id); }
        catch (error) { notice(error.message, true); }
      }, "danger"));
    }
    const content = el("div", {class:"panel-body stack"});
    const summary = run.summary;
    if (summary?.planned != null) {
      const done = summary.completed + summary.errors + summary.interrupted;
      content.append(el("div", {class:"progress-head"}, el("strong", {}, "回合进度"), el("span", {class:"mono"}, done + " / " + summary.planned)),
        el("progress", {max:summary.planned || 1, value:done}));
    }
    if (run.error) content.append(el("p", {class:"notice error"}, run.error));
    if (run.state === "stopping") content.append(el("p", {class:"hint"}, "正在保存进度，等待工作进程停止。"));
    if (run.recordings?.length) content.append(el("div", {class:"toolbar"}, ...recordingLinks(run.recordings)));
    const cards = [el("section", {class:"panel monitor-summary"}, el("header", {class:"panel-head"}, lead, actions))];
    if (content.childElementCount) cards[0].append(content);
    if (run.kind === "training") cards.push(trainingMethod(run));
    else cards[0].append(evaluationMethod(run));
    if (run.metrics?.length) {
      const names = [...new Set(run.metrics.flatMap(point => Object.keys(point.metrics)))];
      if (!names.includes(metricName)) metricName = names[0];
      const selector = select(names.map(n=>{const info=fieldInfo(trainer.metrics,n);return [n,info.label,info.description];}),metricName);
      selector.setAttribute("aria-label", "训练指标");
      const canvas = el("canvas", {class:"metric-chart"});
      const plot = el("div", {class:"chart-body"}, canvas);
      const reading = el("div", {class:"metric-reading"});
      const paint = () => { if (!plot.hidden) drawMetrics(canvas, run.metrics, metricName,fieldInfo(trainer.metrics,metricName)); };
      function showMetric() {
        metricName = selector.value;
        const points = run.metrics.filter(row => Number.isFinite(row.metrics[metricName]));
        const latest = points.at(-1);
        plot.hidden = points.length < 2;
        reading.replaceChildren();
        if (latest) {
          const info=fieldInfo(trainer.metrics,metricName);
          reading.append(el("small", {}, "最新值"), el("strong", {}, formatReading(latest.metrics[metricName],info)),
            el("small", {}, "第 " + latest.step + " 步 · " + points.length + " 次记录"));
          if(info.description) reading.append(el("small",{},info.description));
        }
        paint();
      }
      selector.onchange = showMetric;
      cards.push(el("section", {class:"panel"}, el("div", {class:"panel-head"}, el("h2", {}, "训练指标"), selector), reading, plot));
      showMetric();
      observer = new ResizeObserver(paint);
      observer.observe(canvas);
    }
    const artifacts = Object.entries(run.result?.artifacts || {});
    if (artifacts.length) {
      const links = artifacts.map(([name, path]) => el("a", {class:"artifact-link",
        href:"/api/runs/"+run.id+"/artifact/"+encodeURIComponent(name)}, el("strong", {}, fieldInfo(trainer.artifacts,name).label), el("span", {}, path)));
      cards.push(el("section", {class:"panel"}, el("div", {class:"panel-head"}, el("h2", {}, "训练产物")),
        el("div", {class:"panel-body artifact-list"}, ...links)));
    }
    const folds = [fold("运行日志", el("pre", {class:"log-output"}, run.log || "暂无日志")),
      fold("有效配置", el("pre", {}, JSON.stringify(run.config, null, 2)))];
    if (Object.keys(run.environment).length) folds.push(fold("运行环境", el("pre", {}, JSON.stringify(run.environment, null, 2))));
    for (const node of folds) node.open = open.has(node.firstElementChild.textContent);
    cards.push(el("section", {class:"panel monitor-files"}, ...folds));
    detail.replaceChildren(...cards);
  }

  async function refresh(id) {
    const generation = ++sequence;
    const rows = await api("/api/runs");
    if (generation !== sequence) return;
    const desired = id || selected;
    const next = rows.some(row => row.id === desired) ? desired : id ? null : rows[0]?.id;
    if (next !== selected) {
      observer?.disconnect(); metricName = ""; signature = "";
      detail.replaceChildren();
    }
    selected = next;
    directory(rows, selected);
    if (!selected) {
      detail.replaceChildren(el("div", {class:"panel empty-state"}, el("h2", {}, id ? "这次运行已移除或不存在" : "还没有运行记录"),
        el("a", {class:"button primary", href:"#experiments"}, "新建实验")));
      return;
    }
    const run = await api("/api/runs/"+encodeURIComponent(selected));
    if (generation !== sequence) return;
    const version = JSON.stringify(run);
    if (version !== signature) { signature = version; draw(run); }
  }
  return {refresh};
}

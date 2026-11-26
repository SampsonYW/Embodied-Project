import {element as el, explain, facts} from "./ui.js";
import {formatReading, recordedPolicy, taskName, term, trainerOf, uniq} from "./vocabulary.js";

export function trainingMethod(run) {
  const info = trainerOf(run), task = term("tasks",run.config.task);
  const data = el("dl",{class:"method-facts"});
  facts(data,[["任务目标",task.description || task.label],["训练器",info.label],["输入",info.inputs_text],["模型与输出", info.model],
    ["训练方法",info.objective || info.description],["选型依据",info.selection]]);
  const body = el("div",{class:"panel-body stack"},data);
  const selection = run.environment?.training?.selection_result;
  if (selection?.candidates?.length) {
    const scores = selection.candidates.map(candidate => el("div",{}, el("span",{}, candidate.label),
      el("strong",{},formatReading(candidate.value, selection))));
    body.append(el("section",{class:"selection-result"},el("h3",{},"独立选型结果"),
      el("p",{},selection.metric), el("div",{class:"selection-scores"}, ...scores),
      el("p",{},"已采用"+selection.selected+"。")));
  }
  return el("section",{class:"panel"},el("header",{class:"panel-head"},el("h2",{},"本次训练学什么")),body);
}

export function evaluationMethod(run, selectedTask) {
  const jobs = run.config.jobs.filter(job => !selectedTask || job.task === selectedTask);
  const content = el("div",{class:"method-content"});
  const methods = uniq(jobs.map(job => job.controller));
  const taskGoals = el("ul",{class:"task-goals"});
  for (const id of uniq(jobs.map(job=>job.task))) {
    const info=term("tasks",id);
    taskGoals.append(el("li",{},el("strong",{},info.label), info.description ? "　"+info.description : ""));
  }
  content.append(el("h3",{},"任务目标"),taskGoals);
  for (const id of methods) {
    const options = jobs.filter(job=>job.controller===id);
    const spec = recordedPolicy(run,id);
    const observations = uniq(run.episodes.filter(row=>row.controller===id && options.some(j=>j.task===row.task))
      .map(row=>row.observation_source)).map(key=>term("observations",key));
    const factsList = el("dl",{class:"method-facts"});
    facts(factsList, [["方法",explain(spec.label,spec.description)],["工作原理",spec.description],["模型与输出",spec.model],
      ["输入",spec.inputs_text],["本次观测", observations.length ? el("span",{class:"term-list"},...observations.map(o=>explain(o.label,o.description))) : null]]);
    const groups = new Map();
    for (const job of options) for (const part of spec.components?.[job.task] || []) {
      const key=JSON.stringify([part.role,part.label,part.description]);
      if (!groups.has(key)) groups.set(key, {part, tasks:[]});
      groups.get(key).tasks.push(job.task);
    }
    for (const {part,tasks} of groups.values()) {
      const scope=tasks.length===options.length ? "" : tasks.map(taskName).join("、")+" · ";
      factsList.append(el("dt",{},scope+part.role),el("dd",{},explain(part.label,part.description)));
    }
    content.append(factsList);
  }
  const trainingLinks = uniq(jobs.map(job=>job.task)).map(id=>[id,run.training_runs?.[id]]).filter(([,r])=>r);
  if (trainingLinks.length) content.append(el("div",{class:"toolbar"},el("span",{class:"meta"},"权重来源"),...trainingLinks.map(
    ([id,r])=>el("a",{href:"#job/"+encodeURIComponent(r.id),class:"text-link"},"查看"+taskName(id)+"训练"))));
  return el("section",{class:"method-section"},el("h3",{class:"method-heading"},"本次评测怎么读"),content);
}

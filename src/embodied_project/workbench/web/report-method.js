import {element as el, facts} from "./ui.js";
import {recordedPolicy, taskName, term, uniq} from "./vocabulary.js";

export function evaluationMethod(run, selectedTask) {
  const content = el("div", {class:"method-content"});
  for (const job of run.config.jobs.filter(job => !selectedTask || job.task === selectedTask)) {
    const policy = recordedPolicy(run, job.task, job.controller);
    const rows = run.episodes.filter(row => row.task === job.task && row.controller === job.controller);
    const observations = uniq(rows.map(row => row.observation_source)).map(id => term("observations", id).label);
    const fields = el("dl", {class:"method-facts"});
    facts(fields, [
      ["任务判据", term("tasks", job.task).description],
      ["控制策略", policy.label],
      ["权重训练", policy.training],
      ["模型输出", policy.model],
      ["评测时的观测", observations.join("、")],
      ["策略权重 SHA-256", policy.sha256 ? el("code", {}, policy.sha256) : null],
    ]);
    if (run.config.jobs.length > 1) content.append(el("h4", {}, taskName(job.task)));
    content.append(fields);
  }
  return el("section", {class:"method-section"}, el("h3", {class:"method-heading"}, "任务与策略"), content);
}

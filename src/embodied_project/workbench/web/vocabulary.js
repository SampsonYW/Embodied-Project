/** Shared terminology and formatting for the three workbench pages. */
let catalog = {};
export let defaultInitialQpos = [];
export function initializeVocabulary(data) {
  catalog = {...data.terms, tasks:Object.fromEntries(data.tasks.map(item => [item.id, item]))};
  defaultInitialQpos = data.default_initial_qpos_rad || [];
}
export const printable = value => String(value ?? "").replace(/[_-]+/g, " ").trim();
export const term = (group,id) => Object.hasOwn(catalog[group] || {},id) ? catalog[group][id] : {label:printable(id),description:""};
export const taskName = id => term("tasks", id).label;
export const uniq = values => [...new Set(values.filter(value => value != null && value !== ""))];
export const taskIds = run => uniq(run.task_ids || run.config?.jobs?.map(job => job.task) || (run.task || "").split(/,\s*/));
export const fieldInfo = (schema, key) => Object.hasOwn(schema || {}, key) ? schema[key] : {label:printable(key)};
export function recordedPolicy(run, task, id, actorSha) {
  const policy = run.report_policies?.[task];
  if (policy?.id === id && (!actorSha || policy.sha256 === actorSha)) return policy;
  return run.environment?.policies?.[id] || {label:run.policy_labels?.[id] || id};
}
export const pct = value => Number.isFinite(value) ? new Intl.NumberFormat("zh-CN", {style:"percent", maximumFractionDigits:1}).format(value) : "—";
export const compactNumber = value => typeof value === "number" ? String(Number(value.toPrecision(6))) : String(value ?? "—");
export function formatReading(value, definition = {}) {
  if (value == null) return "—";
  if (definition.format === "percent" && typeof value === "number") return pct(value);
  if (definition.format === "boolean" || typeof value === "boolean") return value ? "是" : "否";
  const numberOrText = v => typeof v === "object" ? JSON.stringify(v) : compactNumber(v);
  const text = Array.isArray(value) ? value.map(numberOrText).join("、") : numberOrText(value);
  return definition.unit ? text + (definition.unit === "°" ? "" : " ") + definition.unit : text;
}
export const concepts = {
  task:"任务规定机器人要达成的目标，以及仿真器如何判定成功。",
  policy:"控制策略读取当前观测，在每个控制步生成机械臂的动作指令。",
  condition:"测试条件规定场景、相机或机械臂有哪些改动。相同任务可以在多种条件下测试同一策略。",
  seed:"种子控制随机生成的场景。在同一任务、配置和场地区域下，重复使用同一种子可以复现相同抽样。",
  layout:"布局由场地分区和随机种子确定，影响方块的起始位置。跨报告比较还需核对任务和实际扰动。",
  pair:"同一报告用相同布局的标称回合作对照。两份终评报告按任务、种子和物理初态指纹配对。",
  rate:"成功回合数除以成功与未达成回合的总数。执行异常、中断和未执行回合单独计数。",
  valid:"控制器完整跑到成功或正常结束的回合计入分母。",
  steps:"一个控制步包含一次观测、动作指令和仿真器状态更新。",
};
const stateTerms = {
  queued:["等待启动","已接收配置，等待本机工作进程开始执行。"], running:["运行中","工作进程正在执行实验。"],
  stopping:["正在停止","已请求中止，工作进程正在保存已有进度。"], completed:["已完成","这次运行已结束，任务成败请看回合统计。"],
  interrupted:["已中断","这次运行在全部计划执行完毕前结束。"], error:["执行异常","工作进程报告执行错误，详情见本报告。"],
};
const outcomeTerms = {
  success:["成功","在规定步数内满足了该任务的成功判定。"], failure:["未达成","回合正常结束时仍未满足任务目标。"],
  error:["执行异常","执行遇到错误，本回合单列，不计入成功率。"], interrupted:["已中断","回合执行中途停止，不计入成功率。"],
  pending:["待执行","已计划，尚未产生回合结果。"],
};
const lookup = (terms, key) => {const [label, description] = terms[key] || [printable(key), ""]; return {label, description};};
export const stateInfo = key => lookup(stateTerms,key);
export const outcomeInfo = key => lookup(outcomeTerms,key);
export const kindName = kind => ({evaluation:"策略评测", capture:"轨迹采集", training:"模型训练"})[kind] || printable(kind);
export const reasonName = key => ({success:"达成任务", time_limit:"达到步数上限", terminated:"任务终止", user_stop:"手动中断",
  error:"执行异常", interrupted:"已中断"})[key] || (key ? term("reasons",key).label : "");
export const formatCell = cell => Array.isArray(cell) ? "区域 " + cell.join(", ") : "";
const cameras = {front:"前视相机", right_wrist:"右腕相机", left_wrist:"左腕相机", wrist:"腕部相机"};
export const cameraName = camera => cameras[camera] || printable(camera);
export function taskTitle(title, ids) {
  let text = title || "";
  for (const id of uniq(ids)) {
    const escaped = id.replace(/[.*+?^$(){}|[\]\\]/g,"\\$&");
    text = text.replace(new RegExp("\\b"+escaped+"\\b","gi"),taskName(id));
  }
  return text;
}
export const runTitle = row => taskTitle(row.title,taskIds(row));
export function directoryMeta(row) {
  const display = runTitle(row);
  const tasks = taskIds(row).map(taskName).filter(name => !display.includes(name));
  const methods = Object.values(row.report_policies || {}).map(item => item.label);
  return uniq([...tasks, ...methods.filter(name => !display.includes(name))]).join(" · ");
}
export const shortId = id => id?.split("-").at(-1)?.slice(-6) || "";
export const activeState = state => ["queued","running","stopping"].includes(state);

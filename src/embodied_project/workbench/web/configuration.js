import {caseInfo, concepts, term} from "./vocabulary.js";
import {element as el, field, fold, select, taskName} from "./ui.js";

const numberInput = (value, min) => el("input", {type:"number", value, min, step:1});
const defaultCondition = kind => kind==="evaluation" ? [{name:"baseline",robot:{action_noise_std_rad:0.003}}] : [{name:"baseline"}];

function parameterInput(definition, initial) {
  const value = initial ?? definition.default;
  if (definition.choices) {
    const choices = definition.choices.map((entry, index) =>
      [index, definition.choice_labels?.[entry] || String(entry)]);
    const index = definition.choices.indexOf(value);
    if (index < 0) choices.unshift(["", "请选择"]);
    const input = select(choices, index < 0 ? "" : index);
    return [input, () => input.value === "" ? undefined : definition.choices[Number(input.value)]];
  }
  if (definition.type === "boolean") {
    const input = el("input", {type:"checkbox", checked:!!value});
    return [input, () => input.checked];
  }
  const numeric = ["integer", "number"].includes(definition.type);
  const input = definition.type === "object" ? el("textarea", {rows:4, spellcheck:false,
    value:value == null ? "" : JSON.stringify(value, null, 2)}) :
    el("input", {type:numeric ? "number" : "text", value:value ?? "", min:definition.min, max:definition.max,
      step:definition.type === "integer" ? 1 : "any"});
  const read = () => {
    const raw = input.value.trim();
    if (raw === "") return undefined;
    if (numeric) return Number(raw);
    if (definition.type === "object") {
      try { return JSON.parse(raw); }
      catch { throw Error((definition.label || "对象参数") + "需要有效的 JSON"); }
    }
    return raw;
  };
  return [input, read];
}

export function jobFields(kind, initial, capabilities, index, clearSelection) {
  const training = kind === "training";
  const plugins = training ? capabilities.trainers : capabilities.policies;
  const tasks = capabilities.tasks.filter(task => plugins.some(plugin => plugin.tasks.includes(task.id)));
  const task = select(tasks.map(t => [t.id, taskName(t.id) + (t.course ? "" : " · 拓展"),t.description]),
    initial.task || tasks[0]?.id);
  const provider = select([]);
  const parameters = el("div", {class:"stack"});
  const methodNote=el("p",{class:"method-note"}), taskNote=el("p",{class:"method-note"}), conditionList=el("div",{class:"condition-list"});
  const captureDefaults = () => kind === "capture" ? tasks.find(item => item.id === task.value)?.capture_defaults : null;
  const seeds = el("input", {type:"text", value:training ? String(initial.seed ?? 0) :
    (initial.seeds || captureDefaults()?.seeds || [0]).join(", ")});
  let automaticSeeds = training ? initial.seed == null : !initial.seeds;
  seeds.addEventListener("input", () => { automaticSeeds = false; });
  const dataset = el("input", {type:"text", value:initial.dataset || ""});
  const catalog = el("datalist", {id:"datasets-"+index});
  dataset.setAttribute("list", catalog.id);
  const datasetField = field("训练数据路径", dataset);
  const providerLabel = training ? "训练器" : "策略";
  const mode = select([["trajectory","位姿回放"], ["full","位姿回放 + 相机原帧"]],
    initial.recording || (kind === "capture" ? "full" : "trajectory"));
  const nx = numberInput(initial.grid?.[0] ?? 1, 1), ny = numberInput(initial.grid?.[1] ?? 1, 1);
  const maxSteps = numberInput(initial.max_steps ?? "", 1);
  maxSteps.placeholder = "任务默认";
  let spec, getters, cases = initial.cases || defaultCondition(kind);

  function renderParameters(values = {}) {
    spec = plugins.find(item => item.id === provider.value);
    if (training && automaticSeeds) seeds.value = String(spec?.default_seed ?? 0);
    getters = {};
    parameters.replaceChildren();
    taskNote.textContent=term("tasks",task.value).description || "";
    methodNote.textContent=[spec?.description, spec?.model, spec?.inputs_text].filter(Boolean).join(" ");
    const controls = [];
    const required = [];
    for (const [name, definition] of Object.entries(spec?.parameters || {})) {
      const [input, read] = parameterInput(definition, values[name]);
      getters[name] = read;
      const node = definition.type === "boolean" ?
        el("label", {class:"checkbox-field"}, input, definition.label || name) : field(definition.label || name,input,definition.description);
      (definition.required && definition.default == null ? required : controls).push(node);
    }
    parameters.append(...required);
    if (controls.length) parameters.append(fold(providerLabel+"参数", ...controls));
    parameters.hidden = !required.length && !controls.length;
    datasetField.hidden = !spec?.inputs?.includes("dataset");
  }
  function showCases() {
    conditionList.replaceChildren(...cases.map(spec=>{
      const info=caseInfo(spec);
      const details=info.description || concepts.condition;
      return el("div",{class:"condition-entry"},el("strong",{},info.label),el("small",{},details));
    }));
  }
  function refreshDataset(previous = []) {
    const sources = capabilities.datasets.filter(d=>d.task===task.value);
    catalog.replaceChildren(...sources.map(d=>el("option",{value:d.path},d.label)));
    if(previous.some(d=>d.path===dataset.value) && !sources.some(d=>d.path===dataset.value)) {
      dataset.value="";
      dataset.dispatchEvent(new Event("input",{bubbles:true}));
    }
    return sources;
  }
  function switchTask(preferred, restore) {
    const eligible = plugins.filter(p => p.tasks.includes(task.value));
    provider.replaceChildren(...eligible.map(p => new Option(p.label, p.id)));
    if (eligible.some(p => p.id === preferred)) provider.value = preferred;
    const sources=refreshDataset();
    if (!restore || !dataset.value) dataset.value = sources[0]?.path || "";
    renderParameters(restore ? initial.parameters : undefined);
  }
  switchTask(initial.trainer || initial.controller || captureDefaults()?.controller, true);
  task.addEventListener("change", () => {
    switchTask(captureDefaults()?.controller || provider.value, false);
    cases = defaultCondition(kind);
    showCases();
    clearSelection();
    if (kind === "capture" && automaticSeeds) seeds.value = (captureDefaults()?.seeds || [0]).join(", ");
  });
  provider.addEventListener("change", () => renderParameters());

  const form = el("div", {class:"stack"}, el("div", {class:"field-grid"}, field("任务", task, concepts.task), field(providerLabel, provider, training ? concepts.trainer : concepts.policy)),taskNote,methodNote);
  if (training) {
    form.append(datasetField, catalog, field("随机种子", seeds, concepts.seed));
  } else {
    form.append(el("div", {class:"field-grid"}, field("随机种子（逗号分隔）", seeds, concepts.seed), field("记录内容",mode,"每回合按控制步保存关节读数、方块位置和朝向，回放时可看前视、腕部相机和三维场景。加录相机原帧会同时保存评测当时的图像，占用更多空间。")));
  }
  form.append(parameters);
  if (!training) {
    showCases();
    form.append(fold("测试条件与抽样范围",conditionList));
    form.append(fold("布局与步数", el("div", {class:"field-grid"}, field("布局 X 分区", nx, concepts.layout), field("布局 Y 分区", ny, concepts.layout)),
      field("最大控制步数", maxSteps)));
  }

  function read() {
    if (!spec) throw Error("此任务尚无可用" + providerLabel);
    const parameters = Object.fromEntries(Object.entries(getters).map(([name, get]) => [name, get()])
      .filter(([,value]) => value !== undefined));
    const tokens = seeds.value.trim().split(/[,，\s]+/).filter(Boolean);
    const values = tokens.map(Number);
    if (!tokens.length || tokens.some(s => !/^\d+$/.test(s)) || !values.every(Number.isSafeInteger))
      throw Error("随机种子应为非负整数");
    if (training) {
      if (values.length !== 1) throw Error("单次训练使用一个随机种子");
      return {task:task.value, trainer:provider.value, parameters, seed:values[0],
        ...(datasetField.hidden ? {} : {dataset:dataset.value.trim()})};
    }
    return {task:task.value, controller:provider.value, parameters, seeds:values, cases,
      grid:[Number(nx.value), Number(ny.value)], recording:mode.value,
      ...(maxSteps.value ? {max_steps:Number(maxSteps.value)} : {})};
  }
  return {form,read,refreshDataset,label:() => taskName(task.value) + " · " + (spec?.label || providerLabel)};
}

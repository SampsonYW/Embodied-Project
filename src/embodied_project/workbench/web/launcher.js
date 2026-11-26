import {caseInfo, caseOptions, term} from "./vocabulary.js";
import {api, byId, button, element as el, explain, facts, field, fold, kindName, select, taskName} from "./ui.js";
import {jobFields} from "./configuration.js";

const submitLabels = {evaluation:"启动评测", capture:"开始采集", training:"启动训练"};
const recordingName = {full:"位姿回放 + 相机原帧", trajectory:"位姿回放"};

export function createComposer(openJob, changeMode) {
  const form = byId("job-form"), fields = byId("job-fields"), feedback = byId("job-validation");
  const typeInputs = [...byId("job-kind").querySelectorAll("input")];
  const title = byId("job-title"), submit = byId("job-submit"), verify = byId("job-validate");
  let kind = "evaluation", readRequest, updatePreview, busy = false, editVersion = 0;
  let activeEditors=[], capabilities, recipes=[], loadVersion=0;
  const message = (text, error = false) => {
    feedback.textContent = text;
    feedback.classList.toggle("error", error);
  };
  function setBusy(value) {
    busy = value;
    verify.disabled = submit.disabled = value || !readRequest;
  }

  function configure(type, config, settings = {}) {
    kind = type;
    editVersion++;
    typeInputs.forEach(input => {input.checked = input.value === kind;});
    submit.textContent = submitLabels[kind];
    message("");
    fields.replaceChildren();
    activeEditors=[];
    const recipe = recipes.find(r => r.id === settings.recipe);
    const jobs = kind === "training" ? [config] : config.jobs || [{}];
    const selection = structuredClone(settings.selection || {});
    let raw = !!(settings.raw || recipe?.error);
    let normalized = null;
    const savedVersion = recipe?.version;
    const recipeId = recipe?.id || "";
    const typePlugins = kind === "training" ? capabilities.trainers : capabilities.policies;
    if (!typePlugins.length) {
      fields.oninput = fields.onchange = null;
      fields.append(el("div", {class:"empty-state"}, el("strong", {}, "尚未注册" + (kind === "training" ? "训练器" : "策略")),
        el("p", {}, "在 configs/plugins.yaml 注册本地实现后刷新页面。")));
      facts(byId("job-preview"), [["实验类型", kindName(kind)]]);
      readRequest = null; updatePreview = null; setBusy(false);
      return;
    }

    if (kind === "evaluation") {
      const input = select([["","自定义配置"], ...recipes.map(r => {const info=term("recipes",r.id);return [r.id,info.label,info.description];})], recipeId);
      input.addEventListener("change", () => {
        const next = recipes.find(item => item.id === input.value);
        configure(kind, next?.config || {}, {recipe:next?.id, workers:workers.value});
      });
      fields.append(field("评测配方", input,"配方保存了任务、策略、随机种子和测试条件。可直接使用或从表单调整。"));
      if (recipe) {
        const info=term("recipes",recipe.id);
        if (info.description) fields.append(el("p",{class:"method-note"},info.description));
      }
    }
    const body = el("div", {class:"stack"});
    const source = el("div", {class:"stack source-editor"});
    const workers = el("input", {type:"number", step:1, min:1, value:settings.workers ?? 1});
    const selectionNote = el("div", {class:"scope-note"});
    const yaml = el("textarea", {class:"config-code", rows:12, spellcheck:false});
    const sourceButton = button("", async () => {
      if (busy) return;
      try {
        if (raw) {
          const version = editVersion;
          const plan = await api("/api/validate", "POST", readRequest());
          if (version === editVersion) configure(kind, plan.config, {recipe:recipeId, workers:Number(workers.value), selection});
        } else {
          yaml.value = JSON.stringify(readForm(), null, 2);
          raw = true;
          refreshMode();
          yaml.focus();
        }
      } catch (error) { message(error.message, true); }
    }, "text-button");
    function clearSelection() {
      for (const key of Object.keys(selection)) delete selection[key];
      selectionNote.hidden = true;
    }
    if (selection.episode_ids?.length || selection.cases?.length) {
      const entries = selection.episode_ids || selection.cases;
      selectionNote.append(el("span", {}, `已限定 ${entries.length} 个${selection.episode_ids ? "回合" : "条件"}`),
        button("清除限定", () => {clearSelection(); updatePreview();}, "text-button"));
    } else selectionNote.hidden = true;
    const editors = jobs.map((job, index) => jobFields(kind, job, capabilities, index, clearSelection));
    activeEditors=editors;
    for (const editor of editors) {
      if (editors.length > 1) {
        const group = fold(editor.label(), editor.form);
        editor.form.addEventListener("change", () => {group.firstElementChild.textContent = editor.label();});
        body.append(group);
      } else body.append(editor.form);
    }
    if (raw) yaml.value = recipe?.text || JSON.stringify(config, null, 2);
    source.append(field("YAML / JSON 配方", yaml));
    const toolrow = el("div", {class:"config-tools"}, sourceButton);
    fields.append(body, source, selectionNote);
    if (kind !== "training") fields.append(fold("运行资源", field("并行进程", workers)));
    fields.append(toolrow);
    if (kind === "evaluation") {
      const name = el("input", {type:"text", value:recipeId, placeholder:"配方名称"});
      const saveButton = button("保存配方", async () => {
        const id = name.value.trim();
        if (!id) { message("请填写配方名称", true); return; }
        try {
          const old = recipes.find(r => r.id === id);
          const text = raw ? yaml.value : JSON.stringify(readForm(), null, 2);
          const saved = await api("/api/recipes/"+encodeURIComponent(id), "PUT", {
            version:id === recipeId ? savedVersion : old?.version ?? null, text});
          if (old) Object.assign(old, saved); else recipes.push(saved);
          configure(kind, saved.config, {recipe:saved.id, workers:workers.value, selection});
          message("已保存配方 " + saved.id);
        } catch (error) { message(error.message, true); }
      });
      fields.append(fold("保存为评测配方", field("配方名称", name), el("div", {class:"toolbar"}, saveButton)));
    }

    function readForm() {
      if (kind === "training") return editors[0].read();
      return {jobs:editors.map(editor => editor.read())};
    }
    readRequest = () => ({kind, title:title.value.trim(), selection, workers:Number(workers.value),
      ...(raw ? {recipe_text:yaml.value} : {config:readForm()})});
    updatePreview = (plan = null) => {
      if (plan) normalized = plan;
      let draft = normalized?.config;
      if (!raw && !draft) { try { draft = readForm(); } catch { /* Invalid fields remain editable. */ } }
      const pairs = [];
      if (draft && kind === "training") {
        const provider = capabilities.trainers.find(row => row.id === draft.trainer);
        pairs.push(["任务", taskName(draft.task)], ["训练器", explain(provider?.label || draft.trainer,provider?.description)], ["随机种子", draft.seed]);
        if (draft.dataset) pairs.push(["数据来源", draft.dataset]);
      } else if (draft?.jobs?.length) {
        const jobs = draft.jobs;
        const ids = [...new Set(jobs.map(j => j.controller))];
        const policies = ids.map(id => capabilities.policies.find(p => p.id === id)?.label || id);
        const recording = [...new Set(jobs.map(j => recordingName[j.recording]))].filter(Boolean);
        const total = jobs.reduce((count, j) => count + j.seeds.length * j.cases.length * j.grid[0] * j.grid[1], 0);
        const conditions=caseOptions(jobs.flatMap(j=>j.cases));
        const count = normalized?.planned ?? (!Object.keys(selection).length && total > 0 ? total : null);
        pairs.push(["任务", jobs.map(j => taskName(j.task)).join("、")], ["策略", policies.join("、")],
          ["测试条件",el("span",{class:"term-list"},...conditions.map(([,label,description])=>explain(label,description)))],
          ["记录内容", recording.join("、")], [normalized ? "已核对回合" : "预计回合", count], ["并行进程", workers.value]);
        if(jobs.some(j=>j.cases.some(c=>c.randomization))) {
          pairs.push(["各任务场景",jobs.map(j=>taskName(j.task)+" "+j.seeds.length*j.grid[0]*j.grid[1]+" 组").join("、")]);
          const ranges=[...new Set(jobs.flatMap(j=>j.cases.filter(c=>c.randomization).flatMap(c=>caseInfo(c).details)))];
          pairs.push(["随机范围",el("div",{class:"condition-list"},...ranges.map(line=>el("small",{class:"method-note"},line)))]);
        }
      } else pairs.push(["配置来源", raw ? "YAML 编辑器" : "表单配置"]);
      facts(byId("job-preview"), pairs);
    };
    function refreshMode() {
      body.hidden = raw;
      source.hidden = !raw;
      sourceButton.textContent = raw ? "应用配方并返回表单" : "编辑 YAML / JSON";
      normalized = null;
      message(recipe?.error && raw ? recipe.error : "", !!(recipe?.error && raw));
      updatePreview();
    }
    refreshMode();
    setBusy(false);
    fields.oninput = fields.onchange = () => {
      editVersion++;
      normalized = null;
      message("");
      updatePreview();
    };
  }

  function defaults(kind) {
    const preferred = recipes.find(r => r.config.jobs?.length && !r.error && r.config.jobs.every(j=>j.cases.every(c=>!c.randomization)));
    if (kind === "evaluation" && preferred) return configure(kind, preferred.config, {recipe:preferred.id});
    configure(kind, {});
  }
  async function send(start) {
    if (busy || !readRequest) return;
    setBusy(true);
    const version = editVersion;
    message(start ? "正在提交…" : "正在检查…");
    try {
      const response = await api(start ? "/api/runs" : "/api/validate", "POST", readRequest());
      if (start) { openJob(response.id); return; }
      if (version !== editVersion) return;
      updatePreview(response);
      message(response.kind === "training" ? "训练配置有效" : `配置有效，预计 ${response.planned} 个回合。`);
    } catch (error) { message(error.message, true); }
    finally { setBusy(false); }
  }
  form.noValidate = true;
  form.addEventListener("submit", event => { event.preventDefault(); send(true); });
  verify.addEventListener("click", () => send(false));
  typeInputs.forEach(input => input.addEventListener("change", () => changeMode(input.value)));
  return {
    async open(type, {recipeId, copy} = {}) {
      const version=++loadVersion;
      const changed=kind !== type || !capabilities;
      if (changed) {
        setBusy(true);
        try {
          const [available, presets]=await Promise.all([api("/api/capabilities?kind="+type),
            type==="evaluation" ? api("/api/recipes") : Promise.resolve([])]);
          if (version!==loadVersion) return;
          capabilities=available;
          recipes=presets;
        } finally {
          if (version===loadVersion) setBusy(false);
        }
      } else if (type==="training") {
        const fresh=await api("/api/datasets");
        if (version!==loadVersion) return;
        const previous=capabilities.datasets;
        capabilities.datasets=fresh;
        for (const editor of activeEditors) editor.refreshDataset(previous);
      }
      if (copy) {
        title.value=copy.title;
        configure(type, copy.config, {workers:copy.request.workers, selection:copy.request.selection});
      } else if (recipeId) {
        const recipe=recipes.find(item => item.id===recipeId);
        if (!recipe) throw Error("找不到这份配方");
        configure(type, recipe.config, {recipe:recipeId});
      } else if (changed) defaults(type);
      if (capabilities.unavailable.length) message(capabilities.unavailable.map(p=>p.id+" · "+p.error).join("；"), true);
    },
  };
}

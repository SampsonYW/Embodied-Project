/** Task vocabulary is shared. Method descriptions belong to the recorded experiment. */
let catalog = {};
export function initializeVocabulary(capabilities) {
  catalog = {...capabilities.terms, tasks:Object.fromEntries(capabilities.tasks.map(item => [item.id, item]))};
}
const printable = value => String(value ?? "").replace(/[_-]+/g, " ").trim();
export const term = (group,id) => Object.hasOwn(catalog[group] || {},id) ? catalog[group][id] : {label:printable(id),description:""};
export const taskName = id => term("tasks", id).label;
export const uniq = values => [...new Set(values.filter(value => value != null && value !== ""))];
export const taskIds = run => uniq(run.task_ids || run.config?.jobs?.map(job => job.task) || (run.task || "").split(/,\s*/));
export const fieldInfo = (schema, key) => Object.hasOwn(schema || {}, key) ? schema[key] : {label:printable(key)};
export function recordedPolicy(run, id) {
  return run.environment?.policies?.[id] || {label:run.policy_labels?.[id] || printable(id)};
}
export const methodsOf = run => uniq(run.policy_ids || run.config?.jobs?.map(job => job.controller) || []).map(id => recordedPolicy(run, id));
export const trainerOf = run => run.environment?.trainer || {label:run.trainer_label || printable(run.trainer || run.config?.trainer)};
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
  pair:"同一报告可比较扰动条件与默认条件。跨报告只配对任务、种子、场地范围和实际条件参数一致的回合。",
  rate:"成功回合数除以成功与未达成回合的总数。执行异常、中断和未执行回合单独计数。",
  valid:"控制器完整跑到成功或正常结束的回合计入分母。",
  steps:"一个控制步包含一次观测、动作指令和仿真器状态更新。",
  trainer:"训练器定义可更新的模型部分、训练数据来源、优化方法和导出产物。",
};
const stateTerms = {
  queued:["等待启动","已接收配置，等待本机工作进程开始执行。"], running:["运行中","工作进程正在执行实验。"],
  stopping:["正在停止","已请求中止，工作进程正在保存已有进度。"], completed:["已完成","这次运行已结束，任务成败请看回合统计。"],
  interrupted:["已中断","这次运行在全部计划执行完毕前结束。"], error:["执行异常","工作进程或实验代码出错，可在运行监控查看日志。"],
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
const props = {
  translation_mm:["平移","mm","相对标称安装位置，沿相机局部 X、Y、Z 三轴移动。",["X","Y","Z"]],
  rotation_deg:["转角","°","绕相机局部 X、Y、Z 轴的安装转角。",["X","Y","Z"]],
  radial_k1:["镜头畸变 k₁","","径向系数 k₁ 改变画面从中心到边缘的弯曲程度，0 对应无额外形变。"],
  exposure_ev:["曝光","EV","相对标称画面的曝光变化。增加 1 EV 会使亮度增益翻倍。"],
  rgb_gain:["颜色增益","","红、绿、蓝通道各自的亮度倍率。",["R","G","B"]],
  blur_sigma:["模糊强度","px","高斯模糊的标准差，以图像像素为单位。"],
  cube_initial_yaw_deg:["红块初始朝向","°","重置时红块绕桌面竖直轴的设定角度。"],
  green_initial_yaw_deg:["绿块初始朝向","°","重置时绿块绕桌面竖直轴的设定角度。"],
  cube_yaw_deg:["方块初始朝向","°","每个方块独立取值，绕桌面竖直轴旋转。"],
};
const arms = {left:"左臂", right:"右臂"};
const ranges = {
  cube_yaw_deg:["cube_yaw_deg"], front_translation_mm:["translation_mm","front"],
  front_rotation_deg:["rotation_deg","front"], radial_k1:["radial_k1","front"], exposure_ev:["exposure_ev","front"],
};
const jointOrder = "顺序为底座、肩、肘、腕俯仰、腕旋转、夹爪。";
export const rounded = (value, digits=2) => Number(value.toFixed(digits)).toString();

// The planner replaces fixed values with sampled values when both address the same parameter.
export function effectFields(spec={}, actuation) {
  spec=spec || {};
  const fields = new Map();
  function add(key, value, camera, range=false) {
    const [name, unit, hint, axes] = props[key] || [printable(key),"",""];
    const label = (camera ? cameraName(camera) + " · " : "") + name;
    const suffix = unit ? (unit==="°" ? "°" : " "+unit) : "";
    let reading;
    if (range) {
      reading = value.map(v=>compactNumber(v)+suffix).join(" 至 ");
      if (axes) reading+="（各轴独立）";
      if (key==="cube_yaw_deg") reading+="（各方块独立）";
    }
    else if (Array.isArray(value)) reading = value.map((v,i)=>(axes?.[i] || "")+" "+rounded(v,3)+suffix).join("　");
    else reading = compactNumber(value)+suffix;
    fields.set([camera,key].join("/"), {key,label,value:reading,mode:range ? "每局均匀抽样" : "设定值",hint,
      group:camera ? "camera" : "yaw"});
  }
  for (const [key,value] of Object.entries(spec.scene || {})) add(key,value);
  for (const group of ["mounts","images"]) for (const [camera,values] of Object.entries(spec[group] || {})) {
    for (const [key,value] of Object.entries(values)) add(key,value,camera);
  }
  for (const [key,bounds] of Object.entries(spec.randomization || {})) {
    if (key==="cube_yaw_deg") {
      fields.delete("/cube_initial_yaw_deg");
      fields.delete("/green_initial_yaw_deg");
    }
    const [prop,camera]=ranges[key] || [key];
    add(prop,bounds,camera,true);
  }
  const result=[...fields.values()];
  const sigma=actuation?.std_rad ?? spec.robot?.action_noise_std_rad;
  if (Number.isFinite(sigma)) result.push({key:"noise",group:"noise",label:"关节执行噪声",mode:sigma ? "每关节每步抽样" : "关闭",
    value:sigma ? "均值 0，标准差 "+compactNumber(sigma)+" rad（约 "+compactNumber(Number((sigma*180/Math.PI).toPrecision(2)))+"°）" : "0 rad",
    hint:"每个控制步、每个有效关节各自采样高斯指令误差。标准差描述噪声幅度。"+(actuation?.seed!=null ? "本策略本局的噪声种子为 "+actuation.seed+"。" : "")});
  const jointVector=(label,values)=>result.push({label,mode:"设定值",group:"robot",value:values.map(compactNumber).join("、")+" rad",hint:jointOrder});
  if (spec.robot?.initial_qpos_rad) jointVector("初始关节角",spec.robot.initial_qpos_rad);
  for (const [arm,bias] of Object.entries(spec.robot?.action_bias_rad || {})) jointVector((arms[arm] || printable(arm))+"固定指令偏差",bias);
  return result;
}
function canonical(value) {
  if (Array.isArray(value)) return value.map(canonical);
  if (value && typeof value === "object") return Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])]));
  return value;
}
export function conditionKey(spec, includeName=true) {
  const {name,label,description,...effects} = spec;
  if(effects.robot?.action_noise_std_rad===0) {
    effects.robot={...effects.robot};
    delete effects.robot.action_noise_std_rad;
    if(!Object.keys(effects.robot).length) delete effects.robot;
  }
  return JSON.stringify(canonical(includeName ? [name,effects] : effects));
}
export function configuredCase(run, row) {
  return run?.config?.jobs?.find(job => job.task === row.task)?.cases.find(item => item.name === row.case) || row.perturbation || {name:row.case};
}
export function caseInfo(spec = {}) {
  const registered = catalog.cases?.[spec.name];
  const fields=effectFields(spec);
  const variant=fields.filter(f=>f.mode!=="关闭").map(f=>f.label).join("、");
  const label = spec.label || registered?.label || variant || "默认场景";
  const lines=fields.map(f=>f.label+"　"+f.value+"（"+f.mode+"）");
  const description = uniq([spec.description || registered?.description, ...lines]).join("\n");
  return {label, description, details:lines, variant,
    key:JSON.stringify([label,conditionKey(spec,false)]), id:spec.name};
}
export function caseOptions(specs) {
  const items = [...new Map(specs.map(spec => {const item=caseInfo(spec);return [item.key,item];})).values()];
  return items.map(item => {
    const peers = items.filter(other => other.label === item.label);
    let label = item.label;
    if (peers.length > 1) {
      const detail = item.details.find(line => peers.every(other => other===item || !other.details.includes(line)));
      const distinctVariant=item.variant && peers.every(other=>other===item || other.variant!==item.variant);
      label += " · " + (distinctVariant ? item.variant : detail || "默认设置");
    }
    return [item.key,label,item.description];
  });
}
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
  const methods = row.kind === "training" ? [trainerOf(row).label] : methodsOf(row).map(item => item.label);
  return uniq([...tasks, ...methods.filter(name => !display.includes(name))]).join(" · ");
}
export const shortId = id => id?.split("-").at(-1)?.slice(-6) || "";
export const activeState = state => ["queued","running","stopping"].includes(state);

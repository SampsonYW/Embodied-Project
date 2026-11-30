/** Common condition metadata for report filters, episode details and playback. */
import {cameraName, compactNumber, defaultInitialQpos, printable, term, uniq} from "./vocabulary.js";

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
    const identity = [camera,key].join("/");
    const neutral = key === "rgb_gain" ? 1 : 0;
    if ([value].flat().every(v => v === neutral)) {
      fields.delete(identity);
      return;
    }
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
    fields.set(identity, {key,label,name,camera,value:reading,mode:range ? "每局均匀抽样" : "设定值",hint,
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
  if (Number.isFinite(sigma) && sigma > 0) result.push({key:"noise",group:"noise",label:"关节执行噪声",mode:"每关节每步抽样",
    value:"均值 0，标准差 "+compactNumber(sigma)+" rad（约 "+compactNumber(Number((sigma*180/Math.PI).toPrecision(2)))+"°）",
    hint:"每个控制步、每个有效关节各自采样高斯指令误差。标准差描述噪声幅度。"+(actuation?.seed!=null ? "本策略本局的噪声种子为 "+actuation.seed+"。" : "")});
  const jointVector=(label,values)=>result.push({label,mode:"设定值",group:"robot",value:values.map(compactNumber).join("、")+" rad",hint:jointOrder});
  const initial = spec.robot?.initial_qpos_rad;
  if (initial?.some((v, i) => v !== defaultInitialQpos[i])) jointVector("初始关节角", initial);
  for (const [arm,bias] of Object.entries(spec.robot?.action_bias_rad || {})) {
    if (bias.some(v => v !== 0)) jointVector((arms[arm] || printable(arm))+"固定指令偏差",bias);
  }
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
  const registered = term("cases", spec.name);
  const fields=effectFields(spec);
  const variant=fields.map(f=>f.label).join("、");
  const label = spec.label || registered.label || variant || "测试条件";
  const lines=fields.map(f=>f.label+"　"+f.value+"（"+f.mode+"）");
  const description = uniq([spec.description, ...lines]).join("\n");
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

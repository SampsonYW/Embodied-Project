import {element as el, explain} from "./ui.js";
import {caseInfo, conditionKey, effectFields, rounded, taskName, uniq} from "./vocabulary.js";

const positionHint = "方块中心的桌面世界坐标。X、Y 为两个水平方向，单位为毫米。";
const orientationHint = "重置并静置后实测的朝向，绕桌面的竖直轴旋转。";
const missing = row => row.live ? "回合结束后显示" : "未记录";

function readings(fields) {
  const grid=el("dl",{class:"perturb-grid"});
  for(const {label,mode,value,hint} of fields) {
    grid.append(el("div",{class:"perturb-item"},
      el("dt",{},explain(label,hint),mode ? el("small",{},mode) : null),
      el("dd",{},value)));
  }
  return grid;
}

function positionRule(grid) {
  const divided=grid?.some(n=>n>1);
  return {label:"方块起始位置",mode:"按种子抽样",value:divided ? "红块在 "+grid.join(" × ")+" 个分区内分别取样" : "在任务起始区内摆放",
    hint:"种子决定开局摆放。双块任务还会让两块保持间隔。布局分区只约束红块。"};
}

function cameraDefault() {
  return {label:"相机安装与成像",value:"使用任务标定，无额外扰动"};
}

function configuredFields(spec, grid) {
  const fields=effectFields(spec);
  const yaw=fields.filter(f=>f.group==="yaw"), cameras=fields.filter(f=>f.group==="camera");
  const arm=fields.filter(f=>f.group==="robot" || f.group==="noise");
  return [positionRule(grid), ...(yaw.length ? yaw : [{label:"方块初始朝向",value:"使用任务默认朝向"}]),
    ...(cameras.length ? cameras : [cameraDefault()]), ...arm,
    ...(!arm.some(f=>f.group==="noise") ? [{label:"关节执行噪声",value:"配方未设置"}] : [])];
}

function selectedCase(run, task, name) {
  const planned=run.control?.cases_by_task;
  if(planned) return planned[task]?.includes(name);
  const filter=run.request?.selection || {};
  if(filter.cases?.length) return filter.cases.includes(task+"="+name);
  if(filter.episode_ids?.length) {
    const prefix=task+"--"+name+"--";
    return filter.episode_ids.some(id=>id.startsWith(prefix) && /^x\d+-y\d+-s\d+$/.test(id.slice(prefix.length)));
  }
  return true;
}

export function reportConditions(run, task, selected, remember) {
  const groups=new Map();
  for(const job of run.config.jobs.filter(j=>!task || j.task===task)) {
    for(const spec of job.cases || []) {
      if(!selectedCase(run,job.task,spec.name)) continue;
      const key=JSON.stringify([conditionKey(spec,false),caseInfo(spec).label,job.grid || [1,1]]);
      if(!groups.has(key)) groups.set(key,{key,spec,grid:job.grid,tasks:[]});
      groups.get(key).tasks.push(job.task);
    }
  }
  if(!groups.size) return null;
  const section=el("section",{class:"report-conditions"});
  const heading=el("h3",{},"场景扰动");
  section.setAttribute("aria-label","本次评测的场景扰动");
  const controls=el("div",{class:"perturb-options"});
  controls.setAttribute("role","group");
  controls.setAttribute("aria-label","选择测试条件");
  const body=el("div");
  section.append(heading,controls,body);
  const options=[...groups.values()];
  function show(group) {
    for(const button of controls.querySelectorAll("button")) button.setAttribute("aria-pressed",String(button.value===group.key));
    const tasks=uniq(group.tasks).map(taskName).join("、");
    const info=caseInfo(group.spec);
    const caption=el("p",{class:"perturb-caption"},el("strong",{},"配方设置")," · ",info.label," · ",tasks);
    body.replaceChildren(caption,readings(configuredFields(group.spec,group.grid)));
  }
  if(options.length>1) {
    const labels=options.map(g=>caseInfo(g.spec).label);
    for(const [i,group] of options.entries()) {
      const name=labels[i];
      const peers=options.filter((g,j)=>j!==i && labels[j]===name);
      let detail="";
      if(peers.length) {
        const others=peers.map(g=>configuredFields(g.spec,g.grid));
        const change=configuredFields(group.spec,group.grid).find(f=>others.every(rows=>!rows.some(r=>r.label===f.label && r.value===f.value)));
        detail=" · "+(change ? change.label+" "+change.value : uniq(group.tasks).map(taskName).join("、"));
      }
      const button=el("button",{type:"button",value:group.key},name+detail);
      button.addEventListener("click",()=>{remember(group.key);show(group);});
      controls.append(button);
    }
  } else controls.hidden=true;
  show(groups.get(selected) || options[0]);
  return section;
}

function cubeReadings(row) {
  const starts=row.initial_positions_m || {}, yaw=row.initial_cube_yaw_deg || {};
  const positions=[], angles=[];
  for(const [key,name] of [["red","红块"],["green","绿块"]]) {
    const xyz=starts[key+"_position_m"] ?? (key==="red" ? starts.cube_position_world_m : null) ?? row.paths?.[key]?.[0];
    if(xyz?.length>=2) positions.push(name+"　X "+rounded(xyz[0]*1000,1)+" mm，Y "+rounded(xyz[1]*1000,1)+" mm");
    if(Number.isFinite(yaw[key])) angles.push(name+" "+rounded(yaw[key])+"°");
  }
  return {positions,angles};
}

export function episodeConditions(row, configured=row.configured_case) {
  const spec=row.perturbation;
  const {positions,angles}=cubeReadings(row);
  const fields=[{label:"方块起始位置",mode:positions.length ? "开局实测" : "",value:positions.join("\n") || missing(row),hint:positionHint}];
  const effects=effectFields(spec || {},row.actuation);
  const ranges=effectFields(configured).filter(f=>f.mode==="每局均匀抽样");
  const yawRange=ranges.find(f=>f.key==="cube_yaw_deg");
  if(angles.length || !effects.some(f=>f.group==="yaw")) {
    fields.push({label:"方块初始朝向",mode:angles.length ? "开局实测" : "",value:angles.join("　") || missing(row),
      hint:orientationHint+(yawRange ? " 配方范围为 "+yawRange.value+"。" : "")});
  }
  for(const entry of effects) {
    if(angles.length && entry.group==="yaw") continue;
    const range=ranges.find(f=>f.label===entry.label) || (entry.group==="yaw" ? yawRange : null);
    fields.push(range ? {...entry,mode:"本局抽样",hint:entry.hint+" 配方范围为 "+range.value+"。"} : entry);
  }
  if(!effects.some(f=>f.group==="camera")) fields.push(spec ? cameraDefault() : {label:"相机安装与成像",value:missing(row)});
  if(!effects.some(f=>f.group==="noise")) fields.push({label:"关节执行噪声",value:spec ? "本局未记录噪声参数" : missing(row)});
  return readings(fields);
}

export function episodePreview(row) {
  const angle=row.initial_cube_yaw_deg?.red, ev=row.perturbation?.images?.front?.exposure_ev;
  return [Number.isFinite(angle) ? "红块 "+rounded(angle,1)+"°" : "", Number.isFinite(ev) ? "前视曝光 "+rounded(ev)+" EV" : ""].filter(Boolean).join(" · ");
}

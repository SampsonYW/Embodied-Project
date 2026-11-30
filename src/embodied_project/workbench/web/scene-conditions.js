import {element as el, explain} from "./ui.js";
import {caseInfo, conditionKey, effectFields, rounded} from "./conditions.js";
import {cameraName, compactNumber, taskName, uniq} from "./vocabulary.js";

const positionHint = "方块中心的桌面世界坐标。X、Y 为两个水平方向，单位为毫米。";
const orientationHint = "重置并静置后实测的朝向，绕桌面的竖直轴旋转。";

function readings(fields) {
  if (!fields.length) return null;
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

function reportFields(group) {
  const fields = effectFields(group.spec);
  if (group.grid) fields.unshift(positionRule(group.grid));
  if (group.spec.camera_profile) {
    const cameras = new Map();
    for (const row of group.rows) {
      for (const field of effectFields(row.perturbation)) {
        if (!field.camera) continue;
        if (!cameras.has(field.camera)) cameras.set(field.camera, new Set());
        cameras.get(field.camera).add(field.name);
      }
    }
    for (const [camera,names] of cameras) {
      fields.push({label:cameraName(camera), mode:"已记录的改动", value:[...names].join("、")});
    }
  }
  return fields;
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
      if(!groups.has(key)) groups.set(key,{key,spec,grid:job.grid,tasks:[],rows:[]});
      const group = groups.get(key);
      group.tasks.push(job.task);
      group.rows.push(...run.episodes.filter(row => row.task === job.task && row.case === spec.name));
    }
  }
  if(!groups.size) return null;
  const section=el("section",{class:"report-conditions"});
  const heading=el("h3",{},"测试条件");
  section.setAttribute("aria-label","本次评测的测试条件");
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
    const seeds = uniq(group.rows.map(row => row.seed)).length;
    const caption=el("p",{class:"perturb-caption"},el("strong",{},info.label)," · ",tasks,
      seeds ? " · "+seeds+" 个已记录种子" : "");
    body.replaceChildren(caption);
    const grid=readings(reportFields(group));
    if (grid) body.append(grid);
  }
  if(options.length>1) {
    const labels=options.map(g=>caseInfo(g.spec).label);
    for(const [i,group] of options.entries()) {
      const name=labels[i];
      const peers=options.filter((g,j)=>j!==i && labels[j]===name);
      let detail="";
      if(peers.length) {
        const others=peers.map(reportFields);
        const change=reportFields(group).find(f=>others.every(rows=>!rows.some(r=>r.label===f.label && r.value===f.value)));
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
    if(Number.isFinite(yaw[key]) && rounded(yaw[key])!=="0") angles.push(name+" "+rounded(yaw[key])+"°");
  }
  return {positions,angles};
}

export function episodeConditions(row, configured=row.configured_case) {
  const spec=row.perturbation;
  const {positions,angles}=cubeReadings(row);
  const fields=[];
  if (positions.length) fields.push({label:"方块起始位置",mode:"开局实测",value:positions.join("\n"),hint:positionHint});
  const effects=effectFields(spec || {},row.actuation);
  const ranges=effectFields(configured).filter(f=>f.mode==="每局均匀抽样");
  const yawRange=ranges.find(f=>f.key==="cube_yaw_deg");
  if(angles.length) {
    fields.push({label:"方块初始朝向",mode:"开局实测",value:angles.join("　"),
      hint:orientationHint+(yawRange ? " 配方范围为 "+yawRange.value+"。" : "")});
  }
  for(const entry of effects) {
    if(entry.group==="yaw" && Number.isFinite(row.initial_cube_yaw_deg?.[entry.key.startsWith("green") ? "green" : "red"])) continue;
    const range=ranges.find(f=>f.label===entry.label) || (entry.group==="yaw" ? yawRange : null);
    if (range) fields.push({...entry,mode:"本局抽样",hint:entry.hint+" 配方范围为 "+range.value+"。"});
    else fields.push(entry.camera && configured?.camera_profile ? {...entry,mode:"本局抽样"} : entry);
  }
  return readings(fields);
}

export function episodePreview(row) {
  const angle=row.initial_cube_yaw_deg?.red, ev=row.perturbation?.images?.front?.exposure_ev;
  return [Number.isFinite(angle) && rounded(angle,1)!=="0" ? "红块 "+rounded(angle,1)+"°" : "",
    Number.isFinite(ev) && ev!==0 ? "前视曝光 "+compactNumber(Number(ev.toPrecision(3)))+" EV" : ""].filter(Boolean).join(" · ");
}

import {directoryMeta, kindName, runTitle, shortId, stateInfo, taskIds, taskName, term} from "./vocabulary.js";
export {kindName,taskName} from "./vocabulary.js";

export const byId = id => document.getElementById(id);

export function element(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value != null) node[key] = value;
  }
  for (const child of children) if (child != null) node.append(child);
  return node;
}

export const option = (value,label,description) => element("option",{value,title:description},label);
export function select(choices,value) {
  const node=element("select",{},...choices.map(([id,label,description])=>option(id,label,description)));
  if (value != null) node.value=value;
  return node;
}
export function explain(label,description,style="term") {
  if (!description) return element("span",{},label);
  const control=element("button",{type:"button",class:style},label);
  control.dataset.explanation=description;
  return control;
}
let fieldId=0;
export function field(label,node,description) {
  if (!description) return element("label",{class:"field"},label,node);
  if (!node.id) node.id="field-"+(++fieldId);
  const help=explain("?",description,"help-icon");
  help.setAttribute("aria-label",label+"说明");
  return element("div",{class:"field"},element("div",{class:"field-caption"},element("label",{htmlFor:node.id},label),help),node);
}
export const button = (label,action,style="") =>
  element("button",{type:"button",class:"button "+style,onclick:action},label);
export const stateName = state => stateInfo(state).label;
const dateFormat = new Intl.DateTimeFormat("zh-CN", {month:"2-digit", day:"2-digit", hour:"2-digit", minute:"2-digit", hour12:false});
export const shortDate = stamp => stamp ? dateFormat.format(new Date(stamp)) : "";

export function stateBadge(state,interactive=false) {
  const info=stateInfo(state);
  if(interactive) return explain(info.label,info.description,"term badge "+state);
  return element("span", {class:"badge "+state, title:info.description}, info.label);
}
export function recordingLinks(recordings) {
  return (recordings || []).map(({id,task,seed},index,all) => element("a", {
    class:"button quiet", href:"#trajectory/"+encodeURIComponent(id),
  }, "查看录制现场" + (task ? " · "+taskName(task)+(seed!=null ? " · 种子 "+seed : "") : all.length>1 ? " "+(index+1) : "")));
}

export async function api(path, method = "GET", body, signal) {
  const options = {method, signal, cache:"no-store"};
  if (body !== undefined) {
    options.headers = {"Content-Type":"application/json"};
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw Error(data.error || `请求失败（${response.status}）`);
  return data;
}

export function notice(message, error = false) {
  const panel = byId("notice");
  panel.hidden = !message;
  panel.classList.toggle("error", error);
  panel.textContent = message;
}

export function tabs(nav, entries, initial, changed) {
  const buttons = new Map();
  const choose = id => {
    for (const [, panel] of entries) {
      const tab = buttons.get(panel.id);
      const active = panel.id === id;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      panel.hidden = !active;
    }
    changed(id);
  };
  for (const [label, panel] of entries) {
    const tab = element("button", {type:"button", id:panel.id+"-tab", onclick:() => choose(panel.id)}, label);
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-controls", panel.id);
    panel.setAttribute("role", "tabpanel");
    panel.setAttribute("aria-labelledby", tab.id);
    buttons.set(panel.id, tab);
  }
  nav.replaceChildren(...buttons.values());
  nav.setAttribute("role", "tablist");
  nav.onkeydown = event => {
    const keys = [...buttons.keys()];
    const index = keys.findIndex(key => buttons.get(key) === event.target);
    const next = {ArrowLeft:(index+keys.length-1) % keys.length, ArrowRight:(index+1) % keys.length,
      Home:0, End:keys.length-1}[event.key];
    if (index < 0 || next == null) return;
    event.preventDefault();
    choose(keys[next]);
    buttons.get(keys[next]).focus();
  };
  if (entries.length) choose(buttons.has(initial) ? initial : entries[0][1].id);
}

export function revealDirectorySelection(list) {
  const current = list.querySelector("a[aria-current]");
  if (!current || !list.clientHeight) return;
  const bounds = list.getBoundingClientRect(), item = current.getBoundingClientRect();
  if (item.top < bounds.top || item.bottom > bounds.bottom) {
    list.scrollTop += item.top - bounds.top - (list.clientHeight - item.height) / 2;
  }
}

export function setupDirectories() {
  for (const directory of document.querySelectorAll(".directory")) {
    const toggle = directory.querySelector(".directory-toggle");
    const expand = open => {
      directory.classList.toggle("expanded", open);
      toggle.setAttribute("aria-expanded", String(open));
      toggle.textContent = open ? "收起目录" : "展开目录";
      if (open) revealDirectorySelection(directory.querySelector(".record-list"));
    };
    toggle.addEventListener("click", () => expand(!directory.classList.contains("expanded")));
    directory.querySelector(".record-list").addEventListener("click", event => {
      if (event.target.closest("a")) expand(false);
    });
  }
}

export function runDirectory(prefix,route) {
  const list=byId(prefix+"-list"), search=byId(prefix+"-search"), count=byId(prefix+"-count");
  const tasks=byId(prefix+"-task");
  let rows=[], selected=null, signature="";
  function draw() {
    const query=search.value.trim().toLowerCase();
    const visible=rows.filter(row=>(!tasks?.value || taskIds(row).includes(tasks.value)) &&
      [runTitle(row),row.title,directoryMeta(row),shortDate(row.started_at),kindName(row.kind),stateName(row.state),row.id].join(" ").toLowerCase().includes(query));
    count.textContent=String(visible.length);
    list.replaceChildren(...visible.map(row=>{
      const title=runTitle(row);
      const repeated=rows.some(other=>other!==row && runTitle(other)===title);
      const stamp=shortDate(row.started_at)+(repeated ? " · "+shortId(row.id) : "");
      const link=element("a",{href:"#"+route+"/"+encodeURIComponent(row.id),class:"list-item"},
        element("strong",{class:"list-title"},title),element("small",{},[directoryMeta(row),stamp].filter(Boolean).join(" · ")),stateBadge(row.state));
      if(row.id===selected) link.setAttribute("aria-current","true");
      return link;
    }));
    if(!visible.length) list.append(element("p",{class:"empty-state compact"}, rows.length ? "没有匹配的记录" : "暂无运行记录"));
  }
  search.addEventListener("input",draw);
  tasks?.addEventListener("change",draw);
  return (items,id)=>{
    const next=JSON.stringify([items,id]);
    if(next===signature) return;
    signature=next; rows=items; selected=id;
    if (tasks) {
      const ids=[...new Set(rows.flatMap(taskIds))], prior=tasks.value;
      tasks.replaceChildren(option("","全部任务"),...ids.map(key=>option(key,taskName(key),term("tasks",key).description)));
      tasks.value=ids.includes(prior)?prior:"";
      tasks.parentElement.hidden=ids.length<2;
    }
    draw(); revealDirectorySelection(list);
  };
}

export function facts(node, pairs) {
  node.replaceChildren(...pairs.filter(([,value]) => value != null && value !== "").flatMap(([key,value]) => [
    element("dt", {}, key), element("dd", {}, value),
  ]));
}

export function fold(title, ...children) {
  return element("details", {class:"settings-fold"}, element("summary", {}, title), element("div", {class:"fold-body stack"}, ...children));
}

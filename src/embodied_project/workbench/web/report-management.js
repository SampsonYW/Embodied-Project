import {api, byId, button, element as el, field, kindName, notice, shortDate} from "./ui.js";
import {activeState, directoryMeta, runTitle, shortId} from "./vocabulary.js";

const reportPath = id => "/api/runs/" + encodeURIComponent(id);
const trashPath = id => "/api/trash/" + encodeURIComponent(id);

export function createReportManagement(openReport) {
  const dialog=byId("report-dialog"), body=byId("report-dialog-body"), title=byId("dialog-title");
  const search=byId("trash-search"), list=byId("trash-list");
  let rows=[], signature="", sequence=0, saving=false, opener;
  function close() { if (!saving && dialog.open) dialog.close(); }
  dialog.addEventListener("cancel",event=>{if(saving) event.preventDefault();});
  dialog.addEventListener("close",()=>{if(opener?.isConnected) opener.focus({preventScroll:true});});
  window.addEventListener("hashchange",close);
  function show(heading,trigger) {
    title.textContent=heading;
    body.replaceChildren();
    if (!dialog.open) {
      opener=trigger;
      dialog.showModal();
    }
  }
  async function save(action,feedback,success) {
    if(saving) return;
    saving=true;
    const controls=[...dialog.querySelectorAll("button,input")];
    controls.forEach(control=>{control.disabled=true;});
    feedback.textContent="正在保存…";
    try {
      await action();
    } catch (error) {
      feedback.textContent=error.message;
      feedback.classList.add("error");
      return;
    } finally {
      saving=false;
      controls.forEach(control=>{control.disabled=false;});
    }
    dialog.close();
    await success();
  }
  function confirmation(row, permanent, trigger, done) {
    const action=permanent?"永久删除":"移入回收站";
    show(action+"整次运行",trigger);
    const feedback=el("p",{class:"form-feedback"});feedback.setAttribute("role","status");
    body.append(el("p",{},el("strong",{},runTitle(row))),
      el("p",{class:"hint"},permanent ? "整次运行的报告、回合、轨迹、录像和关联标注将永久删除，删除后无法恢复。" :
        "整次运行的报告、回合、轨迹、录像和关联标注将一起移入回收站。恢复后可继续查看。"),feedback,
      el("div",{class:"dialog-actions"},button("取消",close),button("确认"+action,()=>save(
        ()=>api((permanent?trashPath:reportPath)(row.id),"DELETE",{}),feedback,done),"danger")));
    body.querySelector("button").focus();
  }
  function manage(run,trigger,changed) {
    if(activeState(run.state) || run.kind==="training") return;
    show("管理报告",trigger);
    const input=el("input",{type:"text",value:run.title,maxLength:140,required:true});
    const feedback=el("p",{class:"form-feedback"});feedback.setAttribute("role","status");
    const form=el("form",{class:"stack"},field("报告名称",input),feedback,
      el("div",{class:"dialog-actions"},button("取消",close),el("button",{type:"submit",class:"button primary"},"保存名称")));
    form.onsubmit=event=>{
      event.preventDefault();
      const name=input.value.trim();
      if(!name) {feedback.textContent="请输入报告名称。";input.focus();return;}
      save(()=>api(reportPath(run.id),"PATCH",{title:name}),feedback,async()=>{await changed(run.id);notice("报告名称已更新。");});
    };
    body.append(form,el("div",{class:"dialog-secondary"},button("移入回收站",event=>confirmation(run,false,event.currentTarget,
      async()=>{await changed(null);notice("整次运行已移入回收站。");}),"danger")));
    input.focus();input.select();
  }
  function drawTrash() {
    const query=search.value.trim().toLowerCase();
    const filtered=rows.filter(row=>[runTitle(row),directoryMeta(row),shortDate(row.started_at),shortId(row.id)].join(" ").toLowerCase().includes(query));
    byId("trash-count").textContent=String(filtered.length);
    if (!filtered.length) {
      list.replaceChildren(el("p",{class:"empty-state"},rows.length?"没有匹配的报告":"回收站为空。"));
      return;
    }
    list.replaceChildren(...filtered.map(row=>{
      const recover=button("恢复",async event=>{
        const control=event.currentTarget;control.disabled=true;
        try {
          await api(trashPath(row.id)+"/restore","POST",{});
          await refresh();openReport(row.id);
        } catch(error) {notice(error.message,true);control.disabled=false;}
      });
      const remove=button(row.purging ? "重试永久删除" : "永久删除",event=>confirmation(row,true,event.currentTarget,async()=>{
        await refresh();notice("已永久删除整次运行。");
      }),"danger");
      return el("article",{class:"trash-row"},el("div",{class:"stack tight"},el("h3",{},runTitle(row)),
        el("small",{class:"meta"},[kindName(row.kind),directoryMeta(row),shortDate(row.started_at),shortId(row.id)].filter(Boolean).join(" · "))),
        el("div",{class:"toolbar"},row.purging ? el("span",{class:"meta"},"永久删除待重试") : recover,remove));
    }));
  }
  search.addEventListener("input",drawTrash);
  async function refresh() {
    const generation=++sequence, next=await api("/api/trash");
    if(generation!==sequence) return;
    const serialized=JSON.stringify(next);
    if(serialized!==signature) {rows=next;signature=serialized;drawTrash();}
  }
  return {manage,refresh};
}

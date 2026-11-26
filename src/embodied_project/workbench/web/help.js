/** Share one tooltip across tables, forms and the player. Focus and tap expose the same text. */
export function setupHelp() {
  const tip = document.createElement("div");
  tip.className = "term-tooltip";
  tip.id = "term-tooltip";
  tip.setAttribute("role","tooltip");
  tip.hidden=true;
  document.body.append(tip);
  let active=null, pinned=null;
  function close() {
    if (active) active.removeAttribute("aria-describedby");
    active=pinned=null;
    tip.hidden=true;
  }
  function show(target) {
    if (!target?.dataset.explanation) return;
    if (active && active!==target) active.removeAttribute("aria-describedby");
    active=target;
    active.setAttribute("aria-describedby",tip.id);
    tip.textContent=target.dataset.explanation;
    tip.hidden=false;
    const box=target.getBoundingClientRect(), size=tip.getBoundingClientRect();
    const left=Math.max(8,Math.min(box.left,innerWidth-size.width-8));
    let top=box.bottom+6;
    if (top+size.height>innerHeight-8) top=Math.max(8,box.top-size.height-6);
    tip.style.left=left+"px"; tip.style.top=top+"px";
  }
  const find=event => event.target.closest?.("[data-explanation]");
  document.addEventListener("pointerover",event => {if (!pinned && event.pointerType==="mouse") {const target=find(event); if (target) show(target);}});
  document.addEventListener("pointerout",event => {if (!pinned && active && active!==document.activeElement && !active.contains(event.relatedTarget)) close();});
  document.addEventListener("focusin",event=> {const target=find(event); if(target) show(target); else close();});
  document.addEventListener("click",event=> {
    const target=find(event);
    if (!target) { close(); return; }
    if (pinned===target) close(); else { pinned=target; show(target); }
  });
  document.addEventListener("keydown",event=> {if(event.key==="Escape") close();});
  window.addEventListener("resize",close);
  window.addEventListener("scroll",event=> {if (event.target!==tip) close();},true);
  window.addEventListener("hashchange",close);
}

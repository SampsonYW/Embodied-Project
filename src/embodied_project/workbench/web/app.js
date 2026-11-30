import {initializeVocabulary} from "./vocabulary.js";
import {setupHelp} from "./help.js";
import {createReportManagement} from "./report-management.js";
import {api, byId, notice, setupDirectories} from "./ui.js";
import {createLibrary} from "./library.js";
import {createResults} from "./results.js";
import {showCourseResults} from "./course.js";

const sections = [...document.querySelectorAll("[data-page]")];
let page, reportView, library, results, management;

function navigate(hash) {
  if (location.hash.slice(1) === hash) void route();
  else location.hash = hash;
}

function showPage(name) {
  if (page === "trajectories" && name !== page) library.close();
  if (page === "results" && name !== page) results.close();
  if (page !== name) window.scrollTo(0, 0);
  page = name;
  for (const link of sections) {
    const active = link.dataset.page === name;
    byId("page-" + link.dataset.page).hidden = !active;
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
}

async function route() {
  notice("");
  try {
    const [path, query] = location.hash.slice(1).split("?");
    const [key, id, other] = path.split("/").map(decodeURIComponent);
    if (key === "course") {
      showPage("course");
      await showCourseResults();
    } else if (key === "results" || key === "trash") {
      showPage("results");
      reportView=key;
      byId("active-reports").hidden=key!=="results";
      byId("trash-reports").hidden=key!=="trash";
      for (const [node,active] of [[byId("nav-reports"),key==="results"],[byId("nav-trash"),key==="trash"]]) {
        if(active) node.setAttribute("aria-current","page"); else node.removeAttribute("aria-current");
      }
      if (key==="trash") { results.close(); await management.refresh(); } else await results.refresh(id || null);
    } else if (["experiments", "recipe", "runs", "job"].includes(key)) {
      const report = key === "job" && id?.startsWith("e~") ? "/" + encodeURIComponent(id) : "";
      location.replace("#results" + report);
    } else {
      const entering = page !== "trajectories";
      showPage("trajectories");
      await library.open(id, other, new URLSearchParams(query).get("report"), entering);
    }
  } catch (error) {
    if (error.name !== "AbortError") notice(error.message, true);
  }
}

async function start() {
  document.querySelector(".skip-link").addEventListener("click", event => {
    event.preventDefault();
    byId("workspace").focus();
  });
  setupDirectories();
  setupHelp();
  try {
    const catalog = await api("/api/catalog");
    initializeVocabulary(catalog);
    const openResults = id => navigate(id ? "results/" + encodeURIComponent(id) : "results");
    management = createReportManagement(openResults);
    library = createLibrary(catalog);
    results = createResults({openResults, manage:management.manage, notice, openTrajectory:(id, other, report) => {
      const path = [id, other].filter(Boolean).map(encodeURIComponent).join("/");
      navigate("trajectory/" + path + "?report=" + encodeURIComponent(report));
    }});
    window.addEventListener("hashchange", route);
    byId("connection-status").textContent = "已连接";
    await route();
    let syncing = false;
    setInterval(async () => {
      if (syncing || document.hidden || page !== "results" || reportView !== "results" || !results.needsRefresh()) return;
      syncing = true;
      try {
        await results.refresh();
        byId("connection-status").textContent = "已连接";
      } catch (error) {
        if (error.name !== "AbortError") byId("connection-status").textContent = "连接中断";
      } finally {
        syncing = false;
      }
    }, 3000);
  } catch (error) {
    byId("connection-status").textContent = "连接失败";
    notice(error.message, true);
  }
}
start();

import {byId, button, element as el} from "./ui.js";
import {cameraName, pct, term} from "./vocabulary.js";
import {loadCourseResults} from "./course-data.js";

const dateFormat = new Intl.DateTimeFormat("zh-CN", {year:"numeric", month:"2-digit", day:"2-digit"});
let request;

function replayUrl(report, example) {
  return "#trajectory/" + encodeURIComponent(example.id) + "?report=" + encodeURIComponent(report.id);
}

function cover(task, report) {
  const sample = report?.success || report?.failure;
  if (!sample) return el("div", {class:"course-cover course-placeholder"}, "暂无回放画面");
  const outcome = report.success ? "成功回合" : "失败回合";
  const picture = el("img", {width:640, height:480, decoding:"async"});
  const unavailable = el("span", {hidden:true}, "相机画面暂不可用");
  const link = el("a", {class:"course-cover", href:replayUrl(report, sample)}, picture, unavailable,
    el("span", {class:"course-play"}, "播放回合"));
  link.setAttribute("aria-label", task.label + " · " + outcome + "回放");
  const controls = el("div", {class:"course-cameras"});
  controls.setAttribute("role", "group");
  controls.setAttribute("aria-label", task.label + "回放相机");
  function show(camera) {
    picture.hidden = false;
    unavailable.hidden = true;
    link.classList.remove("course-placeholder");
    picture.alt = task.label + outcome + "的" + cameraName(camera) + "终局画面";
    picture.src = "/api/trajectory/" + encodeURIComponent(sample.id) + "/frame/" + sample.frame + "/" + camera;
    for (const item of controls.children) item.setAttribute("aria-pressed", String(item.value === camera));
  }
  for (const camera of task.cameras) {
    controls.append(el("button", {type:"button", value:camera, onclick:() => show(camera)}, cameraName(camera)));
  }
  picture.addEventListener("error", () => {
    picture.hidden = true;
    unavailable.hidden = false;
    link.classList.add("course-placeholder");
  });
  show("front");
  return el("figure", {class:"course-media"}, link, controls);
}

function reportLink(title, url, description) {
  const link = el("a", {class:"course-link", href:url}, title);
  link.setAttribute("aria-label", description);
  return link;
}

function resultRow(taskName, report) {
  const heading = el("div", {class:"course-row-head"}, el("h3", {}, "课程成功率"));
  const row = el("section", {class:"course-result"}, heading);
  if (!report) {
    row.append(el("p", {class:"course-pending"}, "尚未发布"));
    return row;
  }
  const links = el("div", {class:"course-links"},
    reportLink("报告", "#results/" + encodeURIComponent(report.id), taskName + "评测报告"));
  if (report.success) links.append(reportLink("成功回放", replayUrl(report, report.success), taskName + "成功回放"));
  if (report.failure) links.append(reportLink("失败回放", replayUrl(report, report.failure), taskName + "失败回放"));
  heading.append(links);
  const rate = report.completed ? report.successes / report.completed : null;
  const track = el("div", {class:"course-track"}, el("span"));
  track.setAttribute("aria-hidden", "true");
  track.style.setProperty("--rate", (rate ?? 0) * 100 + "%");
  row.append(el("div", {class:"course-reading"},
    el("strong", {}, pct(rate)), el("span", {}, report.successes + " / " + report.completed + " 局成功")), track);
  return row;
}

function taskCard([task, report]) {
  const info = term("tasks", task);
  const english = task.charAt(0).toUpperCase() + task.slice(1);
  return el("article", {class:"course-card"}, cover(info, report),
    el("div", {class:"course-card-body"},
      el("header", {class:"course-card-head"},
        el("div", {class:"course-title"}, el("h2", {}, info.label), el("span", {lang:"en"}, english)),
        el("p", {}, info.description)),
      resultRow(info.label, report)));
}

function render({tasks, evaluated_at}) {
  const reports = Object.values(tasks).filter(Boolean);
  const summary = byId("course-summary");
  summary.hidden = !reports.length;
  if (reports.length) {
    const stat = (value, unit) => el("span", {class:"course-stat"}, el("strong", {}, String(value)), unit);
    summary.replaceChildren(
      el("div", {class:"course-stats"}, stat(reports.length, "份报告"),
        stat(reports.reduce((n, report) => n + report.completed, 0), "局评测")),
      el("time", {dateTime:evaluated_at}, "终评日期 " + dateFormat.format(new Date(evaluated_at))));
  }
  const cards = byId("course-tasks");
  if (reports.length) cards.replaceChildren(...Object.entries(tasks).map(taskCard));
  else cards.replaceChildren(el("p", {class:"panel empty-state"}, "课程终评尚未发布。"));
}

export async function showCourseResults() {
  request?.abort();
  const controller = new AbortController();
  request = controller;
  const cards = byId("course-tasks");
  cards.setAttribute("aria-busy", "true");
  try {
    const data = await loadCourseResults(controller.signal);
    if (!controller.signal.aborted) render(data);
  } catch (error) {
    if (controller.signal.aborted) return;
    byId("course-summary").hidden = true;
    cards.replaceChildren(el("div", {class:"panel empty-state"}, el("p", {}, "课程评测读取失败。"),
      button("重新加载", showCourseResults)));
  } finally {
    if (request === controller) cards.removeAttribute("aria-busy");
  }
}

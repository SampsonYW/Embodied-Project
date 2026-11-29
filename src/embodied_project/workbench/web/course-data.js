import {api} from "./ui.js";

const tasks = ["lift", "stack", "sort"];
// The archived course reports keep their original public IDs and source fingerprints.
const publicId = /^e~course-release-([a-f0-9]{16})-([a-z]+)-normal$/;
const empty = () => ({tasks:Object.fromEntries(tasks.map(task => [task, null])), evaluated_at:null});

async function readPublishedReport(entry, signal) {
  const run = await api("/api/runs/" + encodeURIComponent(entry.id), "GET", undefined, signal);
  const source = run.request.provenance;
  const digest = source?.frozen_release?.sha256;
  if (!digest || digest !== source.deployment_sha256 || digest.slice(0, 16) !== entry.release
      || source.source_id !== entry.id || source.task !== entry.task || source.condition !== "normal"
      || run.state !== "completed" || !run.request.planned || run.summary.completed !== run.request.planned) return null;
  const candidates = run.episodes.filter(row => row.trajectory_id);
  const successes = candidates.filter(row => row.status === "success").sort((a,b) => a.steps - b.steps);
  const success = successes[Math.floor(successes.length / 2)];
  const failure = candidates.find(row => row.status === "failure");
  const example = row => row ? {id:row.trajectory_id, frame:row.steps} : null;
  return {
    id:run.id, completed:run.summary.completed,
    successes:run.summary.by_case.reduce((sum, group) => sum + group.successes, 0),
    success:example(success), failure:example(failure),
    ended:run.control.ended_at || run.started_at,
  };
}

export async function loadCourseResults(signal) {
  const catalog = await api("/api/runs?scope=reports", "GET", undefined, signal);
  const releases = new Map();
  for (const run of catalog) {
    const match = publicId.exec(run.id);
    if (!match || run.kind !== "evaluation" || run.state !== "completed") continue;
    const [, release, task] = match;
    if (!tasks.includes(task)) continue;
    if (!releases.has(release)) releases.set(release, []);
    releases.get(release).push({id:run.id, release, task});
  }
  // Prefer all three course reports from one release over a newer partial set.
  const expected = tasks.length;
  const groups = [...releases.values()].sort((a,b) => Number(b.length === expected) - Number(a.length === expected));
  let partial = empty();
  for (const entries of groups) {
    const results = await Promise.all(entries.map(entry => readPublishedReport(entry, signal)));
    const bundle = empty();
    results.forEach((report, index) => {
      if (!report) return;
      bundle.tasks[entries[index].task] = report;
      if (!bundle.evaluated_at || report.ended > bundle.evaluated_at) bundle.evaluated_at = report.ended;
    });
    if (results.filter(Boolean).length === expected) return bundle;
    if (bundle.evaluated_at > (partial.evaluated_at || "")) partial = bundle;
  }
  return partial;
}

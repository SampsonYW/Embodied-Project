import {conditionKey} from "./conditions.js";

function layoutKey(row) {
  if (row.task == null || row.layout_id == null || row.seed == null) return null;
  return JSON.stringify([row.task, row.seed, row.layout_id, row.region]);
}

function sameCondition(a, b) {
  const effects = row => conditionKey(row.perturbation || {name:row.case}, false);
  const noise = row => row.actuation?.std_rad ?? row.perturbation?.robot?.action_noise_std_rad ?? 0;
  return a.case === b.case && effects(a) === effects(b) && noise(a) === noise(b);
}

export function pairEpisodes(references, acrossReports) {
  const layouts = new Map();
  for (const row of references) {
    const key = layoutKey(row);
    if (!key || (!acrossReports && row.case !== "baseline")) continue;
    if (!layouts.has(key)) layouts.set(key, []);
    layouts.get(key).push(row);
  }
  return row => {
    const candidates = layouts.get(layoutKey(row)) || [];
    if (!acrossReports) return row.case !== "baseline" && candidates.length === 1 ? candidates[0] : null;
    // Older reports without a physical fingerprint can only compare like-for-like conditions.
    const matches = candidates.filter(other => row.physical_reset_sha256 && other.physical_reset_sha256
      ? row.physical_reset_sha256 === other.physical_reset_sha256 : sameCondition(row, other));
    if (matches.length <= 1) return matches[0] || null;
    const exact = matches.filter(other => sameCondition(row, other));
    return exact.length === 1 ? exact[0] : null;
  };
}

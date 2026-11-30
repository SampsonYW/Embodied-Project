import assert from "node:assert/strict";
import test from "node:test";
import {effectFields} from "../src/embodied_project/workbench/web/conditions.js";
import {pairEpisodes} from "../src/embodied_project/workbench/web/report-pairing.js";
import {episodePreview} from "../src/embodied_project/workbench/web/scene-conditions.js";
import {initializeVocabulary} from "../src/embodied_project/workbench/web/vocabulary.js";

test("nominal effects, neutral RGB gains and settled yaw rounding add no readings", () => {
  const neutralJoints = [0,0,0,0,0,1];
  initializeVocabulary({tasks:[], terms:{}, default_initial_qpos_rad:neutralJoints});
  assert.deepEqual(effectFields({
    mounts:{front:{translation_mm:[0,0,0]}}, images:{front:{rgb_gain:[1,1,1], exposure_ev:0}},
    scene:{cube_initial_yaw_deg:0}, robot:{action_noise_std_rad:0, initial_qpos_rad:neutralJoints, action_bias_rad:{right:[0,0,0,0,0,0]}},
  }), []);
  assert.equal(episodePreview({initial_cube_yaw_deg:{red:0.00002}, perturbation:{images:{front:{exposure_ev:0}}}}), "");
  const changed = effectFields({images:{front:{rgb_gain:[1,0.9,1]}}, robot:{action_noise_std_rad:0.003}});
  assert.deepEqual(changed.map(field => field.key), ["rgb_gain","noise"]);
});

test("pair different camera conditions only on matching recorded physical resets", () => {
  const nominal = {task:"stack",seed:7,layout_id:"layout",region:[0,1],case:"baseline",physical_reset_sha256:"world"};
  const strong = {...nominal,case:"strong_observation"};
  assert.equal(pairEpisodes([nominal], true)(strong), nominal);
  assert.equal(pairEpisodes([nominal], true)({...strong,physical_reset_sha256:"other"}), null);
  assert.equal(pairEpisodes([nominal,nominal], true)(strong), null);
  const legacy = {...nominal, physical_reset_sha256:undefined};
  assert.equal(pairEpisodes([legacy], true)(strong), null);
  assert.equal(pairEpisodes([legacy], true)({...legacy}), legacy);
});

import assert from 'node:assert/strict';
import {test} from 'node:test';
import {createGoals, recommendCreateGoal} from '../web/create-guide.js';

const profile = (id, fields = {}) => ({id, name: id, builtin: true,
  settings: {texture_method: 'trellis'}, workflow: {available: true}, ...fields});

test('adding the experimental multi-view profile does not change guided recommendations or startup settings', () => {
  const game = profile('game_asset_native');
  const detail = profile('high_detail_native');
  for (const available of [false, true]) {
    const multi = profile('game_asset_pixal3d_multiview', {settings: {preset:'game_asset_native',multiview_only:true},
      workflow: {available,experimental:true,reason:available?'':'Qualification required.'}});
    const catalogue = [multi,game,detail];
    const before = structuredClone(catalogue);
    assert.equal(recommendCreateGoal('game',catalogue).profile,game);
    assert.equal(recommendCreateGoal('character',catalogue).profile,game);
    assert.equal(recommendCreateGoal('detail',catalogue).profile,detail);
    assert.deepEqual(catalogue,before);
  }
});

test('goals recommend existing built-ins and import reuses the model route', () => {
  const game = profile('game_asset_native');
  const detail = profile('high_detail_native');
  const catalogue = [game, detail];
  assert.equal(recommendCreateGoal('game', catalogue).profile, game);
  assert.equal(recommendCreateGoal('character', catalogue).profile, game);
  assert.equal(recommendCreateGoal('detail', catalogue).profile, detail);
  assert.equal(recommendCreateGoal('improve', []).action, 'import');
  assert.equal(recommendCreateGoal('unknown', catalogue), null);
  assert.match(createGoals.find(goal => goal.id === 'character').help, /separate steps/);
});

test('missing native components keep their real reason instead of substituting a legacy or custom recipe', () => {
  const catalogue = [profile('game_d'), profile('custom', {settings: {preset: 'game_asset_native'}}),
    profile('game_asset_native', {workflow: {available: false, reason: 'Pixal3D weights are missing.'}})];
  const result = recommendCreateGoal('game', catalogue);
  assert.equal(result.profile.id, 'game_asset_native');
  assert.equal(result.available, false);
  assert.equal(result.reason, 'Pixal3D weights are missing.');
  assert.equal(recommendCreateGoal('detail', catalogue).profile, null);
  assert.equal(recommendCreateGoal('game', [profile('game_asset_native', {retired: true})]).profile, null);
  assert.equal(recommendCreateGoal('game', [profile('game_asset_native', {builtin: false})]).profile, null);
});

test('unknown readiness is not presented as available or as a confirmed installation failure', () => {
  const result = recommendCreateGoal('detail', [profile('high_detail_native', {workflow: {}})]);
  assert.equal(result.available, undefined);
  assert.equal(result.reason, '');
});

test('native UltraTex information follows saved workflow and current catalogue defaults', () => {
  const native = profile('high_detail_native', {settings: {texture_method: 'trellis'}, workflow: {
    available: true, advanced: [{id: '25', fields: [{name: 'texture_method', default: 'ultratex'}]}]}});
  assert.equal(recommendCreateGoal('detail', [native]).ultratex, true);
  const saved = {...native, settings: {workflow_options: {'25': {texture_method: 'trellis'}}}};
  assert.equal(recommendCreateGoal('detail', [saved]).ultratex, false);
  assert.equal(recommendCreateGoal('game', [profile('game_asset_native', {
    settings: {texture_method: 'ultratex'}})]).ultratex, true);
});

test('previewing any goal leaves catalogue, settings, seeds and startup metadata untouched', () => {
  const catalogue = [profile('game_asset_native'), profile('high_detail_native')];
  const before = structuredClone(catalogue);
  for (const goal of createGoals) recommendCreateGoal(goal.id, catalogue);
  assert.deepEqual(catalogue, before);
});

import {textureMethodChoices} from './texture-methods.js?v=figure-master-ultratex';
import {icon} from './card-menu.js?v=3.4.0';

export const createGoals = Object.freeze([
  {id: 'game', label: 'Game asset', profile: 'game_asset_native',
    help: 'Create a lightweight model for a real-time scene. Review its mesh and materials before export.'},
  {id: 'detail', label: 'Detailed model', profile: 'high_detail_native',
    help: 'Create a dense master for close-up inspection. Prepare a lighter game copy later if needed.'},
  {id: 'character', label: 'Character to animate', profile: 'game_asset_native',
    help: 'For humanoids, use a front T-pose or A-pose with separated limbs. Review the mesh, then rig it in Animate. Rigging and animation are separate steps.'},
  {id: 'improve', label: 'Improve an existing model',
    help: 'Import a 3D file, then use Prepare or Texture Projection on the completed model. You can also open a model already in your collection.'},
]);

// Suggestions use the same built-in catalogue as the profile selector. Never
// substitute a retired recipe, a user's copy, or an assumed hardware profile.
export function recommendCreateGoal(id, profiles = []) {
  const goal = createGoals.find(item => item.id === id);
  if (!goal) return null;
  if (!goal.profile) return {goal, action: 'import'};
  const profile = profiles.find(item => item.id === goal.profile && item.builtin && !item.retired);
  if (!profile) return {goal, action: 'profile', profile: null,
    reason: 'This profile is not in the current catalogue. Choose an available profile in Generation Settings.'};
  const method = profile.settings?.workflow_options?.['25']?.texture_method ??
    profile.workflow?.advanced?.find(stage => stage.id === '25')?.fields
      ?.find(field => field.name === 'texture_method')?.default ?? profile.settings?.texture_method;
  return {goal, action: 'profile', profile, ultratex: method === 'ultratex',
    available: profile.workflow?.available,
    reason: profile.workflow?.available === false
      ? profile.workflow.reason || 'Optional generation components are not ready on this installation.' : ''};
}

const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

export function createCreateGuide({host, getProfiles, selectProfile, openImport, openCollection, openAdvanced}) {
  const choices = el('div', 'create-goal-choices');
  choices.setAttribute('role', 'group');
  choices.setAttribute('aria-label', 'What would you like to make?');
  const detail = el('div', 'create-goal-detail');
  detail.hidden = true;
  const heading = el('strong');
  const help = el('p');
  const readiness = el('p', 'create-goal-readiness');
  readiness.setAttribute('role', 'status');
  const rig = el('p', 'create-goal-readiness');
  const install = el('a', 'create-goal-link', 'Component installation guide');
  install.href = 'https://github.com/yoslo59/TRELLIS-Studio/blob/main/docs/NATIVE_PROFILES.md#windows-setup';
  install.target = '_blank';
  install.rel = 'noopener noreferrer';
  const terms = el('details', 'create-goal-terms');
  terms.append(el('summary', '', 'UltraTex component information'));
  const previewName = textureMethodChoices.find(([id]) => id === 'ultratex')[1];
  terms.append(el('p', '', `This recipe uses native UltraTex materials. The “${previewName}” texture option is a separate compatibility component. Review the existing FLUX.2 Klein 9B and MeshLib terms when choosing components.`));
  const notices = el('a', 'create-goal-link', 'Third-party notices');
  notices.href = 'https://github.com/yoslo59/TRELLIS-Studio/blob/main/THIRD_PARTY_NOTICES.md';
  notices.target = '_blank';
  notices.rel = 'noopener noreferrer';
  terms.append(notices);
  const apply = el('button', 'secondary');
  apply.type = 'button';
  const collection = el('button', 'quiet', 'Open collection');
  collection.type = 'button';
  collection.onclick = openCollection;
  const caution = el('p', 'create-goal-caution', 'Use profile replaces current profile settings. Matching-run times appear in Generation Settings.');
  const feedback = el('p', 'create-goal-feedback');
  feedback.setAttribute('role', 'status');
  const advanced = el('button', 'quiet create-goal-advanced', 'Advanced settings & current graph');
  advanced.type = 'button';
  advanced.onclick = openAdvanced;
  detail.append(heading, help, readiness, rig, install, terms, apply, collection, caution, feedback, advanced);
  host.append(choices, detail);
  let selected = '', status = {};

  function update() {
    const suggestion = recommendCreateGoal(selected, getProfiles());
    detail.hidden = !suggestion;
    if (!suggestion) return;
    const imported = suggestion.action === 'import';
    heading.textContent = imported ? 'Start from a 3D model' : suggestion.profile?.name || 'Profile unavailable';
    help.textContent = suggestion.goal.help;
    apply.textContent = imported ? 'Import model' : 'Use profile';
    apply.disabled = !imported && !suggestion.profile;
    collection.hidden = !imported;
    caution.hidden = imported;
    advanced.hidden = imported;
    terms.hidden = !suggestion.ultratex;
    install.hidden = imported || !suggestion.reason;
    readiness.textContent = imported ? '' : suggestion.reason ? `Needs attention · ${suggestion.reason}`
      : suggestion.available === true ? 'Generation components available on this installation.'
      : 'Studio checks component availability before generation.';
    readiness.hidden = !readiness.textContent;
    rig.textContent = selected === 'character' && status.unirig?.ready === false
      ? `Rigging needs attention · ${status.unirig.message || 'UniRig is not ready. Check the Animate workspace.'}` : '';
    rig.hidden = !rig.textContent;
  }
  for (const goal of createGoals) {
    const button = el('button', 'create-goal-choice');
    const mark = el('span', 'create-goal-mark');
    mark.append(icon({game: 'gamepad', detail: 'wire', character: 'skeleton', improve: 'model-edit'}[goal.id]));
    const label = el('span', 'create-goal-label');
    label.append(el('strong', 'create-goal-title', goal.label), el('small', 'create-goal-caption', {
      game: 'For real-time scenes', detail: 'For close-up work',
      character: 'Prepare for rigging', improve: 'Start from a 3D file',
    }[goal.id]));
    const selectedMark = el('span', 'create-goal-selected');
    selectedMark.append(icon('check'));
    button.append(mark, label, selectedMark);
    button.type = 'button';
    button.setAttribute('aria-label', goal.label);
    button.dataset.createGoal = goal.id;
    button.setAttribute('aria-pressed', 'false');
    button.onclick = () => {
      selected = goal.id;
      for (const peer of choices.children) peer.setAttribute('aria-pressed', String(peer === button));
      feedback.textContent = '';
      update();
    };
    choices.append(button);
  }
  apply.onclick = () => {
    const suggestion = recommendCreateGoal(selected, getProfiles());
    if (suggestion?.action === 'import') return openImport();
    if (!suggestion?.profile) return;
    selectProfile(suggestion.profile.id);
    feedback.textContent = `${suggestion.profile.name} selected. Add a reference image and review Generation Settings.`;
    // Keep the source picker within reach after the explicit choice. The guide
    // can be reopened without affecting the applied settings.
    const panel = host.closest('.create-goal-guide');
    if (panel) panel.open = false;
  };
  return {update, setCapabilities(value) { status = value || {}; update(); }};
}

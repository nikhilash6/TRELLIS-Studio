import {icon} from './card-menu.js';
import {isHi3dWorkflow} from './hi3d-workflow.js?v=hi3d-previews-1';

const roles = {
  front: ['Front', 'input.png', 'prepared.png'],
  left: ['Left', 'input-left.png', 'prepared-left.png'],
  back: ['Back', 'input-back.png', 'prepared-back.png'],
  right: ['Right', 'input-right.png', 'prepared-right.png'],
};
const stageImages = /^workflow-[a-z0-9-]+\.(?:png|webp|jpg)$/;

function element(tag, className, value) {
  const item = document.createElement(tag);
  if (className) item.className = className;
  if (value) item.textContent = value;
  return item;
}

function control(label, className, glyph) {
  const button = element('button', className);
  button.type = 'button';
  if (glyph) {
    button.setAttribute('aria-label', label);
    button.title = label;
    button.append(icon(glyph));
  } else {
    button.textContent = label;
  }
  return button;
}

function referenceImage(view, url) {
  const [name] = roles[view.role];
  return {label: Number.isFinite(view.azimuth) ? name + ' · ' + view.azimuth + '°' : name, url};
}

export function referenceVisuals(views) {
  const images = views.filter(view => Object.hasOwn(roles, view.role) && view.url)
    .map(view => referenceImage(view, view.url));
  return images.length ? {groups: [{label: 'Original', images}]} : null;
}

function sameJobCollectionImage(value, jobId) {
  const prefix = '/api/v1/models/' + jobId + '/collection-preview/';
  return typeof value === 'string' && value.startsWith(prefix) ? value : null;
}

export function generationVisualStages(settings) {
  const hi3d = settings.workflow_id || settings.preset;
  if (isHi3dWorkflow(hi3d)) return ['1', '5', '39', '33', '44', '48',
    ...(hi3d === 'hi3d_comfy_1536' ? ['52'] : []),
    ...(hi3d === 'hi3d_comfy_lowpoly_1024' ? ['335'] : []), '337', '374', '375', '358', '364', '377', '386'];
  const stages = ['reference', 'export'];
  if (settings.workflow_id === 'high_detail_native') {
    stages.push('17', '14', '23', '25', 'hd-ultratex');
    if (settings.view_mode === 'multi') stages.push('pixal');
  } else if (settings.workflow_id === 'game_asset_native' && settings.view_mode === 'multi') {
    stages.push('pixal');
  } else if (!settings.workflow_id && settings.engine === 'pixal3d') {
    stages.push('pixal3d', 'texture');
  }
  return stages;
}

export function generationVisuals(job) {
  const {settings} = job;
  const hi3d = isHi3dWorkflow(settings.workflow_id || settings.preset);
  const referenceNode = hi3d ? '1' : 'reference', outputNode = hi3d ? '386' : 'export';
  const file = name => '/api/jobs/' + encodeURIComponent(job.id) + '/files/' + encodeURIComponent(name);
  const views = Array.isArray(settings.views) && settings.views.length
    ? settings.views.filter(view => view && Object.hasOwn(roles, view.role))
    : [{role: 'front'}];
  const result = Object.create(null);
  const reference = referenceVisuals(views.map(view => ({...view, url: file(roles[view.role][1])})));
  if (reference) {
    const nativeMultiview = ['high_detail_native', 'game_asset_native'].includes(settings.workflow_id) && settings.view_mode === 'multi';
    const pixal = settings.engine === 'pixal3d' || nativeMultiview;
    const preparationComplete = pixal ? 12 : 8;
    const history = job.stage_timings?.entries;
    const prepared = (!settings.workflow_id || nativeMultiview) && (settings.reference_edits || job.state === 'done' ||
      job.progress >= preparationComplete || Array.isArray(history) &&
      history.some(entry => entry.progress >= preparationComplete));
    if (prepared) {
      reference.groups.push({
        label: 'Prepared', images: views.map(view => referenceImage(view,
          file(!pixal && settings.reference_edits ? 'conditioning.png' : roles[view.role][2]))),
      });
    }
    result[referenceNode] = reference;
  }

  const previews = Array.isArray(job.workflow_previews) ? job.workflow_previews : [];
  const stages = generationVisualStages(settings);
  for (const preview of previews) {
    if (!preview || !stageImages.test(preview.file) || !stages.includes(preview.stage)) continue;
    const category = result[preview.stage] ??= {groups: []};
    const label = preview.group || 'Preview';
    let group = category.groups.find(group => group.label === label);
    if (!group) {
      group = {label, images: []};
      category.groups.push(group);
    }
    group.images.push({label: preview.label || 'Stage preview', url: file(preview.file)});
  }
  const geometryNodes={decoded:'17',first_repair:'14',refined_surface:'23',textured:'25',studio_output:'export'};
  for(const measured of Array.isArray(job.geometry_stages)?job.geometry_stages:[]){
    const node=geometryNodes[measured?.stage];
    if(!node||!stages.includes(node)||measured.near_planar!==true||
       !Number.isFinite(measured.min_to_max_extent)||measured.min_to_max_extent<0||measured.min_to_max_extent>=.005)continue;
    const category=result[node]??={groups:[]};
    category.notice='Very thin geometry · smallest extent '+(measured.min_to_max_extent*100).toLocaleString('en-US',{maximumFractionDigits:3})+
      '% of largest. This may be intentional for flat objects; inspect the side view.';
  }
  if (job.state === 'done' && job.media?.available !== false) {
    const output = result[outputNode] ??= {groups: []};
    output.openModel = true;
    const textured = sameJobCollectionImage(job.collection_preview?.textured_url, job.id);
    const clay = sameJobCollectionImage(job.collection_preview?.clay_url, job.id);
    const poster = job.presentation?.thumbnail;
    const images = [];
    if (textured) images.push({label: 'Textured model', url: textured});
    if (clay) images.push({label: 'Geometry', url: clay});
    if (!textured && poster?.revision) {
      images.push({label: 'Saved thumbnail', url: '/api/jobs/' + encodeURIComponent(job.id) +
        '/presentation/thumbnail.png?v=' + encodeURIComponent(poster.revision)});
    }
    if (images.length) output.groups.push({label: 'Model', images});
  }
  return result;
}

export function createWorkflowVisuals(stageIds, {openModel} = {}) {
  const supported = new Set(stageIds);
  const slots = new Map();
  const dialog = element('dialog', 'workflow-preview-dialog');
  dialog.setAttribute('aria-label', 'Workflow image preview');
  const dialogHeader = element('header', 'workflow-preview-header');
  const title = element('strong');
  const caption = element('span', 'workflow-preview-caption');
  caption.setAttribute('aria-live', 'polite');
  const download = element('a', 'secondary workflow-preview-download');
  download.setAttribute('download', '');
  download.append(icon('download'), document.createTextNode('Save image'));
  const closeButton = control('Close image preview', 'quiet workflow-preview-close', 'close');
  dialogHeader.append(title, caption, download, closeButton);
  const imageArea = element('div', 'workflow-preview-image');
  const image = element('img');
  const missing = element('span', 'workflow-preview-missing', 'Image unavailable');
  missing.hidden = true;
  imageArea.append(image, missing);
  const navigation = element('nav', 'workflow-preview-navigation');
  navigation.setAttribute('aria-label', 'Preview images');
  const previous = control('Previous image', 'quiet', 'chevron-left');
  const next = control('Next image', 'quiet', 'chevron-right');
  const position = element('span');
  navigation.append(previous, position, next);
  dialog.append(dialogHeader, imageArea, navigation);
  let items = [];
  let index = 0;

  function showImage() {
    const item = items[index];
    image.alt = item.label;
    missing.hidden = true;
    image.hidden = false;
    image.src = item.url;
    download.href = item.url;
    download.hidden = false;
    download.setAttribute('aria-label', 'Save ' + item.label.toLowerCase());
    caption.textContent = item.label;
    position.textContent = (index + 1) + ' / ' + items.length;
    navigation.hidden = items.length <= 1;
  }

  function browse(step) {
    if (items.length <= 1) return;
    index = (index + step + items.length) % items.length;
    showImage();
  }

  function showPreview(stage, gallery, selected) {
    title.textContent = stage.title + ' · ' + gallery.label;
    items = gallery.images;
    index = selected;
    showImage();
    dialog.showModal();
    closeButton.focus({preventScroll: true});
  }

  closeButton.onclick = () => dialog.close();
  previous.onclick = () => browse(-1);
  next.onclick = () => browse(1);
  image.onerror = () => {
    image.hidden = true;
    missing.hidden = false;
    download.hidden = true;
  };
  dialog.addEventListener('keydown', event => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    browse(event.key === 'ArrowLeft' ? -1 : 1);
  });
  dialog.addEventListener('close', () => {
    if (dialog.open) return;
    image.removeAttribute('src');
    download.removeAttribute('href');
    items = [];
  });

  function mount(stage) {
    if (!supported.has(stage.id)) return null;
    const section = element('div', 'workflow-node-media');
    section.hidden = true;
    const marker = element('span', 'workflow-graph-media-mark');
    marker.title = 'Previews available';
    marker.hidden = true;
    marker.setAttribute('aria-label', 'Previews available');
    marker.append(icon('image'));
    const controls = element('div', 'workflow-preview-modes');
    controls.setAttribute('role', 'group');
    controls.setAttribute('aria-label', 'Image type');
    const grid = element('div', 'workflow-preview-grid');
    const notice=element('p','workflow-preview-notice');notice.hidden=true;
    const viewModel = control('Open in 3D viewer', 'secondary workflow-preview-model');
    viewModel.prepend(icon('cube'));
    viewModel.onclick = openModel;
    section.append(notice, controls, grid, viewModel);
    slots.set(stage.id, {stage, section, marker, controls, grid, viewModel, notice});
    return {element: section, marker};
  }

  function render(slot, value) {
    const groups = value?.groups ?? [];
    const hasModel = Boolean(openModel && value?.openModel);
    slot.viewModel.hidden = !hasModel;
    slot.notice.textContent=value?.notice||'';slot.notice.hidden=!value?.notice;
    const hasMedia = Boolean(groups.length || hasModel || value?.notice);
    const mediaLabel=groups.length?'Previews available':'Geometry note';
    slot.marker.title=mediaLabel;slot.marker.setAttribute('aria-label',mediaLabel);
    slot.marker.replaceChildren(icon(groups.length?'image':'info'));
    if (hasMedia && !slot.hadMedia) slot.section.parentElement.open = true;
    slot.hadMedia ||= hasMedia;
    slot.section.hidden = slot.marker.hidden = !hasMedia;
    const mode = groups.some(group => group.label === slot.mode) ? slot.mode : groups[0]?.label;

    function use(label) {
      slot.mode = label;
      const group = groups.find(item => item.label === label);
      for (const button of slot.controls.children) {
        button.setAttribute('aria-pressed', String(button.textContent === label));
      }
      const signature = JSON.stringify(group ?? null);
      if (signature === slot.gallerySignature) return;
      slot.gallerySignature = signature;
      slot.grid.classList.toggle('workflow-preview-single', group?.images.length === 1);
      const thumbnails = (group?.images ?? []).map((item, selected) => {
        const button = control(item.label, 'workflow-preview-tile');
        button.setAttribute('aria-label', 'Enlarge ' + item.label.toLowerCase());
        const thumbnail = element('img');
        thumbnail.alt = '';
        thumbnail.loading = 'lazy';
        thumbnail.decoding = 'async';
        thumbnail.addEventListener('error', () => {
          thumbnail.hidden = true;
          button.dataset.missing = 'true';
          button.disabled = true;
        });
        thumbnail.src = item.url;
        button.prepend(thumbnail);
        button.onclick = () => showPreview(slot.stage, group, selected);
        return button;
      });
      slot.grid.replaceChildren(...thumbnails);
    }

    slot.controls.hidden = groups.length < 2;
    slot.controls.replaceChildren(...groups.map(group => {
      const button = control(group.label, 'quiet workflow-preview-mode');
      button.onclick = () => use(group.label);
      return button;
    }));
    use(mode);
  }

  return {
    dialog,
    mount,
    close() { if (dialog.open) dialog.close(); },
    update(visuals) {
      for (const [id, slot] of slots) {
        const value = visuals[id] ?? null;
        const signature = JSON.stringify(value);
        if (signature === slot.signature) continue;
        slot.signature = signature;
        render(slot, value);
      }
    },
  };
}

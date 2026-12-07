export const hi3dWorkflows = ['hi3d_comfy_1024', 'hi3d_comfy_1536', 'hi3d_comfy_lowpoly_1024'];
export const isHi3dWorkflow = id => hi3dWorkflows.includes(id);

const stages = [
  ['Starting the Hi3D geometry runtime', '1'],
  ['Starting the surface UV runtime', '337'],
  ['Starting the UltraTex prompt runtime', '356'],
  ['Starting the UltraTex runtime', '354'],
  ['Isolating the reference with BiRefNet', '3'],
  ['Sampling the TRELLIS.2 structure', '24'],
  ['Sampling the TRELLIS.2 shape at 512', '29'],
  ['Sampling the TRELLIS.2 shape at 1024', '31'],
  ['Reconstructing the surface', '34'],
  ['Refining the surface with Hi3D 512', '42'],
  ['Refining the surface with Hi3D 1024', '46'],
  ['Refining the surface with Hi3D 1536', '50'],
  ['Unwrapping the complete Hi3D surface', '337'],
  ['Reducing the Hi3D mesh with LODTailor', '335'],
  ['Baking the low-poly normal map', '341'],
  ['Merging low-poly vertices without discarding UV seams', '342'],
  ['Loading UltraTex diffusion weights', '354'],
  ['Loading the UltraTex decoder', '355'],
  ['Loading the UltraTex text encoder', '356'],
  ['Encoding the UltraTex reference prompts', '357'],
  ['Encoding the UltraTex negative prompts', '376'],
  ['Preparing the UltraTex reference and cameras', '375'],
  ['Generating UltraTex color views', '358'],
  ['Generating UltraTex material views', '364'],
  ['Baking the UltraTex atlas', '377'],
];

export function hi3dRunningNode(label) {
  if (/^(Writing the Studio GLB|Finalizing model)/.test(label)) return '386';
  return stages.find(([text]) => label === text || label.startsWith(text + ' ·'))?.[1] ?? null;
}

export function hi3dBudget(workflow, values = {}) {
  return {resolution: workflow.resolution, triangles: values['335']?.target_tris ?? (workflow.preserve_full_geometry === false ? workflow.target_faces : 0),
    texture_size: values['377']?.texture_size ?? workflow.texture_size};
}

export function applyHi3dProfileMessages(profile, purposes, status) {
  if (!isHi3dWorkflow(profile.settings?.preset)) return false;
  for (const purpose of purposes) {
    if (!purpose) continue;
    purpose.textContent = '';
    purpose.hidden = true;
  }
  status.textContent = profile.workflow?.available === true ? '' :
    profile.workflow?.reason || 'Required components are unavailable.';
  status.hidden = !status.textContent;
  return true;
}

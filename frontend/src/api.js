/**
 * API client for Condition-Aware Indian Traffic Sign Detector backend.
 */
const API_BASE = '/api';

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/health`);
  return res.json();
}

export async function fetchClasses() {
  const res = await fetch(`${API_BASE}/classes`);
  return res.json();
}

export async function fetchConditions() {
  const res = await fetch(`${API_BASE}/conditions`);
  return res.json();
}

export async function fetchVariants() {
  const res = await fetch(`${API_BASE}/variants`);
  return res.json();
}

export async function fetchPresets() {
  const res = await fetch(`${API_BASE}/detect/presets`);
  return res.json();
}

export async function loadPreset(presetId) {
  const res = await fetch(`${API_BASE}/detect/preset/${presetId}`);
  return res.json();
}

export async function detectImage({ file, imageB64, confThreshold = 0.35, iouThreshold = 0.45, variant }) {
  const formData = new FormData();
  if (file) formData.append('file', file);
  if (imageB64) formData.append('image_b64', imageB64);
  formData.append('conf_threshold', confThreshold);
  formData.append('iou_threshold', iouThreshold);
  if (variant) formData.append('variant', variant);

  const res = await fetch(`${API_BASE}/detect/image`, {
    method: 'POST',
    body: formData
  });
  return res.json();
}

export async function generateSimulation(params) {
  const res = await fetch(`${API_BASE}/simulate/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params)
  });
  return res.json();
}

export async function runStressSweep(modelVariant) {
  const res = await fetch(`${API_BASE}/simulate/stress-sweep`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model_variant: modelVariant })
  });
  return res.json();
}

export async function fetchDatasetSamples() {
  const res = await fetch(`${API_BASE}/simulate/dataset-samples`);
  return res.json();
}

export async function runCustomSimulation(params) {
  const res = await fetch(`${API_BASE}/simulate/custom-simulate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params)
  });
  return res.json();
}

export async function runVideoSimulation(params) {
  const query = new URLSearchParams(params).toString();
  const res = await fetch(`${API_BASE}/detect/video-simulation?${query}`, {
    method: 'POST'
  });
  return res.json();
}

export async function fetchAblation() {
  const res = await fetch(`${API_BASE}/benchmark/ablation`);
  return res.json();
}

export async function setActiveVariant(variantId) {
  const res = await fetch(`${API_BASE}/benchmark/set-variant`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ variant_id: variantId })
  });
  return res.json();
}

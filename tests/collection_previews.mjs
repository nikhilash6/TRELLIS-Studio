import assert from 'node:assert/strict';
import test from 'node:test';
import {setImmediate} from 'node:timers/promises';
import {createCollectionPreviews} from '../web/collection-previews.js';

const jobId = 'a'.repeat(32);
const preview = revision => ({
  textured_url: `/api/v1/models/${jobId}/collection-preview/${revision}/textured.webp`,
  clay_url: `/api/v1/models/${jobId}/collection-preview/${revision}/clay.webp`,
});

class Element extends EventTarget {
  constructor(tagName) {
    super();
    this.tagName = tagName;
    this.children = [];
    this.dataset = {};
    this.attributes = new Map();
    this.classes = new Set();
    this.classList = {
      add: value => this.classes.add(value),
      remove: value => this.classes.delete(value),
      contains: value => this.classes.has(value),
      toggle: (value, enabled) => enabled ? this.classes.add(value) : this.classes.delete(value),
    };
    const styles = new Map();
    this.style = {
      setProperty: (name, value) => styles.set(name, value),
      removeProperty: name => styles.delete(name),
      getPropertyValue: name => styles.get(name),
    };
  }
  append(...children) {
    for (const child of children) {
      child.parentElement = this;
      this.children.push(child);
    }
  }
  remove() {
    if (this.parentElement) this.parentElement.children = this.parentElement.children.filter(child => child !== this);
    this.parentElement = null;
  }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  removeAttribute(name) { this.attributes.delete(name); }
  hasAttribute(name) { return this.attributes.has(name); }
  getAttribute(name) { return this.attributes.get(name); }
  set src(value) { this.setAttribute('src', value); }
  get src() { return this.getAttribute('src'); }
  querySelector(selector) {
    assert.equal(selector, ':scope > img[data-reference-url]');
    return this.children.find(child => child.tagName === 'img' && child.dataset.referenceUrl);
  }
  closest(selector) {
    for (let node = this; node; node = node.parentElement) {
      if (selector === 'button.card-open' && node.tagName === 'button' && node.classes.has('card-open')) return node;
      if (selector === '.turntable-playing' && node.classes.has('turntable-playing')) return node;
    }
    return null;
  }
  matches(selector) { return selector === ':focus-visible' && this.focusVisible === true; }
  getBoundingClientRect() { return {left: 100, width: 200}; }
  focus() { document.activeElement = this; }
}

function fixture(t, outcomes = []) {
  let now = 0;
  let clockReads = 0;
  const images = [];
  const observers = [];
  const originals = new Map();
  let controller;
  function install(name, value) {
    originals.set(name, Object.getOwnPropertyDescriptor(globalThis, name));
    Object.defineProperty(globalThis, name, {value, configurable: true, writable: true});
  }
  class Image extends Element {
    constructor() {
      super('img');
      this.index = images.length;
      images.push(this);
    }
    decode() {
      const outcome = typeof outcomes === 'function' ? outcomes(this.index) : outcomes[this.index];
      if (typeof outcome === 'function') return outcome();
      return outcome === 'reject' ? Promise.reject(new Error('Synthetic transient image failure')) : Promise.resolve();
    }
  }
  class IntersectionObserver {
    observed = new Set();
    constructor(callback) { this.callback = callback; observers.push(this); }
    observe(target) { this.observed.add(target); }
    unobserve(target) { this.observed.delete(target); }
    emit(target, isIntersecting) {
      if (this.observed.has(target)) this.callback([{target, isIntersecting}]);
    }
  }
  t.after(() => {
    controller?.clear();
    for (const [name, descriptor] of originals) {
      if (descriptor) Object.defineProperty(globalThis, name, descriptor);
      else delete globalThis[name];
    }
  });
  install('Image', Image);
  install('IntersectionObserver', IntersectionObserver);
  const activeElement = new Element('input');
  install('document', {createElement: tag => new Element(tag), activeElement});
  install('location', new URL('https://studio.example.test/'));
  install('performance', {now: () => { clockReads++; return now; }});
  controller = createCollectionPreviews();
  const button = new Element('button');
  button.classList.add('card-open');
  const media = new Element('span');
  const reference = new Element('img');
  reference.dataset.referenceUrl = '/api/jobs/' + jobId + '/files/input.png';
  media.append(reference);
  button.append(media);
  return {controller, media, button, reference, images, observer: observers[0],
    activeElement, get clockReads() { return clockReads; },
    at(value) { now = value; }, async flush() { await setImmediate(); }};
}

function event(type, properties = {}) {
  return Object.assign(new Event(type, {cancelable: true}), properties);
}

test('a failed visible pair recovers at the same URLs after cooldown and restores the wipe', async t => {
  const f = fixture(t, ['resolve', 'reject', 'resolve', 'resolve']);
  const urls = preview('v2-first');
  f.controller.watch(f.media, urls);
  assert.equal(f.images.length, 0, 'Unobserved/offscreen cards must not load a preview.');
  f.observer.emit(f.media, true);
  await f.flush();
  assert.equal(f.media.dataset.collectionPreview, 'fallback');
  assert.equal(f.reference.src, f.reference.dataset.referenceUrl);
  assert.equal(f.media.children.length, 1);
  f.at(4999);
  f.controller.watch(f.media, urls);
  assert.equal(f.images.length, 2, 'The same pair must respect the first cooldown.');
  f.at(5000);
  f.controller.watch(f.media, urls);
  await f.flush();
  assert.equal(f.images.length, 4);
  assert.deepEqual(f.images.slice(2).map(image => image.src),
    [urls.textured_url, urls.clay_url].map(url => new URL(url, location.href).href));
  assert.equal(f.media.dataset.collectionPreview, 'ready');
  assert.equal(f.media.children.length, 2);
  assert.equal(f.observer.observed.has(f.media), false, 'Ready pairs need no more visibility observations.');
  assert.equal(document.activeElement, f.activeElement, 'A successful retry must not steal focus.');
  assert.equal(f.button.getAttribute('aria-keyshortcuts'), 'ArrowLeft ArrowRight');
  f.media.dispatchEvent(event('pointerenter', {pointerType: 'mouse', clientX: 200}));
  assert.equal(f.media.style.getPropertyValue('--collection-preview-wipe'), '50%');
  f.media.dispatchEvent(event('pointerleave'));
  assert.equal(f.media.style.getPropertyValue('--collection-preview-wipe'), '0%');
  f.button.focusVisible = true;
  f.button.dispatchEvent(event('focus'));
  f.button.dispatchEvent(event('keydown', {key: 'ArrowRight'}));
  assert.equal(f.media.style.getPropertyValue('--collection-preview-wipe'), '60%');
  f.at(100000);
  const clockReads = f.clockReads;
  f.controller.watch(f.media, urls);
  assert.equal(f.images.length, 4, 'A ready pair must never reload for an ordinary poll.');
  assert.equal(f.clockReads, clockReads, 'Ready pairs need no cooldown or timer work during polling.');
});

test('persistent failure stops after the initial pair and two cooled-down retries', async t => {
  const f = fixture(t, () => 'reject');
  const urls = preview('v2-failed');
  f.controller.watch(f.media, urls);
  f.observer.emit(f.media, true);
  await f.flush();
  f.at(5000);
  await f.flush();
  assert.equal(f.images.length, 2, 'Time alone must not schedule background retry work.');
  f.controller.watch(f.media, urls);
  await f.flush();
  assert.equal(f.images.length, 4);
  f.at(34999);
  f.controller.watch(f.media, urls);
  assert.equal(f.images.length, 4, 'The second cooldown must also be respected.');
  f.at(35000);
  f.controller.watch(f.media, urls);
  await f.flush();
  assert.equal(f.images.length, 6);
  f.at(999999);
  f.controller.watch(f.media, urls);
  f.observer.emit(f.media, false);
  f.observer.emit(f.media, true);
  await f.flush();
  assert.equal(f.images.length, 6, 'Persistent failures must have a finite request budget.');
  assert.equal(f.observer.observed.has(f.media), false, 'Exhausted pairs need no more visibility observations.');
  assert.equal(f.media.dataset.collectionPreview, 'fallback');
});

test('a cooled-down failed card retries only when it is visible again', async t => {
  const f = fixture(t, ['reject', 'resolve', 'resolve', 'resolve']);
  const urls = preview('v2-scroll');
  f.controller.watch(f.media, urls);
  f.observer.emit(f.media, true);
  await f.flush();
  f.observer.emit(f.media, false);
  f.at(100000);
  const clockReads = f.clockReads;
  f.controller.watch(f.media, urls);
  await f.flush();
  assert.equal(f.images.length, 2);
  assert.equal(f.clockReads, clockReads, 'Offscreen cards must not run retry clock work.');
  f.observer.emit(f.media, true);
  await f.flush();
  assert.equal(f.images.length, 4);
  assert.equal(f.media.dataset.collectionPreview, 'ready');
});

test('polling cannot duplicate a pending pair and clear rejects its stale completion', async t => {
  let finish;
  const pending = new Promise(resolve => { finish = resolve; });
  const f = fixture(t, ['resolve', () => pending]);
  const urls = preview('v2-pending');
  f.controller.watch(f.media, urls);
  f.observer.emit(f.media, true);
  assert.equal(f.media.dataset.collectionPreview, 'loading');
  f.at(100000);
  f.controller.watch(f.media, urls);
  f.observer.emit(f.media, true);
  assert.equal(f.images.length, 2);
  f.controller.clear();
  finish();
  await f.flush();
  assert.equal(f.media.children.length, 1);
  assert.equal(f.media.dataset.collectionPreview, undefined);
  assert.equal(f.media.hasAttribute('aria-busy'), false);
  assert.equal(f.observer.observed.has(f.media), false);
});

test('a changed revision resets the finite budget and invalid origins still fall back', async t => {
  const f = fixture(t, () => 'reject');
  const urls = preview('v2-old');
  f.controller.watch(f.media, urls);
  f.observer.emit(f.media, true);
  await f.flush();
  for (const time of [5000, 35000]) {
    f.at(time);
    f.controller.watch(f.media, urls);
    await f.flush();
  }
  assert.equal(f.images.length, 6);
  f.observer.emit(f.media, false);
  f.controller.watch(f.media, preview('v2-new'));
  assert.equal(f.images.length, 6, 'New revisions also wait for visibility.');
  f.observer.emit(f.media, true);
  await f.flush();
  assert.equal(f.images.length, 8);
  f.controller.watch(f.media, {textured_url: 'https://other.example.test/image.webp', clay_url: urls.clay_url});
  assert.equal(f.images.length, 8);
  assert.equal(f.observer.observed.has(f.media), false);
  assert.equal(f.reference.src, f.reference.dataset.referenceUrl);
});

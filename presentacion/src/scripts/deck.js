// Controlador del deck: muestra/oculta diapositivas, monta sus escenas three.js, anima con
// View Transitions y mantiene el HUD de Amdahl (fase, f, S(12)) de cada diapositiva.
import { countTo, holdReveals, reduceMotion, reveal } from './motion.js';
import { mountScene } from './scene.js';
import * as S from './scenes.js';

const BUILDERS = {
  buildPortada: S.buildPortada,
  buildCurva: S.buildCurva,
  buildGantt: S.buildGantt,
  buildBarras: S.buildBarras,
  buildEmbudo: S.buildEmbudo,
  buildIslas: S.buildIslas,
};

const slides = [...document.querySelectorAll('[data-slide]')];
const N = slides.length;
const dots = [...document.querySelectorAll('[data-dot]')];
const chips = [...document.querySelectorAll('[data-mode]')];
const bar = document.getElementById('progress-bar');
const counter = document.getElementById('counter');
const prevBtn = document.getElementById('prev');
const nextBtn = document.getElementById('next');
const hud = { phase: document.getElementById('hud-phase'), f: document.getElementById('hud-f'), s: document.getElementById('hud-s') };

// Estado compartido con las escenas: modo del selector de la diapositiva y args del canvas
const st = { current: { mode: null, args: null } };

let idx = 0;
let target = 0;
let stopScene = () => {};
let stopReveal = () => {};
// Último valor mostrado en el HUD; una diapositiva sin data-f / data-s hereda el anterior
const shown = { f: NaN, s: NaN };

const mountSlide = (sec) => {
  const old = sec.querySelector('canvas[data-scene]');
  const build = old && BUILDERS[old.dataset.scene];
  if (!build) return () => {};
  // Canvas nuevo en cada montaje: uno que perdió su contexto WebGL no sirve para otro renderer
  const canvas = old.cloneNode(false);
  old.replaceWith(canvas);
  st.current.args = canvas.dataset.args ? JSON.parse(canvas.dataset.args) : {};
  return mountScene(canvas, build, st);
};

const paintHud = (sec) => {
  hud.phase.textContent = sec.dataset.phase || '–';
  const f = sec.dataset.f === undefined ? shown.f : Number(sec.dataset.f);
  const s = sec.dataset.s === undefined ? shown.s : Number(sec.dataset.s);
  if (Number.isFinite(f)) countTo(hud.f, shown.f, f, (v) => v.toFixed(2));
  if (Number.isFinite(s)) countTo(hud.s, shown.s, s, (v) => `${v.toFixed(2)}×`);
  shown.f = f;
  shown.s = s;
};

const paintChips = (sec) => {
  const own = chips.filter((c) => sec.contains(c));
  if (own.length && !own.some((c) => c.dataset.mode === st.current.mode)) st.current.mode = own[0].dataset.mode;
  own.forEach((c) => c.setAttribute('aria-pressed', String(c.dataset.mode === st.current.mode)));
};

const paint = () => {
  dots.forEach((d, i) => {
    const on = i === idx;
    d.classList.toggle('scale-125', on);
    d.classList.toggle('bg-accent', on);
    d.classList.toggle('bg-white/25', !on);
    if (on) d.setAttribute('aria-current', 'step');
    else d.removeAttribute('aria-current');
  });
  bar.style.transform = `scaleX(${(idx + 1) / N})`;
  counter.textContent = `${idx + 1} / ${N}`;
  prevBtn.disabled = idx === 0;
  nextBtn.disabled = idx === N - 1;
  try {
    history.replaceState(null, '', `#${idx + 1}`);
  } catch {
    /* file:// sin historial: no es crítico */
  }
};

const apply = (to) => {
  slides[idx].hidden = true;
  stopReveal();
  stopScene();
  idx = to;
  const sec = slides[idx];
  sec.hidden = false;
  window.scrollTo(0, 0);
  st.current.mode = null;
  paintChips(sec);
  stopScene = mountSlide(sec);
  stopReveal = reveal(sec);
  paintHud(sec);
  paint();
};

const go = (n) => {
  n = Math.max(0, Math.min(N - 1, n));
  if (n === target) return;
  target = n;
  document.documentElement.style.setProperty('--dir', n > idx ? 1 : -1);
  if (!document.startViewTransition || reduceMotion()) {
    apply(n);
    return;
  }
  let open;
  holdReveals(new Promise((r) => (open = r)));
  const vt = document.startViewTransition(() => apply(n));
  vt.ready.catch(() => {});
  vt.finished.then(open, open);
};

window.addEventListener('keydown', (e) => {
  if (e.target.closest && e.target.closest('button[data-mode]') && e.key === ' ') return;
  if (['ArrowRight', 'PageDown', ' '].includes(e.key)) {
    e.preventDefault();
    go(target + 1);
  }
  if (['ArrowLeft', 'PageUp'].includes(e.key)) {
    e.preventDefault();
    go(target - 1);
  }
  if (e.key === 'Home') go(0);
  if (e.key === 'End') go(N - 1);
});

let x0 = null;
window.addEventListener('touchstart', (e) => { x0 = e.touches[0].clientX; }, { passive: true });
window.addEventListener('touchend', (e) => {
  if (x0 === null) return;
  const dx = e.changedTouches[0].clientX - x0;
  x0 = null;
  if (Math.abs(dx) > 50) go(target + (dx < 0 ? 1 : -1));
});

prevBtn.addEventListener('click', () => go(target - 1));
nextBtn.addEventListener('click', () => go(target + 1));
dots.forEach((d) => d.addEventListener('click', () => go(Number(d.dataset.dot))));
chips.forEach((c) => c.addEventListener('click', () => {
  st.current.mode = c.dataset.mode;
  paintChips(slides[idx]);
}));

const start = Math.max(0, Math.min(N - 1, (parseInt(location.hash.slice(1), 10) || 1) - 1));
slides.forEach((s, i) => { s.hidden = i !== start; });
idx = target = start;
paintChips(slides[start]);
stopScene = mountSlide(slides[start]);
stopReveal = reveal(slides[start]);
paintHud(slides[start]);
paint();

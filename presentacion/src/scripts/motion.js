// Utilidades de movimiento compartidas (mismas curvas que el tema de Tailwind).
import anime from 'animejs/lib/anime.es.js';

export const EASE = 'cubicBezier(0.22, 1, 0.36, 1)';
// ?still congela el movimiento (capturas para revisar el diseño); si no, manda la preferencia del sistema
export const reduceMotion = () => new URLSearchParams(location.search).has('still') || window.matchMedia('(prefers-reduced-motion: reduce)').matches;
export const clamp01 = (x) => Math.min(1, Math.max(0, x));
export const outQuint = (x) => 1 - Math.pow(1 - clamp01(x), 5);

// Las revelaciones esperan a que termine la transición entre diapositivas
let gate = Promise.resolve();
export function holdReveals(promise) {
  gate = promise;
}

// Entrada escalonada de los [data-reveal] de una diapositiva. Devuelve la función que la cancela.
export function reveal(root) {
  const els = root.querySelectorAll('[data-reveal]');
  if (reduceMotion() || els.length === 0) return () => {};
  anime.set(els, { opacity: 0, translateY: 20, filter: 'blur(8px)' });
  let anim = null;
  let alive = true;
  gate.then(() => {
    if (!alive) return;
    anim = anime({
      targets: els,
      opacity: [0, 1],
      translateY: [20, 0],
      filter: ['blur(8px)', 'blur(0px)'],
      duration: 560,
      delay: anime.stagger(70, { start: 100 }),
      easing: EASE,
    });
  });
  return () => {
    alive = false;
    if (anim) anim.pause();
  };
}

// Cuenta de un número a otro en un elemento (HUD). fmt da el texto final de cada valor.
export function countTo(el, from, to, fmt) {
  if (reduceMotion() || !Number.isFinite(from)) {
    el.textContent = fmt(to);
    return;
  }
  const o = { v: from };
  anime.remove(o);
  anime({ targets: o, v: to, duration: 900, easing: EASE, update: () => { el.textContent = fmt(o.v); } });
}

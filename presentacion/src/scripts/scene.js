// Monta un renderer + escena three.js sobre un <canvas> y devuelve la función que la desmonta.
// Equivale a useScene() de presentacion.html (líneas 184-241), sin React.
import * as THREE from 'three';
import { reduceMotion } from './motion.js';

export function mountScene(canvas, build, st = { current: {} }) {
  const T = THREE;
  const reduce = reduceMotion();
  const renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(40, 1, 0.1, 200);
  const api = build({ T, scene, camera, st, reduce }) || {};
  const base = camera.position.clone();
  const target = api.target || new T.Vector3(0, 0, 0);
  const wantAspect = api.aspect || 1.6;

  const resize = () => {
    const w = canvas.clientWidth || 1;
    const h = canvas.clientHeight || 1;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // En pantallas estrechas la escena se aleja para que quepa entera
    const k = Math.max(1, wantAspect / camera.aspect);
    camera.position.copy(base).multiplyScalar(k);
    camera.lookAt(target);
    camera.updateProjectionMatrix();
  };
  resize();
  window.addEventListener('resize', resize);

  // Con movimiento reducido el tiempo queda congelado en 0: la escena se ve completa pero sin animar
  const t0 = performance.now();
  let raf = 0;
  const frame = (now) => {
    if (api.tick) api.tick(reduce ? 0 : (now - t0) / 1000);
    renderer.render(scene, camera);
    raf = requestAnimationFrame(frame);
  };
  raf = requestAnimationFrame(frame);

  return () => {
    cancelAnimationFrame(raf);
    window.removeEventListener('resize', resize);
    scene.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) {
        (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => {
          if (m.map) m.map.dispose();
          m.dispose();
        });
      }
    });
    renderer.dispose();
    renderer.forceContextLoss();
  };
}

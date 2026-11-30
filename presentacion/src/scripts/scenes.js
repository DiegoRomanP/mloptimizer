// Escenas three.js del deck. T (THREE) llega por parámetro; cada build*() devuelve { tick(t), target, aspect }.
// Los datos medidos llegan en st.current.args (data-args del canvas); las formas sintéticas usan semilla fija.
import { clamp01, outQuint } from './motion.js';

export const C = { accent: 0x7dd3fc, glow: 0xf0abfc, gold: 0xfacc15, rose: 0xfb7185, line: 0x2a3142, soft: 0x8b93a3, white: 0xe5e7eb };
const HEX = { accent: '#7dd3fc', glow: '#f0abfc', gold: '#facc15', rose: '#fb7185', soft: '#b4bac6', white: '#e5e7eb' };
const col = (name) => C[name] ?? C.white;

export const amdahl = (f, p) => 1 / (f + (1 - f) / p);

// mulberry32: misma semilla, misma secuencia
export function rng(seed) {
  let a = seed;
  return () => {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const basic = (T, hex, o = 1) => new T.MeshBasicMaterial({ color: hex, transparent: true, opacity: o });
const lineMat = (T, hex, o = 1) => new T.LineBasicMaterial({ color: hex, transparent: true, opacity: o });

function polyline(T, pts, hex, o = 1) {
  const g = new T.BufferGeometry().setFromPoints(pts.map(([x, y, z = 0]) => new T.Vector3(x, y, z)));
  return new T.Line(g, lineMat(T, hex, o));
}
function dashed(T, pts, hex, o = 0.6) {
  const l = new T.Line(new T.BufferGeometry().setFromPoints(pts.map(([x, y, z = 0]) => new T.Vector3(x, y, z))),
    new T.LineDashedMaterial({ color: hex, dashSize: 0.18, gapSize: 0.14, transparent: true, opacity: o }));
  l.computeLineDistances();
  return l;
}

// Texto como sprite, siempre encima de la geometría
export function label(T, lines, { color = HEX.white, px = 44, s = 0.0105, weight = 600, align = 'center' } = {}) {
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d');
  const font = `${weight} ${px}px "Inter Variable", Inter, system-ui, sans-serif`;
  ctx.font = font;
  const w = Math.max(...lines.map((l) => ctx.measureText(l).width));
  const lh = px * 1.25;
  c.width = Math.ceil(w) + 24;
  c.height = Math.ceil(lh * lines.length + 12);
  ctx.font = font;
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.textBaseline = 'middle';
  const x = align === 'left' ? 12 : align === 'right' ? c.width - 12 : c.width / 2;
  lines.forEach((ln, i) => ctx.fillText(ln, x, 6 + lh * (i + 0.5)));
  const tex = new T.CanvasTexture(c);
  const sp = new T.Sprite(new T.SpriteMaterial({ map: tex, transparent: true, depthTest: false, depthWrite: false }));
  sp.scale.set(c.width * s, c.height * s, 1);
  sp.center.set(align === 'left' ? 0 : align === 'right' ? 1 : 0.5, 0.5);
  sp.renderOrder = 10;
  return sp;
}
const at = (o, x, y, z = 0) => { o.position.set(x, y, z); return o; };

// Punto luminoso: núcleo + halo
function dot(T, hex, r = 0.11) {
  const g = new T.Group();
  g.add(new T.Mesh(new T.CircleGeometry(r, 24), basic(T, hex, 1)));
  g.add(new T.Mesh(new T.CircleGeometry(r * 2.4, 24), basic(T, hex, 0.18)));
  return g;
}

// ---------------------------------------------------------------------------------------
// Portada: la superficie S(f, p) de Amdahl y el camino medido por las fases
// ---------------------------------------------------------------------------------------
export function buildPortada({ T, scene, camera, reduce }) {
  camera.position.set(8, 6.2, 11.5);
  const PX = (p) => (p - 1) * 0.9 - 5; // p de 1 a 12
  const FZ = (f) => f * 14 - 4;          // f de 0 a 0.6
  const SY = (s) => s * 0.55;
  const geo = new T.PlaneGeometry(1, 1, 44, 30);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const p = 1 + (pos.getX(i) + 0.5) * 11;
    const f = (pos.getY(i) + 0.5) * 0.6;
    pos.setXYZ(i, PX(p), SY(amdahl(f, p)), FZ(f));
  }
  const surf = new T.Mesh(geo, new T.MeshBasicMaterial({ color: C.accent, wireframe: true, transparent: true, opacity: 0.38 }));
  const world = new T.Group();
  world.add(surf);

  // Camino medido (p = 12): original f 0.45 -> Fase 2 por individuo 0.38 -> por fold 0.25
  const path = [[0.45, 'glow'], [0.38, 'glow'], [0.25, 'gold']];
  const pts = path.map(([f]) => [PX(12), SY(amdahl(f, 12)) + 0.05, FZ(f)]);
  world.add(polyline(T, pts, C.gold, 0.9));
  path.forEach(([f, c], i) => {
    const m = new T.Mesh(new T.SphereGeometry(i === 2 ? 0.2 : 0.14, 20, 14), basic(T, col(c)));
    world.add(at(m, ...pts[i]));
  });

  // Enjambre que recorre la superficie hacia el frente f bajo (una generación tras otra)
  const N = 140;
  const R = rng(7);
  const seeds = Array.from({ length: N }, () => [1 + R() * 11, 0.05 + R() * 0.55, R()]);
  const pg = new T.BufferGeometry();
  const arr = new Float32Array(N * 3);
  pg.setAttribute('position', new T.BufferAttribute(arr, 3));
  world.add(new T.Points(pg, new T.PointsMaterial({ color: C.glow, size: 0.13, transparent: true, opacity: 0.85 })));
  scene.add(world);

  const place = (t) => {
    for (let i = 0; i < N; i++) {
      const [p0, f0, ph] = seeds[i];
      const u = (t / 10 + ph) % 1;
      const k = (1 - Math.cos(u * Math.PI * 2)) / 2;
      const p = p0 + (12 - p0) * k * 0.8;
      const f = f0 + (0.25 - f0) * k * 0.8;
      arr[i * 3] = PX(p);
      arr[i * 3 + 1] = SY(amdahl(f, p)) + 0.08;
      arr[i * 3 + 2] = FZ(f);
    }
    pg.attributes.position.needsUpdate = true;
  };
  return {
    tick: (t) => {
      place(reduce ? 2.5 : t);
      world.rotation.y = reduce ? -0.35 : -0.35 + Math.sin(t * 0.18) * 0.22;
    },
    target: new T.Vector3(0.5, 2.2, 0),
    aspect: 1.2,
  };
}

// ---------------------------------------------------------------------------------------
// Curva de Amdahl: ideal, curvas S(p) para cada f y puntos medidos
// args: { pmax, ymax, curves: [{ f, color, text }], points: [{ p, s, color, text? }] }
// ---------------------------------------------------------------------------------------
export function buildCurva({ T, scene, camera, st, reduce }) {
  const a = st.current.args || {};
  const pmax = a.pmax || 12;
  const ymax = a.ymax || 12;
  const W = 11, H = 5.6;
  const X = (p) => (p / pmax) * W;
  const Y = (s) => (s / ymax) * H;
  camera.position.set(W / 2, H / 2 - 0.2, 10.5);

  const g = new T.Group();
  g.add(polyline(T, [[0, 0], [W + 0.3, 0]], C.soft, 0.6));
  g.add(polyline(T, [[0, 0], [0, H + 0.2]], C.soft, 0.6));
  for (let p = 2; p <= pmax; p += 2) {
    g.add(polyline(T, [[X(p), 0], [X(p), H]], C.line, 0.55));
    g.add(at(label(T, [String(p)], { color: HEX.soft, px: 36 }), X(p), -0.35));
  }
  for (let s = 2; s <= ymax; s += 2) g.add(at(label(T, [String(s)], { color: HEX.soft, px: 36, align: 'right' }), -0.15, Y(s)));
  g.add(at(label(T, ['p (procesos o hilos)'], { color: HEX.soft, px: 34 }), W / 2, -0.85));
  g.add(at(label(T, ['S(p)'], { color: HEX.soft, px: 34 }), 0.1, H + 0.45));
  if (a.ideal !== false) {
    const top = Math.min(pmax, ymax);
    g.add(dashed(T, [[X(1), Y(1)], [X(top), Y(top)]], C.white, 0.35));
    g.add(at(label(T, ['ideal S = p'], { color: HEX.soft, px: 32 }), X(top) - 0.6, Y(top) - 0.15));
  }

  // Curvas: se dibujan de izquierda a derecha (drawRange)
  const anims = [];
  (a.curves || []).forEach((c, k) => {
    const pts = [];
    for (let i = 0; i <= 120; i++) {
      const p = 1 + ((pmax - 1) * i) / 120;
      pts.push([X(p), Y(amdahl(c.f, p))]);
    }
    const l = polyline(T, pts, col(c.color), 0.95);
    l.geometry.setDrawRange(0, 0);
    g.add(l);
    const start = 0.25 + k * 0.35;
    anims.push((e) => l.geometry.setDrawRange(0, Math.floor(121 * outQuint((e - start) / 1.4))));
    if (c.text) {
      // Rótulo a media curva, encima: así no choca con los puntos medidos del extremo
      const pm = c.at || 1 + (pmax - 1) * 0.6; // c.at: p donde va el rótulo si ahí hay un punto
      const lab = at(label(T, [c.text], { color: HEX[c.color] || HEX.white, px: 36, align: 'left' }), X(pm), Y(amdahl(c.f, pm)) + 0.38);
      lab.material.opacity = 0;
      anims.push((e) => { lab.material.opacity = outQuint((e - start - 1) / 0.5); });
      g.add(lab);
    }
  });
  (a.points || []).forEach((pt, k) => {
    const d = at(dot(T, col(pt.color), 0.1), X(pt.p), Y(pt.s), 0.01);
    d.scale.setScalar(0.0001);
    const start = 0.6 + k * 0.08;
    anims.push((e) => d.scale.setScalar(Math.max(0.0001, outQuint((e - start) / 0.5))));
    g.add(d);
    if (pt.text) {
      const lab = at(label(T, [pt.text], { color: HEX[pt.color] || HEX.white, px: 34, align: 'left' }), X(pt.p) + 0.22, Y(pt.s) + 0.3);
      g.add(lab);
    }
  });
  scene.add(g);
  return {
    tick: (t) => {
      const e = reduce ? 99 : t;
      anims.forEach((fn) => fn(e));
      g.rotation.y = reduce ? 0 : Math.sin(t * 0.3) * 0.04;
    },
    target: new T.Vector3(W / 2, H / 2 - 0.2, 0),
    aspect: 1.9,
  };
}

// ---------------------------------------------------------------------------------------
// Gantt de una generación en 12 hilos: tareas por individuo frente a tareas por fold
// Duraciones sintéticas con semilla fija (forma ilustrativa, no medida)
// ---------------------------------------------------------------------------------------
function schedule(costs, lanes) {
  const free = new Array(lanes).fill(0);
  return costs.map((c, i) => {
    let l = 0;
    for (let k = 1; k < lanes; k++) if (free[k] < free[l]) l = k;
    const s = free[l];
    free[l] += c;
    return { lane: l, start: s, dur: c, task: i };
  });
}

export function buildGantt({ T, scene, camera, st, reduce }) {
  const LANES = 12;
  const R = rng(42);
  // 20 individuos con coste muy desigual (n_estimators de 5 a 250)
  const ind = Array.from({ length: 20 }, () => 0.4 + Math.pow(R(), 2.2) * 5.5);
  const plans = {
    individuo: schedule(ind, LANES),
    fold: schedule(ind.flatMap((c) => Array(5).fill(c / 5)), LANES),
  };
  const end = (pl) => Math.max(...pl.map((b) => b.start + b.dur));
  const tmax = end(plans.individuo);
  const W = 11, laneH = 0.36;
  const X = (t) => (t / tmax) * W;
  camera.position.set(W / 2, -(LANES - 1) * laneH * 0.6, 11);

  const root = new T.Group();
  scene.add(root);
  for (let l = 0; l < LANES; l++) {
    root.add(at(label(T, [`hilo ${l + 1}`], { color: HEX.soft, px: 30, align: 'right' }), -0.15, -l * laneH * 1.2));
  }
  let group = null, mode = null, bars = [], barrier = null, tEnd = 0;
  const build = (m) => {
    if (group) {
      root.remove(group);
      group.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
    }
    group = new T.Group();
    bars = plans[m].map((b) => {
      const color = m === 'fold' ? C.accent : C.glow;
      const mesh = new T.Mesh(new T.PlaneGeometry(1, laneH), basic(T, color, 0.25 + 0.6 * ((b.task * 37) % 10) / 10));
      mesh.position.set(X(b.start), -b.lane * laneH * 1.2, 0);
      mesh.userData = b;
      group.add(mesh);
      return mesh;
    });
    tEnd = end(plans[m]);
    barrier = polyline(T, [[X(tEnd), 0.4], [X(tEnd), -(LANES - 1) * laneH * 1.2 - 0.4]], m === 'fold' ? C.accent : C.rose, 0.9);
    group.add(barrier);
    const busy = plans[m].reduce((acc, b) => acc + b.dur, 0);
    const idle = 1 - busy / (tEnd * LANES);
    group.add(at(label(T, [`barrera: ${Math.round(idle * 100)} % de los hilos ociosos`], { color: m === 'fold' ? HEX.accent : HEX.rose, px: 34, align: 'left' }), X(tEnd) + 0.15, 0.55));
    root.add(group);
    mode = m;
  };
  build(st.current.mode || 'individuo');

  return {
    tick: (t) => {
      const want = st.current.mode || 'individuo';
      if (want !== mode) build(want);
      // Cabezal que recorre la generación en 4 s; las barras crecen a su paso
      const head = reduce ? 1e9 : ((t % 5) / 4) * tmax;
      bars.forEach((m) => {
        const b = m.userData;
        const done = clamp01((head - b.start) / b.dur);
        const w = Math.max(0.0001, X(b.dur) * done - 0.02);
        m.scale.x = w;
        m.position.x = X(b.start) + w / 2;
      });
      barrier.material.opacity = head >= tEnd ? 0.95 : 0.15;
    },
    target: new T.Vector3(W / 2, -(LANES - 1) * laneH * 0.6, 0),
    aspect: 2.1,
  };
}

// ---------------------------------------------------------------------------------------
// Barras horizontales (escala log opcional)
// args: { log, unit, rows: [{ text, value, color, shown? }] }
// ---------------------------------------------------------------------------------------
export function buildBarras({ T, scene, camera, st, reduce }) {
  const a = st.current.args || {};
  const rows = a.rows || [];
  const W = 8.2, rowH = 0.95;
  const vals = rows.map((r) => r.value);
  const lo = a.log ? Math.log10(Math.min(...vals)) - 0.4 : 0;
  const hi = a.log ? Math.log10(Math.max(...vals)) : Math.max(...vals);
  const L = (v) => (a.log ? (Math.log10(v) - lo) / (hi - lo) : v / hi) * W * 0.72; // deja sitio a la cifra
  const H = rows.length * rowH;
  camera.position.set(W / 2 - 0.6, -H / 2 + 0.5, 9.5);
  const g = new T.Group();
  const anims = [];
  rows.forEach((r, i) => {
    const y = -i * rowH;
    g.add(at(label(T, [r.text], { color: HEX.white, px: 36, align: 'right' }), -0.25, y));
    const m = new T.Mesh(new T.PlaneGeometry(1, rowH * 0.5), basic(T, col(r.color), 0.9));
    g.add(m);
    const full = Math.max(0.05, L(r.value));
    const v = at(label(T, [r.shown || `${r.value} ${a.unit || ''}`.trim()], { color: HEX[r.color] || HEX.white, px: 36, align: 'left' }), full + 0.15, y);
    g.add(v);
    const start = 0.2 + i * 0.12;
    anims.push((e) => {
      const k = outQuint((e - start) / 0.9);
      m.scale.x = Math.max(0.0001, full * k);
      m.position.set((full * k) / 2, y, 0);
      v.material.opacity = k;
    });
  });
  if (a.log) g.add(at(label(T, ['escala logarítmica'], { color: HEX.soft, px: 30, align: 'right' }), W, -H + 0.25));
  scene.add(g);
  return {
    tick: (t) => anims.forEach((fn) => fn(reduce ? 99 : t)),
    target: new T.Vector3(W / 2 - 0.6, -H / 2 + 0.5, 0),
    aspect: 1.9,
  };
}

// ---------------------------------------------------------------------------------------
// Embudo de cribado: cada generación todos pasan por la criba barata y solo un tercio se entrena
// args: { cheap: 'texto de la criba' }
// ---------------------------------------------------------------------------------------
export function buildEmbudo({ T, scene, camera, st, reduce }) {
  const a = st.current.args || {};
  camera.position.set(0, 0.2, 10);
  const g = new T.Group();
  const gate = new T.Mesh(new T.PlaneGeometry(0.08, 4.2), basic(T, C.glow, 0.8));
  g.add(at(gate, -0.6, 0));
  g.add(at(label(T, [a.cheap || 'criba barata'], { color: HEX.glow, px: 34 }), -0.6, 2.55));
  const box = new T.LineSegments(new T.EdgesGeometry(new T.PlaneGeometry(2.6, 2.2)), lineMat(T, C.gold, 0.9));
  g.add(at(box, 4.2, 0));
  g.add(at(label(T, ['entrenamiento', 'completo'], { color: HEX.gold, px: 34 }), 4.2, 1.7));
  g.add(at(label(T, ['candidatos'], { color: HEX.soft, px: 32 }), -4.6, 2.55));
  g.add(at(label(T, ['descartados con su', 'nota de la criba'], { color: HEX.soft, px: 30 }), 3.2, -2.3));

  const N = 21; // una generación; 7 pasan (1/3)
  const R = rng(5);
  const ps = Array.from({ length: N }, (_, i) => ({ y: (R() - 0.5) * 3.6, q: R(), d: R() * 0.6, i }));
  const ranked = [...ps].sort((p, q) => q.q - p.q);
  const pass = new Set(ranked.slice(0, 7).map((p) => p.i));
  const meshes = ps.map((p) => {
    const m = new T.Mesh(new T.CircleGeometry(0.11, 18), basic(T, pass.has(p.i) ? C.gold : C.accent, 0.95));
    g.add(m);
    return m;
  });
  scene.add(g);
  const place = (u) => {
    ps.forEach((p, k) => {
      const m = meshes[k];
      const v = clamp01((u - p.d * 0.3) / 0.7);
      if (v < 0.5) {
        m.position.set(-4.6 + (v / 0.5) * 4, p.y, 0);
        m.material.opacity = 0.95;
      } else if (pass.has(p.i)) {
        const w = (v - 0.5) / 0.5;
        m.position.set(-0.6 + w * 4.8, p.y * (1 - w) + (ranked.findIndex((r) => r.i === p.i) - 3) * 0.28 * w, 0);
      } else {
        const w = (v - 0.5) / 0.5;
        m.position.set(-0.6 + w * 2.2, p.y - w * 1.8, 0);
        m.material.opacity = 0.95 - w * 0.75;
      }
    });
  };
  return {
    tick: (t) => place(reduce ? 1 : Math.min(1, (t % 5.5) / 4.5)),
    target: new T.Vector3(0, 0.1, 0),
    aspect: 1.9,
  };
}

// ---------------------------------------------------------------------------------------
// Islas MPI: 4 rangos en anillo; con migración, los mejores viajan a la isla siguiente
// ---------------------------------------------------------------------------------------
export function buildIslas({ T, scene, camera, st, reduce }) {
  camera.position.set(0, -0.3, 13.5);
  const g = new T.Group();
  const K = 4, Rad = 2.8;
  const centers = Array.from({ length: K }, (_, k) => {
    const a = Math.PI / 2 - (k * Math.PI * 2) / K;
    return [Math.cos(a) * Rad, Math.sin(a) * Rad];
  });
  const R = rng(11);
  const islands = centers.map(([cx, cy], k) => {
    const ring = new T.LineLoop(new T.BufferGeometry().setFromPoints(
      Array.from({ length: 48 }, (_, i) => new T.Vector3(cx + Math.cos((i / 48) * Math.PI * 2) * 1.05, cy + Math.sin((i / 48) * Math.PI * 2) * 1.05, 0))),
    lineMat(T, C.accent, 0.5));
    g.add(ring);
    g.add(at(label(T, [`rank ${k}`], { color: HEX.soft, px: 32 }), cx, cy - 1.4));
    return Array.from({ length: 9 }, () => {
      const m = new T.Mesh(new T.CircleGeometry(0.075, 14), basic(T, C.glow, 0.9));
      g.add(m);
      return { m, cx, cy, r: 0.2 + R() * 0.7, a0: R() * 6.28, w: 0.3 + R() * 0.6 };
    });
  });
  // Arcos del anillo (isend de k a k+1)
  centers.forEach(([x0, y0], k) => {
    const [x1, y1] = centers[(k + 1) % K];
    const mid = new T.Vector3((x0 + x1) * 0.42, (y0 + y1) * 0.42, 0);
    const curve = new T.QuadraticBezierCurve3(new T.Vector3(x0, y0, 0), mid, new T.Vector3(x1, y1, 0));
    g.add(dashed(T, curve.getPoints(30).map((p) => [p.x, p.y, p.z]), C.gold, 0.35));
  });
  const migrants = centers.map(([x0, y0], k) => {
    const [x1, y1] = centers[(k + 1) % K];
    const curve = new T.QuadraticBezierCurve3(new T.Vector3(x0, y0, 0), new T.Vector3((x0 + x1) * 0.42, (y0 + y1) * 0.42, 0), new T.Vector3(x1, y1, 0));
    const m = new T.Mesh(new T.CircleGeometry(0.12, 18), basic(T, C.gold, 1));
    g.add(m);
    return { m, curve };
  });
  scene.add(g);
  return {
    tick: (t) => {
      const tt = reduce ? 1.3 : t;
      islands.flat().forEach((d) => d.m.position.set(d.cx + Math.cos(d.a0 + tt * d.w) * d.r, d.cy + Math.sin(d.a0 + tt * d.w) * d.r, 0));
      const on = (st.current.mode || 'migran') === 'migran';
      migrants.forEach(({ m, curve }) => {
        const u = (tt % 1.6) / 1.2;
        m.visible = on && u <= 1;
        if (m.visible) m.position.copy(curve.getPoint(outQuint(u)));
      });
    },
    target: new T.Vector3(0, 0, 0),
    aspect: 1.25,
  };
}

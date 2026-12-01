/* Browser simulation of the vision-guided sorting pipeline.
   Thresholds, homography, bin map, and 2-link IK follow the Python modules. */

const $ = (id) => document.getElementById(id);

const CLASSES = ["red", "green", "blue", "yellow"];
const CLASS_NAME = { red: "红色", green: "绿色", blue: "蓝色", yellow: "黄色" };
const PUCK = {
  red: ["#ff7168", "#9f241c"],
  green: ["#7dce73", "#1d6b30"],
  blue: ["#7eb0ff", "#1d4e96"],
  yellow: ["#ffd56a", "#a56d10"],
};
const INK = {
  red: "#e12323",
  green: "#37af2d",
  blue: "#235fdc",
  yellow: "#e6dc19",
};
const BOX = {
  red: "#f01414",
  green: "#1eb414",
  blue: "#145ae6",
  yellow: "#e6be00",
};
const BINS = {
  red: [90, 325],
  green: [235, 325],
  blue: [380, 325],
  yellow: [525, 325],
};
const BASE_RANGE = {
  red: [[0, 95, 70], [10, 255, 255], [170, 95, 70], [179, 255, 255]],
  green: [[36, 65, 55], [88, 255, 255]],
  blue: [[92, 65, 50], [132, 255, 255]],
  yellow: [[18, 85, 75], [36, 255, 255]],
};
const WORLD_CORNERS = [[0, 0], [600, 0], [600, 380], [0, 380]];
const DEFAULT_CORNERS = [[75, 65], [885, 65], [885, 575], [75, 575]];
const ROI = { x: 75, y: 65, w: 810, h: 510 };
const CANON = [
  { label: "red", x: 205, y: 185, r: 31 },
  { label: "green", x: 390, y: 155, r: 27 },
  { label: "blue", x: 610, y: 205, r: 34 },
  { label: "yellow", x: 790, y: 175, r: 29 },
  { label: "blue", x: 270, y: 410, r: 26 },
  { label: "red", x: 510, y: 430, r: 30 },
  { label: "yellow", x: 710, y: 420, r: 32 },
  { label: "green", x: 820, y: 490, r: 24 },
];
const PHASES = ["approach", "grasp", "lift", "transfer", "release", "retreat"];
const PHASE_NAME = {
  approach: "接近",
  grasp: "抓取",
  lift: "抬升",
  transfer: "搬运",
  release: "放置",
  retreat: "撤离",
};
const PHASE_COPY = {
  approach: "末端移到目标沿 +Y 偏移的接近点，夹爪张开。",
  grasp: "末端到达质心，夹爪闭合。",
  lift: "沿 +Y 退回偏移点，物体随末端离开原位。",
  transfer: "关节空间插补，搬到该颜色收纳区前方。",
  release: "放到收纳区中心，夹爪张开。",
  retreat: "再沿 +Y 退出，准备下一个目标。",
};
const PHASE_DUR = {
  approach: 0.72,
  grasp: 0.42,
  lift: 0.55,
  transfer: 0.95,
  release: 0.42,
  retreat: 0.48,
};
const GAUSS = [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16];

const els = {};
const state = {
  l1: 400,
  l2: 360,
  approach: 45,
  elbow: "down",
  minArea: 450,
  sDelta: 0,
  vDelta: 0,
  speed: 1.25,
  paused: false,
  time: 0,
  total: 1,
  imagePoints: DEFAULT_CORNERS.map((p) => p.slice()),
  objects: CANON.map((o) => ({ ...o })),
  detections: [],
  tasks: [],
  segments: [],
  trail: [],
  canonical: true,
  seed: 13,
  maskKey: null,
  calibrating: false,
  busy: false,
  booted: false,
  drag: -1,
  hoverPx: null,
  worldHover: null,
  masks: {},
  H: null,
  Hinv: null,
  H0: null,
  home: [0.5, 1.2],
  buf: null,
};

function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
function lerp(a, b, t) { return a + (b - a) * t; }
function ease(t) { return t * t * (3 - 2 * t); }
function hypot(x, y) { return Math.hypot(x, y); }

function lerpAngle(a, b, t) {
  let d = b - a;
  while (d > Math.PI) d -= Math.PI * 2;
  while (d < -Math.PI) d += Math.PI * 2;
  return a + d * t;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function rand() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function solveLinear(A, b) {
  const n = b.length;
  const M = A.map((row, i) => row.concat(b[i]));
  for (let col = 0; col < n; col += 1) {
    let pivot = col;
    for (let r = col + 1; r < n; r += 1) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-10) return null;
    const tmp = M[col];
    M[col] = M[pivot];
    M[pivot] = tmp;
    const div = M[col][col];
    for (let c = col; c <= n; c += 1) M[col][c] /= div;
    for (let r = 0; r < n; r += 1) {
      if (r === col) continue;
      const f = M[r][col];
      for (let c = col; c <= n; c += 1) M[r][c] -= f * M[col][c];
    }
  }
  return M.map((row) => row[n]);
}

function homography(src, dst) {
  const A = [];
  const b = [];
  for (let i = 0; i < 4; i += 1) {
    const u = src[i][0];
    const v = src[i][1];
    const x = dst[i][0];
    const y = dst[i][1];
    A.push([u, v, 1, 0, 0, 0, -x * u, -x * v]);
    b.push(x);
    A.push([0, 0, 0, u, v, 1, -y * u, -y * v]);
    b.push(y);
  }
  const h = solveLinear(A, b);
  if (!h) return null;
  return [
    [h[0], h[1], h[2]],
    [h[3], h[4], h[5]],
    [h[6], h[7], 1],
  ];
}

function applyH(H, u, v) {
  const x = H[0][0] * u + H[0][1] * v + H[0][2];
  const y = H[1][0] * u + H[1][1] * v + H[1][2];
  const w = H[2][0] * u + H[2][1] * v + H[2][2];
  return [x / w, y / w];
}

function invert3(m) {
  const a = m[0][0];
  const b = m[0][1];
  const c = m[0][2];
  const d = m[1][0];
  const e = m[1][1];
  const f = m[1][2];
  const g = m[2][0];
  const h = m[2][1];
  const i = m[2][2];
  const A = e * i - f * h;
  const B = f * g - d * i;
  const C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-10) return null;
  return [
    [A / det, (c * h - b * i) / det, (b * f - c * e) / det],
    [B / det, (a * i - c * g) / det, (c * d - a * f) / det],
    [C / det, (b * g - a * h) / det, (a * e - b * d) / det],
  ];
}

function convexQuad(pts) {
  const cross = (o, p, q) => (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0]);
  let sign = 0;
  for (let i = 0; i < 4; i += 1) {
    const z = cross(pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]);
    if (Math.abs(z) < 1) return false;
    const s = Math.sign(z);
    if (sign === 0) sign = s;
    else if (s !== sign) return false;
  }
  return true;
}

function acceptableH(H) {
  const p0 = applyH(H, 75, 65);
  const p1 = applyH(H, 885, 65);
  const width = hypot(p1[0] - p0[0], p1[1] - p0[1]);
  return width > 180 && width < 1600 && Number.isFinite(p0[0] + p1[1]);
}

function inverse(xy, elbow, l1, l2) {
  const x = xy[0];
  const y = xy[1];
  let c = (x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2);
  if (c < -1 - 1e-8 || c > 1 + 1e-8) return null;
  c = clamp(c, -1, 1);
  const s = elbow === "down" ? 1 : -1;
  const q2 = Math.atan2(s * Math.sqrt(Math.max(0, 1 - c * c)), c);
  const q1 = Math.atan2(y, x) - Math.atan2(l2 * Math.sin(q2), l1 + l2 * Math.cos(q2));
  return [q1, q2];
}

function forward(q, l1, l2) {
  const a = q[0];
  const b = q[1];
  return [l1 * Math.cos(a) + l2 * Math.cos(a + b), l1 * Math.sin(a) + l2 * Math.sin(a + b)];
}

function elbowPoint(q, l1) {
  return [l1 * Math.cos(q[0]), l1 * Math.sin(q[0])];
}

function cosTheta2(xy, l1, l2) {
  return (xy[0] * xy[0] + xy[1] * xy[1] - l1 * l1 - l2 * l2) / (2 * l1 * l2);
}

function rgbToHsv(r, g, b) {
  const rr = r / 255;
  const gg = g / 255;
  const bb = b / 255;
  const max = Math.max(rr, gg, bb);
  const min = Math.min(rr, gg, bb);
  const d = max - min;
  let h = 0;
  if (d !== 0) {
    if (max === rr) h = ((gg - bb) / d) % 6;
    else if (max === gg) h = (bb - rr) / d + 2;
    else h = (rr - gg) / d + 4;
    h *= 60;
    if (h < 0) h += 360;
  }
  const s = max === 0 ? 0 : d / max;
  return [h / 2, s * 255, max * 255];
}

function round2(n) { return Math.round(n * 100) / 100; }

function degText(rad) {
  return (Math.round((rad * 180) / Math.PI * 100) / 100).toFixed(2);
}

function ensureBuf(n) {
  if (state.buf && state.buf.n === n) return state.buf;
  state.buf = {
    n,
    r: new Float32Array(n),
    g: new Float32Array(n),
    b: new Float32Array(n),
    h: new Float32Array(n),
    s: new Float32Array(n),
    v: new Float32Array(n),
    tmp: new Float32Array(n),
    mask: new Uint8Array(n),
    mA: new Uint8Array(n),
    mB: new Uint8Array(n),
    tmpM: new Uint8Array(n),
  };
  return state.buf;
}

function blurChannel(src, w, h) {
  const tmp = state.buf.tmp;
  const r = 2;
  for (let y = 0; y < h; y += 1) {
    const row = y * w;
    for (let x = 0; x < w; x += 1) {
      let acc = 0;
      for (let k = 0; k < 5; k += 1) {
        const xx = clamp(x + k - r, 0, w - 1);
        acc += src[row + xx] * GAUSS[k];
      }
      tmp[row + x] = acc;
    }
  }
  const dst = new Float32Array(src.length);
  for (let x = 0; x < w; x += 1) {
    for (let y = 0; y < h; y += 1) {
      let acc = 0;
      for (let k = 0; k < 5; k += 1) {
        const yy = clamp(y + k - r, 0, h - 1);
        acc += tmp[yy * w + x] * GAUSS[k];
      }
      dst[y * w + x] = acc;
    }
  }
  return dst;
}

function erodeInto(src, dst, w, h, rad) {
  const tmp = state.buf.tmpM;
  for (let y = 0; y < h; y += 1) {
    const row = y * w;
    for (let x = 0; x < w; x += 1) {
      if (!src[row + x]) { tmp[row + x] = 0; continue; }
      let m = 1;
      for (let k = -rad; k <= rad; k += 1) {
        const xx = x + k;
        if (xx < 0 || xx >= w || !src[row + xx]) { m = 0; break; }
      }
      tmp[row + x] = m;
    }
  }
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const i = y * w + x;
      if (!tmp[i]) { dst[i] = 0; continue; }
      let m = 1;
      for (let k = -rad; k <= rad; k += 1) {
        const yy = y + k;
        if (yy < 0 || yy >= h || !tmp[yy * w + x]) { m = 0; break; }
      }
      dst[i] = m;
    }
  }
}

function dilateInto(src, dst, w, h, rad) {
  const tmp = state.buf.tmpM;
  for (let y = 0; y < h; y += 1) {
    const row = y * w;
    for (let x = 0; x < w; x += 1) {
      if (src[row + x]) { tmp[row + x] = 1; continue; }
      let m = 0;
      for (let k = -rad; k <= rad; k += 1) {
        const xx = x + k;
        if (xx >= 0 && xx < w && src[row + xx]) { m = 1; break; }
      }
      tmp[row + x] = m;
    }
  }
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const i = y * w + x;
      if (tmp[i]) { dst[i] = 1; continue; }
      let m = 0;
      for (let k = -rad; k <= rad; k += 1) {
        const yy = y + k;
        if (yy >= 0 && yy < h && tmp[yy * w + x]) { m = 1; break; }
      }
      dst[i] = m;
    }
  }
}

function openClose(mask, w, h) {
  const a = state.buf.mA;
  const b = state.buf.mB;
  erodeInto(mask, a, w, h, 2);
  dilateInto(a, b, w, h, 2);
  dilateInto(b, a, w, h, 2);
  erodeInto(a, mask, w, h, 2);
}

function components(mask, w, h, minArea) {
  const seen = new Uint8Array(mask.length);
  const stack = new Int32Array(mask.length);
  const out = [];
  for (let i = 0; i < mask.length; i += 1) {
    if (!mask[i] || seen[i]) continue;
    let sp = 0;
    stack[sp] = i;
    sp += 1;
    seen[i] = 1;
    let area = 0;
    let sumX = 0;
    let sumY = 0;
    let minX = w;
    let minY = h;
    let maxX = 0;
    let maxY = 0;
    let peri = 0;
    while (sp) {
      sp -= 1;
      const p = stack[sp];
      const x = p % w;
      const y = (p / w) | 0;
      area += 1;
      sumX += x;
      sumY += y;
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      let edge = x === 0 || y === 0 || x === w - 1 || y === h - 1;
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dx = -1; dx <= 1; dx += 1) {
          if (dx === 0 && dy === 0) continue;
          const xx = x + dx;
          const yy = y + dy;
          if (xx < 0 || yy < 0 || xx >= w || yy >= h || !mask[yy * w + xx]) {
            edge = true;
            continue;
          }
          const n = yy * w + xx;
          if (!seen[n]) {
            seen[n] = 1;
            stack[sp] = n;
            sp += 1;
          }
        }
      }
      if (edge) peri += 1;
    }
    if (area < minArea) continue;
    const circ = (4 * Math.PI * area) / Math.max(peri * peri, 1e-6);
    out.push({
      cx: sumX / area,
      cy: sumY / area,
      area,
      minX,
      minY,
      maxX,
      maxY,
      score: clamp(0.65 + 0.25 * Math.min(circ, 1), 0, 0.99),
    });
  }
  return out;
}

function paintMask(key, mask, w, h) {
  const canvas = els[`mask${key[0].toUpperCase()}${key.slice(1)}`];
  const step = 3;
  const dw = Math.ceil(w / step);
  const dh = Math.ceil(h / step);
  canvas.width = dw;
  canvas.height = dh;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(dw, dh);
  const color = {
    red: [226, 70, 60],
    green: [70, 170, 80],
    blue: [70, 130, 220],
    yellow: [220, 180, 50],
  }[key];
  for (let y = 0; y < dh; y += 1) {
    for (let x = 0; x < dw; x += 1) {
      const src = (y * step) * w + x * step;
      const o = (y * dw + x) * 4;
      if (mask[src]) {
        img.data[o] = color[0];
        img.data[o + 1] = color[1];
        img.data[o + 2] = color[2];
        img.data[o + 3] = 255;
      } else {
        img.data[o] = 16;
        img.data[o + 1] = 18;
        img.data[o + 2] = 15;
        img.data[o + 3] = 255;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
  const full = document.createElement("canvas");
  full.width = w;
  full.height = h;
  const fctx = full.getContext("2d");
  const raw = fctx.createImageData(w, h);
  for (let i = 0; i < mask.length; i += 1) {
    if (!mask[i]) continue;
    const o = i * 4;
    raw.data[o] = color[0];
    raw.data[o + 1] = color[1];
    raw.data[o + 2] = color[2];
    raw.data[o + 3] = 150;
  }
  fctx.putImageData(raw, 0, 0);
  state.masks[key] = full;
}

function rangesFor(label) {
  const pairs = BASE_RANGE[label];
  const tests = [];
  for (let i = 0; i < pairs.length; i += 2) {
    const lo = pairs[i].slice();
    const hi = pairs[i + 1].slice();
    lo[1] = clamp(lo[1] + state.sDelta, 0, 255);
    lo[2] = clamp(lo[2] + state.vDelta, 0, 255);
    tests.push([lo, hi]);
  }
  return tests;
}

function runDetect() {
  const base = els.cameraBase.getContext("2d", { willReadFrequently: true });
  const frame = base.getImageData(0, 0, 960, 640);
  state.frame = frame;
  const { w, h } = ROI;
  const buf = ensureBuf(w * h);
  const data = frame.data;
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const o = ((y + ROI.y) * 960 + (x + ROI.x)) * 4;
      const i = y * w + x;
      const hsv = rgbToHsv(data[o], data[o + 1], data[o + 2]);
      buf.h[i] = hsv[0];
      buf.s[i] = hsv[1];
      buf.v[i] = hsv[2];
    }
  }
  const hh = blurChannel(buf.h, w, h);
  const ss = blurChannel(buf.s, w, h);
  const vv = blurChannel(buf.v, w, h);
  const found = [];
  for (const label of CLASSES) {
    const tests = rangesFor(label);
    const mask = buf.mask;
    for (let i = 0; i < mask.length; i += 1) {
      const H = hh[i];
      const S = ss[i];
      const V = vv[i];
      let on = 0;
      for (let t = 0; t < tests.length; t += 1) {
        const lo = tests[t][0];
        const hi = tests[t][1];
        if (H >= lo[0] && H <= hi[0] && S >= lo[1] && S <= hi[1] && V >= lo[2] && V <= hi[2]) {
          on = 1;
          break;
        }
      }
      mask[i] = on;
    }
    openClose(mask, w, h);
    paintMask(label, mask, w, h);
    for (const comp of components(mask, w, h, state.minArea)) {
      found.push({
        label,
        u: comp.cx + ROI.x,
        v: comp.cy + ROI.y,
        area: comp.area,
        bbox: [comp.minX + ROI.x, comp.minY + ROI.y, comp.maxX - comp.minX + 1, comp.maxY - comp.minY + 1],
        score: comp.score,
      });
    }
  }
  found.sort((a, b) => b.area - a.area);
  const unique = [];
  for (const d of found) {
    const near = unique.some((o) => o.label === d.label && hypot(o.u - d.u, o.v - d.v) < 12);
    if (!near) unique.push(d);
  }
  unique.sort((a, b) => a.label.localeCompare(b.label) || a.v - b.v || a.u - b.u);
  unique.forEach((d, i) => { d.id = i + 1; });
  state.detections = unique;
}

function makeObjects(seed) {
  const rand = mulberry32(seed);
  const objs = [];
  let guard = 0;
  while (objs.length < 8 && guard < 500) {
    guard += 1;
    const label = CLASSES[(rand() * 4) | 0];
    const r = 22 + rand() * 12;
    const x = 130 + rand() * 700;
    const y = 120 + rand() * 400;
    if (objs.some((o) => hypot(o.x - x, o.y - y) < o.r + r + 18)) continue;
    objs.push({ label, x, y, r });
  }
  return objs;
}

function drawScene() {
  const ctx = els.cameraBase.getContext("2d", { willReadFrequently: true });
  ctx.clearRect(0, 0, 960, 640);
  ctx.fillStyle = "#d3dee2";
  ctx.fillRect(0, 0, 960, 640);
  ctx.strokeStyle = "#b2bec3";
  ctx.lineWidth = 5;
  ctx.strokeRect(75, 65, 810, 510);
  const img = ctx.getImageData(0, 0, 960, 640);
  const rand = mulberry32((state.seed ^ 0x9e3779b9) >>> 0);
  for (let n = 0; n < 1400; n += 1) {
    const x = 80 + ((rand() * 800) | 0);
    const y = 70 + ((rand() * 500) | 0);
    const o = (y * 960 + x) * 4;
    const d = ((rand() * 11) | 0) - 5;
    img.data[o] = clamp(img.data[o] + d, 0, 255);
    img.data[o + 1] = clamp(img.data[o + 1] + d, 0, 255);
    img.data[o + 2] = clamp(img.data[o + 2] + d, 0, 255);
  }
  ctx.putImageData(img, 0, 0);
  for (const o of state.objects) {
    ctx.fillStyle = "rgba(90, 110, 120, 0.28)";
    ctx.beginPath();
    ctx.ellipse(o.x + 3, o.y + 4, o.r * 0.92, o.r * 0.62, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = INK[o.label];
    ctx.beginPath();
    ctx.arc(o.x, o.y, o.r, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#f5f5f5";
    ctx.beginPath();
    ctx.arc(o.x - 8, o.y - 9, Math.max(4, o.r / 4), 0, Math.PI * 2);
    ctx.fill();
  }
}

function phasePoints(task) {
  const x = task.pick[0];
  const y = task.pick[1];
  const u = task.place[0];
  const v = task.place[1];
  const a = state.approach;
  return [
    ["approach", [x, y + a]],
    ["grasp", [x, y]],
    ["lift", [x, y + a]],
    ["transfer", [u, v + a]],
    ["release", [u, v]],
    ["retreat", [u, v + a]],
  ];
}

function buildTasks() {
  const mmPerPx = 0.5 * (600 / 810 + 380 / 510);
  const tasks = state.detections.map((d, index) => {
    const world = applyH(state.H, d.u, d.v);
    return {
      index,
      id: d.id,
      label: d.label,
      u: d.u,
      v: d.v,
      area: d.area,
      score: d.score,
      bbox: d.bbox,
      pick: [round2(world[0]), round2(world[1])],
      place: BINS[d.label].slice(),
      radius: clamp(Math.sqrt(d.area / Math.PI) * mmPerPx, 10, 26),
      status: "planned",
      error: "",
      actions: [],
    };
  });
  const used = { red: 0, green: 0, blue: 0, yellow: 0 };
  for (const task of tasks) {
    const plan = [];
    let ok = true;
    for (const [phase, target] of phasePoints(task)) {
      const q = inverse(target, state.elbow, state.l1, state.l2);
      if (!q) {
        ok = false;
        task.status = "unreachable";
        task.error = `${PHASE_NAME[phase]}不可达`;
        break;
      }
      plan.push({ phase, target, q });
    }
    if (ok) task.actions = plan;
    if (task.status === "planned") {
      const n = used[task.label];
      used[task.label] += 1;
      const col = n % 2;
      const row = (n / 2) | 0;
      task.slot = [task.place[0] + (col ? 14 : -14), task.place[1] + row * 16];
    } else {
      task.slot = task.pick.slice();
    }
  }
  state.tasks = tasks;
}

function buildTimeline() {
  const home = inverse([260, 180], state.elbow, state.l1, state.l2) || [0.55, 1.15];
  state.home = home;
  const segments = [{ type: "perceive", duration: 2.25, from: home, to: home }];
  let q = home.slice();
  let t = 2.25;
  for (const task of state.tasks) {
    if (task.status !== "planned") continue;
    task.tApproachStart = t;
    for (const action of task.actions) {
      const dur = PHASE_DUR[action.phase];
      segments.push({
        type: "motion",
        phase: action.phase,
        taskIndex: task.index,
        from: q,
        to: action.q,
        duration: dur,
        target: action.target,
        t0: t,
        t1: t + dur,
      });
      if (action.phase === "grasp") task.tGraspEnd = t + dur;
      if (action.phase === "release") task.tReleaseEnd = t + dur;
      if (action.phase === "retreat") task.tRetreatEnd = t + dur;
      q = action.q;
      t += dur;
    }
  }
  segments.push({ type: "return", duration: 1.05, from: q, to: home, t0: t, t1: t + 1.05 });
  state.segments = segments;
  state.total = segments.reduce((sum, seg) => sum + seg.duration, 0);
}

function segmentAt(time) {
  const segs = state.segments;
  if (!segs.length) return { index: 0, local: 0, seg: null, done: false };
  let t = Math.max(0, time);
  for (let i = 0; i < segs.length; i += 1) {
    if (t < segs[i].duration || i === segs.length - 1) {
      const local = segs[i].duration === 0 ? 1 : clamp(t / segs[i].duration, 0, 1);
      const done = i === segs.length - 1 && t >= segs[i].duration - 1e-4;
      return { index: i, local, seg: segs[i], done };
    }
    t -= segs[i].duration;
  }
  return { index: 0, local: 0, seg: segs[0], done: false };
}

function currentQ(cur) {
  if (!cur.seg) return state.home;
  const t = ease(clamp(cur.local, 0, 1));
  return [lerpAngle(cur.seg.from[0], cur.seg.to[0], t), lerpAngle(cur.seg.from[1], cur.seg.to[1], t)];
}

function gripperOpen(cur) {
  if (!cur.seg || cur.seg.type !== "motion") return 1;
  const t = ease(cur.local);
  if (cur.seg.phase === "grasp") return 1 - t;
  if (cur.seg.phase === "release") return t;
  if (cur.seg.phase === "lift" || cur.seg.phase === "transfer") return 0;
  return 1;
}

function puckPosition(task, ee) {
  if (task.status !== "planned") return task.pick;
  const time = state.time;
  if (time < task.tGraspEnd) return task.pick;
  if (time < task.tReleaseEnd) return ee;
  if (time < task.tRetreatEnd) {
    const u = (time - task.tReleaseEnd) / Math.max(1e-6, task.tRetreatEnd - task.tReleaseEnd);
    return [lerp(task.place[0], task.slot[0], ease(u)), lerp(task.place[1], task.slot[1], ease(u))];
  }
  return task.slot;
}

function meanDrift() {
  if (!state.detections.length || !state.H || !state.H0) return 0;
  let e = 0;
  for (const d of state.detections) {
    const a = applyH(state.H, d.u, d.v);
    const b = applyH(state.H0, d.u, d.v);
    e += (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
  }
  return Math.sqrt(e / state.detections.length);
}

function formatMatrix(H) {
  if (!H) return "—";
  return H.map((row) => row.map((n) => n.toFixed(4).padStart(10)).join(" ")).join("\n");
}

function counts() {
  const c = { red: 0, green: 0, blue: 0, yellow: 0 };
  for (const d of state.detections) c[d.label] += 1;
  return c;
}

function renderStatic() {
  const c = counts();
  const max = Math.max(1, ...CLASSES.map((k) => c[k]));
  for (const label of CLASSES) {
    const meter = $(`meter-${label}`);
    meter.querySelector(".fill").style.width = `${(c[label] / max) * 100}%`;
    meter.querySelector(".num").textContent = String(c[label]);
    $(`mask${label[0].toUpperCase()}${label.slice(1)}N`).textContent = String(c[label]);
  }
  els.chipCount.textContent = `${state.detections.length} / ${state.objects.length}`;
  els.chipSeed.textContent = state.canonical ? "教学场景" : `种子 ${state.seed}`;
  els.chipDrift.textContent = `${meanDrift().toFixed(1)} mm`;
  els.matrixPre.textContent = formatMatrix(state.H);
  const samples = [[120, 90], [260, 180], [525, 325], [90, 370]];
  let err = 0;
  let n = 0;
  for (const p of samples) {
    for (const elbow of ["down", "up"]) {
      const q = inverse(p, elbow, state.l1, state.l2);
      if (!q) continue;
      const f = forward(q, state.l1, state.l2);
      err += (f[0] - p[0]) ** 2 + (f[1] - p[1]) ** 2;
      n += 1;
    }
  }
  const rmse = n ? Math.sqrt(err / n) : Infinity;
  const corners = state.imagePoints;
  let repro = 0;
  for (let i = 0; i < 4; i += 1) {
    const p = applyH(state.H, corners[i][0], corners[i][1]);
    repro += (p[0] - WORLD_CORNERS[i][0]) ** 2 + (p[1] - WORLD_CORNERS[i][1]) ** 2;
  }
  repro = Math.sqrt(repro / 4);
  els.ikNote.textContent = `角点重投影 ${repro.toFixed(3)} mm · 运动学回环 ${rmse.toFixed(3)} mm · 可达 ${Math.abs(state.l1 - state.l2).toFixed(0)}–${(state.l1 + state.l2).toFixed(0)} mm`;
  renderQueue();
}

function renderQueue() {
  els.queue.replaceChildren();
  for (const task of state.tasks) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    const swatch = document.createElement("i");
    swatch.style.background = BOX[task.label];
    const text = document.createElement("span");
    const title = document.createElement("strong");
    title.textContent = `${CLASS_NAME[task.label]} #${task.id}`;
    const small = document.createElement("small");
    small.textContent = `${task.pick[0].toFixed(0)}, ${task.pick[1].toFixed(0)} mm → ${CLASS_NAME[task.label].slice(0, 1)}箱 · ${task.area.toFixed(0)} px · ${task.score.toFixed(2)}`;
    text.append(title, small);
    const em = document.createElement("em");
    em.textContent = task.status === "planned" ? "待分拣" : "不可达";
    btn.append(swatch, text, em);
    btn.addEventListener("click", () => {
      if (task.status !== "planned") return;
      state.time = task.tApproachStart;
      state.paused = true;
      state.trail = [];
    });
    li.append(btn);
    els.queue.append(li);
    task.el = li;
    task.em = em;
  }
  if (!state.tasks.length) {
    const li = document.createElement("li");
    li.textContent = "没有超过面积阈值的目标。";
    els.queue.append(li);
  }
}

function activeTask(cur) {
  if (!cur.seg || cur.seg.type !== "motion") return null;
  return state.tasks[cur.seg.taskIndex] || null;
}

function paintQueue(cur) {
  const task = activeTask(cur);
  for (const item of state.tasks) {
    if (!item.el) continue;
    const on = task && task.index === item.index;
    const done = item.status === "planned" && state.time >= item.tRetreatEnd;
    item.el.classList.toggle("active", Boolean(on));
    item.el.classList.toggle("done", done);
    item.el.classList.toggle("bad", item.status !== "planned");
    item.em.textContent = item.status !== "planned" ? "不可达" : on ? PHASE_NAME[cur.seg.phase] : done ? "已放入" : "待分拣";
  }
}

function updateRail(cur) {
  const order = ["capture", "segment", "centroid", "homography", "assign", "ik", "run"];
  let on = "run";
  if (!state.booted) on = "capture";
  else if (!cur.seg || cur.done) on = "done";
  else if (cur.seg.type === "perceive") {
    const stops = [0.12, 0.32, 0.48, 0.64, 0.78, 0.9, 1];
    on = order[0];
    for (let i = 0; i < stops.length; i += 1) {
      if (cur.local >= stops[i]) on = order[Math.min(i + 1, order.length - 1)];
    }
    if (cur.local < 0.12) on = order[0];
  } else if (cur.seg.type === "return") on = "run";
  els.rail.querySelectorAll("li").forEach((li) => {
    const stage = li.dataset.stage;
    const idx = order.indexOf(stage);
    const onIdx = order.indexOf(on);
    li.classList.toggle("on", stage === on);
    li.classList.toggle("done", on === "done" || (onIdx > -1 && idx < onIdx));
  });
}

function updatePhases(cur) {
  const phase = cur.seg && cur.seg.type === "motion" ? cur.seg.phase : null;
  const phaseIndex = PHASES.indexOf(phase);
  document.querySelectorAll(".phase-node").forEach((node) => {
    const idx = PHASES.indexOf(node.dataset.phase);
    const returning = Boolean(cur.seg && cur.seg.type === "return");
    node.classList.toggle("on", idx === phaseIndex);
    node.classList.toggle("done", phaseIndex > idx || returning || Boolean(cur.done));
  });
}

function statusLine(cur) {
  const planned = state.tasks.filter((t) => t.status === "planned");
  if (!state.booted || state.busy) return "检测中";
  if (state.calibrating) return "标定中";
  if (!planned.length) return "无可达目标";
  if (cur.done) return "完成";
  if (state.paused) return "已暂停";
  if (cur.seg && cur.seg.type === "perceive") return "感知";
  if (cur.seg && cur.seg.type === "return") return "回基座";
  const task = activeTask(cur);
  if (!task) return "执行";
  const nth = planned.findIndex((t) => t.index === task.index) + 1;
  return `分拣 ${nth}/${planned.length}`;
}

function updateHud(cur, q, ee) {
  const task = activeTask(cur);
  let title = "感知桌面";
  let copy = "扫描颜色，计算质心，再映射到桌面毫米坐标。";
  if (cur.seg && cur.seg.type === "return") {
    title = cur.done ? "分拣结束" : "回到停靠姿态";
    copy = cur.done ? "可以改阈值、连杆，或拖动角点再看一次。" : "可达目标已经放下，末端返回停靠点。";
  } else if (task) {
    title = `${PHASE_NAME[cur.seg.phase]} · ${CLASS_NAME[task.label]} #${task.id}`;
    copy = PHASE_COPY[cur.seg.phase];
  } else if (cur.done) {
    title = "分拣结束";
    copy = "可以改阈值、连杆，或拖动角点再看一次。";
  }
  els.cellSub.textContent = title;
  els.phaseCopy.textContent = copy;
  els.chipStatus.textContent = statusLine(cur);
  const ratio = state.total ? clamp(state.time / state.total, 0, 1) : 0;
  els.progressFill.style.width = `${ratio * 100}%`;
  els.progressLabel.textContent = statusLine(cur);
  els.playBtn.textContent = cur.done ? "重播" : state.paused ? "继续" : "暂停";

  const hover = state.worldHover;
  const reach = hover ? inReach(hover) : null;
  els.cellMetrics.textContent = [
    `θ1 ${degText(q[0])}°`,
    `θ2 ${degText(q[1])}°`,
    `末端 ${ee[0].toFixed(1)}, ${ee[1].toFixed(1)} mm`,
    hover ? `光标 ${hover[0].toFixed(0)}, ${hover[1].toFixed(0)} mm ${reach ? "可达" : "超出"}` : "光标 —",
  ].join("    ");

  const target = cur.seg && cur.seg.target;
  const lines = [
    `L1 ${state.l1.toFixed(0)}  L2 ${state.l2.toFixed(0)}  肘${state.elbow === "down" ? "下" : "上"}  +Y ${state.approach.toFixed(0)}`,
    `θ1 ${degText(q[0])}°    θ2 ${degText(q[1])}°`,
    `末端 ${ee[0].toFixed(2)}, ${ee[1].toFixed(2)} mm`,
  ];
  if (target) {
    const c = cosTheta2(target, state.l1, state.l2);
    const dist = hypot(ee[0] - target[0], ee[1] - target[1]);
    lines.push(`关键帧 ${target[0].toFixed(1)}, ${target[1].toFixed(1)}  剩余 ${dist.toFixed(1)} mm`);
    lines.push(`cosθ2 = (x²+y²-L1²-L2²)/(2·L1·L2) = ${c.toFixed(3)}`);
    if (Math.abs(c) > 0.92) lines.push("接近工作空间边界");
  } else {
    lines.push("停靠或感知阶段，末端不跟踪物体。");
  }
  els.jointReadout.textContent = lines.join("\n");
  if (!state.calibrating) els.chipDrift.textContent = `${meanDrift().toFixed(1)} mm`;
}

function inReach(xy) {
  const r = hypot(xy[0], xy[1]);
  return r >= Math.abs(state.l1 - state.l2) - 0.5 && r <= state.l1 + state.l2 + 0.5;
}

function computeBounds(q, cur) {
  const ee = forward(q, state.l1, state.l2);
  const pts = [[0, 0], [600, 0], [600, 380], [0, 380], elbowPoint(q, state.l1), ee];
  if (cur && cur.seg && cur.seg.target) pts.push(cur.seg.target);
  for (const task of state.tasks) {
    const pos = state.calibrating && state.H ? applyH(state.H, task.u, task.v) : puckPosition(task, ee);
    pts.push(pos, task.place);
  }
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of pts) {
    if (!p || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) continue;
    minX = Math.min(minX, p[0]);
    minY = Math.min(minY, p[1]);
    maxX = Math.max(maxX, p[0]);
    maxY = Math.max(maxY, p[1]);
  }
  return { minX: minX - 46, minY: minY - 42, maxX: maxX + 46, maxY: maxY + 46 };
}

function easedBounds(target) {
  const prev = state.viewBounds;
  if (!prev) {
    state.viewBounds = { ...target };
    return state.viewBounds;
  }
  const k = 0.14;
  prev.minX = lerp(prev.minX, target.minX, k);
  prev.minY = lerp(prev.minY, target.minY, k);
  prev.maxX = lerp(prev.maxX, target.maxX, k);
  prev.maxY = lerp(prev.maxY, target.maxY, k);
  return prev;
}

function cameraOf(bounds, w, h) {
  const pad = 28;
  const s = Math.min((w - pad * 2) / (bounds.maxX - bounds.minX), (h - pad * 2) / (bounds.maxY - bounds.minY));
  const ox = pad + ((w - pad * 2) - (bounds.maxX - bounds.minX) * s) / 2;
  const oy = pad + ((h - pad * 2) - (bounds.maxY - bounds.minY) * s) / 2;
  return {
    s,
    to(x, y) { return [ox + (x - bounds.minX) * s, oy + (y - bounds.minY) * s]; },
    from(px, py) { return [(px - ox) / s + bounds.minX, (py - oy) / s + bounds.minY]; },
  };
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x, y, w, h, r);
  else ctx.rect(x, y, w, h);
}

function drawWorld(q, openAmount, cur) {
  const canvas = els.world;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 2 || rect.height < 2) return null;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const bw = Math.max(1, Math.round(rect.width * dpr));
  const bh = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const w = rect.width;
  const h = rect.height;
  const bounds = easedBounds(computeBounds(q, cur));
  const cam = cameraOf(bounds, w, h);
  state.cam = cam;

  ctx.clearRect(0, 0, w, h);
  const floor = ctx.createLinearGradient(0, 0, 0, h);
  floor.addColorStop(0, "#d5cdc0");
  floor.addColorStop(1, "#c3b8a6");
  ctx.fillStyle = floor;
  ctx.fillRect(0, 0, w, h);

  const base = cam.to(0, 0);
  ctx.save();
  ctx.translate(base[0], base[1]);
  ctx.strokeStyle = "rgba(150, 96, 32, 0.28)";
  ctx.lineWidth = 1.25;
  ctx.setLineDash([5, 7]);
  ctx.beginPath();
  ctx.arc(0, 0, (state.l1 + state.l2) * cam.s, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(0, 0, Math.abs(state.l1 - state.l2) * cam.s, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  const tl = cam.to(0, 0);
  const br = cam.to(600, 380);
  const tw = br[0] - tl[0];
  const th = br[1] - tl[1];
  ctx.fillStyle = "rgba(80, 55, 30, 0.16)";
  roundRect(ctx, tl[0] + 7, tl[1] + 9, tw, th, 10);
  ctx.fill();
  ctx.fillStyle = "#f4ecdf";
  roundRect(ctx, tl[0], tl[1], tw, th, 8);
  ctx.fill();
  ctx.save();
  roundRect(ctx, tl[0], tl[1], tw, th, 8);
  ctx.clip();
  ctx.strokeStyle = "rgba(120, 90, 50, 0.13)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 0; x <= 600; x += 20) {
    const p = cam.to(x, 0);
    const qy = cam.to(x, 380);
    ctx.moveTo(p[0], p[1]);
    ctx.lineTo(qy[0], qy[1]);
  }
  for (let y = 0; y <= 380; y += 20) {
    const p = cam.to(0, y);
    const qx = cam.to(600, y);
    ctx.moveTo(p[0], p[1]);
    ctx.lineTo(qx[0], qx[1]);
  }
  ctx.stroke();
  ctx.strokeStyle = "rgba(90, 64, 32, 0.28)";
  ctx.beginPath();
  for (let x = 0; x <= 600; x += 100) {
    const p = cam.to(x, 0);
    const qy = cam.to(x, 380);
    ctx.moveTo(p[0], p[1]);
    ctx.lineTo(qy[0], qy[1]);
  }
  for (let y = 0; y <= 380; y += 100) {
    const p = cam.to(0, y);
    const qx = cam.to(600, y);
    ctx.moveTo(p[0], p[1]);
    ctx.lineTo(qx[0], qx[1]);
  }
  ctx.stroke();
  ctx.fillStyle = "rgba(80, 58, 32, 0.72)";
  ctx.font = "11px Cascadia Mono, Consolas, monospace";
  for (let x = 100; x <= 600; x += 100) {
    const p = cam.to(x, 0);
    ctx.fillText(String(x), p[0] + 3, p[1] + 13);
  }
  for (let y = 100; y <= 380; y += 100) {
    const p = cam.to(0, y);
    ctx.fillText(String(y), p[0] + 4, p[1] - 3);
  }
  ctx.restore();
  ctx.strokeStyle = "rgba(90, 64, 32, 0.45)";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(tl[0] + 0.5, tl[1] + 0.5, tw - 1, th - 1);

  for (const label of CLASSES) {
    drawBin(ctx, cam, label);
  }

  const task = activeTask(cur);
  if (task && cur.seg) {
    const guide = cur.seg.phase === "transfer" || cur.seg.phase === "release" || cur.seg.phase === "retreat"
      ? task.place
      : task.pick;
    const from = cam.to(guide[0], guide[1]);
    const to = cam.to(guide[0], guide[1] + state.approach);
    ctx.save();
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = "rgba(90, 60, 30, 0.55)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(from[0], from[1]);
    ctx.lineTo(to[0], to[1]);
    ctx.stroke();
    ctx.restore();
  }

  if (els.togTrail.checked && state.trail.length > 1) {
    ctx.lineWidth = 1.6;
    ctx.lineCap = "round";
    for (let i = 1; i < state.trail.length; i += 1) {
      const a = cam.to(state.trail[i - 1].x, state.trail[i - 1].y);
      const b = cam.to(state.trail[i].x, state.trail[i].y);
      ctx.globalAlpha = 0.15 + 0.55 * (i / state.trail.length);
      ctx.strokeStyle = state.trail[i].color;
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  const ee = forward(q, state.l1, state.l2);
  for (const item of state.tasks) {
    const carried = item.status === "planned" && state.time >= item.tGraspEnd && state.time < item.tReleaseEnd;
    if (carried) continue;
    const pos = state.calibrating ? applyH(state.H, item.u, item.v) : puckPosition(item, ee);
    drawPuck(ctx, cam, pos, item.radius, item.label, item.status !== "planned");
    if (item.status === "planned" && state.time < item.tGraspEnd) {
      const p = cam.to(pos[0], pos[1]);
      ctx.fillStyle = "#3a3128";
      ctx.font = "12px Bahnschrift, Segoe UI, sans-serif";
      ctx.fillText(`#${item.id}`, p[0] + item.radius * cam.s + 4, p[1] - 2);
    }
  }

  drawBase(ctx, base, cam.s);
  const elbow = cam.to(...elbowPoint(q, state.l1));
  const tip = cam.to(ee[0], ee[1]);
  ctx.strokeStyle = "rgba(70, 48, 28, 0.16)";
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = Math.max(8, 20 * cam.s);
  ctx.beginPath();
  ctx.moveTo(base[0] + 3, base[1] + 5);
  ctx.lineTo(elbow[0] + 3, elbow[1] + 5);
  ctx.lineTo(tip[0] + 3, tip[1] + 5);
  ctx.stroke();
  strokeLink(ctx, base, elbow, Math.max(8, 18 * cam.s), "#3c4440", "#c5cec9");
  strokeLink(ctx, elbow, tip, Math.max(6, 13 * cam.s), "#4a524e", "#d5ded9");
  drawJoint(ctx, elbow, Math.max(7, 9 * cam.s), true);
  drawJoint(ctx, tip, Math.max(4, 5 * cam.s), false);
  if (task) {
    const mark = cam.to(cur.seg.target[0], cur.seg.target[1]);
    drawReticle(ctx, mark, BOX[task.label]);
    const carried = task.status === "planned" && state.time >= task.tGraspEnd && state.time < task.tReleaseEnd;
    if (carried) {
      drawPuck(ctx, cam, ee, task.radius, task.label, false);
      const held = cam.to(ee[0], ee[1]);
      ctx.strokeStyle = "#2c3330";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(held[0], held[1], Math.max(9, task.radius * cam.s) + 4, 0, Math.PI * 2);
      ctx.stroke();
    }
  }
  drawGripper(ctx, cam, q, openAmount);

  ctx.fillStyle = "rgba(70, 52, 32, 0.82)";
  ctx.font = "600 12px Bahnschrift, Segoe UI, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("基座", base[0], base[1] - Math.max(20, 28 * cam.s));
  ctx.textAlign = "left";
  return cam;
}

function strokeLink(ctx, a, b, width, dark, light) {
  ctx.lineCap = "round";
  const grad = ctx.createLinearGradient(a[0], a[1] - width, a[0], a[1] + width);
  grad.addColorStop(0, light);
  grad.addColorStop(0.38, "#d0d6d1");
  grad.addColorStop(1, dark);
  ctx.strokeStyle = grad;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(a[0], a[1]);
  ctx.lineTo(b[0], b[1]);
  ctx.stroke();
  ctx.strokeStyle = "rgba(40, 44, 42, 0.25)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(a[0], a[1]);
  ctx.lineTo(b[0], b[1]);
  ctx.stroke();
}

function drawJoint(ctx, p, r, amber) {
  ctx.fillStyle = "#2c3330";
  ctx.beginPath();
  ctx.arc(p[0], p[1], r, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = amber ? "#e2a04a" : "#d9d3c7";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.arc(p[0], p[1], r * 0.55, 0, Math.PI * 2);
  ctx.stroke();
}

function drawBase(ctx, p, s) {
  ctx.save();
  ctx.translate(p[0], p[1]);
  ctx.fillStyle = "#4e473d";
  roundRect(ctx, -30 * s, -24 * s, 60 * s, 48 * s, 5 * s);
  ctx.fill();
  ctx.fillStyle = "#2c3330";
  ctx.beginPath();
  ctx.arc(0, 0, 13 * s, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#e2a04a";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.arc(0, 0, 8 * s, 0, Math.PI * 2);
  ctx.stroke();
  ctx.fillStyle = "#efe8dc";
  for (let i = 0; i < 4; i += 1) {
    const a = Math.PI / 4 + (i * Math.PI) / 2;
    ctx.beginPath();
    ctx.arc(Math.cos(a) * 22 * s, Math.sin(a) * 16 * s, 1.7, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function drawPuck(ctx, cam, pos, radius, label, bad) {
  const p = cam.to(pos[0], pos[1]);
  const r = Math.max(7, radius * cam.s);
  ctx.fillStyle = "rgba(70, 48, 28, 0.16)";
  ctx.beginPath();
  ctx.ellipse(p[0] + 2, p[1] + 3, r * 0.95, r * 0.72, 0, 0, Math.PI * 2);
  ctx.fill();
  const g = ctx.createRadialGradient(p[0] - r * 0.35, p[1] - r * 0.4, r * 0.15, p[0], p[1], r);
  g.addColorStop(0, PUCK[label][0]);
  g.addColorStop(1, PUCK[label][1]);
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(p[0], p[1], r, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "rgba(255,255,255,0.62)";
  ctx.beginPath();
  ctx.arc(p[0] - r * 0.28, p[1] - r * 0.32, r * 0.2, 0, Math.PI * 2);
  ctx.fill();
  if (bad) {
    ctx.strokeStyle = "#d4654f";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.arc(p[0], p[1], r + 4, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function drawBin(ctx, cam, label) {
  const [x, y] = BINS[label];
  const p = cam.to(x, y);
  const s = cam.s;
  ctx.save();
  ctx.strokeStyle = BOX[label];
  ctx.fillStyle = BOX[label];
  ctx.globalAlpha = 0.16;
  ctx.lineWidth = 1.6;
  const w = 18 * s;
  const h = 12 * s;
  ctx.fillRect(p[0] - w, p[1] - h, w * 2, h * 2);
  ctx.globalAlpha = 1;
  ctx.strokeRect(p[0] - w, p[1] - h, w * 2, h * 2);
  ctx.beginPath();
  ctx.moveTo(p[0] - 4, p[1]);
  ctx.lineTo(p[0] + 4, p[1]);
  ctx.moveTo(p[0], p[1] - 4);
  ctx.lineTo(p[0], p[1] + 4);
  ctx.stroke();
  const total = state.tasks.filter((t) => t.label === label && t.status === "planned").length;
  const done = state.tasks.filter((t) => t.label === label && t.status === "planned" && state.time >= (t.tReleaseEnd || Infinity)).length;
  ctx.fillStyle = "#3a3128";
  ctx.font = "12px Bahnschrift, Segoe UI, Microsoft YaHei, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(`${CLASS_NAME[label].slice(0, 1)} ${done}/${total}`, p[0], p[1] + h + 14);
  ctx.restore();
}

function drawReticle(ctx, p, color) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.arc(p[0], p[1], 15, 0, Math.PI * 2);
  ctx.moveTo(p[0] - 22, p[1]);
  ctx.lineTo(p[0] - 8, p[1]);
  ctx.moveTo(p[0] + 8, p[1]);
  ctx.lineTo(p[0] + 22, p[1]);
  ctx.moveTo(p[0], p[1] - 22);
  ctx.lineTo(p[0], p[1] - 8);
  ctx.moveTo(p[0], p[1] + 8);
  ctx.lineTo(p[0], p[1] + 22);
  ctx.stroke();
  ctx.restore();
}

function drawGripper(ctx, cam, q, openAmount) {
  const ee = forward(q, state.l1, state.l2);
  const ang = q[0] + q[1];
  const dir = [Math.cos(ang), Math.sin(ang)];
  const nrm = [-dir[1], dir[0]];
  const spread = 4 + openAmount * 12;
  const len = 22;
  ctx.lineCap = "round";
  ctx.lineWidth = Math.max(2, 3.2 * cam.s);
  ctx.strokeStyle = openAmount < 0.35 ? "#2c3330" : "#6a6258";
  for (const sign of [-1, 1]) {
    const bx = ee[0] + nrm[0] * sign * spread * 0.25;
    const by = ee[1] + nrm[1] * sign * spread * 0.25;
    const tx = bx + dir[0] * len + nrm[0] * sign * spread;
    const ty = by + dir[1] * len + nrm[1] * sign * spread;
    const a = cam.to(bx, by);
    const b = cam.to(tx, ty);
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
  }
}

function resizeOverlay() {
  const canvas = els.cameraOverlay;
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const bw = Math.max(1, Math.round(rect.width * dpr));
  const bh = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  state.view = { w: rect.width, h: rect.height, dpr };
}

function camPoint(u, v) {
  const view = state.view || { w: 1, h: 1 };
  return [(u / 960) * view.w, (v / 640) * view.h];
}

function imagePoint(event) {
  const rect = els.cameraOverlay.getBoundingClientRect();
  const u = ((event.clientX - rect.left) / rect.width) * 960;
  const v = ((event.clientY - rect.top) / rect.height) * 640;
  return [u, v];
}

function drawOverlay(cur) {
  resizeOverlay();
  const view = state.view;
  if (!view || view.w < 2) return;
  const ctx = els.cameraOverlay.getContext("2d");
  ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
  ctx.clearRect(0, 0, view.w, view.h);
  if (state.maskKey && state.masks[state.maskKey]) {
    ctx.save();
    ctx.globalAlpha = 0.55;
    const p = camPoint(ROI.x, ROI.y);
    const q = camPoint(ROI.x + ROI.w, ROI.y + ROI.h);
    ctx.drawImage(state.masks[state.maskKey], p[0], p[1], q[0] - p[0], q[1] - p[1]);
    ctx.restore();
  }
  if (els.togBins.checked && state.Hinv) {
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.2;
    for (const label of CLASSES) {
      const [x, y] = BINS[label];
      const corners = [[x - 28, y - 16], [x + 28, y - 16], [x + 28, y + 16], [x - 28, y + 16]];
      ctx.beginPath();
      corners.forEach((corner, i) => {
        const px = applyH(state.Hinv, corner[0], corner[1]);
        const s = camPoint(px[0], px[1]);
        if (i === 0) ctx.moveTo(s[0], s[1]);
        else ctx.lineTo(s[0], s[1]);
      });
      ctx.closePath();
      ctx.strokeStyle = BOX[label];
      ctx.stroke();
    }
    ctx.restore();
  }
  const showBoxes = !cur.seg || cur.seg.type !== "perceive" || cur.local > 0.4;
  const alpha = !cur.seg || cur.seg.type !== "perceive" ? 1 : clamp((cur.local - 0.4) / 0.25, 0, 1);
  if (showBoxes) {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.font = "600 13px Bahnschrift, Segoe UI, Microsoft YaHei, sans-serif";
    ctx.lineWidth = 1.5;
    for (const d of state.detections) {
      const [x, y, bw, bh] = d.bbox;
      const a = camPoint(x, y);
      const b = camPoint(x + bw, y + bh);
      if (els.togBox.checked) {
        ctx.strokeStyle = BOX[d.label];
        ctx.strokeRect(a[0], a[1], b[0] - a[0], b[1] - a[1]);
        const text = `${CLASS_NAME[d.label]} #${d.id}`;
        ctx.lineWidth = 3;
        ctx.strokeStyle = "rgba(255,255,255,0.85)";
        ctx.strokeText(text, a[0], Math.max(14, a[1] - 4));
        ctx.lineWidth = 1.5;
        ctx.fillStyle = BOX[d.label];
        ctx.fillText(text, a[0], Math.max(14, a[1] - 4));
      }
      if (els.togCenter.checked) {
        const c = camPoint(d.u, d.v);
        ctx.fillStyle = "#161616";
        ctx.beginPath();
        ctx.arc(c[0], c[1], 2.4, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }
  if (cur.seg && cur.seg.type === "perceive" && cur.local < 0.82) {
    const y = 65 + cur.local / 0.82 * 510;
    const a = camPoint(75, y);
    const b = camPoint(885, y);
    const top = camPoint(75, 65);
    ctx.fillStyle = "rgba(226, 160, 74, 0.12)";
    ctx.fillRect(top[0], top[1], b[0] - a[0], a[1] - top[1]);
    ctx.strokeStyle = "rgba(226, 160, 74, 0.95)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], a[1]);
    ctx.stroke();
  }
  state.imagePoints.forEach((corner, i) => {
    const p = camPoint(corner[0], corner[1]);
    ctx.fillStyle = i === state.drag ? "#e2a04a" : "#fffaf2";
    ctx.strokeStyle = "#2a241c";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.rect(p[0] - 5, p[1] - 5, 10, 10);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#2a241c";
    ctx.font = "11px Bahnschrift, Segoe UI, sans-serif";
    ctx.fillText(String(i + 1), p[0] + 8, p[1] - 6);
  });
}

function describePixel(u, v) {
  if (!state.frame) return "把光标移到图像上，查看 HSV 与类别。";
  const x = clamp(Math.round(u), 0, 959);
  const y = clamp(Math.round(v), 0, 639);
  const o = (y * 960 + x) * 4;
  const data = state.frame.data;
  const hsv = rgbToHsv(data[o], data[o + 1], data[o + 2]);
  let label = "背景";
  for (const name of CLASSES) {
    for (const [lo, hi] of rangesFor(name)) {
      if (hsv[0] >= lo[0] && hsv[0] <= hi[0] && hsv[1] >= lo[1] && hsv[1] <= hi[1] && hsv[2] >= lo[2] && hsv[2] <= hi[2]) {
        label = CLASS_NAME[name];
      }
    }
  }
  const world = state.H ? applyH(state.H, x, y) : null;
  const mm = world ? `  桌面 ${world[0].toFixed(0)}, ${world[1].toFixed(0)} mm` : "";
  return `u ${x}  v ${y}    H ${hsv[0].toFixed(0)}  S ${hsv[1].toFixed(0)}  V ${hsv[2].toFixed(0)}    ${label}${mm}`;
}

function recordTrail(cur, ee) {
  if (state.time + 0.02 < (state.lastTrailTime || 0)) state.trail = [];
  state.lastTrailTime = state.time;
  if (!cur.seg || cur.seg.type === "perceive") return;
  const color = cur.seg.type === "motion" ? BOX[state.tasks[cur.seg.taskIndex].label] : "#6d6458";
  const last = state.trail[state.trail.length - 1];
  if (last && hypot(last.x - ee[0], last.y - ee[1]) < 1.2) return;
  state.trail.push({ x: ee[0], y: ee[1], color });
  if (state.trail.length > 700) state.trail.shift();
}

function drawFrame() {
  const cur = state.segments.length ? segmentAt(state.time) : { index: 0, local: 0, seg: null, done: false };
  const q = currentQ(cur);
  const ee = forward(q, state.l1, state.l2);
  if (state.booted) recordTrail(cur, ee);
  drawOverlay(cur);
  drawWorld(q, gripperOpen(cur), cur);
  if (state.booted) {
    paintQueue(cur);
    updateRail(cur);
    updatePhases(cur);
    updateHud(cur, q, ee);
  }
}

function readParams() {
  state.l1 = Number(els.link1.value);
  state.l2 = Number(els.link2.value);
  state.approach = Number(els.approach.value);
  state.minArea = Number(els.minArea.value);
  state.sDelta = Number(els.sDelta.value);
  state.vDelta = Number(els.vDelta.value);
  state.speed = Number(els.speed.value);
}

function setH(src) {
  const H = homography(src, WORLD_CORNERS);
  const Hinv = H && invert3(H);
  if (!H || !Hinv || !acceptableH(H)) return false;
  state.imagePoints = src.map((p) => p.slice());
  state.H = H;
  state.Hinv = Hinv;
  return true;
}

function rebuild(redetect) {
  state.busy = true;
  els.chipStatus.textContent = "检测中";
  try {
    readParams();
    if (!state.H0) {
      state.H0 = homography(DEFAULT_CORNERS, WORLD_CORNERS);
    }
    if (!setH(state.imagePoints)) setH(DEFAULT_CORNERS);
    if (redetect) {
      drawScene();
      runDetect();
    }
    buildTasks();
    buildTimeline();
    state.time = 0;
    state.trail = [];
    state.lastTrailTime = 0;
    state.viewBounds = null;
    state.calibrating = false;
    renderStatic();
    state.booted = true;
  } catch (err) {
    els.chipStatus.textContent = "仿真出错";
    console.error(err);
  } finally {
    state.busy = false;
  }
}

let rebuildTimer = 0;
function scheduleRebuild(redetect) {
  clearTimeout(rebuildTimer);
  rebuildTimer = setTimeout(() => {
    const paused = state.paused;
    rebuild(redetect);
    state.paused = paused;
  }, redetect ? 90 : 40);
}

function togglePlay() {
  const cur = segmentAt(state.time);
  if (cur.done) {
    state.time = 0;
    state.trail = [];
    state.paused = false;
    return;
  }
  state.paused = !state.paused;
}

function step() {
  const cur = segmentAt(state.time);
  if (cur.done) return;
  let t = 0;
  for (let i = 0; i <= cur.index; i += 1) t += state.segments[i].duration;
  if (state.time >= t - 1e-3 && cur.index < state.segments.length - 1) {
    t += state.segments[cur.index + 1].duration;
  }
  state.time = Math.min(t, state.total);
  state.paused = true;
}

function bindRange(input, label, format, redetect) {
  const sync = () => { label.textContent = format(input.value); };
  input.addEventListener("input", () => {
    sync();
    if (input === els.speed) {
      state.speed = Number(input.value);
      return;
    }
    scheduleRebuild(redetect);
  });
  sync();
}

function nearestCorner(u, v) {
  let best = -1;
  let dist = 18;
  state.imagePoints.forEach((p, i) => {
    const d = hypot(p[0] - u, p[1] - v);
    if (d < dist) { dist = d; best = i; }
  });
  return best;
}

function bind() {
  [
    "chipSeed", "chipCount", "chipDrift", "chipStatus", "rail", "cameraBase", "cameraOverlay",
    "pixelReadout", "maskRed", "maskGreen", "maskBlue", "maskYellow", "togBox", "togCenter",
    "togBins", "togTrail", "world", "cellSub", "phaseCopy", "cellMetrics", "queue", "jointReadout",
    "matrixPre", "ikNote", "minArea", "minAreaVal", "sDelta", "sDeltaVal", "vDelta", "vDeltaVal",
    "link1", "link1Val", "link2", "link2Val", "approach", "approachVal", "elbowDown", "elbowUp",
    "seedInput", "applySeed", "randomSeed", "teachSeed", "resetCorners", "playBtn", "stepBtn",
    "resetBtn", "speed", "speedVal", "progressFill", "progressLabel",
  ].forEach((id) => { els[id] = $(id); });

  bindRange(els.minArea, els.minAreaVal, (v) => String(v), true);
  bindRange(els.sDelta, els.sDeltaVal, (v) => String(v), true);
  bindRange(els.vDelta, els.vDeltaVal, (v) => String(v), true);
  bindRange(els.link1, els.link1Val, (v) => String(v), false);
  bindRange(els.link2, els.link2Val, (v) => String(v), false);
  bindRange(els.approach, els.approachVal, (v) => String(v), false);
  bindRange(els.speed, els.speedVal, (v) => `${Number(v).toFixed(2)}×`, false);

  els.elbowDown.addEventListener("click", () => setElbow("down"));
  els.elbowUp.addEventListener("click", () => setElbow("up"));
  els.playBtn.addEventListener("click", togglePlay);
  els.stepBtn.addEventListener("click", step);
  els.resetBtn.addEventListener("click", () => {
    state.time = 0;
    state.trail = [];
    state.paused = false;
  });
  els.applySeed.addEventListener("click", () => applySeed(false));
  els.randomSeed.addEventListener("click", () => {
    els.seedInput.value = String((Math.random() * 9000 + 1) | 0);
    applySeed(false);
  });
  els.teachSeed.addEventListener("click", () => applySeed(true));
  els.seedInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") applySeed(false);
  });
  els.resetCorners.addEventListener("click", () => {
    state.imagePoints = DEFAULT_CORNERS.map((p) => p.slice());
    scheduleRebuild(false);
  });
  document.querySelectorAll(".mask").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.mask;
      state.maskKey = state.maskKey === key ? null : key;
      document.querySelectorAll(".mask").forEach((node) => node.classList.toggle("on", node.dataset.mask === state.maskKey));
    });
  });
  [els.togBox, els.togCenter, els.togBins, els.togTrail].forEach((input) => {
    input.addEventListener("change", () => drawFrame());
  });

  els.cameraOverlay.addEventListener("pointerdown", (event) => {
    const [u, v] = imagePoint(event);
    const hit = nearestCorner(u, v);
    if (hit < 0) return;
    state.drag = hit;
    state.calibrating = true;
    state.paused = true;
    els.cameraOverlay.setPointerCapture(event.pointerId);
  });
  els.cameraOverlay.addEventListener("pointermove", (event) => {
    const [u, v] = imagePoint(event);
    state.hoverPx = [u, v];
    els.pixelReadout.textContent = describePixel(u, v);
    if (state.drag < 0) {
      els.cameraOverlay.style.cursor = nearestCorner(u, v) >= 0 ? "grab" : "crosshair";
      return;
    }
    const next = state.imagePoints.map((p) => p.slice());
    next[state.drag] = [clamp(u, 8, 952), clamp(v, 8, 632)];
    if (!convexQuad(next)) return;
    const H = homography(next, WORLD_CORNERS);
    const Hinv = H && invert3(H);
    if (!H || !Hinv || !acceptableH(H)) return;
    state.imagePoints = next;
    state.H = H;
    state.Hinv = Hinv;
    els.matrixPre.textContent = formatMatrix(H);
    els.chipDrift.textContent = `${meanDrift().toFixed(1)} mm`;
  });
  const endDrag = () => {
    if (state.drag < 0) return;
    state.drag = -1;
    scheduleRebuild(false);
  };
  els.cameraOverlay.addEventListener("pointerup", endDrag);
  els.cameraOverlay.addEventListener("pointercancel", endDrag);
  els.cameraOverlay.addEventListener("pointerleave", () => {
    if (state.drag >= 0) return;
    state.hoverPx = null;
    els.pixelReadout.textContent = "把光标移到图像上，查看 HSV 与类别。";
  });

  els.world.addEventListener("pointermove", (event) => {
    if (!state.cam) return;
    const rect = els.world.getBoundingClientRect();
    state.worldHover = state.cam.from(event.clientX - rect.left, event.clientY - rect.top);
  });
  els.world.addEventListener("pointerleave", () => { state.worldHover = null; });

  window.addEventListener("keydown", (event) => {
    if (event.target.matches("input, textarea")) return;
    if (event.code === "Space") { event.preventDefault(); togglePlay(); }
    if (event.code === "ArrowRight") { event.preventDefault(); step(); }
    if (event.key === "r" || event.key === "R") {
      state.time = 0;
      state.trail = [];
      state.paused = false;
    }
  });

  const ro = new ResizeObserver(() => drawFrame());
  ro.observe(els.world);
  ro.observe(els.cameraOverlay.parentElement);
}

function setElbow(elbow) {
  state.elbow = elbow;
  els.elbowDown.classList.toggle("on", elbow === "down");
  els.elbowUp.classList.toggle("on", elbow === "up");
  scheduleRebuild(false);
}

function applySeed(canonical) {
  const seed = clamp(Number(els.seedInput.value) || 1, 0, 999999);
  els.seedInput.value = String(canonical ? 13 : seed);
  state.seed = canonical ? 13 : seed;
  state.canonical = canonical;
  state.objects = canonical ? CANON.map((o) => ({ ...o })) : makeObjects(state.seed);
  if (canonical) state.imagePoints = DEFAULT_CORNERS.map((p) => p.slice());
  scheduleRebuild(true);
}

function loop(now) {
  if (!state.prev) state.prev = now;
  const dt = Math.min(0.05, (now - state.prev) / 1000);
  state.prev = now;
  if (state.booted && !state.paused && !state.calibrating && !state.busy) {
    state.time = Math.min(state.total, state.time + dt * state.speed);
  }
  drawFrame();
  requestAnimationFrame(loop);
}

bind();
drawScene();
requestAnimationFrame(loop);
setTimeout(() => rebuild(true), 40);

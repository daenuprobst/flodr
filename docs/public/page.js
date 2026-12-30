'use strict';
{
  const $ = (s, r = document) => r.querySelector(s),
    $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const make = (tag, o = {}) => Object.assign(document.createElement(tag), o);
  const esc = s =>
    Array.from(String(s), c => ('&<>"\''.includes(c) ? `&#${c.codePointAt(0)};` : c)).join('');
  const files = {},
    get = u =>
      (files[u] ||= fetch('data/' + u).then(r => {
        if (!r.ok) throw new Error(`${u}: ${r.status}`);
        return r.json();
      }));
  const raw = b => Uint8Array.from(atob(b), c => c.charCodeAt(0)),
    u16 = b => new Uint16Array(raw(b).buffer);
  const num = n => n.toLocaleString('en'),
    clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v)),
    mean = v => v.reduce((a, b) => a + b, 0) / v.length;

  const hex = h => h.match(/\w\w/g).map(v => parseInt(v, 16)),
    rgb = c => `rgb(${c.join(',')})`,
    pack = ([r, g, b]) => (0xff000000 | (b << 16) | (g << 8) | r) >>> 0;
  const mix = (stops, t) => {
    const x = clamp(t, 0, 0.99999) * (stops.length - 1),
      i = x | 0;
    return stops[i].map((v, k) => Math.round(v + (stops[i + 1][k] - v) * (x - i)));
  };
  const style = getComputedStyle(document.documentElement),
    P = Object.fromEntries(
      ['ground', 'plate', 'ink', 'quiet', 'edge', 'line', 'map', 'res', 'second', 'rest'].map(n => [
        n,
        hex(style.getPropertyValue('--' + n).trim()),
      ]),
    ),
    TONES = [1, 2, 3, 4, 5, 6].map(i => hex(style.getPropertyValue('--t' + i).trim())),
    FACE = getComputedStyle(document.body).fontFamily;
  const RAMP = ['#111ccb', '#2e48ea', '#656fee', '#ab82ee', '#f189ee', '#f4bee1', '#fceefd'].map(
      hex,
    ),
    ramp = Array.from({ length: 256 }, (_, i) => mix(RAMP, i / 255)),
    near = t => ramp[Math.round(255 - 215 * clamp(t))],
    rampCss = `linear-gradient(90deg,${[0, 0.2, 0.4, 0.6, 0.8, 1].map(t => rgb(near(t))).join(',')})`;
  const ready = Promise.all([400, 700].map(w => document.fonts?.load(`${w} 13px ${FACE}`)));

  const lazy = (id, f) => {
    const el = document.getElementById(id);
    const eye = new IntersectionObserver(
      async list => {
        if (!list.some(e => e.isIntersecting)) return;
        eye.disconnect();
        try {
          await ready.catch(() => {});
          await f(el);
        } catch (e) {
          console.error(e);
          el.append(
            make('p', { className: 'note', textContent: 'The data of this figure did not load.' }),
          );
        }
      },
      { rootMargin: '800px' },
    );
    eye.observe(el);
  };
  const onSize = (el, f) => new ResizeObserver(f).observe(el);

  const size = cv => {
    const r = cv.getBoundingClientRect(),
      k = Math.min(2, devicePixelRatio || 1),
      w = Math.max(1, Math.round(r.width * k)),
      h = Math.max(1, Math.round(r.height * k));
    if (cv.width - w || cv.height - h) Object.assign(cv, { width: w, height: h });
    return [w, h, k];
  };
  const discs = {},
    disc = r =>
      (discs[r] ||= Array.from({ length: 16 }, (_, q) => {
        const o = [],
          R = Math.ceil(r) + 1,
          cx = (q & 3) / 4,
          cy = (q >> 2) / 4;
        for (let y = -R; y <= R; y++)
          for (let x = -R; x <= R; x++) {
            let n = 0;
            for (let i = 0; i < 16; i++)
              n +=
                (x - cx + (i & 3) / 4 - 0.375) ** 2 + (y - cy + (i >> 2) / 4 - 0.375) ** 2 <= r * r;
            if (n) o.push(x, y, n / 16);
          }
        return o;
      }));
  const byDepth = z => {
    let lo = 1e9,
      hi = -1e9;
    for (const v of z) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    const f = 1023 / (hi - lo || 1),
      c = new Uint32Array(1025),
      o = new Uint32Array(z.length);
    for (const v of z) c[(((v - lo) * f) | 0) + 1]++;
    for (let i = 1; i < 1025; i++) c[i] += c[i - 1];
    for (let i = 0; i < z.length; i++) o[c[((z[i] - lo) * f) | 0]++] = i;
    return o;
  };
  const points = (cv, x, y, colour, r, order) => {
    const W = cv.width,
      H = cv.height,
      ctx = cv.getContext('2d'),
      D = disc(Math.round(r * 10) / 10);
    let b = cv._b;
    if (!b || b.im.width !== W || b.im.height !== H) {
      const im = ctx.createImageData(W, H);
      b = cv._b = { im, px: new Uint32Array(im.data.buffer) };
    }
    const px = b.px;
    px.fill(0);
    for (let j = 0; j < x.length; j++) {
      const i = order ? order[j] : j,
        X = Math.floor(x[i]),
        Y = Math.floor(y[i]),
        d = D[(((y[i] - Y) * 4) | 0) * 4 + (((x[i] - X) * 4) | 0)],
        q = colour[i];
      for (let k = 0; k < d.length; k += 3) {
        const a = X + d[k],
          e = Y + d[k + 1],
          s = d[k + 2];
        if (a < 0 || e < 0 || a >= W || e >= H) continue;
        const p = e * W + a,
          u = px[p];
        if (s === 1) {
          px[p] = q;
          continue;
        }
        if (!u) {
          px[p] = ((q & 0xffffff) | (Math.round(s * 255) << 24)) >>> 0;
          continue;
        }
        const t = ((u >>> 24) / 255) * (1 - s),
          A = s + t,
          m = h => Math.round((((q >> h) & 255) * s + ((u >> h) & 255) * t) / A) << h;
        px[p] = ((Math.round(A * 255) << 24) | m(16) | m(8) | m(0)) >>> 0;
      }
    }
    ctx.putImageData(b.im, 0, 0);
    return ctx;
  };

  const PAD = 12,
    frame = (cv, wide = 1, tall = 1) => {
      const [W, H, k] = size(cv),
        S = Math.min((W - 2 * PAD * k) / wide, (H - 2 * PAD * k) / tall),
        x0 = (W - S * wide) / 2,
        y0 = (H + S * tall) / 2;
      return { W, H, k, S, px: u => x0 + (u / 4095) * S, py: v => y0 - (v / 4095) * S };
    };
  const scatter = (F, cv, Z, colour, r, order) => {
    const n = Z.length / 2,
      x = new Float32Array(n),
      y = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      x[i] = F.px(Z[2 * i]);
      y[i] = F.py(Z[2 * i + 1]);
    }
    F.ctx = points(cv, x, y, colour, (r ?? clamp(F.S / F.k / 330, 1.1, 1.8)) * F.k, order);
    return Object.assign(F, { x, y });
  };
  const keep = cv => {
    const c = make('canvas', { width: cv.width, height: cv.height });
    c.getContext('2d').drawImage(cv, 0, 0);
    return () => {
      const ctx = cv.getContext('2d');
      ctx.clearRect(0, 0, cv.width, cv.height);
      ctx.drawImage(c, 0, 0);
      return ctx;
    };
  };
  const under = (cv, ev, k) => {
    const r = cv.getBoundingClientRect();
    return [(ev.clientX - r.left) * k, (ev.clientY - r.top) * k];
  };
  const closest = (F, [x, y], ids) => {
    let b = 0,
      bd = 1e12;
    for (let j = 0; j < (ids || F.x).length; j++) {
      const i = ids ? ids[j] : j,
        d = (F.x[i] - x) ** 2 + (F.y[i] - y) ** 2;
      if (d < bd) {
        bd = d;
        b = j;
      }
    }
    return [b, Math.sqrt(bd) / F.k];
  };
  const dot = (ctx, x, y, r, fill, ring, w) => {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 7);
    ctx.fillStyle = rgb(fill);
    ctx.fill();
    if (!ring) return;
    ctx.lineWidth = w;
    ctx.strokeStyle = rgb(ring);
    ctx.stroke();
  };
  const mark = (F, ctx, x, y, c = P.ink) => {
    dot(ctx, x, y, 8 * F.k, P.ground);
    dot(ctx, x, y, 5.5 * F.k, c, P.ink, 1.5 * F.k);
  };
  const text = (ctx, s, x, y) => {
    ctx.lineJoin = 'round';
    ctx.strokeStyle = rgb(P.ground);
    ctx.strokeText(s, x, y);
    ctx.fillStyle = rgb(P.ink);
    ctx.fillText(s, x, y);
  };
  const names = (F, list, weight = 700) => {
    const { ctx, k, W, H } = F,
      used = [],
      h = 15 * k;
    ctx.font = `${weight} ${13 * k}px ${FACE}`;
    ctx.textAlign = 'center';
    ctx.lineWidth = 4 * k;
    for (const [s, x, y] of list) {
      const w = ctx.measureText(s).width / 2 + 4 * k,
        X = clamp(x, w, W - w),
        y0 = clamp(y + 4 * k, h, H - 5 * k),
        free = t =>
          t >= h &&
          t < H &&
          !used.some(u => Math.abs(u[0] - X) < u[2] + w && Math.abs(u[1] - t) < h),
        Y = [0, 1, -1, 2, -2, 3, -3].map(d => y0 + d * h).find(free) ?? y0;
      used.push([X, Y, w]);
      text(ctx, s, X, Y);
    }
  };
  const middles = (Z, L, G) =>
    Array.from({ length: G }, (_, c) => {
      const own = [];
      for (let i = 0; i < L.length; i++) if (L[i] === c) own.push([Z[2 * i], Z[2 * i + 1]]);
      let best = own[0],
        top = -1;
      for (const [x, y] of own) {
        let n = 0;
        for (const [u, v] of own) n += Math.max(0, 160000 - (x - u) ** 2 - (y - v) ** 2);
        if (n > top) {
          top = n;
          best = [x, y];
        }
      }
      return best;
    });

  const loadMap = k =>
    get(`maps3/${k}.json`).then(m => {
      if (!m.z) {
        m.z = u16(m.xy);
        m.l = raw(m.labels);
        m.n = m.l.length;
        m.colour = l => TONES[m.tone[l]];
        m.mid = m.names && m.names.length <= 14 ? middles(m.z, m.l, m.names.length) : [];
      }
      return m;
    });
  const coloured = (m, f = i => m.colour(m.l[i])) =>
    Uint32Array.from({ length: m.n }, (_, i) => pack(f(i)));
  const named = (F, m) =>
    names(
      F,
      m.mid.map(([x, y], i) => [m.names[i], F.px(x), F.py(y)]),
    );

  const grey = async u => {
    const im = new Image();
    im.src = 'data/' + u;
    await im.decode();
    const c = make('canvas', { width: im.width, height: im.height }).getContext('2d', {
      willReadFrequently: true,
    });
    c.drawImage(im, 0, 0);
    const a = c.getImageData(0, 0, im.width, im.height).data;
    return { w: im.width, a: Uint8Array.from({ length: a.length / 4 }, (_, i) => a[4 * i]) };
  };
  const tile = (S, col, row) => (x, y) => S.a[(row * 28 + y) * S.w + col * 28 + x],
    inks = c => Array.from({ length: 256 }, (_, i) => mix([P.plate, c], i / 255)),
    INK = inks(P.ink);
  const print = (cv, f, lut = INK) => {
    const ctx = cv.getContext('2d'),
      im = ctx.createImageData(28, 28);
    for (let y = 0; y < 28; y++)
      for (let x = 0; x < 28; x++)
        im.data.set([...lut[clamp(Math.round(f(x, y)), 0, 255)], 255], 4 * (y * 28 + x));
    ctx.putImageData(im, 0, 0);
  };
  const press = (boxes, b) => {
    for (const box of boxes)
      for (const x of $$('button', box)) x.setAttribute('aria-pressed', x === b);
  };
  const tray = (box, n, name, image, pick, boxes = [box]) => {
    const all = Array.from({ length: n }, (_, i) => {
      const b = make('button', { type: 'button' }),
        c = make('canvas', { width: 28, height: 28 });
      b.setAttribute('aria-label', name(i));
      b.append(c);
      print(c, image(i));
      b.onclick =
        b.onfocus =
        b.onpointerenter =
          () => {
            press(boxes, b);
            pick(i);
          };
      return b;
    });
    box.append(...all);
    return i => {
      press(boxes, all[i]);
      pick(i);
    };
  };
  const dial = (box, items, now, f) => {
    box.replaceChildren(
      ...items.map(([k, label]) => {
        const b = make('button', { type: 'button', textContent: label });
        b.setAttribute('aria-pressed', k === now);
        b.onclick = () => {
          press([box], b);
          f(k);
        };
        return b;
      }),
    );
  };
  const ARROWS = {
    ArrowRight: [1, 0],
    ArrowLeft: [-1, 0],
    ArrowUp: [0, 1],
    ArrowDown: [0, -1],
  };
  const onArrows = (cv, f) =>
    (cv.onkeydown = ev => {
      const a = ARROWS[ev.key];
      if (!a) return;
      ev.preventDefault();
      f(...a);
    });

  const space = (cv, scale = 1, middle = 0.5) => {
    let turn = 0,
      tilt = 0.62,
      drag = null;
    const view = {
      place: (F, floor) => {
        const [cy, sy, cx, sx] = [Math.cos(turn), Math.sin(turn), Math.cos(tilt), Math.sin(tilt)];
        return (a, b, c) => {
          const u = cy * a + sy * c,
            v = cy * c - sy * a,
            w = sx * (b - floor) + cx * v,
            s = F.S * scale * (1 + 0.16 * w);
          return [F.W / 2 + u * s, F.H * middle - (cx * (b - floor) - sx * v) * s, w];
        };
      },
      drag: () => drag,
    };
    const by = (a, b) => {
      turn += a;
      tilt = clamp(tilt + b, -0.2, 1.5);
      view.draw();
    };
    cv.addEventListener('pointerdown', ev => {
      drag = [ev.clientX, ev.clientY];
      cv.setPointerCapture(ev.pointerId);
    });
    cv.addEventListener('pointerup', () => (drag = null));
    cv.addEventListener('pointercancel', () => (drag = null));
    cv.addEventListener('pointermove', ev => {
      if (!drag || !view.on()) return;
      by((ev.clientX - drag[0]) * 0.008, (ev.clientY - drag[1]) * 0.008);
      drag = [ev.clientX, ev.clientY];
    });
    view.by = by;
    view.on = () => true;
    return view;
  };

  lazy('fig1', async () => {
    const D = await get('shapes.json'),
      [cvA, cvB] = [$('#shapeIn'), $('#shapeMap')],
      n = D.n,
      m = n / D.names.length,
      X = Float32Array.from(u16(D.xyz), v => v / 4095 - 0.5),
      Z = u16(D.map),
      colour = [],
      foot = [];
    for (let s = 0; s < n; s += m) {
      const ids = Array.from({ length: m }, (_, i) => s + i),
        [mx, my] = [0, 1].map(d => mean(ids.map(i => Z[2 * i + d]))),
        cov = (a, b) =>
          mean(ids.map(i => (Z[2 * i + a] - [mx, my][a]) * (Z[2 * i + b] - [mx, my][b]))),
        angle = Math.atan2(2 * cov(0, 1), cov(0, 0) - cov(1, 1)) / 2,
        along = ids.map(i => Math.cos(angle) * Z[2 * i] + Math.sin(angle) * Z[2 * i + 1]),
        [lo, hi] = [Math.min(...along), Math.max(...along)];
      colour.push(...along.map(t => near((t - lo) / (hi - lo))));
      foot.push([mx, Math.min(...ids.map(i => Z[2 * i + 1]))]);
    }
    const full = Uint32Array.from(colour, pack),
      view = space(cvA, 0.9, 0.53);
    let A,
      B,
      hot = null;
    const shades = () => {
      if (hot == null) return [full, null];
      const own = new Uint8Array(n),
        [u, v] = [Z[2 * hot], Z[2 * hot + 1]],
        c = Uint32Array.from(colour, (q, i) => {
          own[i] = (Z[2 * i] - u) ** 2 + (Z[2 * i + 1] - v) ** 2 < 170 ** 2;
          return pack(own[i] ? P.ink : mix([P.ground, q], 0.45));
        });
      return [c, own];
    };
    view.draw = () => {
      const [c, own] = shades(),
        F = frame(cvA),
        at = view.place(F, 0),
        x = new Float32Array(n),
        y = new Float32Array(n),
        z = new Float32Array(n);
      for (let i = 0; i < n; i++)
        [x[i], y[i], z[i]] = at(1.04 * X[3 * i], 1.04 * X[3 * i + 1] - 0.09, 1.04 * X[3 * i + 2]);
      const dimmed = own
        ? c
        : Uint32Array.from(colour, (q, i) =>
            pack(mix([P.ground, q], clamp(0.84 + z[i] * 0.5, 0.45))),
          );
      F.ctx = points(cvA, x, y, dimmed, clamp(F.S / F.k / 330, 1, 1.5) * F.k, byDepth(z));
      A = Object.assign(F, { x, y });
      const { ctx, k } = F;
      ctx.globalCompositeOperation = 'destination-over';
      ctx.strokeStyle = rgb(P.line);
      ctx.lineWidth = k;
      ctx.beginPath();
      for (let i = 0; i <= 8; i++) {
        const t = i / 8 - 0.5;
        for (const [a, b] of [
          [
            [t, -0.5],
            [t, 0.5],
          ],
          [
            [-0.5, t],
            [0.5, t],
          ],
        ]) {
          ctx.moveTo(...at(1.04 * a[0], -0.09, 1.04 * a[1]).slice(0, 2));
          ctx.lineTo(...at(1.04 * b[0], -0.09, 1.04 * b[1]).slice(0, 2));
        }
      }
      ctx.stroke();
      ctx.globalCompositeOperation = 'source-over';
      ctx.font = `400 ${12.5 * k}px ${FACE}`;
      ctx.fillStyle = rgb(P.quiet);
      ctx.strokeStyle = rgb(P.quiet);
      ctx.textAlign = 'center';
      ctx.beginPath();
      const o = [-0.52, -0.09, 0.52];
      for (const [d, s] of [
        [[0.2, 0, 0], '1'],
        [[0, 0, -0.2], '2'],
        [[0, 0.2, 0], '3'],
      ]) {
        const [p, q, l] = [0, 1, 1.24].map(t => at(...o.map((v, i) => v + t * d[i])));
        ctx.moveTo(p[0], p[1]);
        ctx.lineTo(q[0], q[1]);
        ctx.fillText(s, l[0], l[1] + 4 * k);
      }
      ctx.stroke();
    };
    const flat = () => {
      const [c, own] = shades();
      B = scatter(frame(cvB), cvB, Z, c, null, own && byDepth(own));
      names(
        B,
        foot.map(([x, y], s) => [D.names[s], B.px(x), B.py(y) + 12 * B.k]),
        400,
      );
    };
    const both = () => {
      view.draw();
      flat();
    };
    const seek = (cv, F) => ev => {
      if (view.drag() || ev.pointerType === 'touch') return;
      const [i, d] = closest(F(), under(cv, ev, F().k)),
        h = d < 14 ? i : null;
      if (h === hot) return;
      hot = h;
      both();
    };
    cvA.style.cssText = 'cursor:grab;touch-action:pan-y';
    cvA.onpointermove = seek(cvA, () => A);
    cvB.onpointermove = seek(cvB, () => B);
    cvB.onclick = ev => {
      const [i, d] = closest(B, under(cvB, ev, B.k));
      hot = d < 24 ? i : null;
      both();
    };
    cvA.onpointerleave = cvB.onpointerleave = () => {
      if (hot == null) return;
      hot = null;
      both();
    };
    onArrows(cvA, (a, b) => view.by(a * 0.15, -b * 0.15));
    onSize(cvA, view.draw);
    onSize(cvB, flat);
  });

  lazy('fig2', async () => {
    const [D, S, m] = await Promise.all([get('digit.json'), grey('digit.png'), loadMap('mnist')]),
      cv = $('#digitMap'),
      dim = coloured(m, i => mix([P.ground, m.colour(m.l[i])], 0.6)),
      [blue, pink] = [inks(P.map), inks(P.res)];
    let F,
      back,
      at = 2;
    const show = i => {
      at = i;
      const [x, y] = [tile(S, 0, i), tile(S, 1, i)];
      for (const c of $$('.digitX')) print(c, x);
      print($('#digitMean'), y, blue);
      print($('#digitRest'), (p, q) => Math.abs(x(p, q) - y(p, q)), pink);
      if (!F) return;
      const [u, v] = [F.px(D.xy[i][0]), F.py(D.xy[i][1])],
        ctx = back();
      ctx.beginPath();
      ctx.moveTo(0, v);
      ctx.lineTo(F.W, v);
      ctx.moveTo(u, 0);
      ctx.lineTo(u, F.H);
      ctx.lineWidth = F.k;
      ctx.strokeStyle = rgb(P.ink);
      ctx.globalAlpha = 0.55;
      ctx.stroke();
      ctx.globalAlpha = 1;
      mark(F, ctx, u, v);
      cv.setAttribute('aria-label', `The place of this digit on the map of all digits`);
    };
    const pick = tray(
      $('#digitTray'),
      D.xy.length,
      i => `Digit ${i}`,
      i => tile(S, 0, i),
      show,
    );
    onSize(cv, () => {
      F = scatter(frame(cv), cv, m.z, dim, 0.9);
      back = keep(cv);
      show(at);
    });
    pick(at);
  });

  lazy('fig3', async () => {
    const D = await get('inverse.json'),
      TITLE = { fmnist: 'Fashion-MNIST', mnist: 'MNIST' },
      cv = $('#decodeMap'),
      out = $('#decoded');
    let key, m, S, F, back, at;
    const show = p => {
      at = p.map(v => clamp(v, 0, 4095));
      const { grid: G, alpha } = D[key],
        gx = clamp((at[0] / 4095) * G - 0.5, 0, G - 1.001),
        gy = clamp((1 - at[1] / 4095) * G - 0.5, 0, G - 1.001),
        [i, j] = [gx | 0, gy | 0],
        [fx, fy] = [gx - i, gy - j],
        q = [
          [i, j, (1 - fx) * (1 - fy)],
          [i + 1, j, fx * (1 - fy)],
          [i, j + 1, (1 - fx) * fy],
          [i + 1, j + 1, fx * fy],
        ].map(([a, b, w]) => [tile(S, a, b), w, alpha[b * G + a]]),
        close = q.reduce((s, [, w, a]) => s + w * a, 0);
      print(out, (x, y) => q.reduce((s, [f, w]) => s + w * f(x, y), 0) * (0.18 + 0.82 * close));
      $('#decodeNote').textContent = close < 0.35 ? 'No training image is near this place.' : '';
      mark(F, back(), F.px(at[0]), F.py(at[1]));
    };
    const draw = () => {
      if (!m) return;
      F = scatter(frame(cv), cv, m.z, coloured(m));
      named(F, m);
      back = keep(cv);
      show(at);
    };
    const load = async k => {
      const [a, b] = await Promise.all([loadMap(k), grey(`decode_${k}.png`)]);
      [key, m, S, at] = [k, a, b, [a.mid[0][0], a.mid[0][1] - 230]];
      draw();
    };
    cv.onpointermove = cv.onpointerdown = ev => {
      if (!F) return;
      const [x, y] = under(cv, ev, F.k);
      show([((x - F.px(0)) / F.S) * 4095, ((F.py(0) - y) / F.S) * 4095]);
    };
    onArrows(cv, (a, b) => show([at[0] + a * 80, at[1] + b * 80]));
    const keys = Object.keys(D);
    dial(
      $('#decodeData'),
      keys.map(k => [k, TITLE[k]]),
      keys[0],
      load,
    );
    await load(keys[0]);
    onSize(cv, draw);
  });

  lazy('fig4', async () => {
    const Q = await get('groups.json'),
      cv = $('#groupMap'),
      box = $('#order'),
      list = $('#groupData'),
      ruler = make('canvas').getContext('2d');
    let key = 'pbmc3k',
      m,
      hub = 0,
      hot = null,
      F;
    const width = (s, px) => {
      ruler.font = `400 ${px}px ${FACE}`;
      return ruler.measureText(s).width;
    };
    const draw = () => {
      if (!m) return;
      const { D, C, names: N } = Q[key],
        apart = C.map(([x, y]) => Math.hypot(x - C[hub][0], y - C[hub][1])),
        others = N.map((_, j) => j).filter(j => j !== hub),
        inData = [...others].sort((a, b) => D[hub][a] - D[hub][b]),
        onMap = [...others].sort((a, b) => apart[a] - apart[b]),
        tint = j => near(inData.indexOf(j) / Math.max(1, others.length - 1));
      const lit = pack(mix([P.ground, P.ink], 0.72)),
        dim = pack(mix([P.ground, P.edge], 0.55));
      F = scatter(
        frame(cv),
        cv,
        m.z,
        Uint32Array.from(m.l, l => (l === hub ? lit : dim)),
        null,
        byDepth(Uint8Array.from(m.l, l => l === hub)),
      );
      const { ctx, k } = F,
        spot = C.map(([x, y]) => [F.px(x), F.py(y)]),
        far = [...inData].reverse();
      F.spot = spot;
      for (const j of far)
        for (const [w, c] of [
          [5, P.ground],
          [j === hot ? 3.5 : 1.8, tint(j)],
        ]) {
          ctx.beginPath();
          ctx.moveTo(...spot[hub]);
          ctx.lineTo(...spot[j]);
          ctx.lineWidth = w * k;
          ctx.strokeStyle = rgb(c);
          ctx.stroke();
        }
      for (const j of far)
        dot(ctx, ...spot[j], (j === hot ? 6.5 : 4.5) * k, tint(j), P.ground, 2 * k);
      mark(F, ctx, ...spot[hub]);
      if (N.length <= 14)
        names(
          F,
          [hub, ...inData].map(j => [N[j], spot[j][0], spot[j][1] - 15 * k]),
          400,
        );
      $('#hub').textContent = N[hub];
      cv.setAttribute('aria-label', `Map with lines from ${N[hub]} to every other group`);

      const n = others.length,
        h = n <= 9 ? 25 : n <= 13 ? 21 : 17,
        fs = h < 20 ? 12 : 13.5,
        W = box.clientWidth,
        L = Math.min(W * 0.6, Math.max(...others.map(j => width(N[j], fs))) + 16),
        y = r => (r + 0.5) * h;
      box.style.height = n * h + 'px';
      box.innerHTML =
        `<svg viewBox="0 0 ${W} ${n * h}" aria-hidden="true">${far
          .map(j => {
            const [a, b] = [y(inData.indexOf(j)), y(onMap.indexOf(j))];
            return `<path d="M${L} ${a}L${W - 4} ${b}" fill="none" stroke="${rgb(tint(j))}" stroke-width="${j === hot ? 3 : 1.6}"/><circle cx="${L}" cy="${a}" r="3" fill="${rgb(tint(j))}"/><circle cx="${W - 4}" cy="${b}" r="3" fill="${rgb(tint(j))}"/>`;
          })
          .join('')}</svg>` +
        inData
          .map(
            (j, r) =>
              `<button type="button" data-j="${j}" style="top:${r * h}px;height:${h}px;font-size:${fs}px;max-width:${L - 8}px">${esc(N[j])}</button>`,
          )
          .join('');
    };
    const histogram = () => {
      const { h, rho } = Q[key],
        ctx = $('#ranks').getContext('2d'),
        im = ctx.createImageData(48, 48),
        top = Float64Array.from(h).sort()[(h.length * 0.985) | 0] || 1;
      h.forEach((v, j) => {
        const t = Math.min(1, v / top);
        im.data.set(
          [...mix([P.ground, ramp[Math.round(t * 255)]], t * 6), 255],
          ((47 - (j % 48)) * 48 + ((j / 48) | 0)) * 4,
        );
      });
      ctx.putImageData(im, 0, 0);
      $('#rho').textContent = rho.toFixed(2);
      $('#ranks').setAttribute('aria-label', `Two-dimensional histogram, rank correlation ${rho}`);
    };
    const from = j => {
      hub = j;
      hot = null;
      draw();
    };
    const over = j => {
      if (j === hot) return;
      hot = j;
      draw();
    };
    box.onclick = ev => {
      const b = ev.target.closest('button');
      if (!b) return;
      from(+b.dataset.j);
      $('button', box)?.focus({ preventScroll: true });
    };
    box.onpointerover = ev => {
      const b = ev.target.closest('button');
      over(b ? +b.dataset.j : null);
    };
    box.onpointerleave = () => over(null);
    cv.style.cursor = 'pointer';
    cv.onclick = ev => {
      const [x, y] = under(cv, ev, F.k),
        far = F.spot.map(([a, b]) => Math.hypot(a - x, b - y));
      from(far.indexOf(Math.min(...far)));
    };
    const load = async k => {
      m = await loadMap(k);
      [key, hub] = [k, 0];
      draw();
      histogram();
    };
    const keys = Object.keys(Q).sort((a, b) => Q[a].names.length - Q[b].names.length);
    list.innerHTML = keys
      .map(k => `<option value="${k}">${esc(Q[k].title)}, ${Q[k].names.length} groups</option>`)
      .join('');
    list.value = key;
    list.onchange = () => load(list.value);
    await load(key);
    onSize(cv, draw);
  });

  lazy('fig5', async () => {
    const N = await get('new.json'),
      [S, m] = await Promise.all([grey('new.png'), loadMap(N.key)]),
      cv = $('#newMap'),
      Z = u16(N.xy),
      L = raw(N.labels),
      dim = coloured(m, () => mix([P.ground, P.edge], 0.5));
    let F,
      back,
      at = 0;
    const show = i => {
      at = i;
      if (F) mark(F, back(), F.px(Z[2 * i]), F.py(Z[2 * i + 1]), P.res);
    };
    const pick = tray(
      $('#newTray'),
      N.thumbs,
      i => `New image ${i + 1}, ${m.names[L[i]]}`,
      i => tile(S, i, 0),
      show,
    );
    onSize(cv, () => {
      F = scatter(frame(cv), cv, m.z, dim);
      for (let i = 0; i < N.m; i++)
        dot(F.ctx, F.px(Z[2 * i]), F.py(Z[2 * i + 1]), 2.1 * F.k, m.colour(L[i]));
      back = keep(cv);
      show(at);
    });
    pick(at);
  });

  lazy('fig6', async () => {
    const [D, S, m] = await Promise.all([
        get('density.json'),
        grey('density.png'),
        loadMap('fmnist'),
      ]),
      cv = $('#densityMap'),
      inp = $('#share'),
      rank = raw(D.rank),
      dim = pack(mix([P.ground, P.edge], 0.3)),
      shade = Array.from({ length: 256 }, (_, i) => pack(near(1 - i / 255)));
    let F, back, at;
    inp.style.setProperty(
      '--rail',
      `linear-gradient(90deg,${[0, 0.25, 0.5, 0.75, 1].map(t => rgb(near(1 - t * t))).join(',')})`,
    );
    const show = p => {
      at = p;
      if (F) mark(F, back(), F.px(p[0]), F.py(p[1]), P.res);
    };
    const draw = () => {
      const q = inp.value ** 2 * 255,
        p = (q / 255) * 100;
      F = scatter(
        frame(cv),
        cv,
        m.z,
        Uint32Array.from(rank, v => (v <= q ? shade[v] : dim)),
        null,
        byDepth(Float32Array.from(rank, v => (v <= q ? 2 - v / 255 : 0))),
      );
      back = keep(cv);
      show(at);
      $('#shareNote').textContent =
        p > 99.9 ? 'All images' : `The least likely ${p < 1 ? p.toFixed(1) : Math.round(p)}%`;
    };
    const boxes = [$('#low'), $('#high')],
      picks = ['low', 'high'].map((s, row) => {
        const Z = u16(D[s].xy),
          L = raw(D[s].labels);
        return tray(
          boxes[row],
          D.k,
          i => `${m.names[L[i]]}, log density ${D[s].logp[i]}`,
          i => tile(S, i, row),
          i => show([Z[2 * i], Z[2 * i + 1]]),
          boxes,
        );
      });
    picks[0](0);
    inp.oninput = draw;
    onSize(cv, draw);
  });

  lazy('fig7', async () => {
    const B = await get('blood.json'),
      cv = $('#bloodMap'),
      box = $('#tracks'),
      wide = B.wide,
      tall = B.wide * B.aspect,
      normal = u16(B.normal),
      line = B.line,
      last = B.hill.length - 1;
    $('#bloodPlot').style.aspectRatio = `${wide} / ${tall}`;
    const strip = (gene, colour = P.ink) => {
      const row = make('div'),
        c = make('canvas', { width: last + 1, height: 1 }),
        ctx = c.getContext('2d'),
        im = ctx.createImageData(last + 1, 1),
        stops = ['#191745', '#2f3fc0', '#7482ff', '#d3d8ff'].map(hex);
      B.genes[gene].forEach((v, i) => im.data.set([...mix(stops, v / 255), 255], 4 * i));
      ctx.putImageData(im, 0, 0);
      c.setAttribute('role', 'img');
      c.setAttribute('aria-label', `Expression of ${gene} along the line`);
      row.innerHTML = `<span style="color:${rgb(colour)}"><i>${gene}</i></span>`;
      row.append(c);
      box.append(row);
    };
    const path = v =>
      v.map((h, i) => `${i ? 'L' : 'M'}${i} ${(100 - h / 2.55).toFixed(1)}`).join('');
    const ground = (label, h, fill, outline, tall_, extra = '') => {
      const row = make('div', { className: 'hill' }),
        id = `g${box.children.length}`;
      row.innerHTML = `<span>${label}</span><div><svg viewBox="0 0 ${last} 100" height="${tall_}" preserveAspectRatio="none" aria-hidden="true"><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1"><stop stop-color="${rgb(fill)}"/><stop offset="1" stop-color="${rgb(mix([P.ground, fill], 0.45))}"/></linearGradient><path d="${path(h)}L${last} 100L0 100Z" fill="url(#${id})"/>${outline ? `<path d="${path(outline)}" fill="none" stroke="${rgb(P.ink)}" stroke-width="1.5" vector-effect="non-scaling-stroke"/>` : ''}<path d="M0 100H${last}" stroke="${rgb(P.quiet)}" vector-effect="non-scaling-stroke"/></svg>${extra}</div>`;
      box.append(row);
    };
    ground(
      `normal<small>${num(B.n)}</small>`,
      B.hill,
      hex('#5b7bff'),
      null,
      78,
      Object.entries(B.types)
        .map(
          ([t, p]) =>
            `<em style="left:${p * 100}%;bottom:${B.hill[Math.round(p * last)] / 2.55}%">${t}</em>`,
        )
        .join(''),
    );
    for (const g of ['Klf1', 'Gata2', 'Pf4', 'Cd34', 'Irf8', 'Elane']) strip(g);
    const groups = B.groups.map((g, i) => ({
      ...g,
      z: u16(g.xy),
      c: [P.res, P.second][i],
      sup: ['Δ/Δ', '−/−'][i],
      said: [
        [0.87, 0.79],
        [0.16, 0.36],
      ][i],
    }));
    for (const g of groups) {
      strip(g.gene, g.c);
      ground(
        `<span style="color:${rgb(g.c)}"><i>${g.gene}</i><sup>${g.sup}</sup></span><small>${num(g.n)}</small>`,
        g.hill,
        g.c,
        g.line,
        62,
        `<em style="left:${g.said[0] * 100}%;bottom:${g.said[1] * 100}%">${num(g.control)} controls</em>`,
      );
    }
    box.append(
      make('div', {
        className: 'foot',
        innerHTML:
          '<span></span><p><b>A</b><span class="note">position along the line</span><b>A′</b></p>',
      }),
      make('i', { className: 'at', hidden: true }),
    );
    let F, back, way;
    const at = $('.at', box);
    const show = p => {
      at.hidden = p == null;
      const ctx = back();
      if (p == null) return;
      box.style.setProperty('--p', p);
      let i = 0;
      while (i < B.way.length - 1 && B.way[i + 1] < p) i++;
      mark(F, ctx, ...way[i]);
    };
    onSize(cv, () => {
      F = scatter(
        frame(cv, wide, tall),
        cv,
        normal,
        new Uint32Array(normal.length / 2).fill(pack(P.rest)),
        1.1,
      );
      const { ctx, k } = F;
      for (const g of groups)
        for (let i = 0; i < g.z.length; i += 2)
          dot(ctx, F.px(g.z[i]), F.py(g.z[i + 1]), 1.7 * k, g.c);
      way = line.map(([x, y]) => [F.px(x), F.py(y)]);
      for (const [w, c] of [
        [5, P.ground],
        [2, P.ink],
      ]) {
        ctx.beginPath();
        way.forEach(p => ctx.lineTo(...p));
        ctx.lineWidth = w * k;
        ctx.lineJoin = 'round';
        ctx.strokeStyle = rgb(c);
        ctx.stroke();
      }
      ctx.font = `700 ${14 * k}px ${FACE}`;
      ctx.lineWidth = 4 * k;
      ctx.textAlign = 'center';
      const end = way[way.length - 1];
      text(ctx, 'A', way[0][0] - 13 * k, way[0][1] + 12 * k);
      text(ctx, 'A′', end[0] + 15 * k, end[1] + 3 * k);
      back = keep(cv);
      show(null);
    });
    box.onpointermove = box.onpointerdown = ev => {
      const r = $('svg', box).getBoundingClientRect();
      show(clamp((ev.clientX - r.left) / r.width));
    };
    cv.onpointermove = cv.onpointerdown = ev => {
      const [x, y] = under(cv, ev, F.k),
        far = way.map(([a, b]) => Math.hypot(a - x, b - y));
      show(B.way[far.indexOf(Math.min(...far))]);
    };
    box.onpointerleave = cv.onpointerleave = () => show(null);
  });

  lazy('fig9', async () => {
    const [T, three] = await Promise.all([get('table.json'), get('solid.json')]),
      body = $('#sets'),
      cv = $('#setMap'),
      plot = $('#setPlot'),
      tip = make('div', { className: 'tip', hidden: true }),
      view = space(cv);
    plot.append(tip);
    let row,
      m,
      F,
      back,
      dim = 2,
      pick = null,
      hot = null;
    const solid = () => dim === 3 && row.solid;
    view.on = solid;
    view.draw = () => {
      const X = (m.solid ||= Float32Array.from(u16(three[row.key]), v => v / 4095 - 0.5)),
        base = frame(cv),
        at = view.place(base, 0),
        n = X.length / 3,
        [x, y, z] = [0, 1, 2].map(() => new Float32Array(n));
      for (let i = 0; i < n; i++) [x[i], y[i], z[i]] = at(X[3 * i], X[3 * i + 1], X[3 * i + 2]);
      points(
        cv,
        x,
        y,
        coloured(m, i => mix([P.ground, m.colour(m.l[i])], clamp(0.72 + z[i] * 0.85, 0.25))),
        1.4 * base.k,
        byDepth(z),
      );
    };
    const draw = () => {
      if (!m) return;
      if (solid()) return view.draw();
      const far = pick == null ? null : m.ranks.subarray(pick * m.n, (pick + 1) * m.n);
      F = scatter(
        frame(cv),
        cv,
        m.z,
        far ? coloured(m, i => near(far[i] / 255)) : coloured(m),
        null,
        far && byDepth(Float32Array.from(far, v => -v)),
      );
      if (far) mark(F, F.ctx, F.x[m.marks[pick]], F.y[m.marks[pick]]);
      else named(F, m);
      back = keep(cv);
    };
    const say = () => {
      cv.setAttribute('aria-label', `Map of ${row.title}`);
      cv.style.cssText = solid() ? 'cursor:grab;touch-action:pan-y' : 'cursor:crosshair';
      plot.toggleAttribute('data-x', false);
      if (!solid()) plot.dataset.x = 'FloDR 1';
      plot.dataset.y = solid() ? '' : 'FloDR 2';
      $('#setNote').innerHTML =
        `<b>${esc(row.title)}.</b> ${esc(row.what)}. ${m.n < row.n ? `${num(m.n)} of ${num(row.n)} rows shown. ` : ''}` +
        (solid()
          ? 'A map with three dimensions. Drag to turn it.'
          : pick == null
            ? `Coloured by ${esc(row.by)}.`
            : `Distance in the data: near<i class="ramp" style="background:${rampCss}"></i>far. <button type="button" class="link">Show groups</button>`);
      const b = $('#setNote button');
      if (b)
        b.onclick = () => {
          pick = null;
          draw();
          say();
        };
    };
    const load = async r => {
      const next = await loadMap(r.key);
      next.ranks ||= raw(next.far);
      if (r.by.startsWith('place')) next.colour = l => near(l / (next.tone.length - 1));
      [row, m, pick, hot] = [r, next, null, null];
      for (const tr of body.children) tr.toggleAttribute('aria-current', tr.dataset.k === r.key);
      $('#setDim').hidden = !r.solid;
      draw();
      say();
    };
    body.innerHTML = T.map(
      r =>
        `<tr data-k="${r.key}"><td><button type="button">${esc(r.title)}</button></td><td>${num(r.n)}</td><td>${num(r.d)}</td><td>${r.kept.toFixed(2)}</td><td>${r.order.toFixed(2)}</td><td>${r.s} s</td></tr>`,
    ).join('');
    body.onclick = ev => {
      const tr = ev.target.closest('tr');
      if (tr) load(T.find(r => r.key === tr.dataset.k));
    };
    dial(
      $('#setDim'),
      [
        [2, '2 dimensions'],
        [3, '3 dimensions'],
      ],
      dim,
      d => {
        dim = d;
        pick = null;
        draw();
        say();
      },
    );
    const leave = () => {
      if (hot == null) return;
      hot = null;
      tip.hidden = true;
      back();
    };
    cv.addEventListener('pointermove', ev => {
      if (!F || solid() || ev.pointerType === 'touch') return;
      const [i, d] = closest(F, under(cv, ev, F.k));
      if (d > 20) return leave();
      if (i === hot) return;
      hot = i;
      const ctx = back();
      ctx.beginPath();
      ctx.arc(F.x[i], F.y[i], 6 * F.k, 0, 7);
      ctx.lineWidth = 1.5 * F.k;
      ctx.strokeStyle = rgb(P.ink);
      ctx.stroke();
      tip.hidden = !m.names;
      if (!m.names) return;
      tip.textContent = m.names[m.l[i]];
      tip.style.left = F.x[i] / F.k + 'px';
      tip.style.top = F.y[i] / F.k + 'px';
    });
    cv.addEventListener('pointerleave', leave);
    cv.onclick = ev => {
      if (solid()) return;
      pick = closest(F, under(cv, ev, F.k), m.marks)[0];
      hot = null;
      tip.hidden = true;
      draw();
      say();
    };
    onArrows(cv, (a, b) => {
      if (solid()) return view.by(a * 0.15, -b * 0.15);
      pick = ((pick ?? -1) + a + b + m.marks.length) % m.marks.length;
      draw();
      say();
    });
    await load(T[0]);
    onSize(cv, draw);
  });
}

(() => {
  'use strict';
  window.__mjlabGaitCleanup?.();
  const panel = document.createElement('section');
  panel.id = 'mjlab-gait-hud';
  panel.setAttribute('aria-label', '步态相位与步频步幅');
  panel.hidden = true;
  panel.innerHTML = `<header><b data-title>步态相位</b>
    <span class="gait-legend">色块：触地 · 空白：摆动</span><span class="gait-spacer"></span>
    <button data-freeze>暂停图表</button><button data-live>回到实时</button>
    <label>窗口 <select aria-label="步态时间窗口"><option>2</option><option selected>5</option><option>10</option><option>20</option><option>30</option></select> s</label>
    <button data-minus aria-label="缩小步态图">−</button><button data-plus aria-label="放大步态图">＋</button>
    <button data-close aria-label="关闭步态显示框" title="关闭步态显示框">×</button></header>
    <div class="gait-message"></div><canvas aria-label="足端触地相位时间图"></canvas>
    <div class="gait-stats"></div><footer>滚轮缩放 · 拖动回看 · 暂停图表不暂停仿真</footer>`;
  const style = document.createElement('style');
  style.textContent = `
    #mjlab-gait-hud {position:fixed;left:16px;bottom:18px;width:min(900px,calc(100vw - 380px));
      z-index:45;box-sizing:border-box;padding:10px 14px 8px;border:1px solid var(--mantine-color-default-border);border-radius:12px;
      background:color-mix(in srgb,var(--mantine-color-body) 78%,transparent);
      backdrop-filter:blur(10px);color:var(--mantine-color-text);
      font:12px system-ui,sans-serif;box-shadow:0 4px 24px #0003;}
    #mjlab-gait-hud[hidden] {display:none !important;}
    #mjlab-gait-hud header {display:flex;gap:8px;align-items:center;flex-wrap:wrap;}
    #mjlab-gait-hud header b {font-size:13px;}
    #mjlab-gait-hud .gait-spacer {flex:1;}
    #mjlab-gait-hud button,#mjlab-gait-hud select {background:var(--mantine-color-default);color:var(--mantine-color-text);
      border:1px solid var(--mantine-color-default-border);border-radius:5px;padding:4px 7px;cursor:pointer;font:inherit;}
    #mjlab-gait-hud option {background:var(--mantine-color-body);}
    #mjlab-gait-hud button:hover {background:var(--mantine-color-default-hover);}
    #mjlab-gait-hud canvas {display:block;width:100%;touch-action:none;cursor:crosshair;margin-top:8px;}
    #mjlab-gait-hud .gait-stats {display:flex;gap:8px;flex-wrap:wrap;}
    #mjlab-gait-hud .gait-stat {flex:1;min-width:120px;border-top:2px solid var(--limb);padding:6px 4px;}
    #mjlab-gait-hud .gait-stat strong {font-variant-numeric:tabular-nums;font-size:14px;}
    #mjlab-gait-hud .gait-stat small {opacity:.65;}
    #mjlab-gait-hud footer,.gait-legend {font-size:10px;color:var(--mantine-color-dimmed);}
    #mjlab-gait-hud footer {margin-top:5px;}
    #mjlab-gait-hud .gait-message {color:var(--mantine-color-orange-text);font-size:11px;margin-top:5px;}
    #mjlab-gait-source {display:none !important;}
    @media(max-width:900px) {#mjlab-gait-hud {width:calc(100vw - 32px);bottom:12px;}.gait-legend {display:none;}}
  `;
  document.head.append(style);
  const launcher = document.createElement('button');
  launcher.id = 'mjlab-gait-open';
  launcher.textContent = '显示步态';
  launcher.hidden = true;
  launcher.style.cssText = 'position:fixed;left:16px;bottom:18px;z-index:45;padding:6px 10px;border:1px solid var(--mantine-color-default-border);border-radius:5px;background:var(--mantine-color-body);color:var(--mantine-color-text);cursor:pointer;font:12px system-ui;';
  document.body.append(panel, launcher);
  const canvas = panel.querySelector('canvas'), ctx = canvas.getContext('2d');
  const select = panel.querySelector('select'), freeze = panel.querySelector('[data-freeze]');
  let latest = null, shown = null, frozen = false, lastPacket = '', span = 5, end = null;
  let drag = null, disposed = false, dismissed = false;
  panel.querySelector('[data-close]').onclick = () => { dismissed = true; draw(); };
  launcher.onclick = () => { dismissed = false; draw(); };
  const number = (x, unit) => Number.isFinite(x) ? `${x.toFixed(unit === 'm' && x < .01 ? 4 : 2)} ${unit}` : '—';

  function zoom(factor, fraction = 1) {
    if (!shown?.rows.length) return;
    const old = span;
    span = Math.max(.25, Math.min(30, span * factor));
    if (end !== null) end += (span - old) * (1 - fraction);
    draw();
  }
  function live() {
    frozen = false; end = null; shown = latest;
    freeze.textContent = '暂停图表';
    draw();
  }
  freeze.onclick = () => {
    frozen = !frozen;
    freeze.textContent = frozen ? '继续图表' : '暂停图表';
    if (!frozen) shown = latest;
    draw();
  };
  panel.querySelector('[data-live]').onclick = live;
  panel.querySelector('[data-minus]').onclick = () => zoom(1.5);
  panel.querySelector('[data-plus]').onclick = () => zoom(1 / 1.5);
  select.onchange = () => { span = Number(select.value); draw(); };
  canvas.addEventListener('wheel', e => {
    e.preventDefault(); e.stopPropagation();
    const r = canvas.getBoundingClientRect();
    zoom(e.deltaY > 0 ? 1.15 : 1 / 1.15, Math.max(0, Math.min(1, (e.clientX - r.left - 48) / (r.width - 60))));
  }, {passive:false});
  canvas.onpointerdown = e => {
    if (!shown?.rows.length) return;
    canvas.setPointerCapture(e.pointerId);
    drag = {x:e.clientX, end:end ?? shown.time};
    e.stopPropagation();
  };
  canvas.onpointermove = e => {
    if (!drag) return;
    const width = Math.max(1, canvas.getBoundingClientRect().width - 60);
    end = Math.min(shown.time, Math.max(shown.rows[0][0] + Math.min(span, shown.time - shown.rows[0][0]), drag.end - (e.clientX - drag.x) / width * span));
    draw();
  };
  canvas.onpointerup = canvas.onpointercancel = () => { drag = null; };
  for (const name of ['pointerdown', 'pointerup', 'click', 'dblclick', 'keydown']) {
    panel.addEventListener(name, e => e.stopPropagation());
  }
  panel.addEventListener('wheel', e => e.stopPropagation(), {passive:true});

  function draw() {
    const data = shown;
    if (!data || disposed) return;
    const enabled = Boolean(latest && (latest.chart || latest.stats));
    panel.hidden = !enabled || dismissed;
    launcher.hidden = !enabled || !dismissed;
    if (panel.hidden) return;
    freeze.disabled = Boolean(latest.frozen);
    panel.querySelector('[data-live]').disabled = Boolean(latest.frozen);
    freeze.textContent = latest.frozen ? '足端显示已冻结' : frozen ? '继续图表' : '暂停图表';
    panel.querySelector('[data-title]').textContent = `${data.mode} · 步态${frozen || latest.frozen ? ' · 已冻结' : end !== null ? ' · 回看' : ' · 实时'}`;
    panel.querySelector('.gait-message').textContent = data.error || (!data.limbs.length || (latest.chart && !data.rows.length) ? '等待足端数据：请运行仿真。' : '');
    canvas.hidden = !latest.chart;
    canvas.style.display = latest.chart ? 'block' : 'none';
    const n = data.limbs.length, height = n * 27 + 30;
    canvas.style.height = `${height}px`;
    const width = canvas.getBoundingClientRect().width || 600;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, width, height);
    const right = end ?? data.time, left = right - span;
    const x0 = 48, plotW = width - 60, x = t => x0 + (t - left) / span * plotW;
    const grid = getComputedStyle(panel).borderTopColor;
    const muted = getComputedStyle(panel.querySelector('footer')).color;
    const track = getComputedStyle(freeze).backgroundColor;
    ctx.font = '11px system-ui'; ctx.textBaseline = 'middle';
    for (let tick = 0; tick <= 5; tick++) {
      const t = left + span * tick / 5, px = x(t);
      ctx.strokeStyle = grid; ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, n * 27); ctx.stroke();
      ctx.fillStyle = muted; ctx.textAlign = tick === 5 ? 'right' : 'left';
      ctx.fillText(`${t.toFixed(span < 2 ? 2 : 1)}s`, px, height - 12);
    }
    data.limbs.forEach((limb, i) => {
      const y = i * 27 + 4, color = `rgb(${limb.color.join(',')})`;
      ctx.fillStyle = track; ctx.fillRect(x0, y, plotW, 18);
      ctx.fillStyle = color; ctx.textAlign = 'left'; ctx.fillText(limb.label, 0, y + 9);
      let runStart = null, runEnd = null;
      const flush = () => {
        if (runStart !== null && runEnd > runStart) ctx.fillRect(x(runStart), y, Math.max(.7, x(runEnd) - x(runStart)), 18);
        runStart = runEnd = null;
      };
      data.rows.forEach((row, j) => {
        const next = data.rows[j + 1]?.[0] ?? row[0] + data.dt;
        if (!row[i + 1] || next < left || row[0] > right) { flush(); return; }
        // A missing control sample is a gap, never an invented stance interval.
        const stop = Math.min(next, row[0] + data.dt * 1.5, right);
        const start = Math.max(left, row[0]);
        if (runEnd !== null && start - runEnd > data.dt * .1) flush();
        if (stop > start) { runStart ??= start; runEnd = stop; }
      });
      flush();
    });
    const stats = panel.querySelector('.gait-stats');
    stats.hidden = !latest.stats;
    stats.replaceChildren();
    if (latest.stats) data.limbs.forEach((limb, i) => {
      const card = document.createElement('div'); card.className = 'gait-stat';
      card.style.setProperty('--limb', `rgb(${limb.color.join(',')})`);
      // Labels originate in the fixed support-name mapping, values are formatted numbers.
      card.textContent = `${limb.label}　`;
      const strong = document.createElement('strong');
      strong.textContent = `${number(data.frequency?.[i], 'Hz')}　${number(data.stride?.[i], 'm')}`;
      card.append(strong, document.createElement('br'));
      const note = document.createElement('small'); note.textContent = '同脚周期频率 / 同脚落点步幅'; card.append(note);
      stats.append(card);
    });
  }
  function poll() {
    const source = document.querySelector('#mjlab-gait-source');
    const raw = source?.dataset.packet;
    if (!raw || raw === lastPacket) return;
    lastPacket = raw;
    try {
      const data = JSON.parse(raw);
      if (latest && !(latest.chart || latest.stats) && (data.chart || data.stats)) dismissed = false;
      if (latest && (data.epoch !== latest.epoch || Boolean(data.frozen) !== Boolean(latest.frozen))) {
        end = null; frozen = false; freeze.textContent = '暂停图表'; shown = data;
      }
      latest = data;
      if (!frozen) shown = latest;
      draw();
    } catch (error) { console.warn('Gait HUD data:', error); }
  }
  // A frozen chart still repaints when the page theme changes.
  const theme = new MutationObserver(() => draw());
  theme.observe(document.documentElement, {
    attributes:true, attributeFilter:['data-mantine-color-scheme', 'style', 'class']
  });
  const interval = setInterval(poll, 100);
  const resize = new ResizeObserver(() => draw()); resize.observe(panel);
  window.__mjlabGaitCleanup = () => {
    disposed = true; clearInterval(interval); resize.disconnect(); theme.disconnect(); panel.remove(); launcher.remove(); style.remove();
    delete window.__mjlabGaitCleanup;
  };
  poll();
})();

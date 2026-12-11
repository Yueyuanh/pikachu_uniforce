(() => {
  'use strict';
  window.__pikachuControlsCleanup?.();
  const assets = __SIM2SIM_ASSETS__;
  const root = document.createElement('div');
  root.id = 'pikachu-sim2sim-ui';
  root.innerHTML = assets.html;
  const style = document.createElement('style');
  style.textContent = assets.css;
  document.head.append(style);
  document.body.append(root);
  const hud = root.querySelector('.sw-hud');
  const safetyMonitor = root.querySelector('.sw-safety-monitor');
  const fsmMonitor = root.querySelector('.sw-fsm-monitor');
  const fsmBody = root.querySelector('[data-fsm-body]');
  const launcher = root.querySelector('[data-hints-open]');
  const held = new Set(), keyboardHeld = new Set(), pointers = new Map();
  const driveKeys = new Set(['KeyW', 'KeyS', 'KeyA', 'KeyD', 'KeyQ', 'KeyE']);
  let input = null, seq = 0, sendUntil = 0, generation = null, stamp = null;
  let lastSeen = 0, connected = false, blocked = true, state = {};
  let hintsVisible = true, uiVisible = true, panel = null;
  let pendingHints = null;

  const readout = (name, text) => root.querySelectorAll(`[data-readout="${name}"]`).forEach(el => { el.textContent = text; });
  const signed = v => `${Number(v) < -0.005 ? '' : '+'}${Number(v || 0).toFixed(2)}`;
  function showHints(visible) {
    hintsVisible = visible;
    hud.hidden = !uiVisible || !visible;
    safetyMonitor.hidden = !uiVisible || !state.watch_safety;
    if (fsmMonitor) fsmMonitor.hidden = !uiVisible || !state.watch_fsm || !state.fsm_html;
    launcher.hidden = uiVisible;
    if (panel) {
      panel.dataset.uiHidden = String(!uiVisible);
      panel.dataset.hudHidden = String(!visible);
    }
  }
  function showUI(visible) {
    uiVisible = visible;
    showHints(hintsVisible);
  }
  function toggleHints(visible) {
    pendingHints = visible;
    showHints(visible);
    const control = [...document.querySelectorAll('input[type="checkbox"]')].find(el => [...(el.labels || [])].some(label => label.textContent.trim() === '显示左上角提示'));
    if (control && control.checked !== visible) control.click();
  }
  root.querySelector('[data-hints-close]').onclick = () => toggleHints(false);
  root.querySelector('[data-safety-close]').onclick = () => send({action:'safety_watch', values:false});
  root.querySelector('[data-fsm-close]')?.addEventListener('click', () => send({action:'fsm_watch', values:false}));
  launcher.onclick = () => showUI(true);
  function send(extra = {}) {
    if (!input || !document.contains(input)) return false;
    const value = JSON.stringify({keys:[...held], seq:++seq, ...extra});
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(input, value);
    input.dispatchEvent(new Event('input', {bubbles:true}));
    return true;
  }
  function paintKeys() {
    root.querySelectorAll('[data-key]').forEach(el => {
      el.dataset.pressed = String(held.has(el.dataset.key));
      el.setAttribute('aria-pressed', el.dataset.pressed);
    });
  }
  function clearHeld() {
    held.clear(); keyboardHeld.clear(); pointers.clear();
    sendUntil = 0;
    paintKeys();
  }
  function stop() {
    const active = held.size || performance.now() <= sendUntil;
    clearHeld();
    if (active) send({stop:true});
  }
  function updateHeld() {
    held.clear();
    for (const key of keyboardHeld) held.add(key);
    for (const key of pointers.values()) held.add(key);
    sendUntil = performance.now() + 1100;
    paintKeys();
    send();
  }
  function action(name, values) {
    if (!connected) return;
    stop();
    send({action:name, values});
  }
  function editable(target) {
    return target instanceof Element && target.closest('input,textarea,select,[contenteditable],[role="textbox"],[role="combobox"],[role="slider"]');
  }
  function keydown(e) {
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey || editable(e.target)) return;
    if (e.code === 'KeyZ') {
      if (e.repeat) return;
      e.preventDefault(); e.stopPropagation();
      showUI(!uiVisible);
      return;
    }
    if (e.code === 'KeyR') {
      e.preventDefault(); e.stopPropagation();
      if (!e.repeat) action('reset');
      return;
    }
    if (!driveKeys.has(e.code) && e.code !== 'KeyF') return;
    e.preventDefault(); e.stopPropagation();
    if (!connected || blocked) return;
    if (e.code === 'KeyF') {
      if (!e.repeat) { stop(); send({posture:'toggle'}); }
    } else if (!e.repeat && !keyboardHeld.has(e.code)) {
      keyboardHeld.add(e.code);
      updateHeld();
    }
  }
  function keyup(e) {
    if (!keyboardHeld.delete(e.code)) return;
    updateHeld();
  }
  root.querySelectorAll('[data-key]').forEach(button => {
    button.addEventListener('pointerdown', e => {
      if (!connected || blocked || e.button !== 0) return;
      e.preventDefault();
      button.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, button.dataset.key);
      updateHeld();
    });
    const release = e => { if (pointers.delete(e.pointerId)) updateHeld(); };
    button.addEventListener('pointerup', release);
    button.addEventListener('pointercancel', release);
    button.addEventListener('lostpointercapture', release);
    button.addEventListener('contextmenu', e => e.preventDefault());
  });
  const visibility = () => { if (document.hidden) stop(); };
  const focusin = e => { if (editable(e.target)) stop(); };
  const hintsChange = e => {
    if (e.target instanceof HTMLInputElement && [...(e.target.labels || [])].some(label => label.textContent.trim() === '显示左上角提示')) {
      pendingHints = e.target.checked;
      showHints(pendingHints);
    }
  };
  window.addEventListener('keydown', keydown, true);
  window.addEventListener('keyup', keyup, true);
  window.addEventListener('blur', stop);
  document.addEventListener('visibilitychange', visibility);
  document.addEventListener('focusin', focusin);
  document.addEventListener('change', hintsChange, true);

  function hideFolder(marker, title) {
    if (!marker) return;
    for (let p = marker.parentElement; p && p !== document.body; p = p.parentElement) {
      if (p.firstElementChild?.textContent.trim() === title) p.dataset.pikachuSource = title;
    }
  }
  function stylePanel(marker) {
    if (panel && !document.contains(panel)) panel = null;
    for (let p = marker?.parentElement; p && p !== document.body; p = p.parentElement) {
      if (p.classList.contains('mantine-Paper-root') && p.style.zIndex === '10') {
        panel = p;
        break;
      }
    }
    if (!panel) return;
    panel.dataset.pikachuPanel = '';
    panel.querySelectorAll('.mantine-Paper-root').forEach(p => {
      if (p.firstElementChild?.classList.contains('mantine-Paper-root')) {
        p.dataset.pikachuSection = '';
        if (p.children.length === 3) {
          p.children[1].dataset.pikachuFolderBody = '';
          p.children[2].dataset.pikachuFolderSpacer = '';
        }
      }
    });
    const header = [...panel.querySelectorAll('div')].find(p => p.style.display === 'flex' && p.style.userSelect === 'none');
    if (header) {
      header.dataset.pikachuHeader = '';
      if (!header.querySelector('[data-ui-close]')) {
        const close = document.createElement('button');
        close.type = 'button'; close.dataset.uiClose = '';
        close.textContent = '×'; close.title = '隐藏界面 · Z';
        close.setAttribute('aria-label', '隐藏控制面板和提示');
        close.onmousedown = close.ontouchstart = e => e.stopPropagation();
        close.onclick = e => { e.stopPropagation(); showUI(false); };
        header.append(close);
      }
    }
    panel.querySelectorAll('.mantine-ScrollArea-viewport').forEach(viewport => {
      viewport.firstElementChild?.firstElementChild?.setAttribute('data-pikachu-panel-content', '');
    });
    panel.querySelectorAll('.mantine-ScrollArea-root').forEach(scroll => {
      for (let size = scroll; size && size !== panel; size = size.parentElement) {
        if (size.style.maxHeight) {
          size.dataset.pikachuPanelScroll = '';
          break;
        }
      }
    });
    showHints(hintsVisible);
  }
  function renderStatus(marker) {
    if (marker.dataset.stamp !== stamp) {
      stamp = marker.dataset.stamp;
      lastSeen = performance.now();
      try { state = JSON.parse(marker.dataset.state || '{}'); } catch { state = {}; }
    }
    connected = Boolean(input && lastSeen && performance.now() - lastSeen < 1500);
    blocked = marker.dataset.blocked === '1' || Boolean(state.paused);
    if (!connected || blocked || (generation !== null && generation !== marker.dataset.generation)) stop();
    generation = marker.dataset.generation;
    const vx = Number(marker.dataset.vx || 0), vy = Number(marker.dataset.vy || 0), wz = Number(marker.dataset.wz || 0);
    readout('xy', `vx ${signed(vx)} · vy ${signed(vy)} m/s`);
    readout('yaw', `wz ${signed(wz)} rad/s`);
    readout('posture', state.label || '等待姿态');
    if (pendingHints === state.hints) pendingHints = null;
    showHints(pendingHints ?? state.hints !== false);
    renderSafety();
    if (fsmBody && state.fsm_html && fsmBody.dataset.lastHtml !== state.fsm_html) {
      fsmBody.innerHTML = state.fsm_html;
      fsmBody.dataset.lastHtml = state.fsm_html;
    }
    root.querySelectorAll('[data-key]').forEach(el => { el.disabled = !connected || blocked; });
    const message = !connected ? '连接中断，运动输入已停止。' : state.latched ? `阻尼保护：${state.reason || '已锁存'}。请在面板中明确重置并解除锁存。` : state.error ? `仿真暂停：${state.error}` : '';
    const alert = root.querySelector('[data-alert]');
    alert.hidden = !message; alert.textContent = message;
  }
  function renderSafety() {
    if (safetyMonitor.hidden) return;
    const safety = state.safety;
    safetyMonitor.dataset.stale = String(!connected);
    const status = safetyMonitor.querySelector('[data-safety-status]');
    status.textContent = !connected ? '连接中断 · 读数已过期' : !safety ? '等待读数' : safety.latched ? '阻尼已锁存' : safety.enabled ? '安全检测已开启' : '仅监测 · 自动急停未使能';
    if (!safety) return;
    const stages = safetyMonitor.querySelector('[data-safety-stages]');
    stages.replaceChildren();
    const stageLabels = {pending:'待检', pass:'通过', warning:'注意', trip:'超限'};
    for (const [key, label] of [['health','数据'],['imu','IMU'],['motor','电机'],['output','输出']]) {
      const el = document.createElement('span'), value = safety.stages[key] || 'pending';
      el.dataset.tone = value; el.textContent = `${label} · ${stageLabels[value] || '待检'}`; stages.append(el);
    }
    const rows = safetyMonitor.querySelector('[data-safety-rows]');
    rows.replaceChildren();
    const number = value => Number.isFinite(value) ? Number(value.toFixed(2)).toString() : '—';
    for (const row of safety.rows) {
      const el = document.createElement('div'); el.className = 'sw-safety-row'; el.dataset.rule = row.key;
      const label = document.createElement('span'); label.textContent = `${row.label} · ${row.unit}`;
      const value = document.createElement('b'); value.textContent = number(row.value);
      value.dataset.tone = row.value === null ? 'pending' : row.trip !== null && row.value >= row.trip ? 'trip' : row.value >= row.warning ? 'warning' : 'pass';
      const thresholds = document.createElement('span'); thresholds.textContent = row.trip === null ? `${number(row.warning)} / 仅观察` : `${number(row.warning)} / ${number(row.trip)} / ${number(row.hard)}`;
      el.append(label, value, thresholds);
      if (row.duration !== null) {
        const timer = document.createElement('small'); timer.textContent = `连续 ${number(row.elapsed)} / ${number(row.duration)} s${row.joint ? ` · ${row.joint}` : ''}`; el.append(timer);
      }
      rows.append(el);
    }
    safetyMonitor.querySelector('[data-safety-reason]').textContent = safety.latched ? safety.reason : '当前值与阈值同单位 · 连续超限按仿真时间累计';
  }
  showHints(true);
  const timer = setInterval(() => {
    const marker = document.getElementById('pikachu-keyboard-status');
    const transport = document.getElementById('pikachu-keyboard-transport');
    stylePanel(transport);
    hideFolder(transport, '键盘传输');
    if (!input || !document.contains(input)) {
      const label = [...document.querySelectorAll('label')].find(e => e.textContent.trim() === 'sim2sim keyboard transport');
      input = label?.closest('.mantine-Flex-root')?.querySelector('input') || null;
    }
    if (marker) renderStatus(marker);
    else { connected = false; blocked = true; stop(); renderSafety(); }
    if (connected && !blocked && (held.size || performance.now() < sendUntil)) send();
  }, 100);
  window.__pikachuControlsCleanup = () => {
    stop(); clearInterval(timer);
    window.removeEventListener('keydown', keydown, true);
    window.removeEventListener('keyup', keyup, true);
    window.removeEventListener('blur', stop);
    document.removeEventListener('visibilitychange', visibility);
    document.removeEventListener('focusin', focusin);
    document.removeEventListener('change', hintsChange, true);
    document.querySelectorAll('[data-pikachu-source]').forEach(el => {
      delete el.dataset.pikachuSource;
    });
    panel?.querySelectorAll('[data-ui-close]').forEach(el => el.remove());
    document.querySelectorAll('[data-pikachu-panel], [data-pikachu-section], [data-pikachu-header], [data-pikachu-panel-content], [data-pikachu-panel-scroll], [data-pikachu-folder-body], [data-pikachu-folder-spacer]').forEach(el => {
      for (const key of ['pikachuPanel', 'pikachuSection', 'pikachuHeader', 'pikachuPanelContent', 'pikachuPanelScroll', 'pikachuFolderBody', 'pikachuFolderSpacer', 'uiHidden', 'hudHidden']) delete el.dataset[key];
    });
    root.remove(); style.remove();
  };
})();

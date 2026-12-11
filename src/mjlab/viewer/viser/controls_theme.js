(() => {
  'use strict';
  window.__pikachuPanelThemeCleanup?.();
  const style = document.getElementById('pikachu-controls-theme') || document.createElement('style');
  style.id = 'pikachu-controls-theme';
  style.textContent = __CONTROLS_CSS__;
  document.head.append(style);
  let pending = false;
  function markPanels() {
    pending = false;
    document.querySelectorAll('.mantine-Paper-root').forEach(panel => {
      if (panel.style.zIndex !== '10') return;
      panel.dataset.pikachuPanel = '';
      panel.querySelectorAll('.mantine-Paper-root').forEach(section => {
        if (!section.firstElementChild?.classList.contains('mantine-Paper-root')) return;
        section.dataset.pikachuSection = '';
        if (section.children.length === 3) {
          section.children[1].dataset.pikachuFolderBody = '';
          section.children[2].dataset.pikachuFolderSpacer = '';
        }
      });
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
    });
  }
  const observer = new MutationObserver(() => {
    if (!pending) {
      pending = true;
      requestAnimationFrame(markPanels);
    }
  });
  observer.observe(document.body, {childList: true, subtree: true});
  markPanels();
  window.__pikachuPanelThemeCleanup = () => observer.disconnect();
})();

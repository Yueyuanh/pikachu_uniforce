(() => {
  'use strict';
  window.__mjlabAppearanceCleanup?.();
  let frame = 0, scene = null, before = null, renderer = null, saved = null;
  let settings = null, previousDpr = null, automaticDpr = null;
  let controls = null, savedControls = null;
  const textures = new WeakSet();

  function install() {
    const viewer = window.__viserMutable;
    settings = window.__viserTestpoints?.devSettings;
    if (!viewer?.scene || !viewer.cameraControl || !settings) {
      frame = requestAnimationFrame(install);
      return;
    }
    scene = viewer.scene;
    before = scene.onBeforeRender;
    controls = viewer.cameraControl;
    savedControls = [controls.smoothTime, controls.draggingSmoothTime];
    controls.smoothTime = 0.25;
    controls.draggingSmoothTime = 0.12;
    previousDpr = settings.get().fixedDpr;
    if (previousDpr === null) {
      automaticDpr = window.devicePixelRatio;
      settings.set({fixedDpr: automaticDpr});
    }
    const eye = viewer.camera.position.clone();
    const direction = eye.clone();

    scene.onBeforeRender = function (gl, drawnScene, camera, ...rest) {
      before.call(this, gl, drawnScene, camera, ...rest);
      if (!renderer) {
        renderer = gl;
        saved = [gl.toneMapping, gl.toneMappingExposure, gl.outputColorSpace];
      }
      // mjswan classic: model RGB/texture bytes as written, no extra tone curve.
      gl.toneMapping = 0;
      gl.toneMappingExposure = 1;
      gl.outputColorSpace = 'srgb-linear';
      const anisotropy = Math.min(4, gl.capabilities.getMaxAnisotropy());
      scene.traverse(object => {
        for (const material of (Array.isArray(object.material) ? object.material : [object.material])) {
          const texture = material?.map;
          if (!material?.userData.mjlabAppearance || !texture || textures.has(texture)) continue;
          texture.colorSpace = '';
          texture.magFilter = 1006; // THREE.LinearFilter
          texture.minFilter = 1008; // THREE.LinearMipmapLinearFilter
          texture.anisotropy = anisotropy;
          texture.needsUpdate = true;
          material.needsUpdate = true;
          textures.add(texture);
        }
      });
      const head = viewer.nodeRefFromName['/mjlab_lighting/headlight'];
      head?.traverse(light => {
        if (!light.isDirectionalLight) return;
        camera.getWorldPosition(eye);
        camera.getWorldDirection(direction);
        light.position.copy(eye);
        light.parent.worldToLocal(light.position);
        light.target.position.copy(eye).add(direction);
        light.target.updateMatrixWorld();
        light.updateMatrixWorld();
      });
    };
  }

  function resize() {
    if (settings && automaticDpr !== null && settings.get().fixedDpr === automaticDpr) {
      automaticDpr = window.devicePixelRatio;
      settings.set({fixedDpr: automaticDpr});
    }
  }
  window.addEventListener('resize', resize);
  frame = requestAnimationFrame(install);
  window.__mjlabAppearanceCleanup = () => {
    cancelAnimationFrame(frame);
    window.removeEventListener('resize', resize);
    if (scene) scene.onBeforeRender = before;
    if (controls) [controls.smoothTime, controls.draggingSmoothTime] = savedControls;
    if (renderer) [renderer.toneMapping, renderer.toneMappingExposure, renderer.outputColorSpace] = saved;
    if (settings && automaticDpr !== null && settings.get().fixedDpr === automaticDpr) settings.set({fixedDpr: previousDpr});
  };
})();

(() => {
  'use strict';
  const packet = __SKYBOX_DATA__;
  const state = window.__mjlabSkybox ??= {version: 0, texture: null, frame: 0};
  state.ground = packet.ground;
  state.groundPlanes = packet.ground_planes;
  state.photoHeight = packet.photo_height;
  state.nearDetail = packet.near_detail;
  const photoDerivatives = `
    vec2 mjlabPhotoDerivative(vec2 gradient) {
      // Longitude wraps from 1 to 0. Keep its footprint local at that seam.
      gradient.x -= floor(gradient.x + 0.5);
      return gradient;
    }
  `;
  function status(text, phase) {
    const label = document.getElementById('mjlab-skybox-status');
    if (label) { label.textContent = text; label.dataset.phase = phase; }
  }
  function projectedMaterial(original, origin) {
    const material = original.clone();
    material.map = state.texture;
    material.userData.mjlabAppearance = 'photo-ground';
    const previousCompile = original.onBeforeCompile;
    material.onBeforeCompile = function (shader, renderer) {
      previousCompile.call(this, shader, renderer);
      shader.uniforms.mjlabGroundOrigin = {value: origin};
      shader.uniforms.mjlabDetailMap = {get value() {return state.detailTexture;}};
      shader.uniforms.mjlabNearDetail = {get value() {return state.nearDetail;}};
      shader.vertexShader = 'varying vec3 mjlabGroundPosition;\n' + shader.vertexShader;
      shader.vertexShader = shader.vertexShader.replace('#include <project_vertex>',
        '#include <project_vertex>\nmjlabGroundPosition = (modelMatrix * vec4(transformed, 1.0)).xyz;');
      shader.fragmentShader = photoDerivatives + 'varying vec3 mjlabGroundPosition;\nuniform vec3 mjlabGroundOrigin;\n' + shader.fragmentShader;
      shader.fragmentShader = `uniform sampler2D mjlabDetailMap;
        uniform bool mjlabNearDetail;
        vec2 mjlabHash(vec2 p) {
          return fract(sin(vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)))) * 43758.5453);
        }
        void mjlabPatch(vec2 p, vec2 cell, out vec3 sharp, out vec3 broad) {
          vec2 random = mjlabHash(cell);
          float angle = floor(random.x * 4.0) * 1.57079632679;
          float c = cos(angle), s = sin(angle);
          vec2 uv = vec2(0.5) + mat2(c, -s, s, c) * (p - cell) * 0.35 + (random - 0.5) * 0.1;
          sharp = texture2D(mjlabDetailMap, uv).rgb;
          broad = texture2D(mjlabDetailMap, uv, 5.0).rgb;
        }
        vec3 mjlabDetail(vec2 p) {
          vec2 cell = floor(p), f = smoothstep(0.0, 1.0, fract(p));
          vec3 a, b, c, d, aa, bb, cc, dd;
          mjlabPatch(p, cell, a, aa);
          mjlabPatch(p, cell + vec2(1.0, 0.0), b, bb);
          mjlabPatch(p, cell + vec2(0.0, 1.0), c, cc);
          mjlabPatch(p, cell + vec2(1.0, 1.0), d, dd);
          vec3 sharp = mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
          vec3 broad = mix(mix(aa, bb, f.x), mix(cc, dd, f.x), f.y);
          return clamp(sharp / max(broad, vec3(0.06)), 0.4, 1.8);
        }\n` + shader.fragmentShader;
      shader.fragmentShader = shader.fragmentShader.replace('#include <shadowmap_pars_fragment>',
        '#include <shadowmap_pars_fragment>\n#include <shadowmask_pars_fragment>');
      shader.fragmentShader = shader.fragmentShader.replace('#include <map_fragment>', `
        vec3 photoDirection = normalize(mjlabGroundPosition - mjlabGroundOrigin);
        vec2 photoUv = vec2(atan(photoDirection.z, photoDirection.x) / (2.0 * PI) + 0.5,
          asin(clamp(photoDirection.y, -1.0, 1.0)) / PI + 0.5);
        vec2 photoDx = mjlabPhotoDerivative(dFdx(photoUv));
        vec2 photoDy = mjlabPhotoDerivative(dFdy(photoUv));
        vec3 mjlabPhotoColor = textureGrad(map, photoUv, photoDx, photoDy).rgb;
      `);
      // Preserve the photograph's broad colours, replacing its stretched close-up
      // features with world-anchored detail. Overlapping random patches hide repeats.
      shader.fragmentShader = shader.fragmentShader.replace('#include <opaque_fragment>',
        `vec3 groundColor = mjlabPhotoColor;
        if (mjlabNearDetail) {
          float nearWeight = 1.0 - smoothstep(3.0, 12.0, length(cameraPosition - mjlabGroundPosition));
          if (nearWeight > 0.001) {
            vec3 base = textureGrad(map, photoUv, photoDx * 32.0, photoDy * 32.0).rgb;
            vec3 detail = mjlabDetail((mjlabGroundPosition - mjlabGroundOrigin).xz);
            groundColor = mix(groundColor, clamp(base * detail, 0.0, 1.0), nearWeight);
          }
        }
        outgoingLight = groundColor * mix(0.35, 1.0, getShadowMask());
        #include <opaque_fragment>`);
    };
    material.customProgramCacheKey = () => 'mjlab-near-detail-ground-v2';
    return material;
  }
  function restoreGround(object, entry) {
    object.material = entry.original;
    entry.projected.forEach(material => material.dispose());
    state.groundMeshes.delete(object);
  }
  function syncGround(viewer) {
    const active = Boolean(state.texture && state.ground);
    const seen = new Set();
    const world = viewer.nodeRefFromName['/fixed_bodies'];
    if (!world) return;
    world.updateWorldMatrix(true, false);
    for (const [name, anchor] of Object.entries(state.groundPlanes)) {
      viewer.nodeRefFromName[name]?.traverse(object => {
        let entry = state.groundMeshes.get(object);
        const materials = Array.isArray(object.material) ? object.material : [object.material];
        if (!entry && !materials.some(material => material?.userData.mjlabAppearance === 'ground')) return;
        if (!active) {
          if (entry) restoreGround(object, entry);
          return;
        }
        seen.add(object);
        if (!entry) {
          const origin = viewer.camera.position.clone();
          entry = {original: object.material, origin,
            projected: materials.map(material => projectedMaterial(material, origin))};
          state.groundMeshes.set(object, entry);
          object.material = Array.isArray(entry.original) ? entry.projected : entry.projected[0];
        }
        // Keep the photographic viewpoint fixed in the simulation world.
        entry.origin.set(anchor[0], anchor[1], anchor[2] + state.photoHeight).applyMatrix4(world.matrixWorld);
        for (const material of entry.projected) {
          if (material.map === state.texture) continue;
          material.map = state.texture;
          material.needsUpdate = true;
        }
      });
    }
    for (const [object, entry] of state.groundMeshes) {
      if (!seen.has(object)) restoreGround(object, entry);
    }
  }
  function installSkyShader(viewer) {
    const material = state.material;
    state.skyUniforms = {
      mjlabSkyEnabled: {value: false}, mjlabSkyMap: {value: null},
      mjlabProjectionInverse: {value: viewer.camera.projectionMatrixInverse},
      mjlabCameraWorld: {value: viewer.camera.matrixWorld},
    };
    const previousCompile = material.onBeforeCompile;
    material.onBeforeCompile = function (shader, renderer) {
      previousCompile.call(this, shader, renderer);
      Object.assign(shader.uniforms, state.skyUniforms);
      shader.vertexShader = `varying vec3 mjlabSkyDirection;
        uniform mat4 mjlabProjectionInverse;
        uniform mat4 mjlabCameraWorld;\n` + shader.vertexShader;
      shader.vertexShader = shader.vertexShader.replace(
        'gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);', `
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        vec4 ray = mjlabProjectionInverse * vec4(gl_Position.xy / gl_Position.w, 1.0, 1.0);
        mjlabSkyDirection = mat3(mjlabCameraWorld) * ray.xyz;
      `);
      shader.fragmentShader = photoDerivatives + `varying vec3 mjlabSkyDirection;
        uniform bool mjlabSkyEnabled;
        uniform sampler2D mjlabSkyMap;\n` + shader.fragmentShader;
      shader.fragmentShader = shader.fragmentShader.replace('vec4 color = texture(colorMap, vUv);', `
        vec4 color;
        if (mjlabSkyEnabled) {
          vec3 direction = normalize(mjlabSkyDirection);
          vec2 uv = vec2(atan(direction.z, direction.x) / 6.28318530718 + 0.5,
            asin(clamp(direction.y, -1.0, 1.0)) / 3.14159265359 + 0.5);
          color = textureGrad(mjlabSkyMap, uv,
            mjlabPhotoDerivative(dFdx(uv)), mjlabPhotoDerivative(dFdy(uv)));
        } else {
          color = texture(colorMap, vUv);
        }
      `);
    };
    material.customProgramCacheKey = () => 'mjlab-direct-sky-v2';
    material.needsUpdate = true;
  }
  function replace(texture, detailTexture, viewer) {
    if (!state.scene) {
      state.scene = viewer.scene;
      state.material = viewer.backgroundMaterial;
      state.visible = state.material.visible;
      state.enabled = state.material.uniforms.enabled.value;
      state.groundMeshes = new Map();
      installSkyShader(viewer);
      const before = viewer.scene.onBeforeRender;
      viewer.scene.onBeforeRender = function (...args) {
        before.apply(this, args);
        syncGround(viewer);
      };
    }
    const old = state.texture, oldDetail = state.detailTexture;
    state.texture = texture;
    state.detailTexture = detailTexture;
    state.skyUniforms.mjlabSkyMap.value = texture;
    state.skyUniforms.mjlabSkyEnabled.value = Boolean(texture);
    state.material.visible = texture ? true : state.visible;
    state.material.uniforms.enabled.value = texture ? true : state.enabled;
    syncGround(viewer);
    old?.dispose();
    oldDetail?.dispose();
  }
  // Settings arrive without any image data. Keep an in-flight decode alive.
  if (packet.reuse) {
    if (state.scene) syncGround(window.__viserMutable);
    if (state.texture?.name === `mjlab-skybox:${packet.name}`) {
      status(packet.name + (state.ground ? ' · 天空球地面' : ''), 'ready');
    } else if (packet.name !== '纯黑') {
      status(`正在准备 ${packet.name}…`, 'loading');
    }
    return;
  }
  const version = ++state.version;
  cancelAnimationFrame(state.frame);
  if (packet.uri && state.texture?.name === `mjlab-skybox:${packet.name}`) {
    syncGround(window.__viserMutable);
    status(packet.name + (state.ground ? ' · 天空球地面' : ''), 'ready');
    return;
  }
  let image = null, detailImage = null;
  if (packet.uri) {
    status(`正在加载 ${packet.name}…`, 'loading');
    image = new Image();
    image.onerror = () => {
      if (version !== state.version) return;
      const viewer = window.__viserMutable;
      if (viewer?.scene && viewer.backgroundMaterial) replace(null, null, viewer);
      status('环境图片解码失败，请重新选择', 'error');
    };
    image.src = packet.uri;
    detailImage = new Image();
    detailImage.onerror = image.onerror;
    detailImage.src = packet.detail_uri;
  }
  function install() {
    if (version !== state.version) return;
    const viewer = window.__viserMutable;
    const sample = viewer?.backgroundMaterial?.uniforms.colorMap.value;
    if (!viewer?.scene || !viewer.backgroundMaterial || !sample ||
        (image && (!image.complete || !detailImage.complete))) {
      state.frame = requestAnimationFrame(install);
      return;
    }
    if (image && (!image.naturalWidth || !detailImage.naturalWidth)) return;
    if (!image) {
      replace(null, null, viewer);
      status(packet.error || (state.ground ? '纯黑 · 地面使用蓝色棋盘格' : '纯黑'), packet.error ? 'error' : 'ready');
      return;
    }
    // Reuse Viser's own Three.js Texture class, so no second engine or CDN is
    // needed. The native black image supplies an ordinary image Texture.
    const texture = new sample.constructor(image);
    // Direct sampler2D rendering avoids a second panorama-to-cubemap conversion.
    texture.colorSpace = ''; // Preserve photo RGB with the classic linear output.
    texture.wrapS = 1000; // RepeatWrapping: interpolate across the longitude seam.
    texture.needsUpdate = true;
    texture.name = `mjlab-skybox:${packet.name}`;
    const detailTexture = new sample.constructor(detailImage);
    detailTexture.colorSpace = '';
    detailTexture.wrapS = detailTexture.wrapT = 1002; // MirroredRepeatWrapping
    detailTexture.anisotropy = 4;
    detailTexture.needsUpdate = true;
    detailTexture.name = `mjlab-ground-detail:${packet.name}`;
    replace(texture, detailTexture, viewer);
    status(packet.name + (state.ground ? ' · 天空球地面' : ''), 'ready');
  }
  state.frame = requestAnimationFrame(install);
})();

"""Model-derived ground appearance for the shared Viser scene."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from PIL import Image
from trimesh.exchange.gltf import export_glb
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial
from viser import _messages


def configure_scene_appearance(
  server, model: mujoco.MjModel, data: mujoco.MjData
) -> None:
  """Use the model's diffuse/ambient light budget, as mjswan classic does."""
  server.scene.set_background_image(np.zeros((2, 2, 3), dtype=np.uint8), format="png")
  server.scene.configure_default_lights(enabled=False)
  server.scene.configure_environment_map(hdri=None, environment_intensity=0.0)
  mujoco.mj_camlight(model, data)
  ambient = np.zeros(3)

  def light_color(rgb):
    peak = float(np.max(rgb))
    linear = np.asarray(rgb) / peak if peak > 0 else np.zeros(3)
    # Viser reads its integer colors as sRGB; MuJoCo light RGB is linear.
    srgb = np.where(
      linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055
    )
    return tuple(np.rint(srgb * 255).astype(int)), peak * np.pi

  for i in range(model.nlight):
    if not model.light_active[i]:
      continue
    ambient += model.light_ambient[i]
    color, intensity = light_color(model.light_diffuse[i])
    name = f"/mjlab_lighting/model_{i}"
    kind = model.light_type[i]
    if kind == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL:
      # Viser's cascaded light points from this position towards the origin.
      server.scene.add_light_directional(
        name,
        color=color,
        intensity=intensity,
        position=-data.light_xdir[i] * 50,
        cast_shadow=bool(model.light_castshadow[i]),
      )
    elif kind in (
      mujoco.mjtLightType.mjLIGHT_POINT,
      mujoco.mjtLightType.mjLIGHT_SPOT,
    ):
      attenuation = model.light_attenuation[i]
      kwargs = dict(
        color=color,
        intensity=intensity,
        position=data.light_xpos[i],
        distance=float(model.light_range[i]),
        decay=2.0 if attenuation[2] > 0 else 1.0 if attenuation[1] > 0 else 0.0,
      )
      if kind == mujoco.mjtLightType.mjLIGHT_SPOT:
        server.scene.add_light_spot(
          name,
          **kwargs,
          direction=tuple(data.light_xdir[i]),
          angle=float(np.deg2rad(model.light_cutoff[i])),
          cast_shadow=bool(model.light_castshadow[i]),
        )
      else:
        server.scene.add_light_point(name, **kwargs)
  headlight = model.vis.headlight
  if headlight.active:
    ambient += headlight.ambient
    color, intensity = light_color(headlight.diffuse)
    server.scene.add_light_directional(
      "/mjlab_lighting/headlight", color=color, intensity=intensity
    )
  color, intensity = light_color(ambient)
  server.scene.add_light_ambient(
    "/mjlab_lighting/ambient", color=color, intensity=intensity
  )

  script = Path(__file__).with_suffix(".js").read_text()

  def install(client):
    client._websock_connection.queue_message(
      _messages.RunJavascriptMessage(source=script)
    )

  server.on_client_connect(install)
  for client in server.get_clients().values():
    install(client)


def plane_mesh(
  model: mujoco.MjModel, geom_id: int
) -> tuple[trimesh.Trimesh, np.ndarray]:
  """MuJoCo planar UV mapping; return whole texture periods for recentring."""
  size = model.geom_size[geom_id, :2]
  mat = int(model.geom_matid[geom_id])
  repeat = model.mat_texrepeat[mat] if mat >= 0 else np.ones(2)
  uniform = mat >= 0 and bool(model.mat_texuniform[mat])
  scale = repeat / np.where((size > 0) & (not uniform), size, 1.0)
  step = np.where(size > 0, 0.0, 2.0 / np.maximum(scale, 1e-6))
  half = np.where(size > 0, size, max(50.0, model.vis.map.zfar * model.stat.extent))
  vertices = np.array(
    [
      [-half[0], -half[1], 0],
      [half[0], -half[1], 0],
      [half[0], half[1], 0],
      [-half[0], half[1], 0],
    ]
  )
  mesh = trimesh.Trimesh(vertices=vertices, faces=[[0, 1, 2], [0, 2, 3]], process=False)
  rgba = (model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[geom_id]).copy()
  material = PBRMaterial(
    baseColorFactor=(rgba * 255).astype(np.uint8),
    metallicFactor=0.0,
    roughnessFactor=0.55,
    alphaMode="BLEND" if rgba[3] < 0.995 else "OPAQUE",
    doubleSided=True,
  )
  tex = -1
  if mat >= 0:
    for role in (
      mujoco.mjtTextureRole.mjTEXROLE_RGB,
      mujoco.mjtTextureRole.mjTEXROLE_RGBA,
    ):
      tex = int(model.mat_texid[mat, role])
      if tex >= 0:
        break
  if tex >= 0 and model.tex_type[tex] == mujoco.mjtTexture.mjTEXTURE_2D:
    w, h, channels = (
      int(model.tex_width[tex]),
      int(model.tex_height[tex]),
      int(model.tex_nchannel[tex]),
    )
    start = int(model.tex_adr[tex])
    pixels = model.tex_data[start : start + w * h * channels].reshape(h, w, channels)
    image = Image.fromarray(np.flipud(pixels).squeeze())
    material.baseColorTexture = image
    # The image is flipped above; match MuJoCo's object-plane coordinates.
    uv = vertices[:, :2] * scale * np.array([0.5, -0.5]) - 0.5
    mesh.visual = TextureVisuals(uv=uv, material=material)
  else:
    mesh.visual = TextureVisuals(material=material)
  return mesh, step


def plane_glb(mesh: trimesh.Trimesh) -> bytes:
  """Filtered checker edges and restrained highlights under model lighting."""

  def sampling(tree):
    tree["samplers"] = [
      {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}
    ]
    for texture in tree.get("textures", []):
      texture["sampler"] = 0
    tree.setdefault("extensionsUsed", []).append("KHR_materials_specular")
    for material in tree.get("materials", []):
      material.setdefault("extras", {})["mjlabAppearance"] = "ground"
      material.setdefault("extensions", {})["KHR_materials_specular"] = {
        "specularFactor": 0.1
      }

  return export_glb(trimesh.Scene(mesh), tree_postprocessor=sampling)


def matte_glb(data: bytes) -> bytes:
  """Set explicit nonmetallic body materials, preserving mesh/texture buffers.

  Vertex-colored exports often omit the material entirely; glTF then defaults
  to metallicFactor=1.0, which makes even an unpainted primitive look metallic.
  """
  length = struct.unpack_from("<I", data, 12)[0]
  tree = json.loads(data[20 : 20 + length])
  materials = tree.setdefault("materials", [])
  default_id = None
  for mesh in tree.get("meshes", []):
    for primitive in mesh["primitives"]:
      if "material" not in primitive:
        if default_id is None:
          default_id = len(materials)
          materials.append({})
        primitive["material"] = default_id
  for material in materials:
    material.setdefault("extras", {})["mjlabAppearance"] = "body"
    pbr = material.setdefault("pbrMetallicRoughness", {})
    pbr["metallicFactor"] = 0.0
    pbr["roughnessFactor"] = 1.0
  chunk = json.dumps(tree, separators=(",", ":")).encode()
  chunk += b" " * (-len(chunk) % 4)
  buffers = data[20 + length :]
  return (
    struct.pack("<4sII", b"glTF", 2, 20 + len(chunk) + len(buffers))
    + struct.pack("<I4s", len(chunk), b"JSON")
    + chunk
    + buffers
  )

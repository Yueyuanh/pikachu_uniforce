"""Optional local photographic skies for the two sim2sim viewers."""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from viser import _messages

FACES = ("posx", "negx", "posy", "negy", "posz", "negz")
BLACK = "纯黑"
CHECKER = "原始蓝色棋盘格"
PHOTO_GROUND = "天空球地面"
MIRAMAR_FACES = ("rt", "lf", "up", "dn", "bk", "ft")


def _face_paths(folder: Path) -> tuple[Path, ...]:
  jpeg = tuple(folder / f"{face}.jpg" for face in FACES)
  if all(path.is_file() for path in jpeg):
    return jpeg
  return tuple(folder / f"miramar_{face}.tga" for face in MIRAMAR_FACES)


def _face_image(path: Path) -> Image.Image:
  with Image.open(path) as image:
    result = image.convert("RGB")
  # Miramar's polar faces use the Quake sky orientation.
  if path.name == "miramar_up.tga":
    return result.transpose(Image.Transpose.ROTATE_90)
  if path.name == "miramar_dn.tga":
    return result.transpose(Image.Transpose.ROTATE_270)
  return result


def discover_skies(root: Path) -> dict[str, Path]:
  """Only offer complete six-face sets; an absent library is optional."""
  if not root.is_dir():
    return {}
  return {
    ("Miramar" if folder.name == "envmap_miramar" else folder.name): folder
    for folder in sorted(root.iterdir())
    if folder.is_dir() and all(path.is_file() for path in _face_paths(folder))
  }


def panorama(folder: Path, width: int = 4096) -> Image.Image:
  """Resample +Y-up cube faces into a 2:1 equirectangular image.

  Longitude runs -pi..pi (+X at the centre), latitude north..south. These
  match Three.js EquirectangularReflectionMapping with a flipped image upload.
  Work in strips to bound the temporary projection/sampling arrays.
  """
  faces = []
  for path in _face_paths(folder):
    image = _face_image(path)
    if image.width != image.height:
      raise ValueError("天空图片必须为正方形")
    faces.append(np.asarray(image))
  if any(face.shape != faces[0].shape for face in faces):
    raise ValueError("六张天空图片的尺寸必须一致")
  height = width // 2
  result = np.empty((height, width, 3), dtype=np.uint8)
  longitude = ((np.arange(width, dtype=np.float32) + 0.5) / width - 0.5) * 2 * np.pi
  for row in range(0, height, 128):
    end = min(row + 128, height)
    latitude = (0.5 - (np.arange(row, end, dtype=np.float32) + 0.5) / height) * np.pi
    x = np.cos(latitude[:, None]) * np.cos(longitude)
    y = np.broadcast_to(np.sin(latitude[:, None]), x.shape)
    z = np.cos(latitude[:, None]) * np.sin(longitude)
    axis = np.argmax(np.stack((np.abs(x), np.abs(y), np.abs(z))), axis=0)
    coordinates = ((-z, -y), (z, -y), (x, z), (x, -z), (x, -y), (-x, -y))
    for i, (face, (u, v)) in enumerate(zip(faces, coordinates, strict=True)):
      component = (x, y, z)[i // 2]
      mask = (axis == i // 2) & ((component >= 0) if i % 2 == 0 else (component < 0))
      scale = np.abs(component[mask])
      px = np.clip(
        (u[mask] / scale + 1) * 0.5 * (face.shape[1] - 1), 0, face.shape[1] - 1
      )
      py = np.clip(
        (v[mask] / scale + 1) * 0.5 * (face.shape[0] - 1), 0, face.shape[0] - 1
      )
      x0, y0 = px.astype(int), py.astype(int)
      x1, y1 = (
        np.minimum(x0 + 1, face.shape[1] - 1),
        np.minimum(y0 + 1, face.shape[0] - 1),
      )
      dx, dy = (px - x0)[:, None], (py - y0)[:, None]
      result[row:end][mask] = np.rint(
        face[y0, x0] * (1 - dx) * (1 - dy)
        + face[y0, x1] * dx * (1 - dy)
        + face[y1, x0] * (1 - dx) * dy
        + face[y1, x1] * dx * dy
      ).astype(np.uint8)
  return Image.fromarray(result)


def _cached_jpeg(folder: Path, *, detail: bool = False) -> bytes:
  """Cache derived JPEGs outside the repository, with source metadata in COM."""
  kind = "ground_1024" if detail else "panorama_4096"
  paths = _face_paths(folder)
  sources = tuple(zip(FACES, paths, strict=True))
  if detail:
    sources = (sources[3],)
  signature = json.dumps(
    [
      1,
      str(folder.resolve()),
      kind,
      [(name, (s := path.stat()).st_size, s.st_mtime_ns) for name, path in sources],
    ]
  ).encode()
  cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
  cache = cache_root / "mjlab" / "skyboxes" / f"{folder.name}_{kind}.jpg"
  try:
    payload = cache.read_bytes()
    with Image.open(io.BytesIO(payload)) as image:
      if image.info.get("comment") == signature:
        return payload
  except (OSError, ValueError):
    pass
  if detail:
    image = _face_image(paths[3]).resize((1024, 1024), Image.Resampling.LANCZOS)
  else:
    image = panorama(folder)
  buffer = io.BytesIO()
  image.save(buffer, format="JPEG", quality=93, comment=signature)
  payload = buffer.getvalue()
  temporary: Path | None = None
  try:
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as handle:
      temporary = Path(handle.name)
      handle.write(payload)
    temporary.replace(cache)
  except OSError:
    pass  # A read-only cache must not prevent viewing the original photographs.
  finally:
    if temporary is not None:
      temporary.unlink(missing_ok=True)
  return payload


@lru_cache(maxsize=2)
def sky_data_uri(folder: Path) -> str:
  """Keep at most two encoded panoramas in host memory; share with the floor."""
  return "data:image/jpeg;base64," + base64.b64encode(_cached_jpeg(folder)).decode()


@lru_cache(maxsize=2)
def ground_detail_uri(folder: Path) -> str:
  """Reuse the downward photograph for close-up, world-anchored surface detail."""
  return (
    "data:image/jpeg;base64,"
    + base64.b64encode(_cached_jpeg(folder, detail=True)).decode()
  )


class SkyboxControls:
  def __init__(
    self,
    server,
    root: Path | None = None,
    *,
    ground_planes: dict[str, tuple[float, float, float]] | None = None,
  ) -> None:
    if root is None:
      library = Path(__file__).resolve().parents[5] / "skybox"
      self.skies = discover_skies(library / "field-skyboxes")
      self.skies.update(discover_skies(library))
    else:
      self.skies = discover_skies(root)
    self.ground_planes = ground_planes or {}
    self.server = server
    self._script_template = Path(__file__).with_suffix(".js").read_text()
    self._lock = threading.Lock()
    self._conversion_lock = threading.Lock()
    self._name = BLACK
    self._uri: str | None = None
    self._detail_uri: str | None = None
    self._error = ""
    with server.gui.add_folder("天空背景", expand_by_default=False):
      self.selection = server.gui.add_dropdown(
        "背景", options=(BLACK, *self.skies), initial_value=BLACK
      )
      self.ground_mode = server.gui.add_dropdown(
        "地面外观",
        options=(CHECKER, PHOTO_GROUND),
        initial_value=CHECKER,
        disabled=not self.ground_planes,
        hint="整张照片连续投影到地面；蓝色棋盘格为默认外观。",
      )
      self.photo_height = server.gui.add_number(
        "照片高度（米）",
        initial_value=1.6,
        min=0.2,
        max=10.0,
        step=0.1,
        visible=False,
        hint="按照片拍摄时镜头离地高度估算；数字越大，照片地面的覆盖范围越大。",
      )
      self.near_detail = server.gui.add_checkbox(
        "近景地面细节",
        initial_value=True,
        visible=False,
        hint="近处显示固定在地面上的表面细节，远处保留连续照片；关闭后使用原始照片投影。",
      )
      server.gui.add_html(
        '<small id="mjlab-skybox-status" role="status" aria-live="polite">'
        + ("纯黑" if self.skies else "未找到本地天空素材，使用纯黑")
        + '</small><details class="pikachu-help"><summary>天空说明</summary><p>'
        '近景细节与连续远景共同显示，地面接收阴影；素材中的建筑与远景仍无三维深度。Field 照片：<a href="https://www.humus.name/" target="_blank" rel="noreferrer">'
        'Emil Persson / Humus</a> · <a href="https://creativecommons.org/licenses/by/3.0/" '
        'target="_blank" rel="noreferrer">CC BY 3.0</a>。Miramar：'
        '<a href="https://www.zfight.com/" target="_blank" rel="noreferrer">'
        "Jockum Skoglund / hipshot</a>；原作者允许修改并要求署名。六面图片转换为全景；"
        "Miramar 下半球为近似纯色，可搭配蓝色棋盘格。</p></details>"
      )

    self.selection.on_update(self._update_sky)
    self.ground_mode.on_update(self._update_settings)
    self.photo_height.on_update(self._update_settings)
    self.near_detail.on_update(self._update_settings)
    server.on_client_connect(self._on_connect)
    for client in server.get_clients().values():
      self._on_connect(client)

  def _on_connect(self, client) -> None:
    with self._lock:
      self._send(client)

  def _update_settings(self, _event) -> None:
    with self._lock:
      self.photo_height.visible = bool(
        self.ground_planes
        and self.selection.value != BLACK
        and self.ground_mode.value == PHOTO_GROUND
      )
      self.near_detail.visible = self.photo_height.visible
      for client in self.server.get_clients().values():
        self._send(client, reuse=True)

  def _update_sky(self, event) -> None:
    self._update_settings(event)
    name = self.selection.value
    if name == BLACK:
      with self._lock:
        if self.selection.value != BLACK:
          return
        self._name, self._uri, self._detail_uri, self._error = BLACK, None, None, ""
        for client in self.server.get_clients().values():
          self._send(client)
      return
    # Only image conversions serialize; small settings updates remain responsive.
    with self._conversion_lock:
      if name != self.selection.value:
        return
      try:
        uri = sky_data_uri(self.skies[name])
        detail_uri = ground_detail_uri(self.skies[name])
        error = ""
      except (OSError, ValueError) as exc:
        uri, detail_uri, error = None, None, f"天空加载失败：{exc}"
      with self._lock:
        if name != self.selection.value:
          return
        self._name, self._uri, self._detail_uri, self._error = (
          name,
          uri,
          detail_uri,
          error,
        )
        if error:
          self.photo_height.visible = False
          self.near_detail.visible = False
        for client in self.server.get_clients().values():
          self._send(client)

  def _make_script(self, reuse: bool = False) -> str:
    name = self.selection.value if reuse else self._name
    return self._script_template.replace(
      "__SKYBOX_DATA__",
      json.dumps(
        {
          "name": BLACK if self._error and name == self._name else name,
          "uri": self._uri if not reuse else None,
          "detail_uri": self._detail_uri if not reuse else None,
          "reuse": reuse,
          "error": self._error if name == self._name else "",
          "ground": bool(self.ground_planes and self.ground_mode.value == PHOTO_GROUND),
          "ground_planes": self.ground_planes,
          "photo_height": float(self.photo_height.value),
          "near_detail": self.near_detail.value,
        }
      ),
    )

  def _send(self, client, *, reuse: bool = False) -> None:
    client._websock_connection.queue_message(
      _messages.RunJavascriptMessage(source=self._make_script(reuse))
    )

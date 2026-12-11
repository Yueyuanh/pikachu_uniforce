"""Shared floating control-panel appearance for every Viser entry point."""

import json
from pathlib import Path
from weakref import WeakSet

import viser
from viser import _messages

_INSTALLED: WeakSet[viser.ViserServer] = WeakSet()


def install_controls_theme(server: viser.ViserServer) -> None:
  if server in _INSTALLED:
    return
  _INSTALLED.add(server)
  server.gui.configure_theme(control_layout="floating", control_width="large")
  path = Path(__file__)
  css = path.with_name("sim2sim_controls.css").read_text()
  css += "\n" + path.with_suffix(".css").read_text()
  script = (
    path.with_suffix(".js").read_text().replace("__CONTROLS_CSS__", json.dumps(css))
  )

  @server.on_client_connect
  def _install(client: viser.ClientHandle) -> None:
    client._websock_connection.queue_message(
      _messages.RunJavascriptMessage(source=script)
    )

  for client in server.get_clients().values():
    _install(client)

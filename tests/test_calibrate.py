import torch

from pikachu_uniforce.calibrate import Windows


def test_reset_blocks_history_windows_and_labels_end_of_interval():
  x = torch.arange(25.0).unsqueeze(-1)
  labels = x * 2
  valid = torch.ones(25, dtype=torch.bool)
  valid[2] = False
  data = [dict(x=x, y=labels, valid=valid)]
  windows = Windows(data, torch.zeros(1), torch.ones(1))
  assert windows.indices[0] == (0, 22)
  history, label = windows[0]
  assert history[0, 0] == 3
  assert history[-1, 0] == 22
  assert label[0] == 44

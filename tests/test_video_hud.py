import numpy as np
from PIL import ImageFont

from pikachu_uniforce.video_hud import ForceHUD


def test_hud_keeps_frame_size_and_force_data_unchanged():
  hud = object.__new__(ForceHUD)
  hud.mode, hud.source = "crawl", "estimated"
  hud.font = ImageFont.load_default(size=15)
  sample = dict(
    force_h_N=[3.0, 4.0, 0.0],
    estimated_force_h_N=[2.0, 3.0, 0.0],
    input_velocity=[0.12, 0.05, 0.0],
    truth_target_velocity=[0.2, 0.0, 0.0],
    measured_velocity=[0.1, 0.0, 0.0],
    force_interval_s=[2.0, 2.02],
    body="base_link",
  )
  image = np.full((720, 1280, 3), 127, dtype=np.uint8)
  result = hud.frame(image, sample)
  assert result.shape == image.shape
  assert np.array_equal(result[300:], image[300:])
  assert not np.array_equal(result[:220, :400], image[:220, :400])
  assert sample["force_h_N"] == [3.0, 4.0, 0.0]

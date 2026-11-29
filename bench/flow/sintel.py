"""
MPI-Sintel training set: scenes, consecutive pairs, .flo files and resizing.

Layout (the official MPI-Sintel-complete archive): <root>/training/<pass>/<scene>/frame_0001.png,
and <root>/training/flow/<scene>/frame_0001.flo, the flow from frame i to frame i + 1.
23 scenes, 1064 frames, 1041 consecutive pairs per pass.

Resizing is bilinear with pixel centres at half-integer positions (as OpenCV's INTER_LINEAR and
PyTorch's interpolate with align_corners=False), without antialiasing, for the images and for
the ground-truth flow alike. The resized flow is then scaled by (new width / old width,
new height / old height) so that it stays in pixels of the new size.
"""

from pathlib import Path

import numpy as np

PASSES = ('clean', 'final')
NATIVE = (436, 1024)                  # height, width of every Sintel frame
FLO_TAG = 202021.25

# Fixed subset for CPU timing (6 scenes)
TIMING_SCENES = ('alley_2', 'ambush_5', 'bandage_1', 'cave_4', 'market_2', 'temple_2')


def parse_res(text):
    """Return (height, width) for '640x480' (width x height) or None for 'native'."""
    if text == 'native':
        return None
    width, height = (int(v) for v in text.lower().split('x'))
    return height, width


def list_scenes(root, pass_name):
    """Return the sorted scene names of a pass."""
    folder = Path(root) / 'training' / pass_name
    if not folder.is_dir():
        raise FileNotFoundError('no Sintel pass folder at {}'.format(folder))
    return sorted(p.name for p in folder.iterdir() if p.is_dir())


def scene_frames(root, pass_name, scene):
    """Return the sorted frame paths of a scene."""
    return sorted((Path(root) / 'training' / pass_name / scene).glob('frame_*.png'))


def scene_flows(root, scene):
    """Return the sorted ground-truth flow paths of a scene (one per consecutive pair)."""
    return sorted((Path(root) / 'training' / 'flow' / scene).glob('frame_*.flo'))


def read_flo(path):
    """Read a Middlebury .flo file into an (H, W, 2) float32 array."""
    with open(path, 'rb') as stream:
        tag = np.frombuffer(stream.read(4), '<f4')[0]
        if tag != np.float32(FLO_TAG):
            raise ValueError('{} is not a .flo file (tag {})'.format(path, tag))
        width, height = np.frombuffer(stream.read(8), '<i4')
        data = np.frombuffer(stream.read(), '<f4', count=int(width) * int(height) * 2)
    return data.reshape(int(height), int(width), 2).astype(np.float32)


def write_flo(path, flow):
    """Write an (H, W, 2) flow as a Middlebury .flo file."""
    flow = np.asarray(flow, np.float32)
    height, width = flow.shape[:2]
    with open(path, 'wb') as stream:
        np.array([FLO_TAG], '<f4').tofile(stream)
        np.array([width, height], '<i4').tofile(stream)
        flow.astype('<f4').tofile(stream)


def read_png(path):
    """Read an image as (H, W, 3) uint8 RGB (needs Pillow)."""
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'), np.uint8).copy()


def _axis(n_in, n_out):
    """Return the two source indices and the weight of the second, per output index."""
    pos = (np.arange(n_out, dtype=np.float64) + 0.5) * (n_in / n_out) - 0.5
    pos = np.clip(pos, 0.0, n_in - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, n_in - 1)
    return lo, hi, (pos - lo).astype(np.float32)


def resize_bilinear(array, height, width):
    """Resize an (H, W[, C]) array bilinearly to (height, width), float32 output."""
    array = np.asarray(array, np.float32)
    y0, y1, wy = _axis(array.shape[0], height)
    x0, x1, wx = _axis(array.shape[1], width)
    extra = (None,) * (array.ndim - 2)
    wy = wy[(slice(None), None) + extra]
    wx = wx[(None, slice(None)) + extra]
    top = array[y0][:, x0] * (1 - wx) + array[y0][:, x1] * wx
    bottom = array[y1][:, x0] * (1 - wx) + array[y1][:, x1] * wx
    return top * (1 - wy) + bottom * wy


def resize_image(rgb, height, width):
    """Resize an (H, W, 3) uint8 image bilinearly; rounded back to uint8."""
    if rgb.shape[:2] == (height, width):
        return rgb
    return np.clip(np.rint(resize_bilinear(rgb, height, width)), 0, 255).astype(np.uint8)


def resize_flow(flow, height, width):
    """Resize a flow bilinearly and scale it into pixels of the new size."""
    h_in, w_in = flow.shape[:2]
    if (h_in, w_in) == (height, width):
        return np.asarray(flow, np.float32)
    out = resize_bilinear(flow, height, width)
    out[..., 0] *= width / w_in
    out[..., 1] *= height / h_in
    return out


def load_scene(root, pass_name, scene, size=None):
    """
    Return (frames, flows) of a scene: len(frames) == len(flows) + 1.

    size is (height, width) or None for the native size. Frames are uint8 RGB, flows float32
    in pixels of that size.
    """
    frame_paths = scene_frames(root, pass_name, scene)
    flow_paths = scene_flows(root, scene)
    if len(frame_paths) != len(flow_paths) + 1:
        raise ValueError('{}: {} frames but {} flows'.format(
            scene, len(frame_paths), len(flow_paths)))
    frames, flows = [], []
    for path in frame_paths:
        rgb = read_png(path)
        frames.append(resize_image(rgb, *size) if size else rgb)
    for path in flow_paths:
        flow = read_flo(path)
        flows.append(resize_flow(flow, *size) if size else flow)
    return frames, flows

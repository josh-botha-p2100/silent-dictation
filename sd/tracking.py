"""What the camera sees, drawn so you can watch it work: green face-mesh lines (lip outline
bright, face and eyes faint), the box the lip model actually reads, the mouth patch it gets,
and how far your head is turned. Used by the dictation preview and the training window."""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .config import ROOT
from .engine import head_turn

# The lip model's reference face (same file and points as pipelines/.../video_process.py):
# right eye, left eye, nose tip, mouth centre in a 256 x 256 frame.
_REF = np.load(os.path.join(ROOT, "pipelines", "detectors", "mediapipe", "20words_mean_face.npy"))
STABLE = np.vstack([_REF[36:42].mean(0), _REF[42:48].mean(0), _REF[31:36].mean(0), _REF[48:68].mean(0)])
HALF = 48  # the model reads a 96 x 96 patch around the mouth

LIP = (74, 222, 128, 255)
FACE = (74, 222, 128, 110)
BOX = (255, 255, 255, 230)


class Mesh:
    """MediaPipe face mesh (468 points) for drawing only; the lip model does not use it."""

    def __init__(self):
        import mediapipe as mp

        c = mp.solutions.face_mesh_connections
        self.lips = list(c.FACEMESH_LIPS)
        self.faint = list(c.FACEMESH_FACE_OVAL | c.FACEMESH_LEFT_EYE | c.FACEMESH_RIGHT_EYE
                          | c.FACEMESH_LEFT_EYEBROW | c.FACEMESH_RIGHT_EYEBROW)
        self.mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                                    refine_landmarks=False, min_detection_confidence=0.5,
                                                    min_tracking_confidence=0.5)

    def points(self, rgb):
        res = self.mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        h, w = rgb.shape[:2]
        return np.array([[p.x * w, p.y * h] for p in res.multi_face_landmarks[0].landmark], dtype=np.float32)


def mouth_transform(kp):
    """Affine map from the camera image to the model's reference face, as the lip model does it."""
    if kp is None:
        return None
    t = cv2.estimateAffinePartial2D(np.asarray(kp, np.float32), STABLE.astype(np.float32), method=cv2.LMEDS)[0]
    return t


def mouth_box(kp):
    """Corners (in image pixels) of the patch the lip model reads."""
    t = mouth_transform(kp)
    if t is None:
        return None
    m = t @ np.array([kp[3][0], kp[3][1], 1.0])
    corners = np.array([[m[0] - HALF, m[1] - HALF], [m[0] + HALF, m[1] - HALF],
                        [m[0] + HALF, m[1] + HALF], [m[0] - HALF, m[1] + HALF]])
    inv = cv2.invertAffineTransform(t)
    return np.hstack([corners, np.ones((4, 1))]) @ inv.T


def mouth_patch(grey, kp):
    """The 96 x 96 grey patch the lip model gets from this frame."""
    t = mouth_transform(kp)
    if t is None:
        return None
    warped = cv2.warpAffine(grey, t, (256, 256))
    m = t @ np.array([kp[3][0], kp[3][1], 1.0])
    x, y = int(round(m[0])), int(round(m[1]))
    patch = warped[max(0, y - HALF):y + HALF, max(0, x - HALF):x + HALF]
    return patch if patch.size else None


def draw(rgb, mesh_pts, kp, mesh, size, mirror=True):
    """Camera frame with the tracking drawn on, resized to `size` (w, h), mirrored like a
    selfie view. `kp` and `mesh_pts` are in `rgb` pixel coordinates."""
    img = Image.fromarray(rgb).convert("RGB")
    d = ImageDraw.Draw(img, "RGBA")
    scale = max(1, img.width // 320)
    if mesh_pts is not None and mesh is not None:
        for a, b in mesh.faint:
            d.line([tuple(mesh_pts[a]), tuple(mesh_pts[b])], fill=FACE, width=scale)
        for a, b in mesh.lips:
            d.line([tuple(mesh_pts[a]), tuple(mesh_pts[b])], fill=LIP, width=2 * scale)
    if kp is not None:
        box = mouth_box(kp)
        if box is not None:
            d.polygon([tuple(p) for p in box], outline=BOX, width=2 * scale)
        for x, y in kp:
            r = 3 * scale
            d.ellipse([x - r, y - r, x + r, y + r], fill=LIP)
    if mirror:
        img = ImageOps.mirror(img)
    return img.resize(size, Image.BILINEAR)


def turn_words(kp, warn=0.25):
    """Plain words for the head angle, from the viewer's (mirrored) point of view."""
    if kp is None:
        return "No face", None
    t = head_turn(kp)
    if abs(t) <= warn * 0.6:
        return "Facing the camera", t
    side = "right" if t < 0 else "left"  # mirrored view: nose left in the image = you turned right
    return (f"Turned a little {side}" if abs(t) <= warn else f"Turned {side}, face the camera"), t

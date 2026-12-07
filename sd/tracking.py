"""What the camera sees, drawn so you can watch it work: the face mesh as fine
hairlines (lips bright, face and eyes faint), corner marks on the patch the lip model actually
reads, the mouth patch it gets, and how far your head is turned. Used by the dictation
preview and the training window.

Drawn after the frame is scaled to the view, with anti-aliased lines placed to 1/16 of a
pixel. Until 4 Dec it was drawn on the 640 x 360 frame and then shrunk, which turned the
four alignment points into 7 px blobs and the lips into a solid green shape (Josh: "cleaner,
more precision, smaller particles")."""
import os

import cv2
import numpy as np
from PIL import Image

from .config import ROOT
from .engine import head_turn

# The lip model's reference face (same file and points as pipelines/.../video_process.py):
# right eye, left eye, nose tip, mouth centre in a 256 x 256 frame.
_REF = np.load(os.path.join(ROOT, "pipelines", "detectors", "mediapipe", "20words_mean_face.npy"))
STABLE = np.vstack([_REF[36:42].mean(0), _REF[42:48].mean(0), _REF[31:36].mean(0), _REF[48:68].mean(0)])
HALF = 48  # the model reads a 96 x 96 patch around the mouth

GREEN = (74, 222, 128)
WHITE = (255, 255, 255)
SHIFT = 4  # cv2 fixed point: coordinates in 1/16 px
ONE = 1 << SHIFT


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


def _fx(p):
    return int(round(float(p[0]) * ONE)), int(round(float(p[1]) * ONE))


def _line(img, a, b, color, width=1):
    cv2.line(img, _fx(a), _fx(b), color, width, cv2.LINE_AA, SHIFT)


def _dot(img, p, r, color):
    cv2.circle(img, _fx(p), max(1, int(round(r * ONE))), color, -1, cv2.LINE_AA, SHIFT)


def _blend(base, layer, alpha):
    return cv2.addWeighted(layer, alpha, base, 1.0 - alpha, 0)


def _brackets(img, quad, color, frac=0.2, width=1):
    """Corner marks on a (possibly rotated) box, like a camera's focus frame."""
    for i in range(4):
        c, nxt, prv = quad[i], quad[(i + 1) % 4], quad[i - 1]
        _line(img, c, c + (nxt - c) * frac, color, width)
        _line(img, c, c + (prv - c) * frac, color, width)


def draw(rgb, mesh_pts, kp, mesh, size, mirror=True):
    """Camera frame with the tracking drawn on, at `size` (w, h), mirrored like a selfie
    view. `kp` and `mesh_pts` are in `rgb` pixel coordinates. Dotting all 468 landmarks was
    tried on 4 Dec and turned down: Josh kept it clean."""
    w, h = size
    src_h, src_w = rgb.shape[:2]
    frame = cv2.resize(np.ascontiguousarray(rgb), (w, h), interpolation=cv2.INTER_AREA)
    if mirror:
        frame = cv2.flip(frame, 1)
    frame = cv2.convertScaleAbs(frame, alpha=0.88)  # a touch darker so the hairlines read
    sx, sy = w / src_w, h / src_h
    lw = max(1, int(round(w / 480)))  # 1 px in the dictation view, 2 in a view 720+ px wide

    def to_view(p):
        p = np.asarray(p, np.float64) * (sx, sy)
        if mirror:
            p[..., 0] = (w - 1) - p[..., 0]
        return p

    if mesh_pts is not None and mesh is not None:
        pts = to_view(mesh_pts)
        faint = frame.copy()
        for a, b in mesh.faint:
            _line(faint, pts[a], pts[b], GREEN, lw)
        frame = _blend(frame, faint, 0.5)
        lips = frame.copy()
        for a, b in mesh.lips:  # outer and inner lip lines, no fill
            _line(lips, pts[a], pts[b], GREEN, lw)
        frame = _blend(frame, lips, 0.9)
    if kp is not None:
        box = mouth_box(kp)
        marks = frame.copy()
        if box is not None:
            quad = to_view(box)
            for i in range(4):  # the whole patch, barely there
                _line(marks, quad[i], quad[(i + 1) % 4], WHITE, lw)
            frame = _blend(frame, marks, 0.18)
            marks = frame.copy()
            _brackets(marks, quad, WHITE, 0.2, lw)
        for p in to_view(kp):  # eyes, nose, mouth: what the lip model aligns on
            _dot(marks, p, 1.3 * lw, WHITE)
        frame = _blend(frame, marks, 0.92)
    return Image.fromarray(frame)


def turn_words(kp, warn=0.25):
    """Plain words for the head angle, from the viewer's (mirrored) point of view."""
    if kp is None:
        return "No face", None
    t = head_turn(kp)
    if abs(t) <= warn * 0.6:
        return "Facing the camera", t
    side = "right" if t < 0 else "left"  # mirrored view: nose left in the image = you turned right
    return (f"Turned a little {side}" if abs(t) <= warn else f"Turned {side}, face the camera"), t

"""Unified indoor / outdoor dataset layer for the ablation study.

Every dataset is exposed through one interface so the training engine never
branches on which domain it is in::

    {"image":  FloatTensor (3,H,W)   ImageNet-normalised
     "depth":  FloatTensor (1,H,W)   metres
     "mask":   BoolTensor  (1,H,W)   valid GT
     "domain": "indoor" | "outdoor"
     "dataset": str
     "key":    str                   stable per-sample id}

Registered sources
------------------
=============== ======== ================= =========================================
key             domain   GT                role
=============== ======== ================= =========================================
nyu             indoor   Kinect, inpainted train + in-domain test (Eigen 654)
vkitti2         outdoor  synthetic, dense  train + in-domain test; perfect GT edges
kitti_sel       outdoor  LiDAR, sparse     zero-shot real-outdoor test (1000 imgs)
diode_indoor    indoor   FARO laser, dense zero-shot indoor test
diode_outdoor   outdoor  FARO laser, dense zero-shot outdoor test
=============== ======== ================= =========================================

DIODE is the linchpin of the indoor/outdoor comparison: both of its splits come
from the *same* laser scanner and the same capture protocol, so an
indoor-vs-outdoor gap measured on DIODE is a property of the scenes, not of a
change in sensor. Every other indoor/outdoor pair in the literature confounds
the two.
"""
from __future__ import annotations

import glob
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def data_root() -> Path:
    return Path(os.environ.get("ACV_DATA",
                               Path(__file__).resolve().parents[1] / "datasets"))


# ─────────────────────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class DatasetSpec:
    key: str
    domain: str                  # indoor | outdoor
    min_depth: float
    max_depth: float
    crop: Optional[str]          # eigen | garg | None
    gt_kind: str                 # dense | sparse | synthetic
    trainable: bool
    note: str = ""


DATASET_SPECS: Dict[str, DatasetSpec] = {
    "nyu": DatasetSpec("nyu", "indoor", 1e-3, 10.0, "eigen", "dense", True,
                       "Kinect GT with colourisation inpainting; edges are slightly rounded"),
    "vkitti2": DatasetSpec("vkitti2", "outdoor", 1e-3, 80.0, "garg", "synthetic", True,
                           "rendered GT: perfectly sharp discontinuities, ideal for EBW"),
    "kitti_sel": DatasetSpec("kitti_sel", "outdoor", 1e-3, 80.0, "garg", "sparse", False,
                             "official KITTI depth-prediction validation selection"),
    "diode_indoor": DatasetSpec("diode_indoor", "indoor", 0.6, 10.0, None, "dense", False,
                                "FARO laser; same sensor as diode_outdoor"),
    "diode_outdoor": DatasetSpec("diode_outdoor", "outdoor", 0.6, 80.0, None, "dense", False,
                                 "FARO laser; same sensor as diode_indoor"),
    "hypersim": DatasetSpec("hypersim", "indoor", 1e-3, 20.0, None, "synthetic", True,
                            "photorealistic INDOOR with exact rendered depth; fills the "
                            "sharp-GT indoor cell that NYU and vKITTI2 leave empty"),
}


# ─────────────────────────────────────────────────────────────────────────────
# Shared transform
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class AugmentConfig:
    """Augmentation is held identical across every ablation arm.

    Anything stochastic that could interact with the factor under study
    (notably blur, which would confound the edge-bleeding measurements) is
    off by default and has to be switched on explicitly.
    """
    enabled: bool = True
    hflip: bool = True
    crop_scale: Tuple[float, float] = (0.85, 1.0)
    depth_jitter: float = 0.05
    color_jitter: float = 0.4
    grayscale_p: float = 0.05
    rotate_deg: float = 0.0        # off: rotation resamples depth across edges
    blur_p: float = 0.0            # off: would confound edge-bleeding metrics
    erase_p: float = 0.0


class DepthDatasetBase(Dataset):
    """Resize / normalise / augment shared by every source."""

    def __init__(self,
                 spec: DatasetSpec,
                 img_size: Tuple[int, int] = (320, 416),
                 augment: Optional[AugmentConfig] = None,
                 limit: Optional[int] = None,
                 seed: int = 0):
        self.spec = spec
        self.img_size = tuple(img_size)
        self.aug = augment or AugmentConfig(enabled=False)
        self.seed = seed
        self.samples: List = []
        self._limit = limit

    def _finalise(self):
        """Deterministically subsample after the concrete class lists files."""
        if self._limit is not None and len(self.samples) > self._limit:
            rng = random.Random(self.seed)
            idx = sorted(rng.sample(range(len(self.samples)), self._limit))
            self.samples = [self.samples[i] for i in idx]

    def __len__(self):
        return len(self.samples)

    # -- helpers ------------------------------------------------------------
    def _resize_pair(self, rgb: np.ndarray, depth: np.ndarray, mask: np.ndarray):
        h, w = self.img_size
        img = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        img = F.interpolate(img[None], size=(h, w), mode="bilinear",
                            align_corners=False, antialias=True)[0]
        # Nearest for depth and mask: bilinear would invent intermediate depths
        # across discontinuities -- i.e. it would manufacture edge bleeding in
        # the ground truth we are trying to measure against.
        d = F.interpolate(torch.from_numpy(depth).float()[None, None],
                          size=(h, w), mode="nearest")[0]
        m = F.interpolate(torch.from_numpy(mask).float()[None, None],
                          size=(h, w), mode="nearest")[0] > 0.5
        return img, d, m

    def _augment(self, img: torch.Tensor, depth: torch.Tensor, mask: torch.Tensor):
        a = self.aug
        if not a.enabled:
            return img, depth, mask
        if a.hflip and random.random() < 0.5:
            img, depth, mask = (torch.flip(t, dims=[-1]) for t in (img, depth, mask))
        if a.crop_scale and a.crop_scale[0] < 1.0:
            f = random.uniform(*a.crop_scale)
            H, W = img.shape[-2:]
            ch, cw = int(H * f), int(W * f)
            top, left = random.randint(0, H - ch), random.randint(0, W - cw)
            img = img[..., top:top + ch, left:left + cw]
            depth = depth[..., top:top + ch, left:left + cw]
            mask = mask[..., top:top + ch, left:left + cw]
            img = F.interpolate(img[None], size=(H, W), mode="bilinear",
                                align_corners=False, antialias=True)[0]
            depth = F.interpolate(depth[None], size=(H, W), mode="nearest")[0]
            mask = F.interpolate(mask[None].float(), size=(H, W), mode="nearest")[0] > 0.5
        if a.depth_jitter:
            # Scale jitter on depth only; the network is trained with a
            # scale-invariant term, so this mainly regularises the bins head.
            depth = depth * random.uniform(1 - a.depth_jitter, 1 + a.depth_jitter)
        if a.color_jitter:
            c = a.color_jitter
            img = img * random.uniform(1 - c, 1 + c)                       # brightness
            mean = img.mean()
            img = (img - mean) * random.uniform(1 - c, 1 + c) + mean       # contrast
            img = img.clamp(0, 1)
        if a.grayscale_p and random.random() < a.grayscale_p:
            img = img.mean(0, keepdim=True).expand_as(img).contiguous()
        return img, depth, mask

    def _normalise(self, img: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        return (img - mean) / std

    def _pack(self, rgb, depth, mask, key):
        img, d, m = self._resize_pair(rgb, depth, mask)
        img, d, m = self._augment(img, d, m)
        m = m & (d > self.spec.min_depth) & (d < self.spec.max_depth) & torch.isfinite(d)
        d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
        return {
            "image": self._normalise(img),
            "depth": d,
            "mask": m,
            "domain": self.spec.domain,
            "dataset": self.spec.key,
            "key": key,
        }


# ─────────────────────────────────────────────────────────────────────────────
# NYU Depth V2 (H5)
# ─────────────────────────────────────────────────────────────────────────────
class NYUH5(DepthDatasetBase):
    """NYU Depth V2 with a scene-disjoint development split.

    ``split="dev"`` carves a fixed set of *whole scenes* out of the training
    data. Model selection and the screening tier of the ablation run against
    dev; the official 654-image Eigen test set (``split="val"``) is touched
    only by the final confirmatory runs. Holding out entire scenes rather than
    random frames matters because consecutive NYU frames are near-duplicates —
    a frame-level split would leak the dev set into training.
    """

    # Every 25th scene in sorted order: spread across scene types, fixed forever.
    DEV_SCENE_STRIDE = 25

    def __init__(self, split="train", root: Optional[Path] = None, **kw):
        super().__init__(DATASET_SPECS["nyu"], **kw)
        root = Path(root or data_root() / "nyu_depth_v2")
        d = root / ("val" if split == "val" else "train")
        files = sorted(glob.glob(str(d / "**" / "*.h5"), recursive=True))
        if not files:
            raise FileNotFoundError(
                f"no .h5 under {d}. Run: bash scripts/download_datasets.sh nyu_h5")

        if split in ("train", "dev"):
            scenes = sorted({os.path.basename(os.path.dirname(f)) for f in files})
            dev_scenes = set(scenes[::self.DEV_SCENE_STRIDE])
            want_dev = split == "dev"
            files = [f for f in files
                     if (os.path.basename(os.path.dirname(f)) in dev_scenes) == want_dev]
            self.dev_scenes = sorted(dev_scenes)
        self.samples = files
        self._finalise()

    def __getitem__(self, i):
        import h5py
        fp = self.samples[i]
        with h5py.File(fp, "r") as f:
            rgb = np.transpose(np.asarray(f["rgb"]), (1, 2, 0)).astype(np.uint8)
            depth = np.asarray(f["depth"], dtype=np.float32)
        return self._pack(rgb, depth, depth > 0, os.path.relpath(fp))


# ─────────────────────────────────────────────────────────────────────────────
# Virtual KITTI 2
# ─────────────────────────────────────────────────────────────────────────────
class VKITTI2(DepthDatasetBase):
    """Rendered driving scenes; depth PNG is uint16 centimetres.

    Split is by *scene* rather than by frame: neighbouring frames of one
    sequence are near-duplicates, so a random frame split would leak the test
    set into training and inflate every number in the table.
    """
    TRAIN_SCENES = ("Scene01", "Scene02", "Scene06")
    DEV_SCENES = ("Scene18",)
    VAL_SCENES = ("Scene20",)

    # The release ships ten variants of every scene and two cameras. Six
    # variants (clone/fog/morning/overcast/rain/sunset) share identical
    # geometry and differ only photometrically; the four rotation variants and
    # the second camera give genuinely different viewpoints.
    PHOTOMETRIC = ("clone", "fog", "morning", "overcast", "rain", "sunset")
    GEOMETRIC = ("15-deg-left", "15-deg-right", "30-deg-left", "30-deg-right")
    ALL_VARIANTS = PHOTOMETRIC + GEOMETRIC

    # ``clone`` alone is 950 training frames against NYU's 45596 -- a 48x
    # imbalance that silently turns a step-matched cross-domain comparison
    # into a 25x epoch mismatch. Defaulting to the full variant set and both
    # cameras gives 19000 frames, which brings the two domains within 1.3x.
    # Pass variants=("clone",), cameras=("Camera_0",) to reproduce the
    # original restricted split.
    VARIANTS = ALL_VARIANTS
    CAMERAS = ("Camera_0", "Camera_1")

    def __init__(self, split="train", root: Optional[Path] = None,
                 variants: Optional[Sequence[str]] = None,
                 cameras: Optional[Sequence[str]] = None, **kw):
        super().__init__(DATASET_SPECS["vkitti2"], **kw)
        root = Path(root or data_root() / "vkitti2")
        scenes = {"train": self.TRAIN_SCENES, "dev": self.DEV_SCENES,
                  "val": self.VAL_SCENES}[split]
        variants = tuple(variants) if variants else self.VARIANTS
        cameras = tuple(cameras) if cameras else self.CAMERAS
        # Held-out splits stay on the un-manipulated single camera: a dev/test
        # set should not be inflated by photometric copies of its own frames.
        if split != "train":
            variants, cameras = ("clone",), ("Camera_0",)
        self.variants, self.cameras = variants, cameras
        for sc in scenes:
            for var in variants:
                for cam in cameras:
                    dd = root / sc / var / "frames" / "depth" / cam
                    for dp in sorted(dd.glob("depth_*.png")):
                        rp = (root / sc / var / "frames" / "rgb" / cam /
                              dp.name.replace("depth_", "rgb_").replace(".png", ".jpg"))
                        if rp.exists():
                            self.samples.append((str(rp), str(dp)))
        if not self.samples:
            raise FileNotFoundError(
                f"no vKITTI2 frames under {root}. "
                f"Run: bash scripts/download_datasets.sh vkitti2")
        self._finalise()

    def __getitem__(self, i):
        import cv2
        rp, dp = self.samples[i]
        rgb = cv2.cvtColor(cv2.imread(rp, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        raw = cv2.imread(dp, cv2.IMREAD_ANYDEPTH).astype(np.float32)
        depth = raw / 100.0                       # centimetres -> metres
        # 65535 cm is the renderer's "sky / no surface" sentinel.
        mask = (raw > 0) & (raw < 65535)
        return self._pack(rgb, depth, mask, os.path.basename(rp))


# ─────────────────────────────────────────────────────────────────────────────
# KITTI depth-prediction validation selection
# ─────────────────────────────────────────────────────────────────────────────
class KITTISelection(DepthDatasetBase):
    """1000 self-contained RGB + sparse-LiDAR pairs; no KITTI-raw needed."""

    def __init__(self, split="val", root: Optional[Path] = None, **kw):
        super().__init__(DATASET_SPECS["kitti_sel"], **kw)
        root = Path(root or data_root() / "kitti_selection")
        hits = list(root.glob("**/val_selection_cropped"))
        if not hits:
            raise FileNotFoundError(
                f"val_selection_cropped not found under {root}. "
                f"Run: bash scripts/download_datasets.sh kitti_selection")
        base = hits[0]
        for gp in sorted((base / "groundtruth_depth").glob("*.png")):
            rp = base / "image" / gp.name.replace("groundtruth_depth", "image")
            if rp.exists():
                self.samples.append((str(rp), str(gp)))
        self._finalise()

    def __getitem__(self, i):
        import cv2
        rp, gp = self.samples[i]
        rgb = cv2.cvtColor(cv2.imread(rp, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        raw = cv2.imread(gp, cv2.IMREAD_ANYDEPTH).astype(np.float32)
        depth = raw / 256.0                       # KITTI's uint16 encoding
        return self._pack(rgb, depth, raw > 0, os.path.basename(rp))


# ─────────────────────────────────────────────────────────────────────────────
# Hypersim
# ─────────────────────────────────────────────────────────────────────────────
class Hypersim(DepthDatasetBase):
    """Photorealistic indoor renders with exact depth.

    This is the dataset that completes the 2x2 of {indoor, outdoor} x {soft GT,
    sharp GT}. NYU is soft+indoor and vKITTI2 is sharp+outdoor, so any
    comparison between them confounds ground-truth sharpness with domain.
    Hypersim is sharp+indoor and separates the two.

    **Distance vs. depth.** Hypersim's ``depth_meters`` channel stores the
    Euclidean distance from the camera *centre* to the surface, not the planar
    z-depth every other dataset (and every metric here) assumes. Using it raw
    inflates depth toward the image corners by up to ~15% at this field of
    view. The conversion is

        z = distance / sqrt(((u - cx)/f)^2 + ((v - cy)/f)^2 + 1)

    with the focal length the renderer used, 886.81 px at 1024x768.
    """
    FOCAL_1024x768 = 886.81
    # Scene-disjoint splits, assigned by sorted scene order so they are stable.
    DEV_EVERY = 12          # every 12th scene -> dev
    VAL_EVERY = 13          # every 13th (offset) -> test

    def __init__(self, split="train", root: Optional[Path] = None, **kw):
        super().__init__(DATASET_SPECS["hypersim"], **kw)
        root = Path(root or data_root() / "hypersim")
        scenes = sorted(d.name for d in root.glob("ai_*") if d.is_dir())
        if not scenes:
            raise FileNotFoundError(
                f"no Hypersim scenes under {root}. "
                f"Run: bash scripts/download_datasets.sh hypersim")
        dev = set(scenes[::self.DEV_EVERY])
        val = set(scenes[6::self.VAL_EVERY]) - dev
        keep = {"train": [s for s in scenes if s not in dev and s not in val],
                "dev": sorted(dev), "val": sorted(val)}[split]
        self.scenes = keep
        for sc in keep:
            for cam in sorted((root / sc / "images").glob("scene_cam_*_geometry_hdf5")):
                rgb_dir = Path(str(cam).replace("_geometry_hdf5", "_final_preview"))
                if not rgb_dir.is_dir():
                    continue
                for dp in sorted(cam.glob("frame.*.depth_meters.hdf5")):
                    frame = dp.name.split(".")[1]
                    rp = rgb_dir / f"frame.{frame}.tonemap.jpg"
                    if rp.exists():
                        self.samples.append((str(rp), str(dp)))
        self._finalise()

    def _planar(self, dist: np.ndarray) -> np.ndarray:
        h, w = dist.shape
        f = self.FOCAL_1024x768 * (w / 1024.0)      # focal scales with width
        u = np.arange(w, dtype=np.float32) - (w - 1) / 2.0
        v = np.arange(h, dtype=np.float32) - (h - 1) / 2.0
        uu, vv = np.meshgrid(u, v)
        return dist / np.sqrt((uu / f) ** 2 + (vv / f) ** 2 + 1.0)

    def __getitem__(self, i):
        import cv2, h5py
        rp, dp = self.samples[i]
        rgb = cv2.cvtColor(cv2.imread(rp, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        with h5py.File(dp, "r") as f:
            dist = np.asarray(f["dataset"], dtype=np.float32)
        depth = self._planar(dist)
        mask = np.isfinite(depth) & (depth > 0)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        return self._pack(rgb, depth, mask, os.path.basename(rp))


# ─────────────────────────────────────────────────────────────────────────────
# DIODE
# ─────────────────────────────────────────────────────────────────────────────
class DIODE(DepthDatasetBase):
    """FARO laser GT with an explicit validity mask, indoors and outdoors."""

    def __init__(self, scene_type="indoors", split="val",
                 root: Optional[Path] = None, **kw):
        key = "diode_indoor" if scene_type.startswith("indoor") else "diode_outdoor"
        super().__init__(DATASET_SPECS[key], **kw)
        root = Path(root or data_root() / f"diode_{split}")
        folder = "indoors" if scene_type.startswith("indoor") else "outdoor"
        for dp in sorted(root.glob(f"**/{folder}/**/*_depth.npy")):
            rp = Path(str(dp).replace("_depth.npy", ".png"))
            mp = Path(str(dp).replace("_depth.npy", "_depth_mask.npy"))
            if rp.exists() and mp.exists():
                self.samples.append((str(rp), str(dp), str(mp)))
        if not self.samples:
            raise FileNotFoundError(
                f"no DIODE {folder} samples under {root}. "
                f"Run: bash scripts/download_datasets.sh diode_val")
        self._finalise()

    def __getitem__(self, i):
        import cv2
        rp, dp, mp = self.samples[i]
        rgb = cv2.cvtColor(cv2.imread(rp, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        depth = np.load(dp).squeeze().astype(np.float32)
        mask = np.load(mp).squeeze() > 0
        return self._pack(rgb, depth, mask, os.path.basename(rp))


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────
def build_dataset(key: str, split: str = "train", **kw) -> DepthDatasetBase:
    if key == "nyu":
        return NYUH5(split=split, **kw)
    if key == "vkitti2":
        return VKITTI2(split=split, **kw)
    if key == "kitti_sel":
        return KITTISelection(split=split, **kw)
    if key == "hypersim":
        return Hypersim(split=split, **kw)
    if key == "diode_indoor":
        return DIODE("indoors", **kw)
    if key == "diode_outdoor":
        return DIODE("outdoor", **kw)
    raise ValueError(f"unknown dataset {key!r}; known: {sorted(DATASET_SPECS)}")


def build_loader(key: str,
                 split: str = "train",
                 batch_size: int = 16,
                 num_workers: int = 8,
                 img_size: Tuple[int, int] = (320, 416),
                 augment: Optional[AugmentConfig] = None,
                 limit: Optional[int] = None,
                 seed: int = 0,
                 shuffle: Optional[bool] = None,
                 drop_last: Optional[bool] = None) -> DataLoader:
    train = split == "train"
    ds = build_dataset(key, split, img_size=img_size,
                       augment=augment or AugmentConfig(enabled=train),
                       limit=limit, seed=seed)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train if shuffle is None else shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=train if drop_last is None else drop_last,
        persistent_workers=num_workers > 0,
        generator=g,
    )


def dataset_report(keys: Sequence[str] = tuple(DATASET_SPECS)) -> List[dict]:
    """Availability + size of each registered source; used by the setup check."""
    out = []
    for k in keys:
        spec = DATASET_SPECS[k]
        rec = {"key": k, "domain": spec.domain, "gt": spec.gt_kind,
               "range_m": [spec.min_depth, spec.max_depth], "crop": spec.crop}
        for split in (("train", "val") if spec.trainable else ("val",)):
            try:
                ds = build_dataset(k, split)
                rec[f"n_{split}"] = len(ds)
            except FileNotFoundError as e:
                rec[f"n_{split}"] = 0
                rec.setdefault("missing", str(e).split(".")[0])
        out.append(rec)
    return out

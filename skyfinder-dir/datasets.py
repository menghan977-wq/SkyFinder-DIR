import logging
import os

import numpy as np
from PIL import Image
from scipy.ndimage import convolve1d
from torch.utils import data
import torchvision.transforms as transforms

from utils import get_lds_kernel_window


print = logging.info
BIN_COUNT = 79


class SkyFinder(data.Dataset):
    """SkyFinder continuous-temperature regression dataset."""

    def __init__(self, df, image_root, img_size, split="train", reweight="none",
                 lds=False, lds_kernel="gaussian", lds_ks=5, lds_sigma=2):
        self.df = df.reset_index(drop=True)
        self.image_root = image_root
        self.img_size = img_size
        self.split = split
        self.weights = self._prepare_weights(
            reweight=reweight, lds=lds, lds_kernel=lds_kernel,
            lds_ks=lds_ks, lds_sigma=lds_sigma,
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index % len(self.df)]
        image_path = os.path.join(self.image_root, row["image_path"])
        with Image.open(image_path) as image:
            image = image.convert("RGB")

        # SMOTER/SMOGN manifests keep the source image in ``image_path`` and
        # describe a second image plus the interpolation coefficient.  Images
        # are synthesized lazily so the experiments do not need a second,
        # potentially very large, image directory.
        if row.get("sample_kind", "original") == "synthetic":
            neighbor_path = os.path.join(
                self.image_root, str(row["neighbor_image_path"])
            )
            with Image.open(neighbor_path) as neighbor:
                neighbor = neighbor.convert("RGB")
            image = image.resize((self.img_size, self.img_size), Image.BILINEAR)
            neighbor = neighbor.resize(
                (self.img_size, self.img_size), Image.BILINEAR
            )
            image = Image.blend(image, neighbor, float(row["mix_lambda"]))

            noise_ratio = float(row.get("noise_ratio", 0.0))
            if noise_ratio > 0:
                pixels = np.asarray(image, dtype=np.float32) / 255.0
                rng = np.random.default_rng(int(row.get("noise_seed", index)))
                pixels += rng.normal(0.0, noise_ratio, pixels.shape).astype(
                    np.float32
                )
                image = Image.fromarray(
                    np.uint8(np.clip(pixels, 0.0, 1.0) * 255.0), mode="RGB"
                )

        image = self.get_transform()(image)
        target = np.asarray([row["TempM_C"]], dtype=np.float32)
        bin_id = np.asarray([row["bin_id"]], dtype=np.float32)
        weight = np.asarray(
            [self.weights[index] if self.weights is not None else 1.0],
            dtype=np.float32,
        )
        return image, target, weight, bin_id

    def get_transform(self):
        if self.split == "train":
            return transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomCrop(self.img_size, padding=16),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([.5, .5, .5], [.5, .5, .5]),
            ])
        return transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize([.5, .5, .5], [.5, .5, .5]),
        ])

    def _prepare_weights(self, reweight, lds=False, lds_kernel="gaussian",
                         lds_ks=5, lds_sigma=2):
        assert reweight in {"none", "inverse", "sqrt_inv"}
        assert reweight != "none" if lds else True, \
            "Set reweight to 'sqrt_inv' or 'inverse' when using LDS"

        bins = self.df["bin_id"].astype(int).to_numpy()
        if ((bins < 0) | (bins >= BIN_COUNT)).any():
            raise ValueError("bin_id must be in [0, 78]")
        counts = np.bincount(bins, minlength=BIN_COUNT).astype(np.float64)
        if reweight == "sqrt_inv":
            effective_counts = np.sqrt(counts)
        elif reweight == "inverse":
            effective_counts = np.clip(counts, 5, 1000)
        else:
            return None

        print(f"Using re-weighting: [{reweight.upper()}]")
        if lds:
            kernel = get_lds_kernel_window(lds_kernel, lds_ks, lds_sigma)
            print(f"Using LDS: [{lds_kernel.upper()}] ({lds_ks}/{lds_sigma})")
            effective_counts = convolve1d(
                effective_counts, weights=kernel, mode="constant"
            )

        per_sample_counts = effective_counts[bins]
        if (per_sample_counts <= 0).any():
            raise ValueError("LDS/reweighting produced a non-positive sample density")
        weights = 1.0 / per_sample_counts
        weights *= len(weights) / weights.sum()
        return weights.astype(np.float32)

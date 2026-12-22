"""
Synchronized RGB-Thermal transforms for paired DEIM training and evaluation.
"""

import random
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F_nn
import torchvision.transforms.v2 as T
import torchvision.transforms.v2.functional as F

from .._misc import Image as TVImage, convert_to_tv_tensor
from ...core import register

__all__ = [
    "MosaicRGBT",
    "RandomPhotometricDistortRGBT",
    "ConvertPILImageRGBT",
    "AsymmetricModalityDegradationRGBT",
]


@register()
class MosaicRGBT(T.Transform):
    """Synchronized 4-image Mosaic augmentation for paired {'rgb', 'ir'} inputs."""

    def __init__(
        self,
        output_size=320,
        max_size=None,
        rotation_range=0,
        translation_range=(0.1, 0.1),
        scaling_range=(0.5, 1.5),
        probability=1.0,
        fill_value=114,
        use_cache=False,
        max_cached_images=50,
        random_pop=True,
    ) -> None:
        super().__init__()
        self.resize = T.Resize(size=output_size, max_size=max_size)
        self.probability = probability
        self.affine_transform = T.RandomAffine(
            degrees=rotation_range,
            translate=translation_range,
            scale=scaling_range,
            fill=fill_value,
        )
        self.use_cache = use_cache
        self.mosaic_cache = []
        self.max_cached_images = max_cached_images
        self.random_pop = random_pop

    @staticmethod
    def _clone(tensor_dict):
        return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in tensor_dict.items()}

    def load_samples_from_dataset(self, image_dict, target, dataset):
        get_size_func = F.get_size if hasattr(F, "get_size") else F.get_spatial_size
        image_dict, target = self.resize(image_dict, target)
        resized_images, resized_targets = [image_dict], [target]
        max_height, max_width = get_size_func(image_dict["rgb"])

        for idx in random.choices(range(len(dataset)), k=3):
            extra_img, extra_tgt = dataset.load_item(idx)
            extra_img, extra_tgt = self.resize(extra_img, extra_tgt)
            height, width = get_size_func(extra_img["rgb"])
            max_height = max(max_height, height)
            max_width = max(max_width, width)
            resized_images.append(extra_img)
            resized_targets.append(extra_tgt)

        return resized_images, resized_targets, max_height, max_width

    def load_samples_from_cache(self, image_dict, target, cache):
        image_dict, target = self.resize(image_dict, target)
        cache.append(dict(rgb=image_dict["rgb"], ir=image_dict["ir"], labels=target))

        if len(cache) > self.max_cached_images:
            index = random.randint(0, len(cache) - 2) if self.random_pop else 0
            cache.pop(index)

        sample_indices = random.choices(range(len(cache)), k=3)
        mosaic_samples = [
            dict(
                img={"rgb": cache[idx]["rgb"].copy(), "ir": cache[idx]["ir"].copy()},
                labels=self._clone(cache[idx]["labels"]),
            )
            for idx in sample_indices
        ]
        mosaic_samples = [
            dict(
                img={"rgb": image_dict["rgb"].copy(), "ir": image_dict["ir"].copy()},
                labels=self._clone(target),
            )
        ] + mosaic_samples

        get_size_func = F.get_size if hasattr(F, "get_size") else F.get_spatial_size
        sizes = [get_size_func(s["img"]["rgb"]) for s in mosaic_samples]
        max_height = max(sz[0] for sz in sizes)
        max_width = max(sz[1] for sz in sizes)
        return mosaic_samples, max_height, max_width

    @staticmethod
    def _merge_pairs(images, targets, max_height, max_width):
        placement_offsets = [(0, 0), (max_width, 0), (0, max_height), (max_width, max_height)]
        merged_rgb = Image.new(mode=images[0]["rgb"].mode, size=(max_width * 2, max_height * 2), color=0)
        merged_ir = Image.new(mode=images[0]["ir"].mode, size=(max_width * 2, max_height * 2), color=0)

        for i, pair in enumerate(images):
            merged_rgb.paste(pair["rgb"], placement_offsets[i])
            merged_ir.paste(pair["ir"], placement_offsets[i])

        offsets = torch.tensor(placement_offsets).repeat(1, 2)
        merged_target = {}
        for key in targets[0]:
            if key == "boxes":
                values = [tgt[key] + offsets[i] for i, tgt in enumerate(targets)]
            else:
                values = [tgt[key] for tgt in targets]
            merged_target[key] = torch.cat(values, dim=0) if isinstance(values[0], torch.Tensor) else values

        return {"rgb": merged_rgb, "ir": merged_ir}, merged_target

    def forward(self, *inputs):
        if len(inputs) == 1:
            inputs = inputs[0]
        image_dict, target, dataset = inputs

        if self.probability < 1.0 and random.random() > self.probability:
            return image_dict, target, dataset

        if self.use_cache:
            mosaic_samples, max_height, max_width = self.load_samples_from_cache(
                image_dict, target, self.mosaic_cache
            )
            images = [s["img"] for s in mosaic_samples]
            targets = [s["labels"] for s in mosaic_samples]
        else:
            images, targets, max_height, max_width = self.load_samples_from_dataset(
                image_dict, target, dataset
            )

        mosaic_pair, mosaic_target = self._merge_pairs(images, targets, max_height, max_width)
        spatial_size = mosaic_pair["rgb"].size[::-1]
        if "boxes" in mosaic_target:
            mosaic_target["boxes"] = convert_to_tv_tensor(
                mosaic_target["boxes"], "boxes", box_format="xyxy", spatial_size=spatial_size
            )
        if "masks" in mosaic_target:
            mosaic_target["masks"] = convert_to_tv_tensor(mosaic_target["masks"], "masks")

        mosaic_pair, mosaic_target = self.affine_transform(mosaic_pair, mosaic_target)
        return mosaic_pair, mosaic_target, dataset


@register()
class RandomPhotometricDistortRGBT(nn.Module):
    """Apply photometric distort to RGB and mild brightness/contrast jitter to IR independently."""

    def __init__(self, p: float = 0.5, ir_brightness: float = 0.3, ir_contrast: float = 0.3) -> None:
        super().__init__()
        self.p = p
        self.rgb_distort = T.RandomPhotometricDistort(p=p)
        self.ir_jitter = T.ColorJitter(brightness=ir_brightness, contrast=ir_contrast)

    def forward(self, *inputs):
        sample = inputs if len(inputs) > 1 else inputs[0]
        if len(sample) == 3:
            image_dict, target, dataset = sample
            has_dataset = True
        else:
            image_dict, target = sample
            dataset = None
            has_dataset = False

        rgb = self.rgb_distort(image_dict["rgb"])
        ir = self.ir_jitter(image_dict["ir"]) if random.random() < self.p else image_dict["ir"]
        out_pair = {"rgb": rgb, "ir": ir}

        return (out_pair, target, dataset) if has_dataset else (out_pair, target)


@register()
class ConvertPILImageRGBT(nn.Module):
    """Convert {'rgb', 'ir'} PIL images to a 6-channel tv_tensors.Image [6, H, W]."""

    def __init__(self, dtype: str = "float32", scale: bool = True) -> None:
        super().__init__()
        self.dtype = dtype
        self.scale = scale

    def _to_tensor(self, pil_img: Image.Image) -> torch.Tensor:
        t = F.pil_to_tensor(pil_img)
        if self.dtype == "float32":
            t = t.float()
        if self.scale:
            t = t / 255.0
        return t

    def forward(self, *inputs):
        sample = inputs if len(inputs) > 1 else inputs[0]
        if len(sample) == 3:
            image_dict, target, dataset = sample
            has_dataset = True
        else:
            image_dict, target = sample
            dataset = None
            has_dataset = False

        cat_img = TVImage(torch.cat([self._to_tensor(image_dict["rgb"]), self._to_tensor(image_dict["ir"])], dim=0))
        return (cat_img, target, dataset) if has_dataset else (cat_img, target)


@register()
class AsymmetricModalityDegradationRGBT(nn.Module):
    """Training-only mutually exclusive RGB/IR degradation (AMDA) to activate reliability gating."""

    def __init__(
        self,
        p_rgb_deg: float = 0.125,
        p_ir_deg: float = 0.125,
        dropout_ratio: float = 0.20,
    ) -> None:
        super().__init__()
        assert p_rgb_deg >= 0.0 and p_ir_deg >= 0.0 and (p_rgb_deg + p_ir_deg) <= 1.0
        self.p_rgb_deg = p_rgb_deg
        self.p_ir_deg = p_ir_deg
        self.dropout_ratio = dropout_ratio

    def forward(self, *inputs):
        sample = inputs if len(inputs) > 1 else inputs[0]
        if len(sample) == 3:
            img, target, dataset = sample
            has_dataset = True
        else:
            img, target = sample
            dataset = None
            has_dataset = False

        u = random.random()
        if u < self.p_rgb_deg:
            rgb = img[:3].clone()
            ir = img[3:6]
            if random.random() < self.dropout_ratio:
                rgb.zero_()
            else:
                scale = random.uniform(0.05, 0.25)
                sigma = random.uniform(0.02, 0.06)
                rgb = (rgb * scale + torch.randn_like(rgb) * sigma).clamp_(0.0, 1.0)
            out = TVImage(torch.cat([rgb, ir], dim=0))
        elif u < (self.p_rgb_deg + self.p_ir_deg):
            rgb = img[:3]
            ir = img[3:6].clone()
            if random.random() < self.dropout_ratio:
                ir.zero_()
            else:
                blurred = F_nn.avg_pool2d(ir.unsqueeze(0), kernel_size=5, stride=1, padding=2).squeeze(0)
                mean_val = blurred.mean(dim=(1, 2), keepdim=True)
                alpha = random.uniform(0.05, 0.30)
                sigma = random.uniform(0.01, 0.03)
                ir = (mean_val + alpha * (blurred - mean_val) + torch.randn_like(ir) * sigma).clamp_(0.0, 1.0)
            out = TVImage(torch.cat([rgb, ir], dim=0))
        else:
            out = img

        return (out, target, dataset) if has_dataset else (out, target)

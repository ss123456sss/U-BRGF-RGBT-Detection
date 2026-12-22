"""
Paired RGB-Thermal COCO dataset for DEIM.
"""

import os
from PIL import Image

from .coco_dataset import CocoDetection, mscoco_category2label
from .._misc import convert_to_tv_tensor
from ...core import register

__all__ = ["CocoRGBTDetection"]


@register()
class CocoRGBTDetection(CocoDetection):
    """Loads aligned visible (RGB) and infrared (IR) image pairs with shared COCO annotations."""

    __inject__ = ["transforms"]
    __share__ = ["remap_mscoco_category"]

    def __init__(
        self,
        img_folder: str,
        ir_folder: str,
        ann_file: str,
        transforms,
        return_masks: bool = False,
        remap_mscoco_category: bool = False,
    ):
        super().__init__(
            img_folder=img_folder,
            ann_file=ann_file,
            transforms=transforms,
            return_masks=return_masks,
            remap_mscoco_category=remap_mscoco_category,
        )
        self.ir_folder = ir_folder

    def load_item(self, idx):
        rgb_img, target = super().load_item(idx)
        img_info = self.coco.loadImgs(self.ids[idx])[0]
        ir_path = os.path.join(self.ir_folder, img_info["file_name"])
        if not os.path.exists(ir_path):
            raise FileNotFoundError(f"Missing paired IR image: {ir_path}")

        with Image.open(ir_path) as ir_raw:
            ir_img = ir_raw.convert("RGB")

        if ir_img.size != rgb_img.size:
            raise ValueError(
                f"RGB/IR size mismatch for {img_info['file_name']}: rgb={rgb_img.size}, ir={ir_img.size}"
            )

        return {"rgb": rgb_img, "ir": ir_img}, target

    def extra_repr(self) -> str:
        return f" ir_folder: {self.ir_folder}\n" + super().extra_repr()

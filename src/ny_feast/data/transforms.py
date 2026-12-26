import torchvision.transforms.v2 as v2
import torch
import torch.nn as nn

class Letterbox(nn.Module):

    def __init__(self, img_size, fill_value=114):

        super().__init__()

        self.img_size = img_size
        self.fill_value = fill_value

    def forward(self, image, target = None):
        H, W = image.shape[-2:]
        scale = self.img_size / max(H, W)
        new_h = max(1, round(scale * H))
        new_w = max(1, round(scale * W))

        padding = [0, 0, self.img_size - new_w, self.img_size - new_h] # l, t, r, b
        image = v2.functional.resize(image, size=[new_h, new_w], antialias=True)
        image = v2.functional.pad(image, padding=padding, fill=self.fill_value)

        if target is None:
            return image
        else:
            target["boxes"] = v2.functional.resize(target["boxes"], size=[new_h, new_w])
            target["boxes"] = v2.functional.pad(target["boxes"], padding=padding)
            return image, target
        
def build_train_transforms(img_size=512, fill_value=114):
    transforms = v2.Compose([
        v2.ToImage(),
        v2.Resize(size=None, max_size=640, antialias=True),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        v2.RandomZoomOut(fill=fill_value, side_range=(1.0, 2.0), p=0.5),
        v2.RandomApply([v2.RandomIoUCrop(min_scale=0.5, max_scale=1.0)], p=0.5),
        v2.RandomHorizontalFlip(p=0.5),
        Letterbox(img_size=img_size, fill_value=fill_value),
        v2.SanitizeBoundingBoxes(min_size=4.0),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])
    return transforms

def build_finetune_transforms(img_size=512, fill_value=114):
    transforms = v2.Compose([
        v2.ToImage(),
        v2.Resize(size=None, max_size=640, antialias=True),
        v2.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.0),
        v2.RandomHorizontalFlip(p=0.5),
        Letterbox(img_size=img_size, fill_value=fill_value),
        v2.SanitizeBoundingBoxes(min_size=4.0),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])
    return transforms

def build_val_transforms(img_size=512, fill_value=114):
    transforms = v2.Compose([
        v2.ToImage(),
        Letterbox(img_size=img_size, fill_value=fill_value),
        v2.SanitizeBoundingBoxes(min_size=1.0),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])
    return transforms
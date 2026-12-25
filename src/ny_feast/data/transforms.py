import torchvision.transforms.v2 as v2
import torch

def build_train_transforms(img_size=416):
    transforms = v2.Compose([
        v2.ToImage(),
        v2.Resize(size=None, max_size=640, antialias=True),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        v2.RandomZoomOut(fill=0, side_range=(1.0, 2.0), p=0.5),
        v2.RandomApply([v2.RandomIoUCrop(min_scale=0.5, max_scale=1.0)], p=0.5),
        v2.RandomHorizontalFlip(p=0.5),
        v2.Resize((img_size, img_size), antialias=True),
        v2.SanitizeBoundingBoxes(min_size=4.0),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])
    return transforms

def build_val_transforms(img_size=416):
    transforms = v2.Compose([
        v2.ToImage(),
        v2.Resize((img_size, img_size), antialias=True),
        v2.SanitizeBoundingBoxes(min_size=1.0),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])
    return transforms
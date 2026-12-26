import torch
from torch.utils.data import Dataset
import json
from collections import defaultdict
from PIL import Image
import torchvision.transforms.v2 as v2
from torchvision import tv_tensors
from torchvision.io import decode_image, ImageReadMode

class NYDataset(Dataset):
    
    def __init__(self, ant_path, images_paths, transforms = None, source_filter = None, label_offset = 0):
        super().__init__()

        self.images_paths = images_paths
        self.transforms = transforms
        self.label_offset = label_offset

        with open(ant_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        self.images = [image for image in data["images"] if source_filter is None or image["source"] in source_filter]
        valid_image_ids = {image["id"] for image in self.images}

        self.ant_by_image = defaultdict(list)
        for raw_ant in data["annotations"]:
            if raw_ant["image_id"] in valid_image_ids:
                xmin, ymin, w, h = raw_ant["bbox"]
                xmax = xmin + w
                ymax = ymin + h
                if xmax <= xmin or ymax <= ymin:
                    continue
                ant = {
                    "category_id": raw_ant["category_id"],
                    "bbox": [xmin, ymin, xmax, ymax]
                }
                self.ant_by_image[raw_ant["image_id"]].append(ant)

    def __len__(self):
        return len(self.images)

    def apply_transforms(self, image, boxes, labels):
        boxes = tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=tuple(image.shape[-2:]))
        if self.transforms is None:
            image = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])(image)
        else:
            target = {"boxes": boxes, "labels": labels}
            image, target = self.transforms(image, target)
            boxes, labels = target["boxes"], target["labels"]

        boxes = boxes.as_subclass(torch.Tensor)
        return image, boxes, labels
    
    def __getitem__(self, idx):
        image_data = self.images[idx]
        image = decode_image(str(self.images_paths[image_data["source"]] / image_data["file_name"]), mode=ImageReadMode.RGB)
        ants = self.ant_by_image[image_data["id"]]
        if len(ants) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor([ant["bbox"] for ant in ants], dtype=torch.float32)
            labels = torch.tensor([ant["category_id"] + self.label_offset for ant in ants], dtype=torch.int64)

        orig_size = tuple(image.shape[-2:]) # H, W
        image, boxes, labels = self.apply_transforms(image, boxes, labels)
        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": image_data["id"],
            "orig_size": orig_size,
            "source": image_data["source"]
        }
        return image, target

def collate_fn(batch):
    list_of_images, list_of_targets = zip(*batch)
    return list(list_of_images), list(list_of_targets)
import random
import torch
import torch.nn as nn

class DummyModel(nn.Module):
    def forward(self, images):
        result = []
        for img in images:
            _, h, w = img.shape
            m = random.randint(0, 10)
            if m == 0:
                boxes = torch.zeros((0, 4), dtype=torch.float32, device=img.device)
                labels = torch.zeros((0,), dtype=torch.int64, device=img.device)
                scores = torch.zeros((0,), dtype=torch.float32, device=img.device)
            else:
                xy1 = torch.rand((m, 2), device=img.device) * torch.tensor([w - 1, h - 1], device=img.device)
                wh = torch.rand((m, 2), device=img.device) * 100.0 + 10.0
                xy2 = torch.minimum(xy1 + wh, torch.tensor([w, h], dtype=torch.float32, device=img.device))
                boxes = torch.cat([xy1, xy2], dim=1)
                labels = torch.randint(0, 12, (m,), device=img.device)
                scores = torch.rand((m,), device=img.device)

            result.append({"boxes": boxes, "labels": labels, "scores": scores})
        return result
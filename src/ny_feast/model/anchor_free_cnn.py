import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from ny_feast.model.decode_func import decode_and_nms

class AnchorFreeCnn(nn.Module):

    def __init__(self,
        backbone, 
        num_classes, 
        score_threshold, 
        nms_iou_threshold, 
        max_boxes=100, 
        fpn_ch=128,
        use_panet = False,
        use_ctr = True
    ):

        super().__init__()

        self.use_panet = use_panet
        self.use_ctr = use_ctr

        self.backbone = backbone
        ch3, ch4, ch5 = backbone.feature_info.channels()
        self.strides = backbone.feature_info.reduction()

        if not self.use_panet:
            self.fpn = FPN(out_ch=fpn_ch, ch3=ch3, ch4=ch4, ch5=ch5)
        else:
            self.fpn = PANet(out_ch=fpn_ch, ch3=ch3, ch4=ch4, ch5=ch5)

        self.head = SharedDecoupledHead(in_ch=fpn_ch, num_classes=num_classes, use_ctr=self.use_ctr)

        self.score_threshold = score_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.max_boxes = max_boxes

    def _build_grid(self, fpn_out):
        strides = []
        points = []
        for p_level, stride in zip(fpn_out, self.strides):
            H, W = p_level.shape[-2:]
            device, dtype = p_level.device, p_level.dtype
            ys, xs = torch.meshgrid(torch.arange(H, device=device, dtype=dtype), torch.arange(W, device=device, dtype=dtype), indexing="ij")
            points_level = torch.stack([(xs + 0.5) * stride, (ys + 0.5) * stride], dim=-1).reshape(-1, 2)
            points.append(points_level)
            strides.append(torch.full((H * W,), stride, device=device, dtype=dtype))
        points = torch.cat(points)
        strides = torch.cat(strides)

        return points, strides

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = torch.stack(x, dim=0)

        img_h, img_w = x.shape[-2:]

        features = self.backbone(x)
        fpn_out = self.fpn(*features)
        cls_all, reg_all, ctr_all = self.head(fpn_out)

        points, strides = self._build_grid(fpn_out)

        if self.training:
            return {"cls": cls_all, "reg": reg_all, "ctr": ctr_all, "points": points, "strides": strides}
        else:
            output = decode_and_nms(
                cls_all, 
                reg_all, 
                ctr_all, 
                points, 
                strides, 
                self.score_threshold, 
                self.nms_iou_threshold, 
                img_h, 
                img_w, 
                self.max_boxes
            )
            return output

class DepthwiseSeparableConv(nn.Module):

    def __init__(self, in_ch, stride=1):

        super().__init__()

        self.dws_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=in_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_ch,
                bias=False
            ),
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=in_ch,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False
            ),
            nn.BatchNorm2d(num_features=in_ch),
            nn.SiLU()
        )

    def forward(self, x):
        return self.dws_conv(x)

class FPN(nn.Module):

    def __init__(self, out_ch, ch3, ch4, ch5):

        super().__init__()

        self.lat_conv5 = nn.Conv2d(
            in_channels=ch5,
            out_channels=out_ch,
            kernel_size=1,
            stride=1,
            padding=0
        )
        self.lat_conv4 = nn.Conv2d(
            in_channels=ch4,
            out_channels=out_ch,
            kernel_size=1,
            stride=1,
            padding=0
        )
        self.lat_conv3 = nn.Conv2d(
            in_channels=ch3,
            out_channels=out_ch,
            kernel_size=1,
            stride=1,
            padding=0
        )

        self.dws_conv5 = DepthwiseSeparableConv(in_ch=out_ch)
        self.dws_conv4 = DepthwiseSeparableConv(in_ch=out_ch)
        self.dws_conv3 = DepthwiseSeparableConv(in_ch=out_ch)
        

    def forward(self, C3, C4, C5):
        lat5 = self.lat_conv5(C5)
        P5 = self.dws_conv5(lat5)

        lat4 = self.lat_conv4(C4)
        lat5_up = F.interpolate(lat5, size=lat4.shape[-2:], mode="nearest")
        lat4 = lat4 + lat5_up
        P4 = self.dws_conv4(lat4)

        lat3 = self.lat_conv3(C3)
        lat4_up = F.interpolate(lat4, size=lat3.shape[-2:], mode="nearest")
        lat3 = lat3 + lat4_up
        P3 = self.dws_conv3(lat3)

        return P3, P4, P5

class PANet(FPN):

    def __init__(self, out_ch, ch3, ch4, ch5):

        super().__init__(out_ch, ch3, ch4, ch5)

        self.down3 = DepthwiseSeparableConv(in_ch=out_ch, stride=2)
        self.down4 = DepthwiseSeparableConv(in_ch=out_ch, stride=2)

        self.up_conv4 = DepthwiseSeparableConv(in_ch=out_ch, stride=1)
        self.up_conv5 = DepthwiseSeparableConv(in_ch=out_ch, stride=1)

    def forward(self, C3, C4, C5):
        P3, P4, P5 = super().forward(C3, C4, C5)

        N3 = P3

        n3_down = self.down3(N3)
        N4 = self.up_conv4(n3_down + P4)

        n4_down = self.down4(N4)
        N5 = self.up_conv5(n4_down + P5)

        return N3, N4, N5

class SharedDecoupledHead(nn.Module):

    def __init__(self, in_ch=128, num_classes=12, num_levels=3, prior_prob=0.01, use_ctr=True):

        super().__init__()

        self.use_ctr = use_ctr

        self.cls_tower = nn.Sequential(
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=in_ch,
                kernel_size=3,
                padding=1,
                stride=1,
                bias=False
            ),
            nn.GroupNorm(num_groups=8, num_channels=in_ch),
            nn.SiLU(),
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=in_ch,
                kernel_size=3,
                padding=1,
                stride=1,
                bias=False
            ),
            nn.GroupNorm(num_groups=8, num_channels=in_ch),
            nn.SiLU(),
        )
        self.cls_pred = nn.Conv2d(
            in_channels=in_ch,
            out_channels=num_classes,
            kernel_size=1,
            stride=1,
            padding=0
        )
        bias_value = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_pred.bias, bias_value)

        self.reg_tower = nn.Sequential(
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=in_ch,
                kernel_size=3,
                padding=1,
                stride=1,
                bias=False
            ),
            nn.GroupNorm(num_groups=8, num_channels=in_ch),
            nn.SiLU(),
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=in_ch,
                kernel_size=3,
                padding=1,
                stride=1,
                bias=False
            ),
            nn.GroupNorm(num_groups=8, num_channels=in_ch),
            nn.SiLU(),
        )
        self.reg_pred = nn.Sequential(
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=4,
                kernel_size=1,
                stride=1,
                padding=0
            ),
            nn.Softplus(),
        )

        self.log_scales = nn.Parameter(torch.zeros(num_levels))

        if self.use_ctr:
            self.ctr_pred = nn.Conv2d(
                in_channels=in_ch,
                out_channels=1,
                kernel_size=1,
                stride=1,
                padding=0
            )

    def forward(self, features):
        all_out = {"cls": [], "reg": [], "ctr": []}
        for idx, p_level in enumerate(features):
            cls_tower = self.cls_tower(p_level)
            cls_pred = self.cls_pred(cls_tower)

            reg_tower = self.reg_tower(p_level)
            reg_pred = self.reg_pred(reg_tower) * torch.exp(self.log_scales[idx])

            if self.use_ctr:
                ctr_pred = self.ctr_pred(reg_tower)
                all_out["ctr"].append(ctr_pred.permute(0, 2, 3, 1).flatten(1, 2))

            all_out["cls"].append(cls_pred.permute(0, 2, 3, 1).flatten(1, 2))
            all_out["reg"].append(reg_pred.permute(0, 2, 3, 1).flatten(1, 2))

        cls_all = torch.cat(all_out["cls"], dim=1)
        reg_all = torch.cat(all_out["reg"], dim=1)

        if self.use_ctr:
            ctr_all = torch.cat(all_out["ctr"], dim=1)
        else:
            ctr_all = None

        return cls_all, reg_all, ctr_all

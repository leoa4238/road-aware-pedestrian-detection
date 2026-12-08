"""Road-Guided Attention (RGA) 탐지 모델과 비교 변형들.

학습 시 도로 마스크(make_road_masks.py 출력, 1=road)를 이미지의 4번째 채널(255=도로)로 붙여서 읽는다.
그래서 mosaic, 회전·이동, 뒤집기 같은 기하 증강이 이미지와 마스크에 똑같이 적용된다.
색 증강(HSV, Albumentations)은 앞 3채널(이미지)에만 적용한다.

변형 (--variant)                      추론 입력      설명
    baseline       RGB            YOLO 그대로 (같은 학습 코드로 학습한 기준선)
    road_input     RGB + 마스크   도로 마스크를 입력 채널로 추가 (추론에도 외부 마스크 필요)
    road_head      RGB            도로 분할 head + 보조 손실만 (YOLOP식 다중작업, 탐지 특징에는 반영 안 함)
    cbam           RGB            Detect 입력(P3/P4/P5)에 CBAM. 도로 정보 없음 (attention 자체의 효과)
    rga            RGB            도로 head가 예측한 도로 확률로 공간 attention을 유도 (제안)
    rga_boundary   RGB            rga + 도로 경계 prior (도로 확률의 형태학적 gradient)
    road_risk      RGB            road_head + 위험도 head를 한 네트워크에서 탐지·도로·위험도 손실로 함께 학습 (3-task)

3-task 통합 학습 (road_risk, train_rga.py --variant road_risk --init <road_head best.pt>):
    위험도 head 입력은 risk_head.py와 같다 (P3 RoIAlign 외형 + 도로 확률 RoIAlign 문맥 + 통로 기하 8개).
    기본은 문맥 + 기하 (--risk-use). 이때 위험도 손실은 도로 확률 RoIAlign을 거쳐 도로 head와 backbone으로 전해진다.
    정답 등급은 증강된 배치에서 바로 만든다: 증강된 정답 보행자 박스 + 4번째 채널(SegFormer 도로 마스크)에
    eval_risk.risk_levels 규칙 적용 (오프라인 정답 등급과 같은 정의). 학습 때 입력 박스는 정답 박스를 조금 흔들어
    탐지 박스 오차에 익숙해지게 한다. 외형·문맥 경로는 미분 가능하므로 위험도 손실이 backbone, neck, 도로 head까지 전해진다.
    통로 기하는 이미지 하단 가운데를 자차 위치로 보므로 mosaic, 이동(translate) 증강은 끄고 학습한다 (train_rga.py가 자동 설정).

RGA 블록 (레벨 i의 특징 F, 도로 확률 r):
    Mc = sigmoid(MLP(AvgPool(F)) + MLP(MaxPool(F)))                  채널 attention (CBAM과 같음)
    Ms = sigmoid(Conv7x7([mean_c(F), max_c(F), r (, b)]))            도로 유도 공간 attention
    F' = F * (1 + gamma * (Mc * Ms - 1)),  gamma 초기값 0               학습 시작 시 기준선과 동일
CBAM 변형은 Ms의 입력에서 r, b만 뺀 것이므로 "도로 정보의 효과"만 분리해서 비교할 수 있다.
도로 확률 r은 detach 해서 쓴다. 도로 head는 도로 손실로만 학습되고 r은 계속 "도로 확률" 의미를 유지한다.

학습한 가중치를 불러올 때는 이 파일이 `rga` 모듈로 import 가능해야 한다 (aihub/ 폴더가 sys.path에 있을 것).
aihub/*.py 스크립트로 실행하면 자동으로 그렇게 된다.
"""
from __future__ import annotations

import argparse
import weakref
from copy import copy, deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.data.augment import Albumentations, Compose, Format, RandomHSV
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.nn.modules import Conv
from ultralytics.nn.tasks import DetectionModel, yaml_model_load
from ultralytics.utils import LOGGER, colorstr
from ultralytics.utils.patches import imread
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.torch_utils import de_parallel
from torchvision.ops import roi_align

VARIANTS = ("baseline", "road_input", "road_head", "cbam", "rga", "rga_boundary", "road_risk")
HEAD_VARIANTS = {"road_head", "rga", "rga_boundary", "road_risk"}
PRIOR_CHANNELS = {"cbam": 0, "rga": 1, "rga_boundary": 2}  # 공간 attention에 추가로 들어가는 도로 채널 수
ROAD_VALUE = 1  # make_road_masks.py 마스크에서 road 값

# 마지막 forward의 도로 logits. 모듈 속성으로 두면 EMA/체크포인트 deepcopy에 텐서가 끼어들어서 따로 둔다.
# 모델 객체를 약한 참조로 키로 쓰므로 모델이 사라지면 함께 지워진다.
_ROAD_LOGITS: "weakref.WeakKeyDictionary[nn.Module, torch.Tensor]" = weakref.WeakKeyDictionary()
_NECK_FEATS: "weakref.WeakKeyDictionary[nn.Module, list]" = weakref.WeakKeyDictionary()  # road_risk: Detect 입력

# 위험도 head (risk_head.py 단독 학습과 road_risk 통합 학습이 같이 쓴다)
GEO_NAMES = ["lateral_m", "edge_dist_m", "on_road", "on_ego", "h_norm", "foot_y", "center_offset", "image_road_ratio"]
RISK_INPUTS = ("app", "ctx", "geo")
# 분리 학습 ablation(2026-12): 외형(app)을 넣으면 과적합(train loss -> 0, val macro-F1 하락), ctx+geo가 가장 좋음
RISK_DEFAULT_USE = ("ctx", "geo")
RISK_RULE = {"lat_m": 2.0, "edge_m": 1.0, "near_h": 0.10, "ped_height": 1.7, "road_thr": 0.5}
RISK_CLASS_WEIGHT = (0.85, 0.74, 2.10)  # 정답 등급 비율(안전 39%, 주의 45%, 위험 16%)의 역수
MASK_W = 640  # 위험 등급 판정에 쓰는 도로 지도 가로 크기 (SegFormer 마스크와 같게)


# ----------------------------------------------------------------------------- 데이터
def road_mask_path(image_file: str | Path) -> Path:
    """<data>/images/<split>/<stem>.jpg -> <data>/road_masks/<split>/<stem>.png"""
    p = Path(image_file)
    return p.parents[2] / "road_masks" / p.parent.name / f"{p.stem}.png"


class _RGBOnly:
    """색 증강을 앞 3채널(이미지)에만 적용하고 도로 채널은 그대로 둔다."""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, labels):
        img = labels["img"]
        if img.ndim == 3 and img.shape[2] > 3:
            extra = img[..., 3:]
            labels["img"] = np.ascontiguousarray(img[..., :3])
            labels = self.transform(labels)
            labels["img"] = np.concatenate([labels["img"], extra], axis=2)
            return labels
        return self.transform(labels)


class _FormatRGB:
    """Format은 3채널일 때만 BGR->RGB로 뒤집는다. 4채널이면 앞 3채널만 직접 RGB 순서로 바꾼 뒤 넘긴다."""

    def __init__(self, transform: Format):
        self.transform = transform

    def __getattr__(self, name):
        # 데이터 로더 작업 프로세스로 pickle 복원될 때 self.transform이 아직 없으면 무한 재귀가 나므로 막는다
        if name == "transform":
            raise AttributeError(name)
        return getattr(self.transform, name)

    def __call__(self, labels):
        img = labels["img"]
        if img.ndim == 3 and img.shape[2] == 4:
            labels["img"] = np.ascontiguousarray(img[..., [2, 1, 0, 3]])
        return self.transform(labels)


def _wrap_transforms(compose: Compose) -> None:
    for i, t in enumerate(compose.transforms):
        if isinstance(t, Compose):
            _wrap_transforms(t)
        elif isinstance(t, (RandomHSV, Albumentations)):
            compose.transforms[i] = _RGBOnly(t)
        elif isinstance(t, Format):
            compose.transforms[i] = _FormatRGB(t)


class RoadMaskDataset(YOLODataset):
    """이미지 BGR 3채널 + 도로 채널(255=road, 0=그 외)을 4채널로 읽는 YOLO 데이터셋.

    mosaic 빈칸은 114로 채워지므로 모델 쪽에서는 도로 채널을 0.5(=127.5/255) 기준으로 이진화해서 쓴다.
    """

    def __init__(self, *args, **kwargs):
        self.missing_masks = 0
        super().__init__(*args, **kwargs)
        if self.cache == "disk":
            raise ValueError("RoadMaskDataset은 cache='disk'를 지원하지 않습니다 (도로 채널이 빠짐). cache=False 또는 'ram'을 쓰세요.")

    def _read_road(self, image_file: str, w: int, h: int) -> np.ndarray:
        mask = imread(str(road_mask_path(image_file)), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            self.missing_masks += 1
            if self.missing_masks in (1, 100, 1000):
                LOGGER.warning(f"{self.prefix}도로 마스크 없음 ({self.missing_masks}개째): {road_mask_path(image_file)}")
            return np.zeros((h, w), dtype=np.uint8)
        road = (mask == ROAD_VALUE).astype(np.uint8) * 255
        if road.shape[:2] != (h, w):
            road = cv2.resize(road, (w, h), interpolation=cv2.INTER_NEAREST)
        return road

    def load_image(self, i, rect_mode=True):
        # BaseDataset.load_image와 같은 흐름(리사이즈, mosaic 버퍼)에 도로 채널만 추가한다
        if self.ims[i] is not None:
            return self.ims[i], self.im_hw0[i], self.im_hw[i]
        f = self.im_files[i]
        im = imread(f, cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"Image Not Found {f}")
        h0, w0 = im.shape[:2]
        im = np.concatenate([im, self._read_road(f, w0, h0)[..., None]], axis=2)
        if rect_mode:
            r = self.imgsz / max(h0, w0)
            if r != 1:
                w, h = (min(int(np.ceil(w0 * r)), self.imgsz), min(int(np.ceil(h0 * r)), self.imgsz))
                im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
        elif not (h0 == w0 == self.imgsz):
            im = cv2.resize(im, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        if self.augment:
            self.ims[i], self.im_hw0[i], self.im_hw[i] = im, (h0, w0), im.shape[:2]
            self.buffer.append(i)
            if 1 < len(self.buffer) >= self.max_buffer_length:
                j = self.buffer.pop(0)
                if self.cache != "ram":
                    self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None
        return im, (h0, w0), im.shape[:2]

    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        _wrap_transforms(transforms)
        return transforms


def build_road_dataset(cfg, img_path, batch, data, mode="train", rect=False, stride=32):
    """ultralytics build_yolo_dataset과 같은 설정으로 RoadMaskDataset을 만든다."""
    return RoadMaskDataset(
        img_path=img_path,
        imgsz=cfg.imgsz,
        batch_size=batch,
        augment=mode == "train",
        hyp=cfg,
        rect=cfg.rect or rect,
        cache=cfg.cache or None,
        single_cls=cfg.single_cls or False,
        stride=int(stride),
        pad=0.0 if mode == "train" else 0.5,
        prefix=colorstr(f"{mode}: "),
        task=cfg.task,
        classes=cfg.classes,
        data=data,
        fraction=cfg.fraction if mode == "train" else 1.0,
    )


# ----------------------------------------------------------------------------- 모듈
class ChannelGate(nn.Module):
    """CBAM 채널 attention."""

    def __init__(self, c: int, reduction: int = 16):
        super().__init__()
        hidden = max(c // reduction, 8)
        self.mlp = nn.Sequential(nn.Conv2d(c, hidden, 1, bias=False), nn.SiLU(), nn.Conv2d(hidden, c, 1, bias=False))

    def forward(self, x):
        return torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))


class SpatialGate(nn.Module):
    """공간 attention. prior_channels > 0이면 도로 확률(과 경계)을 함께 입력받는다."""

    def __init__(self, prior_channels: int = 0, k: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2 + prior_channels, 1, k, padding=k // 2)

    def forward(self, x, prior=None):
        maps = [x.mean(1, keepdim=True), x.amax(1, keepdim=True)]
        if prior is not None:
            maps.append(prior.to(x.dtype))
        return torch.sigmoid(self.conv(torch.cat(maps, 1)))


class GuidedAttention(nn.Module):
    """F' = F * (1 + gamma * (Mc * Ms - 1)). gamma=0에서 시작해 처음에는 항등 함수다."""

    def __init__(self, c: int, prior_channels: int = 0):
        super().__init__()
        self.channel = ChannelGate(c)
        self.spatial = SpatialGate(prior_channels)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x, prior=None):
        att = self.channel(x) * self.spatial(x, prior)
        return x * (1 + self.gamma.to(x.dtype) * (att - 1))


class RoadHead(nn.Module):
    """P3(stride 8) 특징에서 도로 logits을 예측하는 가벼운 head."""

    def __init__(self, c: int, hidden: int = 64, prior: float = 0.25):
        super().__init__()
        self.conv = Conv(c, hidden, 3)
        self.out = nn.Conv2d(hidden, 1, 1)
        nn.init.constant_(self.out.bias, float(np.log(prior / (1 - prior))))  # 평균 도로 비율로 초기화

    def forward(self, x):
        return self.out(self.conv(x))


class NeckAttention(nn.Module):
    """Detect 직전의 [P3, P4, P5]에 도로 head와 attention을 적용한다."""

    def __init__(self, channels: list[int], variant: str):
        super().__init__()
        self.road_head = RoadHead(channels[0]) if variant in HEAD_VARIANTS else None
        self.boundary = variant == "rga_boundary"
        n_prior = PRIOR_CHANNELS.get(variant)
        self.blocks = nn.ModuleList(GuidedAttention(c, n_prior) for c in channels) if n_prior is not None else None

    def forward(self, feats):
        logits = self.road_head(feats[0]) if self.road_head is not None else None
        if self.blocks is None:
            return feats, logits
        r = torch.sigmoid(logits).detach() if logits is not None else None
        out = []
        for f, block in zip(feats, self.blocks):
            prior = None
            if r is not None:
                ri = r if r.shape[-2:] == f.shape[-2:] else F.adaptive_avg_pool2d(r, f.shape[-2:])
                prior = ri
                if self.boundary:
                    # 형태학적 gradient(dilate - erode): 도로 경계 부근에서 크다
                    edge = F.max_pool2d(ri, 3, 1, 1) + F.max_pool2d(-ri, 3, 1, 1)
                    prior = torch.cat([ri, edge], 1)
            out.append(block(f, prior))
        return out, logits


class RiskHead(nn.Module):
    """보행자 하나마다 외형(app) + 도로 문맥(ctx) + 통로 기하(geo)로 안전/주의/위험 logits."""

    def __init__(self, c_app: int, n_geo: int = len(GEO_NAMES), use: tuple[str, ...] = RISK_INPUTS, n_cls: int = 3):
        super().__init__()
        self.use = tuple(use)
        dim = 0
        if "app" in self.use:
            self.app = nn.Sequential(nn.Conv2d(c_app, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
                                     nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(256, 128), nn.SiLU())
            dim += 128
        if "ctx" in self.use:
            self.ctx = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.SiLU(), nn.AdaptiveAvgPool2d(3), nn.Flatten(),
                                     nn.Linear(144, 32), nn.SiLU())
            dim += 32
        if "geo" in self.use:
            self.geo = nn.Sequential(nn.Linear(n_geo, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
            dim += 32
        self.cls = nn.Sequential(nn.Linear(dim, 128), nn.SiLU(), nn.Dropout(0.2), nn.Linear(128, n_cls))

    def forward(self, app, ctx, geo):
        parts = []
        if "app" in self.use:
            parts.append(self.app(app))
        if "ctx" in self.use:
            parts.append(self.ctx(ctx))
        if "geo" in self.use:
            parts.append(self.geo(geo))
        return self.cls(torch.cat(parts, 1))


def risk_rois(feat: torch.Tensor, prob: torch.Tensor, rois: torch.Tensor, in_w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """rois: (N, 5) [이미지 번호, x1, y1, x2, y2] 입력 텐서 픽셀 좌표. feat: P3 (stride 8), prob: 도로 확률 (B, 1, h, w).
    반환: 외형 (N, C, 7, 7), 발 주변 도로 문맥 (N, 1, 7, 7). 미분 가능."""
    rois = rois.float()
    x1, y1, x2, y2 = rois[:, 1], rois[:, 2], rois[:, 3], rois[:, 4]
    w, h, cx = x2 - x1, y2 - y1, (x1 + x2) / 2
    wc = torch.maximum(3 * w, h)  # 발 주변 창: 폭 max(3w, h), 발 위아래 0.5h
    crois = torch.stack([rois[:, 0], cx - wc / 2, y2 - 0.5 * h, cx + wc / 2, y2 + 0.5 * h], 1)
    app = roi_align(feat.float(), rois, 7, 1 / 8, 2, True)
    ctx = roi_align(prob.float(), crois, 7, prob.shape[-1] / in_w, 2, True)
    return app, ctx


def content_region(ori_hw, in_hw, imgsz: int | None = None) -> tuple[int, int, int, int]:
    """letterbox된 입력 텐서(in_hw) 안에서 원본 영상이 차지하는 영역 (top, left, h, w). 가운데 정렬 letterbox 가정.
    학습(정사각 imgsz)과 검증(rect 배치, 확대 없음) 모두 맞는다."""
    h0, w0 = int(ori_hw[0]), int(ori_hw[1])
    hh, ww = in_hw
    imgsz = int(imgsz or max(hh, ww))
    r = imgsz / max(h0, w0)  # load_image: 긴 변을 imgsz로
    h1, w1 = min(int(np.ceil(h0 * r)), imgsz), min(int(np.ceil(w0 * r)), imgsz)
    r2 = min(hh / h1, ww / w1, 1.0)  # LetterBox (학습은 정사각이라 1, 검증은 scaleup=False)
    nh, nw = int(round(h1 * r2)), int(round(w1 * r2))
    top, left = int(round((hh - nh) / 2 - 0.1)), int(round((ww - nw) / 2 - 0.1))
    return max(top, 0), max(left, 0), min(nh, hh), min(nw, ww)


# ----------------------------------------------------------------------------- 모델
class RoadAwareDetectionModel(DetectionModel):
    def __init__(self, cfg="yolov8s.yaml", ch=3, nc=None, verbose=True, variant=None, road_loss_weight=None,
                 risk_loss_weight=None, risk_use=None):
        cfg = deepcopy(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
        variant = variant or cfg.get("road_variant", "baseline")
        if variant not in VARIANTS:
            raise ValueError(f"variant={variant}, 가능한 값: {VARIANTS}")
        cfg["road_variant"] = variant
        cfg["road_loss_weight"] = float(road_loss_weight if road_loss_weight is not None else cfg.get("road_loss_weight", 1.0))
        super().__init__(cfg, ch=4 if variant == "road_input" else 3, nc=nc, verbose=False)
        self.road_variant = variant
        self.road_loss_weight = cfg["road_loss_weight"]
        if variant in HEAD_VARIANTS or variant in PRIOR_CHANNELS:
            channels = [branch[0].conv.in_channels for branch in self.model[-1].cv2]
            self.neck_attn = NeckAttention(channels, variant)
        if variant == "road_risk":
            self.p3_index = [float(s) for s in self.stride].index(8.0)
            cfg["risk_loss_weight"] = float(risk_loss_weight if risk_loss_weight is not None
                                            else cfg.get("risk_loss_weight", 1.0))
            cfg.setdefault("risk_rule", dict(RISK_RULE))
            cfg["risk_use"] = list(risk_use or cfg.get("risk_use", RISK_DEFAULT_USE))
            self.risk_loss_weight = cfg["risk_loss_weight"]
            self.risk_rule = dict(cfg["risk_rule"])
            self.risk_head = RiskHead(channels[self.p3_index], use=tuple(cfg["risk_use"]))
        if verbose:
            self.info()

    def _prepare_input(self, x):
        road_input = getattr(self, "road_variant", None) == "road_input" or (
            getattr(self, "road_variant", None) is None and x.shape[1] == 4)
        if x.shape[1] > 3:
            rgb, road = x[:, :3], (x[:, 3:4] > 0.5).to(x.dtype)  # mosaic 빈칸(114/255)은 도로 아님
            return torch.cat([rgb, road], 1) if road_input else rgb
        if road_input:  # 마스크 없이 호출된 경우(워밍업 등): 도로 채널 0
            return torch.cat([x, x.new_zeros(x.shape[0], 1, *x.shape[2:])], 1)
        return x

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        x = self._prepare_input(x)
        attn = getattr(self, "neck_attn", None)
        if attn is None:
            return super()._predict_once(x, profile, visualize, embed)
        y, last = [], self.model[-1]
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            if m is last:
                x, logits = attn(x)
                if logits is not None:
                    _ROAD_LOGITS[self] = logits
                if getattr(self, "risk_head", None) is not None:
                    _NECK_FEATS[self] = list(x)  # Detect가 리스트를 제자리에서 바꾸므로 복사
            x = m(x)
            y.append(x if m.i in self.save else None)
        return x

    def loss(self, batch, preds=None):
        """탐지 손실(box, cls, dfl) + 도로 분할 BCE 손실. 도로 head가 없는 변형은 road_loss=0."""
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        img = batch["img"]
        if preds is None:
            preds = self.forward(img)
        det_loss, det_items = self.criterion(preds, batch)
        logits = _ROAD_LOGITS.pop(self, None)
        road = det_loss.new_zeros(())
        if logits is not None and img.shape[1] > 3:
            target = F.adaptive_avg_pool2d((img[:, 3:4] > 0.5).float(), logits.shape[-2:])
            road = F.binary_cross_entropy_with_logits(logits.float(), target)
        weighted = (road * img.shape[0] * self.road_loss_weight).reshape(1).to(det_loss.dtype)
        loss, items = torch.cat([det_loss, weighted]), torch.cat([det_items, road.detach().reshape(1).to(det_items.dtype)])
        if getattr(self, "risk_head", None) is None:
            return loss, items
        feats = _NECK_FEATS.pop(self, None)
        risk = det_loss.new_zeros(())
        if feats is not None and logits is not None and img.shape[1] > 3:
            risk = self.risk_loss(batch, feats[self.p3_index], logits)
        weighted = (risk * img.shape[0] * self.risk_loss_weight).reshape(1).to(det_loss.dtype)
        return torch.cat([loss, weighted]), torch.cat([items, risk.detach().reshape(1).to(items.dtype)])

    def risk_loss(self, batch: dict, feat: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """증강된 배치의 정답 보행자마다 위험도 head 교차 엔트로피. 정답 등급은 정답 박스 + SegFormer 도로 채널의 규칙 판정."""
        from eval_risk import risk_levels  # 순환 import 방지

        img = batch["img"]
        n_img, _, hh, ww = img.shape
        names = getattr(self, "names", None) or {}
        ped = next((int(k) for k, v in names.items() if v == "pedestrian"), None)
        if ped is None:
            return feat.new_zeros(())
        cls = batch["cls"].view(-1).to(feat.device)
        sel = cls == ped
        if not bool(sel.any()):
            return feat.new_zeros(())
        rule = argparse.Namespace(**self.risk_rule)
        imgsz = getattr(getattr(self, "args", None), "imgsz", None)  # 트레이너가 model.args를 붙인다
        boxes = (xywh2xyxy(batch["bboxes"].to(feat.device)[sel].float())
                 * torch.tensor([ww, hh, ww, hh], device=feat.device)).cpu().numpy()
        bidx = batch["batch_idx"].view(-1).to(feat.device)[sel].long().cpu().numpy()
        prob = torch.sigmoid(logits.float())
        prob_in = F.interpolate(prob.detach(), size=(hh, ww), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
        road_in = (img[:, 3] > 0.5).cpu().numpy()
        rng = np.random.default_rng()
        rois, geos, ys = [], [], []
        for k in np.unique(bidx):
            b = boxes[bidx == k]
            top, left, nh, nw = content_region(batch["ori_shape"][k], (hh, ww), imgsz)
            mh = max(int(round(MASK_W * nh / nw)), 1)
            road_gt = cv2.resize(road_in[k, top:top + nh, left:left + nw].astype(np.uint8), (MASK_W, mh),
                                 interpolation=cv2.INTER_NEAREST).astype(bool)
            road_pr = cv2.resize(prob_in[k, top:top + nh, left:left + nw], (MASK_W, mh),
                                 interpolation=cv2.INTER_LINEAR) >= rule.road_thr
            scale = np.array([left, top, left, top], np.float32), np.array([nw, nh, nw, nh], np.float32)
            ys.append(risk_levels(np.clip((b - scale[0]) / scale[1], 0, 1), road_gt, rule)["level"].to_numpy())
            if self.training:  # 탐지 박스 오차 흉내: 폭·높이의 5% 표준편차로 좌표를 흔든다
                wh = np.tile(b[:, 2:] - b[:, :2], 2)
                b = b + rng.normal(0, 0.05, b.shape).astype(np.float32) * wh
                b[:, 2:] = np.maximum(b[:, 2:], b[:, :2] + 2)
            geos.append(geo_features_rule(np.clip((b - scale[0]) / scale[1], 0, 1), road_pr, rule))
            rois.append(np.concatenate([np.full((len(b), 1), k, np.float32), b], 1))
        rois_t = torch.from_numpy(np.concatenate(rois)).float().to(feat.device)
        geo_t = torch.from_numpy(np.concatenate(geos)).float().to(feat.device)
        y_t = torch.from_numpy(np.concatenate(ys)).long().to(feat.device)
        with torch.autocast(device_type=feat.device.type, enabled=False):
            app, ctx = risk_rois(feat, prob, rois_t, ww)
            dt = next(self.risk_head.parameters()).dtype  # 학습 중 검증에서는 모델 전체가 half
            out = self.risk_head(app.to(dt), ctx.to(dt), geo_t.to(dt)).float()
            w = torch.tensor(RISK_CLASS_WEIGHT, device=feat.device)
            if not bool((y_t >= 0).any()):  # 배치 전체가 판단불가(통로 추출 실패)면 손실 0
                return out.sum() * 0.0
            return F.cross_entropy(out, y_t, weight=w, ignore_index=-1)  # 판단불가(-1)는 학습에서 뺀다

    @torch.no_grad()
    def predict_road(self, img: torch.Tensor) -> torch.Tensor | None:
        """도로 확률 맵 (stride 8). 도로 head가 없는 변형이면 None."""
        self.forward(img)
        logits = _ROAD_LOGITS.pop(self, None)
        return None if logits is None else torch.sigmoid(logits)


def geo_features_rule(boxes: np.ndarray, road: np.ndarray, args) -> np.ndarray:
    """통로 기하 특징 8개 (GEO_NAMES 순서). boxes: (N, 4) 정규화 xyxy, road: (H, W) bool 도로 지도."""
    from eval_risk import risk_levels

    lv = risk_levels(boxes, road, args)
    h = boxes[:, 3] - boxes[:, 1]
    return np.stack([
        np.minimum(lv["lateral_m"].to_numpy(dtype=float), 10) / 10,
        np.minimum(lv["edge_dist_m"].to_numpy(dtype=float), 5) / 5,
        lv["on_road"].to_numpy(dtype=float),
        lv["on_ego"].to_numpy(dtype=float),
        np.clip(h * 5, 0, 2),
        boxes[:, 3],
        np.abs((boxes[:, 0] + boxes[:, 2]) / 2 - 0.5) * 2,
        np.full(len(boxes), road.mean()),
    ], 1).astype(np.float32).reshape(-1, len(GEO_NAMES))


# ----------------------------------------------------------------------------- 학습/평가
class RoadValidator(DetectionValidator):
    def build_dataset(self, img_path, mode="val", batch=None):
        return build_road_dataset(self.args, img_path, batch, self.data, mode=mode, stride=self.stride)


class RoadTrainer(DetectionTrainer):
    """train()을 부르기 전에 road_variant, road_loss_weight를 지정한다. 이어서 학습할 때는 체크포인트 값을 쓴다."""

    road_variant = "baseline"
    road_loss_weight = 1.0
    risk_loss_weight = 1.0
    risk_use = RISK_DEFAULT_USE
    force_variant = False  # True면 체크포인트(예: road_head best.pt)에서 시작하되 구조는 road_variant로 바꾼다
    risk_lr_mult = 10.0  # 새로 붙인 위험도 head만 학습률을 높인다 (나머지는 이미 수렴한 가중치의 미세조정)

    def validate(self):
        """road_risk는 best.pt를 val 위험도 손실이 가장 낮은 epoch으로 고른다 (조기 종료와 같은 선택).
        탐지 mAP 기준으로 고르면 위험도 head가 덜 배운 초반 epoch이 뽑힌다 (2026-12 실험: 탐지는 epoch 내내 거의 일정,
        val risk_loss는 5 epoch 근처 최저 후 과적합으로 상승)."""
        if self.road_variant != "road_risk":
            return super().validate()
        metrics = self.validator(self)
        metrics.pop("fitness", None)
        risk = metrics.get("val/risk_loss")
        fitness = -float(risk) if risk is not None else -float(self.loss.detach().cpu().numpy())
        if self.best_fitness is None or self.best_fitness < fitness:
            self.best_fitness = fitness
        return metrics, fitness

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        opt = super().build_optimizer(model, name, lr, momentum, decay, iterations)
        head = getattr(de_parallel(model), "risk_head", None)
        if head is None or self.risk_lr_mult == 1:
            return opt
        ids = {id(p) for p in head.parameters()}
        for g in opt.param_groups:
            g["params"] = [p for p in g["params"] if id(p) not in ids]
        base = opt.param_groups[0]["lr"]
        opt.add_param_group({"params": [p for p in head.parameters() if p.requires_grad],
                             "lr": base * self.risk_lr_mult, "weight_decay": decay})
        LOGGER.info(f"{colorstr('road-aware:')} risk head lr x{self.risk_lr_mult} ({len(ids)} tensors)")
        return opt

    def build_dataset(self, img_path, mode="train", batch=None):
        gs = max(int(de_parallel(self.model).stride.max() if self.model else 0), 32)
        return build_road_dataset(self.args, img_path, batch, self.data, mode=mode, rect=mode == "val", stride=gs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        from_ckpt = isinstance(cfg, dict) and "road_variant" in cfg and not self.force_variant
        model = RoadAwareDetectionModel(
            cfg, nc=self.data["nc"], verbose=verbose,
            variant=None if from_ckpt else self.road_variant,
            road_loss_weight=None if from_ckpt else self.road_loss_weight,
            risk_loss_weight=None if from_ckpt else self.risk_loss_weight,
            risk_use=None if from_ckpt else self.risk_use,
        )
        if weights:
            model.load(weights, verbose=verbose)
            first = model.model[0].conv.weight
            src_in = de_parallel(weights).model[0].conv.weight.shape[1] if isinstance(weights, nn.Module) else None
            if model.road_variant == "road_input" and src_in == 3:
                with torch.no_grad():
                    first[:, 3:] = 0  # 사전학습 RGB 가중치 + 도로 채널 0으로 시작 (처음에는 기준선과 동일)
        self.road_variant = model.road_variant
        extra = (f" risk_loss_weight={model.risk_loss_weight} risk_use={','.join(model.risk_head.use)}"
                 if model.road_variant == "road_risk" else "")
        LOGGER.info(f"{colorstr('road-aware:')} variant={model.road_variant} road_loss_weight={model.road_loss_weight}{extra}")
        return model

    def get_validator(self):
        self.loss_names = ("box_loss", "cls_loss", "dfl_loss", "road_loss") + (
            ("risk_loss",) if self.road_variant == "road_risk" else ())
        return RoadValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

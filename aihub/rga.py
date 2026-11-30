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
from ultralytics.utils.torch_utils import de_parallel

VARIANTS = ("baseline", "road_input", "road_head", "cbam", "rga", "rga_boundary")
HEAD_VARIANTS = {"road_head", "rga", "rga_boundary"}
PRIOR_CHANNELS = {"cbam": 0, "rga": 1, "rga_boundary": 2}  # 공간 attention에 추가로 들어가는 도로 채널 수
ROAD_VALUE = 1  # make_road_masks.py 마스크에서 road 값

# 마지막 forward의 도로 logits. 모듈 속성으로 두면 EMA/체크포인트 deepcopy에 텐서가 끼어들어서 따로 둔다.
# 모델 객체를 약한 참조로 키로 쓰므로 모델이 사라지면 함께 지워진다.
_ROAD_LOGITS: "weakref.WeakKeyDictionary[nn.Module, torch.Tensor]" = weakref.WeakKeyDictionary()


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


# ----------------------------------------------------------------------------- 모델
class RoadAwareDetectionModel(DetectionModel):
    def __init__(self, cfg="yolov8s.yaml", ch=3, nc=None, verbose=True, variant=None, road_loss_weight=None):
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
        return torch.cat([det_loss, weighted]), torch.cat([det_items, road.detach().reshape(1).to(det_items.dtype)])

    @torch.no_grad()
    def predict_road(self, img: torch.Tensor) -> torch.Tensor | None:
        """도로 확률 맵 (stride 8). 도로 head가 없는 변형이면 None."""
        self.forward(img)
        logits = _ROAD_LOGITS.pop(self, None)
        return None if logits is None else torch.sigmoid(logits)


# ----------------------------------------------------------------------------- 학습/평가
class RoadValidator(DetectionValidator):
    def build_dataset(self, img_path, mode="val", batch=None):
        return build_road_dataset(self.args, img_path, batch, self.data, mode=mode, stride=self.stride)


class RoadTrainer(DetectionTrainer):
    """train()을 부르기 전에 road_variant, road_loss_weight를 지정한다. 이어서 학습할 때는 체크포인트 값을 쓴다."""

    road_variant = "baseline"
    road_loss_weight = 1.0

    def build_dataset(self, img_path, mode="train", batch=None):
        gs = max(int(de_parallel(self.model).stride.max() if self.model else 0), 32)
        return build_road_dataset(self.args, img_path, batch, self.data, mode=mode, rect=mode == "val", stride=gs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        from_ckpt = isinstance(cfg, dict) and "road_variant" in cfg
        model = RoadAwareDetectionModel(
            cfg, nc=self.data["nc"], verbose=verbose,
            variant=None if from_ckpt else self.road_variant,
            road_loss_weight=None if from_ckpt else self.road_loss_weight,
        )
        if weights:
            model.load(weights, verbose=verbose)
            first = model.model[0].conv.weight
            src_in = de_parallel(weights).model[0].conv.weight.shape[1] if isinstance(weights, nn.Module) else None
            if model.road_variant == "road_input" and src_in == 3:
                with torch.no_grad():
                    first[:, 3:] = 0  # 사전학습 RGB 가중치 + 도로 채널 0으로 시작 (처음에는 기준선과 동일)
        self.road_variant = model.road_variant
        LOGGER.info(f"{colorstr('road-aware:')} variant={model.road_variant} road_loss_weight={model.road_loss_weight}")
        return model

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss", "road_loss"
        return RoadValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

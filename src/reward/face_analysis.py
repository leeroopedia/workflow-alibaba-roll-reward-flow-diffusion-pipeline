"""Face detection, recognition, and reward scoring for video diffusion training.

Provides a complete face analysis pipeline that:
1. Detects faces in video frames using SCRFD
2. Extracts face embeddings using ArcFace
3. Detects facial landmarks
4. Computes face identity preservation scores as reward signals

Inspired by https://github.com/deepinsight/insightface
"""

import math
import os
from typing import Optional, Tuple

import numpy as np
import onnx
import torch
import torch.nn.functional as F
import torchvision.ops as ops
from onnx2torch import convert
from skimage import transform as trans
from torchvision.transforms.functional import resize

# Standard face alignment reference points for ArcFace
ARCFACE_DST = torch.tensor(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]]
).float()


def distance2bbox(
    points: torch.Tensor,
    distance: torch.Tensor,
    max_shape: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Decode distance predictions to bounding boxes.

    Args:
        points: Anchor points of shape (N, 2) as [x, y].
        distance: Predicted distances from each point to box edges (left, top, right, bottom).
        max_shape: Optional (height, width) to clamp box coordinates.

    Returns:
        Decoded bounding boxes of shape (N, 4) as [x1, y1, x2, y2].
    """
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    if max_shape is not None:
        x1 = x1.clamp(min=0, max=max_shape[1])
        y1 = y1.clamp(min=0, max=max_shape[0])
        x2 = x2.clamp(min=0, max=max_shape[1])
        y2 = y2.clamp(min=0, max=max_shape[0])
    return torch.stack([x1, y1, x2, y2], dim=-1)


def distance2kps(
    points: torch.Tensor,
    distance: torch.Tensor,
    max_shape: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Decode distance predictions to facial keypoints.

    Args:
        points: Anchor points of shape (N, 2).
        distance: Predicted distances to keypoints.
        max_shape: Optional (height, width) to clamp coordinates.

    Returns:
        Decoded keypoints tensor.
    """
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, i % 2] + distance[:, i]
        py = points[:, i % 2 + 1] + distance[:, i + 1]
        if max_shape is not None:
            px = px.clamp(min=0, max=max_shape[1])
            py = py.clamp(min=0, max=max_shape[0])
        preds.append(px)
        preds.append(py)
    return torch.stack(preds, dim=-1)


def estimate_norm(
    lmk: np.ndarray,
    image_size: int = 112,
    mode: str = "arcface",
) -> torch.Tensor:
    """Estimate the similarity transform for face alignment.

    Args:
        lmk: Facial landmarks of shape (5, 2).
        image_size: Target aligned face image size.
        mode: Alignment mode (only 'arcface' supported).

    Returns:
        3x3 homogeneous transformation matrix.
    """
    assert lmk.shape == (5, 2)
    assert image_size % 112 == 0 or image_size % 128 == 0

    if image_size % 112 == 0:
        ratio = float(image_size) / 112.0
        diff_x = 0
    else:
        ratio = float(image_size) / 128.0
        diff_x = 8.0 * ratio

    dst = ARCFACE_DST * ratio
    dst[:, 0] += diff_x
    tform = trans.SimilarityTransform()
    tform.estimate(lmk, dst)
    return torch.from_numpy(tform.params).float()


def norm_crop(
    img: torch.Tensor,
    landmark: torch.Tensor,
    image_size: int = 112,
    mode: str = "arcface",
) -> torch.Tensor:
    """Crop and align a face region from an image using landmarks.

    Args:
        img: Input image tensor of shape (C, H, W).
        landmark: 5-point facial landmarks of shape (5, 2).
        image_size: Output aligned face size.
        mode: Alignment mode.

    Returns:
        Aligned face image of shape (C, image_size, image_size).
    """
    M_homogeneous = estimate_norm(landmark.cpu().numpy() if isinstance(landmark, torch.Tensor) else landmark,
                                  image_size, mode)
    C, H, W = img.shape
    img = img.unsqueeze(0)
    T = torch.tensor([[2 / W, 0, -1], [0, 2 / H, -1], [0, 0, 1]])
    T_inv = torch.inverse(T)
    theta = torch.inverse(T @ M_homogeneous @ T_inv)
    theta = theta[:2, :].unsqueeze(0).to(img.device)
    grid = F.affine_grid(theta, img.size(), align_corners=True)
    transformed = F.grid_sample(img, grid, align_corners=True)
    warped = transformed[0][:, :image_size, :image_size]
    return warped


def invert_affine_transform(matrix: torch.Tensor) -> torch.Tensor:
    """Invert a 2x3 affine transformation matrix.

    Args:
        matrix: Affine transformation matrix of shape (*, 2, 3).

    Returns:
        Inverted affine matrix of shape (*, 2, 3).
    """
    L = matrix[..., :2]
    T = matrix[..., 2:]
    a, b = L[..., 0, 0], L[..., 0, 1]
    c, d = L[..., 1, 0], L[..., 1, 1]
    det = a * d - b * c
    inv_det = 1.0 / det
    inv_L = torch.stack([
        torch.stack([d * inv_det, -b * inv_det], dim=-1),
        torch.stack([-c * inv_det, a * inv_det], dim=-1),
    ], dim=-2)
    inv_T = -torch.matmul(inv_L, T)
    return torch.cat([inv_L, inv_T], dim=-1)


def face_transform(
    data: torch.Tensor,
    center: Tuple[float, float],
    output_size: int,
    scale: float,
    rotation: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply affine transformation to crop and align a face region.

    Args:
        data: Input image tensor of shape (C, H, W).
        center: Face center coordinates (x, y).
        output_size: Output crop size.
        scale: Scale factor.
        rotation: Rotation angle in degrees.
        device: Target device.

    Returns:
        Tuple of (cropped face tensor, affine matrix).
    """
    def to_homogeneous(mat: torch.Tensor) -> torch.Tensor:
        return torch.vstack([mat, torch.tensor([0.0, 0.0, 1.0])])

    scale_ratio = scale
    rot = float(rotation) * np.pi / 180.0
    cx = center[0] * scale_ratio
    cy = center[1] * scale_ratio
    C, H, W = data.shape

    t1 = to_homogeneous(torch.tensor([[scale_ratio, 0, 0], [0, scale_ratio, 0]])).float()
    t2 = to_homogeneous(torch.tensor([[1, 0, -cx], [0, 1, -cy]])).float()
    cos_theta = math.cos(rot)
    sin_theta = math.sin(rot)
    t3 = to_homogeneous(torch.tensor(
        [[cos_theta, -sin_theta, 0], [sin_theta, cos_theta, 0]]
    )).float()
    t4 = to_homogeneous(torch.tensor(
        [[1, 0, output_size / 2], [0, 1, output_size / 2]]
    )).float()
    M_homogeneous = t4 @ t3 @ t2 @ t1
    M = M_homogeneous[:2, :]

    T = torch.tensor([[2 / W, 0, -1], [0, 2 / H, -1], [0, 0, 1]])
    theta = torch.inverse(T @ M_homogeneous @ torch.inverse(T))
    theta = theta[:2, :].unsqueeze(0).to(device)
    grid = F.affine_grid(theta, data.unsqueeze(0).size(), align_corners=True)
    transformed = F.grid_sample(data.unsqueeze(0), grid, align_corners=True)
    cropped = transformed[0][:, :output_size, :output_size]
    return cropped.unsqueeze(0), M


class Face(dict):
    """Face data container storing bounding box, keypoints, and embeddings.

    Attributes:
        bbox: Bounding box coordinates [x1, y1, x2, y2].
        kps: Facial keypoints.
        det_score: Detection confidence score.
        embedding: Face embedding vector (set by ArcFace).
    """

    def __init__(self, d: Optional[dict] = None, **kwargs):
        if d is None:
            d = {}
        if kwargs:
            d.update(**kwargs)
        for k, v in d.items():
            setattr(self, k, v)

    def __setattr__(self, name: str, value) -> None:
        if isinstance(value, (list, tuple)):
            value = [self.__class__(x) if isinstance(x, dict) else x for x in value]
        elif isinstance(value, dict) and not isinstance(value, self.__class__):
            value = self.__class__(value)
        super().__setattr__(name, value)
        super().__setitem__(name, value)

    __setitem__ = __setattr__

    def __getattr__(self, name: str):
        return None

    @property
    def embedding_norm(self) -> Optional[torch.Tensor]:
        """L2 norm of the face embedding."""
        if self.embedding is None:
            return None
        return torch.norm(self.embedding)

    @property
    def normed_embedding(self) -> Optional[torch.Tensor]:
        """Unit-normalized face embedding."""
        if self.embedding is None:
            return None
        return self.embedding / self.embedding_norm


class SCRFD:
    """SCRFD face detector using an ONNX model converted to PyTorch.

    Detects faces with bounding boxes, confidence scores, and 5-point keypoints.

    Args:
        model_file: Path to the SCRFD ONNX model file.
        device: Device to run inference on.
    """

    def __init__(self, model_file: str, device: str = "cuda") -> None:
        self.model_file = model_file
        self.device = device
        self.center_cache: dict = {}
        self.nms_thresh = 0.4
        self.det_thresh = 0.5

        model = onnx.load(self.model_file)
        self.torch_model = convert(model)
        self.torch_model.eval()
        self.torch_model.requires_grad_(False)
        self.torch_model.to(self.device)

        self.use_kps = True
        self.fmc = 3
        self._num_anchors = 2
        self._feat_stride_fpn = [8, 16, 32]
        self.input_size = (640, 640)

    def forward(
        self,
        det_img: torch.Tensor,
        threshold: float = 0.5,
    ) -> Tuple[list, list, list]:
        """Run the detection network forward pass.

        Args:
            det_img: Input image tensor of shape (1, C, H, W).
            threshold: Detection confidence threshold.

        Returns:
            Tuple of (scores_list, bboxes_list, keypoints_list) per FPN level.
        """
        input_height = det_img.shape[2]
        input_width = det_img.shape[3]
        scores_list, bboxes_list, kpss_list = [], [], []
        net_outs = self.torch_model(det_img.float())

        for idx, stride in enumerate(self._feat_stride_fpn):
            scores = net_outs[idx].cpu()
            bbox_preds = net_outs[idx + self.fmc].cpu() * stride
            if self.use_kps:
                kps_preds = net_outs[idx + self.fmc * 2].cpu() * stride

            height = input_height // stride
            width = input_width // stride
            key = (height, width, stride)

            if key in self.center_cache:
                anchor_centers = self.center_cache[key]
            else:
                rows = torch.arange(height)
                cols = torch.arange(width)
                grid_y, grid_x = torch.meshgrid(rows, cols, indexing="ij")
                anchor_centers = torch.stack([grid_x, grid_y], dim=-1).float()
                anchor_centers = (anchor_centers * stride).reshape((-1, 2))
                if self._num_anchors > 1:
                    anchor_centers = torch.stack(
                        [anchor_centers] * self._num_anchors, dim=1
                    ).reshape((-1, 2))
                if len(self.center_cache) < 100:
                    self.center_cache[key] = anchor_centers

            pos_inds = np.where(scores >= threshold)[0]
            bboxes = distance2bbox(anchor_centers, bbox_preds)
            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes[pos_inds])
            if self.use_kps:
                kpss = distance2kps(anchor_centers, kps_preds).reshape((kps_preds.shape[0], -1, 2))
                kpss_list.append(kpss[pos_inds])

        return scores_list, bboxes_list, kpss_list

    @torch.no_grad()
    def detect(
        self,
        image: torch.Tensor,
        input_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Detect faces in an image.

        Args:
            image: Input image tensor of shape (C, H, W) with values in [-1, 1].
            input_size: Detection input size (width, height). Defaults to (640, 640).

        Returns:
            Tuple of (detections, keypoints) where detections has shape (N, 5)
            with [x1, y1, x2, y2, score] and keypoints has shape (N, 5, 2).
        """
        input_size = self.input_size if input_size is None else input_size
        im_ratio = float(image.shape[1]) / image.shape[2]
        model_ratio = float(input_size[1]) / input_size[0]

        if im_ratio > model_ratio:
            new_height = input_size[1]
            new_width = int(new_height / im_ratio)
        else:
            new_width = input_size[0]
            new_height = int(new_width * im_ratio)

        det_scale = float(new_height) / image.shape[1]
        resized_img = resize(image, (new_height, new_width), antialias=True)
        det_img = torch.zeros((3, input_size[1], input_size[0]), device=self.device)
        det_img[:, :new_height, :new_width] = resized_img
        det_img = det_img.unsqueeze(0)

        scores_list, bboxes_list, kpss_list = self.forward(det_img, self.det_thresh)

        scores = torch.vstack(scores_list)
        scores_ravel = scores.flatten()
        order = torch.argsort(scores_ravel, descending=True)
        bboxes = torch.vstack(bboxes_list) / det_scale
        if self.use_kps:
            kpss = torch.vstack(kpss_list) / det_scale

        pre_det = torch.cat((bboxes, scores), dim=1).float()
        pre_det = pre_det[order]
        keep = self._nms(pre_det)
        det = pre_det[keep, :]

        if self.use_kps:
            kpss = kpss[order, :, :]
            kpss = kpss[keep, :, :]
        else:
            kpss = None

        return det, kpss

    def _nms(self, dets: torch.Tensor) -> list:
        """Apply non-maximum suppression to filter overlapping detections."""
        boxes = dets[:, :4]
        scores = dets[:, 4]
        keep = ops.nms(boxes, scores, iou_threshold=self.nms_thresh)
        return keep.tolist()


class ArcFace:
    """ArcFace face recognition model for extracting 512-dim face embeddings.

    Args:
        model_file: Path to the ArcFace ONNX model file.
        device: Device to run inference on.
    """

    def __init__(self, model_file: str, device: str = "cuda") -> None:
        self.model_file = model_file
        self.device = device
        model = onnx.load(self.model_file)
        self.torch_model = convert(model)
        self.torch_model.eval()
        self.torch_model.to(self.device)
        self.torch_model.requires_grad_(False)
        self.input_size = (112, 112)

    def get(
        self,
        img: torch.Tensor,
        face: Face,
        input_size: Tuple[int, int] = (112, 112),
    ) -> torch.Tensor:
        """Extract face embedding from a detected face.

        Args:
            img: Full image tensor of shape (C, H, W).
            face: Detected face with keypoints.
            input_size: Model input size.

        Returns:
            Face embedding vector of shape (512,).
        """
        aimg = norm_crop(img, landmark=face.kps, image_size=self.input_size[0])
        im_ratio = float(aimg.shape[1]) / aimg.shape[2]
        model_ratio = float(input_size[1]) / input_size[0]

        if im_ratio > model_ratio:
            new_height = input_size[1]
            new_width = int(new_height / im_ratio)
        else:
            new_width = input_size[0]
            new_height = int(new_width * im_ratio)

        resized_img = resize(aimg, (new_height, new_width), antialias=True)
        face.embedding = self._get_feat(resized_img.unsqueeze(0)).flatten()
        return face.embedding

    def compute_sim(self, feat1: torch.Tensor, feat2: torch.Tensor) -> torch.Tensor:
        """Compute cosine similarity between two face embeddings."""
        feat1 = feat1.ravel()
        feat2 = feat2.ravel()
        return torch.dot(feat1, feat2) / (torch.norm(feat1) * torch.norm(feat2))

    def _get_feat(self, imgs: torch.Tensor) -> torch.Tensor:
        """Extract features from aligned face images (expects RGB, converts to BGR)."""
        imgs = imgs[:, [2, 1, 0], :, :]  # RGB -> BGR
        return self.torch_model(imgs)


class Landmark:
    """Facial landmark detector for 106-point landmarks.

    Args:
        model_file: Path to the landmark ONNX model file.
        device: Device to run inference on.
    """

    def __init__(self, model_file: str, device: str = "cuda") -> None:
        self.model_file = model_file
        self.device = device
        model = onnx.load(self.model_file)
        self.torch_model = convert(model)
        self.torch_model.eval()
        self.torch_model.to(device)
        self.torch_model.requires_grad_(False)
        self.lmk_dim = 2
        self.lmk_num = 106
        self.input_size = (192, 192)

    def get(
        self,
        img: torch.Tensor,
        face: Face,
        input_size: Tuple[int, int] = (192, 192),
    ) -> torch.Tensor:
        """Extract 106-point landmarks from a detected face.

        Args:
            img: Full image tensor of shape (C, H, W).
            face: Detected face with bounding box.
            input_size: Model input size.

        Returns:
            Predicted landmarks of shape (106, 2).
        """
        bbox = face.bbox
        w, h = (bbox[2] - bbox[0]), (bbox[3] - bbox[1])
        center = ((bbox[2] + bbox[0]) / 2, (bbox[3] + bbox[1]) / 2)
        _scale = self.input_size[0] / (max(w, h) * 1.5)

        aimg, M = face_transform(img, center, self.input_size[0], _scale, 0, img.device)
        aimg = (aimg + 1) / 2 * 255.0
        aimg = aimg[:, [2, 1, 0], :, :]  # RGB -> BGR

        input_size = self.input_size if input_size is None else input_size
        im_ratio = float(aimg.shape[2]) / aimg.shape[3]
        model_ratio = float(input_size[1]) / input_size[0]

        if im_ratio > model_ratio:
            new_height = input_size[1]
            new_width = int(new_height / im_ratio)
        else:
            new_width = input_size[0]
            new_height = int(new_width * im_ratio)

        resized_img = resize(aimg, (new_height, new_width), antialias=True)
        det_img = torch.zeros((aimg.shape[0], 3, input_size[1], input_size[0]), device=self.device)
        det_img[:, :, :new_height, :new_width] = resized_img

        pred = self.torch_model(det_img)[0].reshape((-1, 2))
        if self.lmk_num < pred.shape[0]:
            pred = pred[self.lmk_num * -1:, :]
        pred[:, 0:2] += 1
        pred[:, 0:2] *= self.input_size[0] // 2

        IM = invert_affine_transform(M).to(img.device)
        ones = torch.ones((pred.shape[0], 1), dtype=pred.dtype, device=pred.device)
        points_hom = torch.cat([pred, ones], dim=1).unsqueeze(-1)
        pred = torch.matmul(IM, points_hom)[:, :2, :].squeeze(-1)
        return pred


class FaceAnalysis:
    """Unified face analysis interface combining detection, recognition, and landmarks.

    Loads SCRFD (detection), ArcFace (recognition), and Landmark models from a
    single directory containing the ONNX model files.

    Args:
        root: Directory containing the ONNX model files:
            - scrfd_10g_bnkps.onnx (face detection)
            - glintr100.onnx (face recognition)
            - 2d106det.onnx (landmark detection)
        device: Device to run models on.
    """

    def __init__(self, root: str = "~/.insightface", device: str = "cuda") -> None:
        self.root = root
        self.device = device
        self.detection_model = SCRFD(os.path.join(root, "scrfd_10g_bnkps.onnx"), device)
        self.landmark_model = Landmark(os.path.join(root, "2d106det.onnx"), device)
        self.arcface_model = ArcFace(os.path.join(root, "glintr100.onnx"), device)

    def embedding_loss(
        self,
        id_embedding: torch.Tensor,
        gt_embedding: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-frame cosine similarity loss between face embeddings.

        Args:
            id_embedding: Generated video face embeddings of shape (B, F, C).
            gt_embedding: Ground truth face embeddings of shape (B, F, C).
            mask: Frame validity mask of shape (B, F).

        Returns:
            Mean cosine distance loss over valid frames.
        """
        cos_sim = F.cosine_similarity(id_embedding, gt_embedding, dim=2)
        cos_loss = (1 - cos_sim) * mask
        valid_frame_count = mask.sum() + 1e-8
        return cos_loss.sum() / valid_frame_count

    def pool_embedding_loss(
        self,
        id_embedding: torch.Tensor,
        gt_embedding: torch.Tensor,
        id_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute pooled cosine similarity between generated and reference face embeddings.

        Computes all-pairs cosine similarity between generated video frames and
        reference frames, weighted by frame validity masks.

        Args:
            id_embedding: Generated video face embeddings of shape (B, F_gen, C).
            gt_embedding: Ground truth face embeddings of shape (B, F_gt, C).
            id_mask: Validity mask for generated frames of shape (B, F_gen).

        Returns:
            Weighted mean cosine similarity score.
        """
        id_emb_expanded = id_embedding.unsqueeze(2)
        gt_emb_expanded = gt_embedding.unsqueeze(1)
        gt_mask = torch.ones(gt_embedding.shape[0], gt_embedding.shape[1]).to(id_mask.device)
        gt_mask[:, 0] = 0
        is_all_zero = (gt_embedding == 0).all(dim=-1)
        gt_mask[is_all_zero] = 0

        cos_sim_all = F.cosine_similarity(id_emb_expanded, gt_emb_expanded, dim=3)
        valid_mask = id_mask.unsqueeze(2) * gt_mask.unsqueeze(1)

        gt_valid_count = gt_mask.sum(dim=1) + 1e-8
        weight_matrix = valid_mask / (gt_valid_count.unsqueeze(1).unsqueeze(2) + 1e-8)
        mean_similarities = (cos_sim_all * weight_matrix).sum(dim=2)
        cos_loss = mean_similarities * id_mask
        valid_frame_count = id_mask.sum() + 1e-8
        return cos_loss.sum() / valid_frame_count

# -*- encoding: utf-8 -*-
"""
DB 文本检测模块

基于 PP-OCRv5_server_det 模型，使用 PaddlePaddle 推理引擎。
参考：PaddleOCR ppocr/postprocess/db_postprocess.py 和 RapidOCR ch_ppocr_det
"""
import os
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pyclipper
from shapely.geometry import Polygon


class TextDetector:
    """DB (Differentiable Binarization) 文本检测器"""

    def __init__(
        self,
        model_dir: str,
        use_gpu: bool = False,
        gpu_id: int = 0,
        limit_side_len: int = 960,
        limit_type: str = "max",
        thresh: float = 0.3,
        box_thresh: float = 0.6,
        max_candidates: int = 1000,
        unclip_ratio: float = 1.5,
        use_dilation: bool = False,
        score_mode: str = "fast",
    ):
        self.limit_side_len = limit_side_len
        self.limit_type = limit_type
        self.thresh = thresh
        self.box_thresh = box_thresh
        self.max_candidates = max_candidates
        self.unclip_ratio = unclip_ratio
        self.use_dilation = use_dilation
        self.score_mode = score_mode

        # 图像归一化参数 (来自 inference.yml)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.scale = 1.0 / 255.0

        self.min_size = 3

        if use_dilation:
            self.dilation_kernel = np.array([[1, 1], [1, 1]], dtype=np.uint8)
        else:
            self.dilation_kernel = None

        self._init_predictor(model_dir, use_gpu, gpu_id)

    def _init_predictor(self, model_dir: str, use_gpu: bool, gpu_id: int):
        """初始化 PaddlePaddle 推理引擎"""
        import paddle.inference as paddle_infer

        model_file = os.path.join(model_dir, "inference.json")
        params_file = os.path.join(model_dir, "inference.pdiparams")

        config = paddle_infer.Config()
        config.set_prog_file(model_file)
        config.set_params_file(params_file)

        if use_gpu:
            config.enable_use_gpu(100, gpu_id)
        else:
            config.disable_gpu()

        config.disable_glog_info()
        config.switch_ir_optim(True)

        self.predictor = paddle_infer.create_predictor(config)
        self.input_names = self.predictor.get_input_names()
        self.output_names = self.predictor.get_output_names()

    def __call__(self, img: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[List[float]]]:
        """检测图像中的文本区域

        Args:
            img: BGR 格式图像 (H, W, 3)

        Returns:
            boxes: 四边形坐标 (N, 4, 2)，左上-右上-右下-左下
            scores: 每个检测框的置信度
        """
        start_time = time.perf_counter()

        if img is None:
            return None, None

        ori_h, ori_w = img.shape[:2]

        # 1. 预处理
        preprocessed, ratio_h, ratio_w = self._preprocess(img)
        if preprocessed is None:
            return None, None

        # 2. 推理
        input_tensor = self.predictor.get_input_handle(self.input_names[0])
        input_tensor.copy_from_cpu(preprocessed)
        self.predictor.run()

        # 3. 获取输出
        output = self.predictor.get_output_handle(self.output_names[0])
        preds = output.copy_to_cpu()  # shape: (1, 1, H', W') 或 (1, ...)

        # 4. 后处理
        boxes, scores = self._postprocess(preds, ori_h, ori_w, ratio_h, ratio_w)

        elapse = time.perf_counter() - start_time
        if boxes is not None and len(boxes) > 0:
            boxes = self._sorted_boxes(boxes)

        return boxes, scores

    def _preprocess(self, img: np.ndarray) -> Tuple[Optional[np.ndarray], float, float]:
        """检测预处理：Resize → Normalize → ToCHW

        与 inference.yml 中 PreProcess.transform_ops 对齐：
        - DetResizeForTest: resize_long=960, 对齐到 32 的倍数
        - NormalizeImage: mean/std, scale=1/255
        - ToCHWImage: HWC → CHW
        """
        h, w = img.shape[:2]

        # Resize: 限制最长边，对齐到32的倍数
        if self.limit_type == "max":
            if max(h, w) > self.limit_side_len:
                ratio = self.limit_side_len / max(h, w)
            else:
                ratio = 1.0
        else:
            if min(h, w) < self.limit_side_len:
                ratio = self.limit_side_len / min(h, w)
            else:
                ratio = 1.0

        resize_h = int(round(h * ratio / 32) * 32)
        resize_w = int(round(w * ratio / 32) * 32)

        if resize_h <= 0 or resize_w <= 0:
            return None, 1.0, 1.0

        resized = cv2.resize(img, (resize_w, resize_h))

        # 归一化: (img * scale - mean) / std
        normalized = (resized.astype(np.float32) * self.scale - self.mean) / self.std

        # ToCHW: HWC → CHW
        chw = normalized.transpose((2, 0, 1))

        # 增加 batch 维度
        batch = np.expand_dims(chw, axis=0).astype(np.float32)

        ratio_h = h / resize_h
        ratio_w = w / resize_w

        return batch, ratio_h, ratio_w

    def _postprocess(
        self,
        preds: np.ndarray,
        ori_h: int,
        ori_w: int,
        ratio_h: float,
        ratio_w: float,
    ) -> Tuple[Optional[np.ndarray], Optional[List[float]]]:
        """检测后处理：DB 概率图 → 文本框

        与 PaddleOCR DBPostProcess 完全一致
        """
        # preds shape 通常是 (1, 1, H, W) 或 (1, H, W)
        if preds.ndim == 4:
            pred = preds[0, 0, :, :]
        elif preds.ndim == 3:
            pred = preds[0, :, :]
        else:
            return None, None

        # 二值化
        segmentation = pred > self.thresh

        if self.dilation_kernel is not None:
            mask = cv2.dilate(
                segmentation.astype(np.uint8), self.dilation_kernel
            )
        else:
            mask = segmentation.astype(np.uint8)

        # 检测框的实际尺寸（resize 后的尺寸）
        src_h, src_w = mask.shape

        boxes, scores = self._boxes_from_bitmap(pred, mask, ori_w, ori_h, ratio_w, ratio_h)

        if len(boxes) == 0:
            return None, None

        # 过滤 + 排序
        boxes, scores = self._filter_det_res(np.array(boxes, dtype=np.int32), scores, ori_h, ori_w)

        return boxes, scores

    def _boxes_from_bitmap(
        self,
        pred: np.ndarray,
        bitmap: np.ndarray,
        dest_width: int,
        dest_height: int,
        ratio_w: float,
        ratio_h: float,
    ) -> Tuple[List[np.ndarray], List[float]]:
        """从二值图提取文本框"""
        height, width = bitmap.shape

        contours, _ = cv2.findContours(
            (bitmap * 255).astype(np.uint8),
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        num_contours = min(len(contours), self.max_candidates)
        boxes, scores = [], []

        for idx in range(num_contours):
            contour = contours[idx]
            points, sside = self._get_mini_boxes(contour)
            if sside < self.min_size:
                continue

            points = np.array(points)
            if self.score_mode == "fast":
                score = self._box_score_fast(pred, points.reshape(-1, 2))
            else:
                score = self._box_score_slow(pred, contour)

            if self.box_thresh > score:
                continue

            # unclip 扩展
            box_list = self._unclip(points, self.unclip_ratio)
            if len(box_list) != 1:
                continue
            box = np.array(box_list[0]).reshape(-1, 1, 2).astype(np.int32)
            box, sside = self._get_mini_boxes(box)
            if sside < self.min_size + 2:
                continue

            box = np.array(box)

            # 映射回原图坐标
            box[:, 0] = np.clip(
                np.round(box[:, 0] / width * dest_width), 0, dest_width
            )
            box[:, 1] = np.clip(
                np.round(box[:, 1] / height * dest_height), 0, dest_height
            )

            boxes.append(box.astype(np.int32))
            scores.append(score)

        return boxes, scores

    @staticmethod
    def _get_mini_boxes(contour: np.ndarray) -> Tuple[List, float]:
        """获取轮廓的最小外接矩形，并排序为左上-右上-右下-左下"""
        bounding_box = cv2.minAreaRect(contour)
        points = sorted(list(cv2.boxPoints(bounding_box)), key=lambda x: x[0])

        index_1, index_2, index_3, index_4 = 0, 1, 2, 3
        if points[1][1] > points[0][1]:
            index_1 = 0
            index_4 = 1
        else:
            index_1 = 1
            index_4 = 0
        if points[3][1] > points[2][1]:
            index_2 = 2
            index_3 = 3
        else:
            index_2 = 3
            index_3 = 2

        box = [points[index_1], points[index_2], points[index_3], points[index_4]]
        return box, min(bounding_box[1])

    @staticmethod
    def _box_score_fast(bitmap: np.ndarray, box: np.ndarray) -> float:
        """快速计算框内概率均值"""
        h, w = bitmap.shape[:2]
        box = box.copy()
        xmin = np.clip(np.floor(box[:, 0].min()).astype(np.int32), 0, w - 1)
        xmax = np.clip(np.ceil(box[:, 0].max()).astype(np.int32), 0, w - 1)
        ymin = np.clip(np.floor(box[:, 1].min()).astype(np.int32), 0, h - 1)
        ymax = np.clip(np.ceil(box[:, 1].max()).astype(np.int32), 0, h - 1)

        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
        box[:, 0] = box[:, 0] - xmin
        box[:, 1] = box[:, 1] - ymin
        cv2.fillPoly(mask, box.reshape(1, -1, 2).astype(np.int32), 1)
        return cv2.mean(bitmap[ymin : ymax + 1, xmin : xmax + 1], mask)[0]

    @staticmethod
    def _box_score_slow(bitmap: np.ndarray, contour: np.ndarray) -> float:
        """精确计算多边形内概率均值"""
        h, w = bitmap.shape[:2]
        contour = contour.copy().reshape(-1, 2)

        xmin = np.clip(np.min(contour[:, 0]), 0, w - 1)
        xmax = np.clip(np.max(contour[:, 0]), 0, w - 1)
        ymin = np.clip(np.min(contour[:, 1]), 0, h - 1)
        ymax = np.clip(np.max(contour[:, 1]), 0, h - 1)

        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
        contour[:, 0] = contour[:, 0] - xmin
        contour[:, 1] = contour[:, 1] - ymin
        cv2.fillPoly(mask, contour.reshape(1, -1, 2).astype(np.int32), 1)
        return cv2.mean(bitmap[ymin : ymax + 1, xmin : xmax + 1], mask)[0]

    @staticmethod
    def _unclip(box: np.ndarray, unclip_ratio: float) -> list:
        """扩展文本框，返回多边形列表"""
        poly = Polygon(box)
        distance = poly.area * unclip_ratio / poly.length
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(box, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        expanded = offset.Execute(distance)
        return expanded

    def _filter_det_res(
        self,
        dt_boxes: np.ndarray,
        scores: List[float],
        img_height: int,
        img_width: int,
    ) -> Tuple[np.ndarray, List[float]]:
        """过滤检测结果：排序角点、裁切到图像边界、过滤过小的框"""
        dt_boxes_new, new_scores = [], []
        for box, score in zip(dt_boxes, scores):
            box = self._order_points_clockwise(box)
            box = self._clip_det_res(box, img_height, img_width)

            rect_width = int(np.linalg.norm(box[0] - box[1]))
            rect_height = int(np.linalg.norm(box[0] - box[3]))
            if rect_width <= 3 or rect_height <= 3:
                continue

            dt_boxes_new.append(box)
            new_scores.append(score)

        if len(dt_boxes_new) == 0:
            return np.array([]), []
        return np.array(dt_boxes_new, dtype=np.int32), new_scores

    @staticmethod
    def _order_points_clockwise(pts: np.ndarray) -> np.ndarray:
        """将四个角点排序为 左上-右上-右下-左下（顺时针）"""
        x_sorted = pts[np.argsort(pts[:, 0]), :]
        left_most = x_sorted[:2, :]
        right_most = x_sorted[2:, :]

        left_most = left_most[np.argsort(left_most[:, 1]), :]
        (tl, bl) = left_most

        right_most = right_most[np.argsort(right_most[:, 1]), :]
        (tr, br) = right_most

        return np.array([tl, tr, br, bl], dtype=np.float32)

    @staticmethod
    def _clip_det_res(points: np.ndarray, img_height: int, img_width: int) -> np.ndarray:
        """将检测框裁切到图像边界内"""
        for pno in range(points.shape[0]):
            points[pno, 0] = int(min(max(points[pno, 0], 0), img_width - 1))
            points[pno, 1] = int(min(max(points[pno, 1], 0), img_height - 1))
        return points

    @staticmethod
    def _sorted_boxes(dt_boxes: np.ndarray) -> np.ndarray:
        """将文本框从上到下、从左到右排序（阅读顺序）"""
        if len(dt_boxes) == 0:
            return dt_boxes

        y_coords = dt_boxes[:, 0, 1]
        y_order = np.argsort(y_coords, kind="stable")
        boxes_y_sorted = dt_boxes[y_order]
        y_sorted = y_coords[y_order]

        dy = np.diff(y_sorted)
        line_increments = (dy >= 10).astype(np.int32)
        line_ids = np.concatenate([[0], np.cumsum(line_increments)])

        x_coords = boxes_y_sorted[:, 0, 0]
        final_order = np.lexsort((x_coords, line_ids))

        return boxes_y_sorted[final_order]

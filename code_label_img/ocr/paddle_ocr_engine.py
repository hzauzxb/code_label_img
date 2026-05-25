# -*- encoding: utf-8 -*-
"""
PaddleOCR 引擎

基于 PaddlePaddle 推理的 OCR 引擎，支持：
- 行级 OCR: 返回每行的文本 + bbox + 置信度
- 字符级 OCR (char_bbox=True): 额外返回每个字符的文本 + bbox + 置信度

一次推理完成检测 + 识别 + 字符坐标计算，无需二次调用。
"""
import copy
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from .text_detector import TextDetector
from .text_classifier import TextClassifier
from .text_recognizer import TextRecognizer
from .cal_char_boxes import calc_char_boxes, get_rotate_crop_image

logger = logging.getLogger(__name__)


class PaddleOCREngine:
    """PaddleOCR 引擎

    一次推理同时支持行级和字符级 OCR 输出。

    Usage:
        engine = PaddleOCREngine(
            det_model_dir="/path/to/PP-OCRv5_server_det",
            rec_model_dir="/path/to/PP-OCRv5_server_rec",
        )
        result = engine.recognize("image.jpg")
        # 行级结果
        for line in result:
            print(line["text"], line["bbox"], line["confidence"])

        result = engine.recognize("image.jpg", char_bbox=True)
        # 行级 + 字符级（chars 嵌入每行内）
        for line in result:
            for ch in line.get("chars", []):
                print(ch["char"], ch["bbox"], ch["confidence"])
    """

    def __init__(
        self,
        det_model_dir: Optional[str] = None,
        rec_model_dir: Optional[str] = None,
        cls_model_dir: Optional[str] = None,
        use_gpu: bool = False,
        gpu_id: int = 0,
        use_cls: bool = False,
        # 检测参数
        det_limit_side_len: int = 960,
        det_limit_type: str = "max",
        det_thresh: float = 0.3,
        det_box_thresh: float = 0.6,
        det_unclip_ratio: float = 1.5,
        # 识别参数
        rec_batch_num: int = 6,
        # 预处理参数
        max_side_len: int = 2000,   # 输入图片最长边限制
        min_side_len: int = 32,     # 输入图片最短边限制
    ):
        self.use_cls = use_cls
        self.max_side_len = max_side_len
        self.min_side_len = min_side_len

        # PaddlePaddle 初始化时会偷偷把 root logger 的级别改成 WARNING
        # （副作用来自 paddle.inference 的某段日志配置），导致后续业务 INFO 全部被吞。
        # 这里在引擎初始化前后保存/恢复 root level，把这个副作用限定在引擎边界内。
        _root_logger = logging.getLogger()
        _saved_level = _root_logger.level

        try:
            # 初始化检测器
            self.text_detector = TextDetector(
                model_dir=det_model_dir,
                use_gpu=use_gpu,
                gpu_id=gpu_id,
                limit_side_len=det_limit_side_len,
                limit_type=det_limit_type,
                thresh=det_thresh,
                box_thresh=det_box_thresh,
                unclip_ratio=det_unclip_ratio,
            )

            # 初始化分类器（可选）
            self.text_classifier = None
            if use_cls and cls_model_dir:
                self.text_classifier = TextClassifier(
                    model_dir=cls_model_dir,
                    use_gpu=use_gpu,
                    gpu_id=gpu_id,
                )

            # 初始化识别器
            self.text_recognizer = TextRecognizer(
                model_dir=rec_model_dir,
                use_gpu=use_gpu,
                gpu_id=gpu_id,
                rec_batch_num=rec_batch_num,
            )
        finally:
            # 恢复 root logger 级别，抵消 paddle 内部的副作用
            if _root_logger.level != _saved_level:
                _root_logger.setLevel(_saved_level)

    def recognize(
        self,
        image_path: Union[str, Path, np.ndarray],
        char_bbox: bool = False,
    ) -> List[Dict[str, Any]]:
        """OCR 识别

        Args:
            image_path: 图片路径 或 numpy array (BGR, H, W, 3)
            char_bbox: 是否返回字符级 bbox

        Returns:
            [
                {
                    "text": str,
                    "bbox": [x1, y1, x2, y2],
                    "confidence": float,
                    "chars": [  # 仅 char_bbox=True 时有此字段
                        {"char": str, "bbox": [x1,y1,x2,y2], "confidence": float},
                        ...
                    ]
                },
                ...
            ]
        """
        # 1. 加载图像
        if isinstance(image_path, (str, Path)):
            ori_img = cv2.imread(str(image_path))
            if ori_img is None:
                logger.error(f"无法读取图片: {image_path}")
                return []
        elif isinstance(image_path, np.ndarray):
            ori_img = image_path.copy()
        else:
            logger.error(f"不支持的图片类型: {type(image_path)}")
            return []

        ori_h, ori_w = ori_img.shape[:2]

        # 2. 预处理（限制图片尺寸）
        img, ratio_h, ratio_w = self._preprocess_img(ori_img)

        # 3. 文本检测
        dt_boxes, dt_scores = self.text_detector(img)

        if dt_boxes is None or len(dt_boxes) == 0:
            return []

        # 4. 在预处理后的图像上裁剪文本行
        crop_img_list = []
        for box in dt_boxes:
            crop = get_rotate_crop_image(img, copy.deepcopy(box))
            crop_img_list.append(crop)

        # 5. 方向分类矫正（可选）
        if self.use_cls and self.text_classifier is not None:
            crop_img_list = self.text_classifier(crop_img_list)

        # 6. 文本识别
        rec_results = self.text_recognizer(crop_img_list)

        # 7. 组装行级结果（保留中间数据供步骤8使用）
        lines = []
        _line_data = []  # 暂存 (dt_box, crop_img, rec_res) 用于字符级计算
        for i, (box, score, rec_res) in enumerate(
            zip(dt_boxes, dt_scores, rec_results)
        ):
            text = rec_res.get("text", "")
            conf = rec_res.get("conf", 0.0)

            if not text or not text.strip():
                continue

            # 将四点坐标转为轴对齐矩形
            bbox = self._quad_to_rect(box)

            lines.append({
                "text": text,
                "bbox": bbox,
                "confidence": round(conf, 4),
            })
            _line_data.append((box, crop_img_list[i], rec_res))

        # 8. 字符级 bbox（可选）— 嵌入到对应行
        if char_bbox and lines:
            for line_idx, line_info in enumerate(lines):
                dt_box, crop_img, rec_res = _line_data[line_idx]
                char_results = calc_char_boxes(crop_img, dt_box, rec_res)

                chars = []
                for ch_res in char_results:
                    ch_bbox = self._quad_to_rect(ch_res["bbox"])
                    chars.append({
                        "char": ch_res["char"],
                        "bbox": ch_bbox,
                        "confidence": ch_res["confidence"],
                    })
                line_info["chars"] = chars

        return lines

    def _preprocess_img(
        self, img: np.ndarray
    ) -> Tuple[np.ndarray, float, float]:
        """预处理：限制图像尺寸在 [min_side_len, max_side_len] 范围内"""
        h, w = img.shape[:2]
        ratio_h, ratio_w = 1.0, 1.0

        # 限制最长边
        max_value = max(h, w)
        if max_value > self.max_side_len:
            if h > w:
                ratio = self.max_side_len / h
            else:
                ratio = self.max_side_len / w
            resize_h = int(round(h * ratio / 32) * 32)
            resize_w = int(round(w * ratio / 32) * 32)
            if resize_h > 0 and resize_w > 0:
                img = cv2.resize(img, (resize_w, resize_h))
                ratio_h = h / resize_h
                ratio_w = w / resize_w

        return img, ratio_h, ratio_w

    @staticmethod
    def _quad_to_rect(quad) -> List[int]:
        """四点坐标 → 轴对齐矩形 [x1, y1, x2, y2]"""
        if quad is None:
            return [0, 0, 0, 0]
        pts = np.array(quad).reshape(-1, 2)
        xs, ys = pts[:, 0], pts[:, 1]
        return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]

# -*- encoding: utf-8 -*-
"""
文本行方向分类模块

基于 PP-LCNet_x0_25_textline_ori 模型，使用 PaddlePaddle 推理引擎。
分类 0°（正常）和 180°（倒置），对 180° 的文本行做旋转矫正。
"""
import os
from typing import List

import cv2
import numpy as np


class TextClassifier:
    """文本行方向分类器（0°/180°）"""

    def __init__(
        self,
        model_dir: str,
        use_gpu: bool = False,
        gpu_id: int = 0,
        batch_size: int = 6,
        cls_thresh: float = 0.9,
    ):
        self.batch_size = batch_size
        self.cls_thresh = cls_thresh

        # 预处理参数 (来自 inference.yml)
        self.cls_image_shape = (3, 48, 192)  # C, H, W（resize 目标）
        self.mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self.std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self.scale = 1.0 / 255.0

        # 标签列表 (来自 inference.yml PostProcess.Topk.label_list)
        self.label_list = ["0_degree", "180_degree"]

        self._init_predictor(model_dir, use_gpu, gpu_id)

    def _init_predictor(self, model_dir: str, use_gpu: bool, gpu_id: int):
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

    def __call__(
        self, img_list: List[np.ndarray]
    ) -> List[np.ndarray]:
        """对文本行图像做方向分类，180° 的图像翻转矫正。

        Args:
            img_list: 文本行裁剪图列表，每张为 BGR 格式 (H, W, 3)

        Returns:
            矫正后的图像列表（原地修改 180° 的图像）
        """
        if not img_list:
            return img_list

        img_num = len(img_list)

        for beg_idx in range(0, img_num, self.batch_size):
            end_idx = min(img_num, beg_idx + self.batch_size)
            batch_imgs = []

            for idx in range(beg_idx, end_idx):
                img = img_list[idx]
                # 预处理：Resize → Normalize → ToCHW
                norm_img = self._preprocess(img)
                batch_imgs.append(norm_img)

            batch = np.stack(batch_imgs, axis=0).astype(np.float32)

            # 推理
            input_tensor = self.predictor.get_input_handle(self.input_names[0])
            input_tensor.copy_from_cpu(batch)
            self.predictor.run()

            output = self.predictor.get_output_handle(self.output_names[0])
            preds = output.copy_to_cpu()  # shape: (batch, 2)

            # 后处理
            pred_idxs = preds.argmax(axis=1)
            for rno, pred_idx in enumerate(pred_idxs):
                if pred_idx == 1 and preds[rno, 1] > self.cls_thresh:
                    # 180° → 旋转矫正
                    img_list[beg_idx + rno] = cv2.rotate(
                        img_list[beg_idx + rno], cv2.ROTATE_180
                    )

        return img_list

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """分类预处理：Resize(192, 48) → Normalize → ToCHW

        与 inference.yml 中 PreProcess.transform_ops 对齐：
        - ResizeImage: size=[192, 48]
        - NormalizeImage: mean/std, scale=1/255
        - ToCHWImage
        """
        _, img_h, img_w = self.cls_image_shape

        # Resize 到固定尺寸 (宽, 高) = (192, 48)
        resized = cv2.resize(img, (img_w, img_h))

        # 归一化
        normalized = (resized.astype(np.float32) * self.scale - self.mean) / self.std

        # ToCHW
        chw = normalized.transpose((2, 0, 1))
        return chw

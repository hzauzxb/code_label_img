# -*- encoding: utf-8 -*-
"""
文字识别模块

基于 PP-OCRv5_server_rec 模型 (CRNN + CTC)，使用 PaddlePaddle 推理引擎。
支持 CTC 解码 + 字符列索引提取，为字符级 bbox 计算提供 word_info。

参考：RapidOCR ch_ppocr_rec、PaddleOCR ppocr/postprocess/rec_postprocess.py
"""
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml


class CTCLabelDecode:
    """CTC 标签解码器，将模型输出转为文本 + 字符列索引信息"""

    def __init__(self, character_list: List[str]):
        # CTC 需要 blank 在索引 0
        self.character = ["blank"] + character_list
        self.dict = {char: i for i, char in enumerate(self.character)}

    def __call__(
        self,
        preds: np.ndarray,
        wh_ratio_list: Tuple[float, ...] = (1.0,),
        max_wh_ratio: float = 1.0,
    ) -> List[Dict[str, Any]]:
        """解码 CTC 输出

        Args:
            preds: 模型输出 (batch, T, num_classes)，已过 softmax
            wh_ratio_list: 每个样本的宽高比
            max_wh_ratio: 批次内最大宽高比

        Returns:
            每个样本的 dict: {text, conf, line_txt_len, word_cols, conf_list}
        """
        preds_idx = preds.argmax(axis=2)
        preds_prob = preds.max(axis=2)

        results = []
        batch_size = len(preds_idx)
        ignored_tokens = [0]  # blank token

        for batch_idx in range(batch_size):
            token_indices = preds_idx[batch_idx]

            # 去重 + 去 blank
            selection = np.ones(len(token_indices), dtype=bool)
            selection[1:] = token_indices[1:] != token_indices[:-1]
            for ignored_token in ignored_tokens:
                selection &= token_indices != ignored_token

            # 提取字符列表和置信度
            char_list = [
                self.character[text_id]
                for text_id in token_indices[selection]
            ]
            conf_list = preds_prob[batch_idx][selection].tolist()
            conf_list = [round(c, 5) for c in conf_list]

            if len(conf_list) == 0:
                conf_list = [0.0]

            text = "".join(char_list)
            avg_conf = round(float(np.mean(conf_list)), 5)

            # 提取字符列索引信息（用于字符级 bbox 计算）
            word_info = self._get_char_info(text, selection)

            # line_txt_len: 该文本行对应的 CTC 有效列数
            word_info["line_txt_len"] = (
                len(token_indices) * wh_ratio_list[batch_idx] / max_wh_ratio
            )
            word_info["conf_list"] = conf_list

            results.append({
                "text": text,
                "conf": avg_conf,
                **word_info,
            })

        return results

    def _get_char_info(self, text: str, selection: np.ndarray) -> Dict[str, Any]:
        """提取每个字符的 CTC 列索引

        中英文都按字符粒度处理，每个字符独立一个 bbox

        Returns:
            {
                "char_cols": List[int],    # 每个字符在 CTC 输出中的列索引
                "line_txt_len": float,      # (稍后由调用方设置)
            }
        """
        valid_col = np.where(selection)[0]
        char_cols = []

        for c_i, char in enumerate(text):
            if c_i < len(valid_col):
                char_cols.append(int(valid_col[c_i]))

        return {
            "char_cols": char_cols,
        }


class TextRecognizer:
    """CRNN + CTC 文字识别器"""

    def __init__(
        self,
        model_dir: str,
        use_gpu: bool = False,
        gpu_id: int = 0,
        rec_batch_num: int = 6,
        rec_image_shape: Tuple[int, int, int] = (3, 48, 320),
    ):
        self.rec_batch_num = rec_batch_num
        self.rec_image_shape = rec_image_shape

        # 从 inference.yml 加载字符字典
        self.character_list = self._load_character_dict(model_dir)

        # CTC 解码器
        self.ctc_decoder = CTCLabelDecode(self.character_list)

        self._init_predictor(model_dir, use_gpu, gpu_id)

    def _load_character_dict(self, model_dir: str) -> List[str]:
        """从模型目录的 inference.yml 中加载字符字典"""
        yml_path = Path(model_dir) / "inference.yml"
        if not yml_path.exists():
            raise FileNotFoundError(f"inference.yml not found in {model_dir}")

        with open(yml_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        post_config = config.get("PostProcess", {})
        character_dict = post_config.get("character_dict", [])

        if not character_dict:
            raise ValueError("character_dict not found in inference.yml")

        # PP-OCRv5 模型训练时 use_space_char=True，需要在字符表末尾追加空格
        character_dict = list(character_dict) + [" "]

        return character_dict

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
    ) -> List[Dict[str, Any]]:
        """识别文本行图像

        Args:
            img_list: 文本行裁剪图列表，每张为 BGR 格式 (H, W, 3)
                      形状可不一致（按原始比例预处理）

        Returns:
            每个样本的识别结果列表：
            [{text, conf, char_cols, line_txt_len, conf_list}, ...]
        """
        if not img_list:
            return []

        # 按宽高比排序以加速批处理（相似宽高比的放一起）
        width_list = [img.shape[1] / max(img.shape[0], 1) for img in img_list]
        indices = np.argsort(np.array(width_list))

        img_num = len(img_list)
        all_results = [{"text": "", "conf": 0.0, "char_cols": [], "line_txt_len": 0.0, "conf_list": []} for _ in range(img_num)]

        for beg_idx in range(0, img_num, self.rec_batch_num):
            end_idx = min(img_num, beg_idx + self.rec_batch_num)

            # 计算本批次的最大宽高比
            imgC, imgH, imgW = self.rec_image_shape
            max_wh_ratio = imgW / imgH
            wh_ratio_list = []

            for ino in range(beg_idx, end_idx):
                h, w = img_list[indices[ino]].shape[:2]
                wh_ratio = w * 1.0 / h
                max_wh_ratio = max(max_wh_ratio, wh_ratio)
                wh_ratio_list.append(wh_ratio)

            # 预处理
            norm_img_batch = []
            for ino in range(beg_idx, end_idx):
                norm_img = self._preprocess(
                    img_list[indices[ino]], max_wh_ratio
                )
                norm_img_batch.append(norm_img[np.newaxis, :])

            batch = np.concatenate(norm_img_batch, axis=0).astype(np.float32)

            # 推理
            input_tensor = self.predictor.get_input_handle(self.input_names[0])
            input_tensor.copy_from_cpu(batch)
            self.predictor.run()

            output = self.predictor.get_output_handle(self.output_names[0])
            preds = output.copy_to_cpu()  # (batch, T, num_classes) — 已过 softmax

            # CTC 解码
            decoded = self.ctc_decoder(
                preds,
                wh_ratio_list=tuple(wh_ratio_list),
                max_wh_ratio=max_wh_ratio,
            )

            # 将结果放回原始顺序
            for rno, result in enumerate(decoded):
                all_results[indices[beg_idx + rno]] = result

        return all_results

    def _preprocess(self, img: np.ndarray, max_wh_ratio: float) -> np.ndarray:
        """识别预处理：等比缩放 + 右 padding + 归一化

        与 PaddleOCR resize_norm_img_chinese 完全一致：
        - 等比缩放高度到 imgH
        - 宽度按比例缩放，但不超过 imgH * max_wh_ratio
        - 右侧 padding 到固定宽度
        - 归一化: (img/255 - 0.5) / 0.5 → [-1, 1]
        """
        imgC, imgH, imgW = self.rec_image_shape
        assert imgC == img.shape[2], f"Expected {imgC} channels, got {img.shape[2]}"

        h, w = img.shape[:2]
        ratio = w / float(h)
        max_width = int(imgH * max_wh_ratio)

        if math.ceil(imgH * ratio) > max_width:
            resized_w = max_width
        else:
            resized_w = int(math.ceil(imgH * ratio))

        resized = cv2.resize(img, (resized_w, imgH))
        resized = resized.astype(np.float32)
        resized = resized.transpose((2, 0, 1)) / 255.0
        resized -= 0.5
        resized /= 0.5

        # 右侧 padding
        padding_im = np.zeros((imgC, imgH, max_width), dtype=np.float32)
        padding_im[:, :, 0:resized_w] = resized

        return padding_im

    @property
    def num_classes(self) -> int:
        """字符类别数（含 blank）"""
        return len(self.character_list) + 1  # +1 for blank

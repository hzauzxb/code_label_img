# -*- encoding: utf-8 -*-
"""
字符级 bbox 计算模块

利用 CTC 识别模型的列索引信息，通过透视逆变换将字符坐标从裁剪图映射回原图。
核心算法来自 RapidOCR cal_rec_boxes/main.py

流程:
1. 对每个文本行: 裁剪图 + 检测框 + 识别结果(char_cols)
2. avg_col_width = crop_width / line_txt_len  → 每个 CTC 列对应的像素宽度
3. char_x = (col_idx + 0.5) × avg_col_width  → 字符在裁剪图中的水平位置
4. 逆透视变换 → 映射回原图坐标
"""
import copy
import math
from typing import Dict, List

import cv2
import numpy as np


def get_rotate_crop_image(img: np.ndarray, points: np.ndarray) -> np.ndarray:
    """透视变换裁剪：将四边形文本区域矫正为水平矩形

    Args:
        img: 原图
        points: 四个角点 (4, 2)，左上-右上-右下-左下

    Returns:
        矫正后的矩形图像
    """
    img_crop_width = int(
        max(
            np.linalg.norm(points[0] - points[1]),
            np.linalg.norm(points[2] - points[3]),
        )
    )
    img_crop_height = int(
        max(
            np.linalg.norm(points[0] - points[3]),
            np.linalg.norm(points[1] - points[2]),
        )
    )
    pts_std = np.array(
        [
            [0, 0],
            [img_crop_width, 0],
            [img_crop_width, img_crop_height],
            [0, img_crop_height],
        ]
    ).astype(np.float32)

    M = cv2.getPerspectiveTransform(points.astype(np.float32), pts_std)
    dst_img = cv2.warpPerspective(
        img,
        M,
        (img_crop_width, img_crop_height),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )

    # 竖排文字矫正：高度/宽度 >= 1.5 时旋转 90°
    dst_h, dst_w = dst_img.shape[:2]
    if dst_h * 1.0 / dst_w >= 1.5:
        dst_img = np.rot90(dst_img)

    return dst_img


def calc_char_boxes(
    img: np.ndarray,
    dt_box: np.ndarray,
    rec_result: Dict,
) -> List[Dict]:
    """计算单个文本行中每个字符的原图坐标

    Args:
        img: 裁剪后的文本行图像 (H, W, 3)
        dt_box: 该文本行在原图中的四边形框 (4, 2)
        rec_result: 识别结果，含 char_cols, line_txt_len, conf_list

    Returns:
        [{char, bbox, conf}, ...]  每个字符的信息
    """
    text = rec_result.get("text", "")
    char_cols = rec_result.get("char_cols", [])
    conf_list = rec_result.get("conf_list", [])
    line_txt_len = rec_result.get("line_txt_len", 0.0)

    if not text or line_txt_len == 0 or not char_cols:
        return []

    h, w = img.shape[:2]

    # 裁剪图中的图像框
    img_box = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)

    # 1. 在裁剪图坐标系中计算每个字符的 bbox
    char_boxes_in_crop = _calc_char_boxes_in_crop(
        text, char_cols, conf_list, img_box, line_txt_len, w
    )

    if not char_boxes_in_crop:
        return []

    # 2. 调整重叠
    char_boxes_in_crop = _adjust_box_overlap(char_boxes_in_crop)

    # 3. 确定文本方向
    is_vertical = _is_vertical_box(dt_box)

    # 4. 逆透视变换：裁剪图坐标 → 原图坐标
    char_boxes_in_original = _reverse_rotate_crop_image(
        dt_box, char_boxes_in_crop, is_vertical
    )

    # 5. 组装结果
    results = []
    for i, ch_box in enumerate(char_boxes_in_original):
        ch = text[i] if i < len(text) else ""
        conf = conf_list[i] if i < len(conf_list) else 0.0
        results.append({
            "char": ch,
            "bbox": ch_box,  # 4 点 [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            "confidence": round(conf, 5),
        })

    return results


def _calc_char_boxes_in_crop(
    text: str,
    char_cols: List[int],
    conf_list: List[float],
    img_box: np.ndarray,
    line_txt_len: float,
    crop_width: int,
) -> List[np.ndarray]:
    """在裁剪图坐标系中计算每个字符的 bbox

    核心公式:
      avg_col_width = crop_width / line_txt_len
      center_x = (col_idx + 0.5) × avg_col_width
      char_width = avg_char_width (根据连续字符的列间距计算，或按总宽度均分)
    """
    # 矩形边界
    x0, y0 = img_box[0]
    x1, y1 = img_box[2]

    rect_width = x1 - x0
    avg_col_width = rect_width / max(line_txt_len, 1)

    if not char_cols:
        return []

    # 计算每个字符的平均宽度
    char_widths = _calc_char_widths(char_cols, avg_col_width)
    avg_char_width = _calc_avg_char_width(char_widths, rect_width, len(text))

    results = []
    for i, col_idx in enumerate(char_cols):
        # 字符中心点
        center_x = (col_idx + 0.5) * avg_col_width

        # 字符框左右边界
        if i < len(char_widths):
            cw = char_widths[i]
        else:
            cw = avg_char_width

        char_x0 = max(int(center_x - cw / 2), 0) + x0
        char_x1 = min(int(center_x + cw / 2), rect_width) + x0

        cell = np.array([
            [char_x0, y0],
            [char_x1, y0],
            [char_x1, y1],
            [char_x0, y1],
        ], dtype=np.float32)

        results.append(cell)

    return results


def _calc_char_widths(
    char_cols: List[int],
    avg_col_width: float,
) -> List[float]:
    """根据连续字符的 CTC 列间距计算每个字符的宽度"""
    if not char_cols:
        return []

    widths = []
    for i in range(len(char_cols)):
        if i == 0:
            if len(char_cols) > 1:
                w = (char_cols[1] - char_cols[0]) * avg_col_width
            else:
                w = avg_col_width * 3  # 单字符默认宽度
        elif i == len(char_cols) - 1:
            w = (char_cols[i] - char_cols[i - 1]) * avg_col_width
        else:
            w = (char_cols[i + 1] - char_cols[i - 1]) * avg_col_width / 2

        widths.append(max(w, avg_col_width * 0.5))

    return widths


def _calc_avg_char_width(
    char_widths: List[float],
    total_width: float,
    txt_len: int,
) -> float:
    """计算平均字符宽度"""
    if txt_len == 0:
        return 0.0

    if len(char_widths) > 0:
        return sum(char_widths) / len(char_widths)

    return total_width / txt_len


def _adjust_box_overlap(
    word_box_list: List[np.ndarray],
) -> List[np.ndarray]:
    """调整相邻字符框的重叠部分"""
    if len(word_box_list) < 2:
        return word_box_list

    for i in range(len(word_box_list) - 1):
        cur, nxt = word_box_list[i], word_box_list[i + 1]
        if cur[1][0] > nxt[0][0]:  # cur 右边 > nxt 左边 → 重叠
            distance = abs(cur[1][0] - nxt[0][0])
            cur[1][0] -= distance / 2
            cur[2][0] -= distance / 2
            nxt[0][0] += distance - distance / 2
            nxt[3][0] += distance - distance / 2

    return word_box_list


def _is_vertical_box(box: np.ndarray) -> bool:
    """判断检测框是否为竖排文字

    竖排文字特征：高度 / 宽度 >= 1.5
    """
    edge_lengths = [
        float(np.linalg.norm(box[0] - box[1])),  # 上边
        float(np.linalg.norm(box[1] - box[2])),  # 右边
        float(np.linalg.norm(box[2] - box[3])),  # 下边
        float(np.linalg.norm(box[3] - box[0])),  # 左边
    ]

    width = max(edge_lengths[0], edge_lengths[2])
    height = max(edge_lengths[1], edge_lengths[3])

    if width < 1e-6:
        return True

    aspect_ratio = round(height / width, 2)
    return aspect_ratio >= 1.5


def _reverse_rotate_crop_image(
    bbox_points: np.ndarray,
    char_boxes: List[np.ndarray],
    is_vertical: bool,
) -> List[List[List[int]]]:
    """逆透视变换：将裁剪图中的字符坐标映射回原图

    这是 get_rotate_crop_image 的逆操作。
    bbox_points 为原图中的检测框四边形 (4,2)
    char_boxes 为裁剪图中的字符坐标列表
    """
    # 偏移量
    left = int(np.min(bbox_points[:, 0]))
    top = int(np.min(bbox_points[:, 1]))

    # 将检测框平移到原点
    bbox_shifted = bbox_points.copy().astype(np.float32)
    bbox_shifted[:, 0] -= left
    bbox_shifted[:, 1] -= top

    # 计算裁剪图的宽高
    img_crop_width = int(np.linalg.norm(bbox_shifted[0] - bbox_shifted[1]))
    img_crop_height = int(np.linalg.norm(bbox_shifted[0] - bbox_shifted[3]))

    # 目标矩形（裁剪图中的标准矩形）
    pts_std = np.array(
        [
            [0, 0],
            [img_crop_width, 0],
            [img_crop_width, img_crop_height],
            [0, img_crop_height],
        ]
    ).astype(np.float32)

    # 正向透视变换矩阵 M 及其逆矩阵 IM
    M = cv2.getPerspectiveTransform(bbox_shifted, pts_std)
    _, IM = cv2.invert(M)

    new_char_boxes = []
    for char_box in char_boxes:
        new_points = []
        for point in char_box:
            new_point = point.copy()

            # 竖排文字：先旋转 90°
            if is_vertical:
                new_point = _rotate_point(
                    math.radians(-90),
                    new_point[0], new_point[1],
                    0, 0,
                )
                new_point[0] += img_crop_width

            # 逆透视变换
            p = np.array([new_point[0], new_point[1], 1.0])
            x, y, z = np.dot(IM, p)
            nx, ny = x / z, y / z

            # 加回偏移量
            nx = int(nx + left)
            ny = int(ny + top)
            new_points.append([nx, ny])

        # 排序四个角点为左上-右上-右下-左下
        new_points = _order_points(new_points)
        new_char_boxes.append(new_points)

    return new_char_boxes


def _rotate_point(
    angle: float,
    value_x: float,
    value_y: float,
    point_x: float,
    point_y: float,
) -> List[float]:
    """绕 (point_x, point_y) 顺时针旋转"""
    s_rotate_x = (
        (value_x - point_x) * math.cos(angle)
        + (value_y - point_y) * math.sin(angle)
        + point_x
    )
    s_rotate_y = (
        (value_y - point_y) * math.cos(angle)
        - (value_x - point_x) * math.sin(angle)
        + point_y
    )
    return [s_rotate_x, s_rotate_y]


def _order_points(ori_box: List[List[int]]) -> List[List[int]]:
    """将四个点排序为 左上-右上-右下-左下"""
    box = np.array(ori_box, dtype=np.float32).reshape((-1, 2))
    center_x, center_y = np.mean(box[:, 0]), np.mean(box[:, 1])

    if np.any(box[:, 0] == center_x) and np.any(box[:, 1] == center_y):
        # 菱形
        p1 = box[np.where(box[:, 0] == np.min(box[:, 0]))][:1]
        p2 = box[np.where(box[:, 1] == np.min(box[:, 1]))][:1]
        p3 = box[np.where(box[:, 0] == np.max(box[:, 0]))][:1]
        p4 = box[np.where(box[:, 1] == np.max(box[:, 1]))][:1]
    elif np.all(box[:, 0] == center_x):
        # 所有点横坐标相同（竖排）
        y_sort = np.argsort(box[:, 1])
        p1, p2, p3, p4 = box[y_sort[0]], box[y_sort[1]], box[y_sort[2]], box[y_sort[3]]
    elif np.any(box[:, 0] == center_x) and np.all(box[:, 1] != center_y):
        # 只有两点横坐标相等，先上下再左右
        p12 = box[np.where(box[:, 1] < center_y)]
        p34 = box[np.where(box[:, 1] > center_y)]
        p1 = p12[np.where(p12[:, 0] == np.min(p12[:, 0]))][:1]
        p2 = p12[np.where(p12[:, 0] == np.max(p12[:, 0]))][:1]
        p3 = p34[np.where(p34[:, 0] == np.max(p34[:, 0]))][:1]
        p4 = p34[np.where(p34[:, 0] == np.min(p34[:, 0]))][:1]
    else:
        # 先左右再上下
        p14 = box[np.where(box[:, 0] < center_x)]
        p23 = box[np.where(box[:, 0] > center_x)]
        p1 = p14[np.where(p14[:, 1] == np.min(p14[:, 1]))][:1]
        p4 = p14[np.where(p14[:, 1] == np.max(p14[:, 1]))][:1]
        p2 = p23[np.where(p23[:, 1] == np.min(p23[:, 1]))][:1]
        p3 = p23[np.where(p23[:, 1] == np.max(p23[:, 1]))][:1]

    result = []
    for p in [p1, p2, p3, p4]:
        arr = np.array(p).reshape(-1)
        result.append([int(arr[0]), int(arr[1])])

    return result

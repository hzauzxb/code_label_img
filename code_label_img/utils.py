"""工具函数"""

import colorsys
import os
import json
import base64
from pathlib import Path

from code_label_img.config import Config


def split_colon_lines(ocr_result: list) -> list:
    """用字符级 bbox 将行中间带冒号的行切开

    规则：
    - 冒号在末尾（如 "备注："、"附言："）→ 不切
    - 冒号在中间（如 "客户号：0589001965"）→ 切开
      - 前一段：冒号前文本 + 冒号
      - 后一段：冒号后文本（可能还包含下一个中间冒号，会被继续切分）
    - 一行有多个中间冒号时，每个冒号都会切开

    Args:
        ocr_result: OCR 结果 list，每个元素含 text、bbox、confidence、chars

    Returns:
        拆分后的 OCR 结果 list
    """
    if not ocr_result:
        return ocr_result

    # 检查是否有任何行包含字符级数据
    has_chars = any(line.get("chars") for line in ocr_result)
    if not has_chars:
        return ocr_result

    new_lines = []

    for line in ocr_result:
        text = line.get("text", "")
        line_chars = line.get("chars", [])

        if not line_chars:
            new_lines.append(line)
            continue

        # 找出所有不在末尾的冒号位置（字符索引）
        split_positions = []
        search_start = 0
        while True:
            best_pos = -1
            for cc in ("：", ":"):
                pos = text.find(cc, search_start)
                if pos != -1:
                    if best_pos == -1 or pos < best_pos:
                        best_pos = pos
            if best_pos == -1:
                break
            # 冒号在末尾（如"备注："）→ 不切
            if best_pos < len(text) - 1:
                split_positions.append(best_pos)
            search_start = best_pos + 1

        if not split_positions or any(p >= len(line_chars) for p in split_positions):
            # 不需要拆分（无切点或字符数据不完整）
            new_lines.append(line)
        else:
            # 按每个中间冒号位置逐段切开
            sorted_positions = sorted(split_positions)
            seg_start = 0

            for col_pos in sorted_positions:
                seg_end = col_pos + 1  # 包含冒号
                seg_chars = line_chars[seg_start:seg_end]
                if seg_chars:
                    seg_text = "".join(c["char"] for c in seg_chars)
                    px = [c["bbox"][0] for c in seg_chars]
                    py = [c["bbox"][1] for c in seg_chars]
                    seg_bbox = [
                        min(px),
                        min(py),
                        max(c["bbox"][2] for c in seg_chars),
                        max(c["bbox"][3] for c in seg_chars),
                    ]
                    new_lines.append({
                        "text": seg_text,
                        "bbox": seg_bbox,
                        "confidence": line.get("confidence", 0.0),
                        "chars": seg_chars,
                    })
                seg_start = seg_end

            # 剩余部分（最后一个中间冒号之后）
            if seg_start < len(line_chars):
                suffix_chars = line_chars[seg_start:]
                suffix_text = "".join(c["char"] for c in suffix_chars)
                sx = [c["bbox"][0] for c in suffix_chars]
                sy = [c["bbox"][1] for c in suffix_chars]
                suffix_bbox = [
                    min(sx),
                    min(sy),
                    max(c["bbox"][2] for c in suffix_chars),
                    max(c["bbox"][3] for c in suffix_chars),
                ]
                new_lines.append({
                    "text": suffix_text,
                    "bbox": suffix_bbox,
                    "confidence": line.get("confidence", 0.0),
                    "chars": suffix_chars,
                })

    return new_lines


def split_space_lines(ocr_result: list) -> list:
    """用字符级 bbox 将行中间带空格的行切开

    规则：
    - 空格在末尾（如 "备注 "）→ 不切
    - 空格在中间（如 "姓名 张三"）→ 切开，空格丢弃
    - 支持半角空格 (U+0020) 和全角空格 (U+3000)
    - 一行有多个中间空格时，每个空格都会切开

    Args:
        ocr_result: OCR 结果 list，每个元素含 text、bbox、confidence、chars

    Returns:
        拆分后的 OCR 结果 list
    """
    if not ocr_result:
        return ocr_result

    # 检查是否有任何行包含字符级数据
    has_chars = any(line.get("chars") for line in ocr_result)
    if not has_chars:
        return ocr_result

    new_lines = []

    for line in ocr_result:
        text = line.get("text", "")
        line_chars = line.get("chars", [])

        if not line_chars:
            new_lines.append(line)
            continue

        # 找出所有不在末尾的空格位置（字符索引）
        split_positions = []
        for i, ch in enumerate(text):
            if ch in (" ", "　") and i < len(text) - 1:
                split_positions.append(i)

        if not split_positions or split_positions[0] >= len(line_chars):
            # 不需要拆分
            new_lines.append(line)
        else:
            # 按每个中间空格位置逐段切开
            sorted_positions = sorted(split_positions)
            seg_start = 0

            for space_pos in sorted_positions:
                seg_end = space_pos  # 不包含空格
                if seg_end > seg_start:
                    seg_chars = line_chars[seg_start:seg_end]
                    seg_text = "".join(c["char"] for c in seg_chars)
                    px = [c["bbox"][0] for c in seg_chars]
                    py = [c["bbox"][1] for c in seg_chars]
                    seg_bbox = [
                        min(px),
                        min(py),
                        max(c["bbox"][2] for c in seg_chars),
                        max(c["bbox"][3] for c in seg_chars),
                    ]
                    new_lines.append({
                        "text": seg_text,
                        "bbox": seg_bbox,
                        "confidence": line.get("confidence", 0.0),
                        "chars": seg_chars,
                    })
                seg_start = space_pos + 1  # 跳过空格字符

            # 剩余部分（最后一个中间空格之后）
            if seg_start < len(line_chars):
                suffix_chars = line_chars[seg_start:]
                suffix_text = "".join(c["char"] for c in suffix_chars)
                sx = [c["bbox"][0] for c in suffix_chars]
                sy = [c["bbox"][1] for c in suffix_chars]
                suffix_bbox = [
                    min(sx),
                    min(sy),
                    max(c["bbox"][2] for c in suffix_chars),
                    max(c["bbox"][3] for c in suffix_chars),
                ]
                new_lines.append({
                    "text": suffix_text,
                    "bbox": suffix_bbox,
                    "confidence": line.get("confidence", 0.0),
                    "chars": suffix_chars,
                })

    return new_lines


def split_gap_lines(ocr_result: list, gap_ratio: float = 0.5) -> list:
    """按字符间距拆分 OCR 行：同行内相邻字符 bbox 间距超过阈值则拆为多行

    阈值 = 当前行内单字最小宽度 × gap_ratio（默认 0.5）。
    即：gap > 单字最小宽度的 1/2 时，在该位置拆分为独立行。

    对于每行 OCR 结果，从左到右检查相邻字符的水平间距。
    用于处理"同一行但实际是多个分离文本块"的情况。

    处理顺序应放在冒号/空格拆分之前。

    Args:
        ocr_result: OCR 结果 list，每个元素含 text、bbox、chars
        gap_ratio: gap 阈值相对于单字最小宽度的比例，默认 0.5（即 gap > 最小字宽/2 时拆分）

    Returns:
        拆分后的 OCR 结果 list
    """
    if not ocr_result:
        return ocr_result

    has_chars = any(line.get("chars") for line in ocr_result)
    if not has_chars:
        return ocr_result

    new_lines = []

    for line in ocr_result:
        chars = line.get("chars", [])
        if not chars:
            new_lines.append(line)
            continue

        # 按 x 坐标（左→右）排序
        sorted_chars = sorted(chars, key=lambda c: c.get("bbox", [0, 0, 0, 0])[0])

        # 计算单字最小宽度
        char_widths = []
        for c in sorted_chars:
            bbox = c.get("bbox", [0, 0, 0, 0])
            if len(bbox) == 4:
                w = bbox[2] - bbox[0]
                if w > 0:
                    char_widths.append(w)
        min_char_width = min(char_widths) if char_widths else 0
        gap_threshold = min_char_width * gap_ratio if min_char_width > 0 else 1

        # 按间距切分（阈值 = 单字最小宽度 × gap_ratio）
        segments = []
        seg_start = 0

        for i in range(len(sorted_chars) - 1):
            cur_bbox = sorted_chars[i].get("bbox", [0, 0, 0, 0])
            nxt_bbox = sorted_chars[i + 1].get("bbox", [0, 0, 0, 0])
            if len(cur_bbox) == 4 and len(nxt_bbox) == 4:
                gap = nxt_bbox[0] - cur_bbox[2]  # 下一个左 - 当前右
                if gap > gap_threshold:
                    segments.append(sorted_chars[seg_start:i + 1])
                    seg_start = i + 1

        segments.append(sorted_chars[seg_start:])  # 最后一段

        # 为每个片段生成新的 OCR 行
        for seg_chars in segments:
            if not seg_chars:
                continue
            seg_text = "".join(c.get("char", "") for c in seg_chars)
            xs, ys, x2s, y2s = [], [], [], []
            for c in seg_chars:
                bbox = c.get("bbox", [0, 0, 0, 0])
                if len(bbox) == 4:
                    xs.append(bbox[0])
                    ys.append(bbox[1])
                    x2s.append(bbox[2])
                    y2s.append(bbox[3])
            seg_bbox = [min(xs), min(ys), max(x2s), max(y2s)] if xs else [0, 0, 0, 0]
            new_lines.append({
                "text": seg_text,
                "bbox": seg_bbox,
                "confidence": line.get("confidence", 0.0),
                "chars": seg_chars,
            })

    return new_lines


def _is_chinese_char(ch: str) -> bool:
    """判断字符是否属于中文类（仅汉字 + 括号 + 冒号）

    规则：
    - 汉字（CJK 统一表意文字及扩展）→ 中文
    - 括号（()[]{}（）【】《》〈〉）→ 中文
    - 冒号（:：）→ 中文
    - 日文假名、韩文 → 中文
    - 其余字符（含中文标点 、。，；！？等、数字、英文等）→ 英文
    """
    # 括号 → 中文
    if ch in '()[]{}（）【】《》〈〉':
        return True

    # 冒号 → 中文
    if ch in ':：':
        return True

    code = ord(ch)

    # CJK 统一表意文字及扩展
    if (0x3400 <= code <= 0x4DBF or     # CJK Ext-A
        0x4E00 <= code <= 0x9FFF or     # CJK Unified Ideographs
        0xF900 <= code <= 0xFAFF or     # CJK Compatibility Ideographs
        0x20000 <= code <= 0x2A6DF or   # CJK Ext-B
        0x2A700 <= code <= 0x2EBEF or   # CJK Ext-C~F
        0x2F800 <= code <= 0x2FA1F):    # CJK Compatibility Supplement
        return True

    # 日文假名 / 韩文
    if (0x3040 <= code <= 0x309F or     # Hiragana
        0x30A0 <= code <= 0x30FF or     # Katakana
        0xAC00 <= code <= 0xD7AF):      # Hangul Syllables
        return True

    return False


def split_language_lines(ocr_result: list) -> list:
    """按中英文语言边界拆分文本块

    规则：
    - 每个文本块拆分后必须是纯中文或纯英文
    - 中文：汉字、括号（()[]{}（）【】《》）、冒号（:：）
    - 英文：数字、ASCII 字母、空格、除括号和冒号外的所有标点（含中文标点 、。，；！？等）
    - 在语言类别变化的位置处切开

    Args:
        ocr_result: OCR 结果 list，每个元素含 text、bbox、confidence、chars

    Returns:
        拆分后的 OCR 结果 list
    """
    if not ocr_result:
        return ocr_result

    has_chars = any(line.get("chars") for line in ocr_result)
    if not has_chars:
        return ocr_result

    new_lines = []

    for line in ocr_result:
        text = line.get("text", "")
        line_chars = line.get("chars", [])

        if not line_chars:
            new_lines.append(line)
            continue

        # 逐字符判断语言类别，记录类别变化的位置
        split_positions = []
        prev_is_cn = None
        for i, ch in enumerate(text):
            cur_is_cn = _is_chinese_char(ch)
            if prev_is_cn is not None and cur_is_cn != prev_is_cn:
                split_positions.append(i)
            prev_is_cn = cur_is_cn

        if not split_positions:
            # 整个文本块语言一致，无需拆分
            new_lines.append(line)
        else:
            sorted_positions = sorted(set(split_positions))
            seg_start = 0

            for pos in sorted_positions:
                seg_end = pos
                if seg_end > seg_start:
                    seg_chars = line_chars[seg_start:seg_end]
                    seg_text = "".join(c["char"] for c in seg_chars)
                    px = [c["bbox"][0] for c in seg_chars]
                    py = [c["bbox"][1] for c in seg_chars]
                    seg_bbox = [
                        min(px),
                        min(py),
                        max(c["bbox"][2] for c in seg_chars),
                        max(c["bbox"][3] for c in seg_chars),
                    ]
                    new_lines.append({
                        "text": seg_text,
                        "bbox": seg_bbox,
                        "confidence": line.get("confidence", 0.0),
                        "chars": seg_chars,
                    })
                seg_start = pos

            # 最后一个片段
            if seg_start < len(line_chars):
                suffix_chars = line_chars[seg_start:]
                suffix_text = "".join(c["char"] for c in suffix_chars)
                sx = [c["bbox"][0] for c in suffix_chars]
                sy = [c["bbox"][1] for c in suffix_chars]
                suffix_bbox = [
                    min(sx),
                    min(sy),
                    max(c["bbox"][2] for c in suffix_chars),
                    max(c["bbox"][3] for c in suffix_chars),
                ]
                new_lines.append({
                    "text": suffix_text,
                    "bbox": suffix_bbox,
                    "confidence": line.get("confidence", 0.0),
                    "chars": suffix_chars,
                })

    return new_lines


# 括号配对映射（用于 split_bracket_lines 匹配括号）
_BRACKET_PAIRS = {
    '(': ')', '（': '）',
    '[': ']', '【': '】',
    '{': '}', '《': '》',
    '〈': '〉',
}
_BRACKET_OPEN = set(_BRACKET_PAIRS.keys())
_BRACKET_CLOSE = set(_BRACKET_PAIRS.values())
_BRACKET_CLOSE_TO_OPEN = {v: k for k, v in _BRACKET_PAIRS.items()}


def split_bracket_lines(ocr_result: list) -> list:
    """按括号边界拆分文本块：括号内容与外部分离

    规则：
    - 匹配的括号对及其内部内容保持为一个文本块（含嵌套）
    - 括号外内容与括号内内容切开
    - 未匹配的括号视为切分边界，括号贴左边

    示例：
        "ab(12)c" → "ab" | "(12)" | "c"
        "asd）34" → "asd）" | "34"

    Args:
        ocr_result: OCR 结果 list，每个元素含 text、bbox、confidence、chars

    Returns:
        拆分后的 OCR 结果 list
    """
    if not ocr_result:
        return ocr_result

    has_chars = any(line.get("chars") for line in ocr_result)
    if not has_chars:
        return ocr_result

    new_lines = []

    for line in ocr_result:
        text = line.get("text", "")
        line_chars = line.get("chars", [])

        if not line_chars:
            new_lines.append(line)
            continue

        # 栈式深度追踪，确定切分位置
        split_positions = set()
        depth = 0
        stack = []  # 开括号栈

        for i, ch in enumerate(text):
            if ch in _BRACKET_OPEN:
                if depth == 0:
                    split_positions.add(i)  # 进入括号组，在开括号前切分
                depth += 1
                stack.append(ch)
            elif ch in _BRACKET_CLOSE:
                if stack and _BRACKET_PAIRS.get(stack[-1]) == ch:
                    # 匹配的闭括号
                    depth -= 1
                    stack.pop()
                    if depth == 0:
                        split_positions.add(i + 1)  # 退出括号组，在闭括号后切分
                else:
                    # 未匹配的闭括号 → 作为边界，切在闭括号后
                    if depth == 0:
                        split_positions.add(i + 1)

        if not split_positions:
            new_lines.append(line)
        else:
            sorted_positions = sorted(split_positions)
            seg_start = 0

            for pos in sorted_positions:
                seg_end = pos
                if seg_end > seg_start:
                    seg_chars = line_chars[seg_start:seg_end]
                    seg_text = "".join(c["char"] for c in seg_chars)
                    px = [c["bbox"][0] for c in seg_chars]
                    py = [c["bbox"][1] for c in seg_chars]
                    seg_bbox = [
                        min(px),
                        min(py),
                        max(c["bbox"][2] for c in seg_chars),
                        max(c["bbox"][3] for c in seg_chars),
                    ]
                    new_lines.append({
                        "text": seg_text,
                        "bbox": seg_bbox,
                        "confidence": line.get("confidence", 0.0),
                        "chars": seg_chars,
                    })
                seg_start = pos

            # 最后一个片段
            if seg_start < len(line_chars):
                suffix_chars = line_chars[seg_start:]
                suffix_text = "".join(c["char"] for c in suffix_chars)
                sx = [c["bbox"][0] for c in suffix_chars]
                sy = [c["bbox"][1] for c in suffix_chars]
                suffix_bbox = [
                    min(sx),
                    min(sy),
                    max(c["bbox"][2] for c in suffix_chars),
                    max(c["bbox"][3] for c in suffix_chars),
                ]
                new_lines.append({
                    "text": suffix_text,
                    "bbox": suffix_bbox,
                    "confidence": line.get("confidence", 0.0),
                    "chars": suffix_chars,
                })

    return new_lines


# 货币符号集合（用于 split_currency_lines 匹配）
_CURRENCY_SYMBOLS = {'￥', '＄', '¥', '$'}


def split_currency_lines(ocr_result: list) -> list:
    """将表示货币的符号（￥、＄、¥、$）单独切分为独立的文本块

    规则：
    - ￥、＄、¥、$ 等货币符号无论在中文还是英文文本中，都被单独切出
    - 货币符号前后的文本各自成为独立的文本块

    示例：
        "金额￥100.00" → "金额" | "￥" | "100.00"
        "Total＄50" → "Total" | "＄" | "50"

    Args:
        ocr_result: OCR 结果 list，每个元素含 text、bbox、confidence、chars

    Returns:
        拆分后的 OCR 结果 list
    """
    if not ocr_result:
        return ocr_result

    has_chars = any(line.get("chars") for line in ocr_result)
    if not has_chars:
        return ocr_result

    new_lines = []

    for line in ocr_result:
        text = line.get("text", "")
        line_chars = line.get("chars", [])

        if not line_chars:
            new_lines.append(line)
            continue

        # 找出所有货币符号的位置（字符索引）
        split_positions = []
        for i, ch in enumerate(text):
            if ch in _CURRENCY_SYMBOLS:
                split_positions.append(i)

        if not split_positions or any(p >= len(line_chars) for p in split_positions):
            # 不需要拆分（无货币符号或字符数据不完整）
            new_lines.append(line)
        else:
            sorted_positions = sorted(split_positions)
            seg_start = 0

            for pos in sorted_positions:
                # 货币符号前面的内容
                if pos > seg_start:
                    seg_chars = line_chars[seg_start:pos]
                    seg_text = "".join(c["char"] for c in seg_chars)
                    px = [c["bbox"][0] for c in seg_chars]
                    py = [c["bbox"][1] for c in seg_chars]
                    seg_bbox = [
                        min(px),
                        min(py),
                        max(c["bbox"][2] for c in seg_chars),
                        max(c["bbox"][3] for c in seg_chars),
                    ]
                    new_lines.append({
                        "text": seg_text,
                        "bbox": seg_bbox,
                        "confidence": line.get("confidence", 0.0),
                        "chars": seg_chars,
                    })

                # 货币符号本身
                symbol_chars = line_chars[pos:pos + 1]
                symbol_text = "".join(c["char"] for c in symbol_chars)
                px = [c["bbox"][0] for c in symbol_chars]
                py = [c["bbox"][1] for c in symbol_chars]
                symbol_bbox = [
                    min(px),
                    min(py),
                    max(c["bbox"][2] for c in symbol_chars),
                    max(c["bbox"][3] for c in symbol_chars),
                ]
                new_lines.append({
                    "text": symbol_text,
                    "bbox": symbol_bbox,
                    "confidence": line.get("confidence", 0.0),
                    "chars": symbol_chars,
                })

                seg_start = pos + 1

            # 最后一个货币符号之后的内容
            if seg_start < len(line_chars):
                suffix_chars = line_chars[seg_start:]
                suffix_text = "".join(c["char"] for c in suffix_chars)
                sx = [c["bbox"][0] for c in suffix_chars]
                sy = [c["bbox"][1] for c in suffix_chars]
                suffix_bbox = [
                    min(sx),
                    min(sy),
                    max(c["bbox"][2] for c in suffix_chars),
                    max(c["bbox"][3] for c in suffix_chars),
                ]
                new_lines.append({
                    "text": suffix_text,
                    "bbox": suffix_bbox,
                    "confidence": line.get("confidence", 0.0),
                    "chars": suffix_chars,
                })

    return new_lines


def strip_chars_from_ocr(ocr_result: list) -> list:
    """剥离 OCR 结果中的逐字/置信度字段，只保留行级 text + bbox

    每个元素只保留 text 和 bbox 两个字段。
    用于减少 LLM 上下文 token 消耗。

    Args:
        ocr_result: OCR 结果 list

    Returns:
        精简后的 OCR 结果 list（新对象）
    """
    if not ocr_result:
        return ocr_result
    return [
        {"text": item.get("text", ""), "bbox": item.get("bbox", [])}
        for item in ocr_result
        if isinstance(item, dict)
    ]


def list_images(folder_path: str, config: Config = None, skip_existing: bool = True) -> list[str]:
    """列出文件夹中所有支持的图片文件（未标注的原始图片）

    Args:
        folder_path: 图片文件夹路径
        config: 配置对象
        skip_existing: 是否跳过已有标注文件的图片（断点续传）

    过滤规则：
        - 忽略后缀含 _ocr 或 _vis 的可视化产物图
        - skip_existing=True 时，忽略已有同名 .json 标注文件的图片

    Returns:
        待标注的图片路径列表
    """
    config = config or Config()
    supported = config.LABEL_SUPPORTED_FORMATS
    images = []
    for f in sorted(os.listdir(folder_path)):
        # 忽略可视化产物图片
        p = Path(f)
        stem = p.stem
        if stem.endswith(("_ocr", "_vis", "_ocr_split")):
            continue

        ext = p.suffix.lower()
        if ext not in supported:
            continue

        image_path = os.path.join(folder_path, f)

        # 断点续传：跳过已有标注文件的图片
        if skip_existing:
            label_path = image_to_label_path(image_path)
            if os.path.exists(label_path):
                continue

        images.append(image_path)
    return images


def image_to_label_path(image_path: str) -> str:
    """将图片路径转换为 图片名_label.json 标注文件路径"""
    p = Path(image_path)
    return str(p.parent / f"{p.stem}_label.json")


def image_to_log_path(image_path: str) -> str:
    """将图片路径转换为同名Markdown日志文件路径"""
    return str(Path(image_path).with_suffix(".md"))


def load_default_requirements(folder_path: str) -> dict:
    """加载文件夹中的default_requirements.json"""
    req_path = os.path.join(folder_path, "default_requirements.json")
    if not os.path.exists(req_path):
        return {}
    with open(req_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_default_requirements(folder_path: str, requirements: dict) -> str:
    """保存需求到文件夹的default_requirements.json"""
    req_path = os.path.join(folder_path, "default_requirements.json")
    with open(req_path, "w", encoding="utf-8") as f:
        json.dump(requirements, f, ensure_ascii=False, indent=2)
    return req_path


def encode_image_to_data_url(image_path: str, max_size: int = None) -> str:
    """将图片编码为 base64 data URL，供多模态 LLM 使用

    Args:
        image_path: 图片路径
        max_size: 最长边最大像素，超过则等比缩放。默认从 LLM_IMAGE_MAX_SIZE 环境变量读取
    """
    from PIL import Image
    import io

    if max_size is None:
        from code_label_img.config import Config
        max_size = Config().LLM_IMAGE_MAX_SIZE

    img = Image.open(image_path)
    orig_w, orig_h = img.size

    # 按最长边等比缩放
    longest = max(orig_w, orig_h)
    if max_size > 0 and longest > max_size:
        ratio = max_size / longest
        new_w = int(orig_w * ratio)
        new_h = int(orig_h * ratio)
        img = img.resize((new_w, new_h), Image.LANCZOS)

    # 转换为 RGB（确保 JPEG 编码兼容）
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    image_data = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{image_data}"


def resize_image_to_max_size(image_path: str, max_size: int = None) -> bool:
    """将图片等比缩放到目标最长边（原地修改文件）

    OCR 前调用此函数，使 OCR 坐标与后续所有处理（可视化、发给 LLM）使用同一尺寸，
    无需再单独缩放坐标。

    Args:
        image_path: 图片路径（原地修改）
        max_size: 目标最长边像素，默认从 LLM_IMAGE_MAX_SIZE 环境变量读取。
                  <=0 表示不缩放。

    Returns:
        True 表示已缩放，False 表示无需缩放或跳过
    """
    from PIL import Image

    if max_size is None:
        from code_label_img.config import Config
        max_size = Config().LLM_IMAGE_MAX_SIZE

    if max_size <= 0:
        return False

    img = Image.open(image_path)
    orig_w, orig_h = img.size
    longest = max(orig_w, orig_h)

    if longest == max_size:
        return False  # 尺寸一致，无需缩放

    ratio = max_size / longest
    new_w = int(orig_w * ratio)
    new_h = int(orig_h * ratio)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    img.save(image_path)
    return True


def image_to_ocr_vis_path(image_path: str) -> str:
    """将图片路径转换为 OCR 可视化结果路径"""
    p = Path(image_path)
    return str(p.parent / f"{p.stem}_ocr{p.suffix}")


def image_to_ocr_split_vis_path(image_path: str) -> str:
    """将图片路径转换为 OCR 拆分后可视化结果路径（_ocr_split）"""
    p = Path(image_path)
    return str(p.parent / f"{p.stem}_ocr_split{p.suffix}")


def image_to_vis_path(image_path: str) -> str:
    """将图片路径转换为标注可视化结果路径"""
    p = Path(image_path)
    return str(p.parent / f"{p.stem}_vis{p.suffix}")


def image_to_requires_path(image_path: str) -> str:
    """将图片路径转换为该图片的额外需求规则文件路径（{stem}_requires.json）"""
    p = Path(image_path)
    return str(p.parent / f"{p.stem}_requires.json")


def image_to_ocr_json_path(image_path: str) -> str:
    """将图片路径转换为 OCR 结果 JSON 文件路径（{stem}_ocr.json）"""
    p = Path(image_path)
    return str(p.parent / f"{p.stem}_ocr.json")


# 常见中文字体备选（按順序探测）
_FALLBACK_CN_FONTS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/share/fonts/truetype/arphic/ukai.ttc",
    "/System/Library/Fonts/PingFang.ttc",  # macOS
    "/System/Library/Fonts/STHeiti Light.ttc",  # macOS
    "C:/Windows/Fonts/msyh.ttc",  # Windows
    "C:/Windows/Fonts/simhei.ttf",  # Windows
]

_FONT_CACHE: dict = {}


def _resolve_cn_font_path() -> str:
    """解析中文字体路径：优先 LABEL_CN_FONT_PATH，其次备选列表"""
    cfg_path = Config().LABEL_CN_FONT_PATH
    if cfg_path and os.path.exists(cfg_path):
        return cfg_path
    for p in _FALLBACK_CN_FONTS:
        if os.path.exists(p):
            return p
    return ""


def _load_font(size: int = 14):
    """加载支持中文的字体，失败时回退到 PIL 默认字体"""
    from PIL import ImageFont

    cache_key = (size,)
    if cache_key in _FONT_CACHE:
        return _FONT_CACHE[cache_key]

    font_path = _resolve_cn_font_path()
    if font_path:
        try:
            font = ImageFont.truetype(font_path, size)
            _FONT_CACHE[cache_key] = font
            return font
        except (IOError, OSError):
            pass
    # 最后回退（不支持中文，会显示为方块或丢失）
    font = ImageFont.load_default()
    _FONT_CACHE[cache_key] = font
    return font


def draw_ocr_visualization(image_path: str, ocr_result: list, output_path: str, char_level: bool = True, line_width: int = 4) -> str:
    """在图片上绘制 OCR 检测框，生成 OCR 可视化图

    优先使用字符级 bbox（chars），无字符级数据时回退到行级 bbox。
    设置 char_level=False 可强制使用行级 bbox（用于拆分后的行级可视化）。

    Args:
        image_path: 原始图片路径
        ocr_result: OCR 识别结果 list，每个元素有 text、bbox，可选 chars
        output_path: 输出图片路径
        char_level: 是否使用字符级 bbox（默认 True），False 时强制行级
        line_width: 行级框的像素宽度（默认 4）

    Returns:
        output_path
    """
    from PIL import Image, ImageDraw

    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    if not ocr_result:
        img.save(output_path)
        return output_path

    # 收集所有字符级 bbox（仅当 char_level=True 时）
    char_boxes = []
    if char_level:
        for block in ocr_result:
            chars = block.get("chars", [])
            if chars:
                for ch in chars:
                    bbox = ch.get("bbox", [0, 0, 0, 0])
                    if len(bbox) == 4 and (bbox[2] > bbox[0] and bbox[3] > bbox[1]):
                        char_boxes.append(bbox)

    # 有字符级数据 → 逐字画框
    if char_boxes:
        for bbox in char_boxes:
            x1, y1, x2, y2 = bbox
            draw.rectangle([x1, y1, x2, y2], outline="red", width=1)
    else:
        # 无字符级数据 → 行级框（或 char_level=False 强制行级）
        for block in ocr_result:
            bbox = block.get("bbox", [0, 0, 0, 0])
            if len(bbox) == 4 and (bbox[2] > bbox[0] and bbox[3] > bbox[1]):
                x1, y1, x2, y2 = bbox
                draw.rectangle([x1, y1, x2, y2], outline="red", width=line_width)

    img.save(output_path)
    return output_path


# 字段可视化颜色调色板 —— 不同字段使用不同颜色，便于区分
# 通过 HSL 色彩空间均匀分布色相，生成互不相同的 30 种颜色

_FIELD_COLOR_COUNT = 30


def _get_field_color(index: int):
    """根据字段序号获取可视化颜色（RGB 元组）

    前 30 个字段：色相均匀分布（每次偏移 12°），饱和度 70%，亮度 45%
    第 31~60 个字段：色相循环，但亮度降至 32% 以区分第二轮
    第 61~90 个字段：色相循环，饱和度降至 45% 以区分第三轮
    超过 90 个字段：在色相上加入微小偏移（±3°）防止完全重复，继续循环
    """
    cycle = index // _FIELD_COLOR_COUNT
    idx_in_cycle = index % _FIELD_COLOR_COUNT
    hue = (idx_in_cycle * 12) % 360 / 360.0  # 0.0 ~ 1.0

    if cycle == 0:
        lightness = 0.45
        saturation = 0.70
    elif cycle == 1:
        lightness = 0.32
        saturation = 0.70
    elif cycle == 2:
        lightness = 0.45
        saturation = 0.45
    else:
        # 第三轮之后：继续循环色相，并加入微小偏移防止完全重复
        hue = ((idx_in_cycle * 12) + (cycle - 2) * 3) % 360 / 360.0
        lightness = 0.32 + (cycle % 2) * 0.08  # 交替 0.32 / 0.40
        saturation = 0.45

    r, g, b = colorsys.hls_to_rgb(hue, lightness, saturation)
    return (int(r * 255), int(g * 255), int(b * 255))


def draw_label_visualization(image_path: str, labels: dict, output_path: str, field_order: list = None) -> str:
    """在图片上绘制标注结果，生成标注可视化图

    根据 labels 内容自适应绘制：
    - 包含 bbox 相关字段时绘制边界框
    - 始终在图片上叠加标注字段名和值
    - 不同字段使用不同颜色绘制 bbox 和标签，便于区分

    Args:
        image_path: 原始图片路径
        labels: 标注结果字典
        output_path: 输出图片路径
        field_order: 字段顺序列表（可选），传入时使用 1-based 序号代替中文字段名

    Returns:
        output_path
    """
    from PIL import Image, ImageDraw, ImageFont

    # 构建字段名 → 序号映射 和 字段名 → 颜色映射
    label_index: dict = {}
    field_color: dict = {}  # 字段名 → RGB 颜色元组
    if field_order:
        for i, fname in enumerate(field_order):
            label_index[fname] = str(i + 1)
            field_color[fname] = _get_field_color(i)

    def _resolve_label(key: str) -> str:
        """根据 field_order 将字段名转为序号，无 field_order 时保持原样"""
        if not field_order:
            return key
        # 处理 "银行标识" 或 "银行标识.bbox" 格式
        base = key.split(".")[0] if "." in key else key
        return label_index.get(base, key)

    def _resolve_color(key: str):
        """根据字段名获取对应颜色，无 field_order 时使用默认红色"""
        if not field_order:
            return _get_field_color(0)  # 默认红色
        base = key.split(".")[0] if "." in key else key
        return field_color.get(base, _get_field_color(0))

    img = Image.open(image_path).convert("RGB")

    font = _load_font(14)

    # 框线宽度固定为 1px
    line_width = 1

    # 标签背景色（30% 不透明度 = alpha 77，避免遮挡后方文字）
    def _label_bg_color(rgb):
        """根据 RGB 颜色元组生成对应的半透明背景色"""
        return (*rgb, 77)

    # 独立透明叠加层，用于绘制标签背景和文字（真正实现 alpha 混合）
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    # 原图 draw 只用于绘制 bbox 边框（不透明确为纯色即可）
    img_draw = ImageDraw.Draw(img)

    def _is_bbox_list(v, depth=0):
        """判断值是否为 bbox 列表 [[x1,y1,x2,y2], ...] 或 [x1,y1,x2,y2]"""
        if depth > 3:
            return False
        if isinstance(v, list) and len(v) == 4 and all(isinstance(x, (int, float)) for x in v):
            return True
        if isinstance(v, list) and len(v) > 0:
            return all(_is_bbox_list(item, depth + 1) for item in v)
        return False

    def _draw_text_with_bg(xy, text, fill_text="white", bg_color=None):
        """在叠加层上绘制带半透明背景的文本（真正 alpha 混合），自动避免越界"""
        if bg_color is None:
            bg_color = _label_bg_color(_get_field_color(0))
        x, y = int(xy[0]), int(xy[1])
        # 越界保护
        x = max(0, min(x, overlay.width - 1))
        y = max(0, min(y, overlay.height - 1))
        bbox_text = overlay_draw.textbbox((x, y), text, font=font)
        # 若右越界，左移
        if bbox_text[2] > overlay.width:
            x -= (bbox_text[2] - overlay.width)
            x = max(0, x)
            bbox_text = overlay_draw.textbbox((x, y), text, font=font)
        overlay_draw.rectangle(
            [bbox_text[0] - 2, bbox_text[1] - 2, bbox_text[2] + 2, bbox_text[3] + 2],
            fill=bg_color,
        )
        overlay_draw.text((x, y), text, fill=fill_text, font=font)

    def _draw_bboxes_with_label(value, label_text, rgb_color=None):
        """绘制 bbox（可能是单个或列表），并在每个 bbox 上方贴上 label

        Args:
            value: bbox 数据
            label_text: 标签文本
            rgb_color: RGB 颜色元组，如 (220, 40, 40)，默认红色
        """
        if rgb_color is None:
            rgb_color = _get_field_color(0)
        label_bg = _label_bg_color(rgb_color)
        # 半透明填充色（透明度 80% = alpha 204，与框颜色一致）
        fill_color = (*rgb_color, 204)
        # 单个 bbox: [x1,y1,x2,y2]
        if isinstance(value, list) and len(value) == 4 and all(isinstance(x, (int, float)) for x in value):
            x1, y1, x2, y2 = [int(v) for v in value]
            if x2 > x1 and y2 > y1:
                # 绘制半透明填充（叠加层）
                overlay_draw.rectangle([x1, y1, x2, y2], fill=fill_color)
                # 绘制 1px 边框（原图）
                img_draw.rectangle([x1, y1, x2, y2], outline=rgb_color, width=1)
        # bbox 列表: [[x1,y1,x2,y2], ...]
        elif isinstance(value, list):
            for idx, item in enumerate(value):
                _draw_bboxes_with_label(item, f"{label_text}[{idx}]", rgb_color)

    for key, value in labels.items():
        resolved = _resolve_label(key)
        field_rgb = _resolve_color(key)
        if _is_bbox_list(value):
            _draw_bboxes_with_label(value, resolved, field_rgb)
        elif isinstance(value, dict):
            for sub_key, sub_val in value.items():
                if _is_bbox_list(sub_val):
                    composite_key = f"{resolved}.{sub_key}"
                    _draw_bboxes_with_label(sub_val, composite_key, field_rgb)

    # 将半透明叠加层与原图进行 alpha 合成
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    img.save(output_path)
    return output_path

"""CoderAgent工具集 - 编写并执行代码"""

import json
import subprocess
import sys
import os
import glob
from typing import Optional


# 项目根的 tmp 目录（CoderAgent 生成的代码存放点）
DEFAULT_TMP_DIR = os.path.join(os.getcwd(), "tmp")


def get_coder_tools_schema() -> list[dict]:
    """返回CoderAgent的工具schema列表"""
    return [
        {
            "type": "function",
            "function": {
                "name": "write_and_run_code",
                "description": (
                    "为当前这张图片编写一个一次性的标注函数。"
                    "代码必须定义并只定义一个函数："
                    "def label(image_path: str, ocr_result: list) -> dict。"
                    "ocr_result 是已解析的 OCR 结果列表（每项含 text、bbox 字段）。"
                    "函数必须返回一个 dict，key 为标注字段的中文名，value 格式为 {\"value\": \"字段值(必须为字符串,去掉换行符)\", \"bbox\": [x1,y1,x2,y2]}。"
                    "如果 value 在原图中跨多行，bbox 取所有行外接矩形(union)，value 拼接后去掉换行符。"
                    "runner 会自动调用它并 print(json.dumps(...))。"
                    "不要在函数外面写业务逻辑、不要自己调用 label() 也不要 print。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": (
                                "Python 源码，必须包含且仅包含一个顶层函数定义："
                                "def label(image_path: str, ocr_result: list) -> dict。"
                                "可以在文件顶部写 import 语句。"
                                "函数内可使用 PIL/OpenCV 读取 image_path，可直接遍历 ocr_result 列表获取每个文本块的 text+bbox。"
                                "如果 value 跨多行，合并所有行为一个 bbox(union)，value 拼接后去掉换行符。"
                                "返回值必须是 JSON-serializable 的 dict。不要 print、不要调用 label 本身。"
                            ),
                        },
                        "description": {
                            "type": "string",
                            "description": "这段代码的功能说明",
                        },
                    },
                    "required": ["code", "description"],
                },
            },
        },
    ]


class CoderToolHandler:
    """CoderAgent的工具执行处理器

    代码文件保存到项目根 tmp/ 下，按 {image_stem}_code_{idx}.py 命名。
    图片处理完成后调用 cleanup() 删除该图片的所有代码文件。
    """

    def __init__(self, tmp_dir: Optional[str] = None):
        self.tmp_dir = tmp_dir or DEFAULT_TMP_DIR
        os.makedirs(self.tmp_dir, exist_ok=True)

        self._image_path: Optional[str] = None
        self._image_stem: Optional[str] = None
        self._ocr_result = None
        self._code_idx: int = 0

        self._last_code = None
        self._last_result = None

    def set_image(self, image_path: Optional[str]):
        """切换到新图片，重置代码序号"""
        self._image_path = image_path
        if image_path:
            base = os.path.basename(image_path)
            self._image_stem = os.path.splitext(base)[0]
        else:
            self._image_stem = None
        self._code_idx = 0

    def set_ocr_result(self, ocr_result):
        """设置当前图片的 OCR 结果（作为 label() 函数的参数传入）

        兜底校验：必须为 list，且每个元素必须是 dict。非法元素会被剔除并打印警告。
        防止 LLM 中转时把 dict 退化为字符串导致 label() 内部 .get() 调用崩溃。
        """
        import logging as _logging
        _logger = _logging.getLogger(__name__)

        if ocr_result is None:
            self._ocr_result = None
            return

        if not isinstance(ocr_result, list):
            _logger.warning(
                f"[CoderToolHandler] ocr_result 非 list（type={type(ocr_result).__name__}），重置为空 list"
            )
            self._ocr_result = []
            return

        sanitized = []
        bad_count = 0
        for idx, item in enumerate(ocr_result):
            if isinstance(item, dict):
                # 剥离 confidence（无用字段）
                sanitized.append({k: v for k, v in item.items() if k != "confidence"})
            else:
                bad_count += 1
                _logger.warning(
                    f"[CoderToolHandler] ocr_result[{idx}] 非 dict（type={type(item).__name__}），已剔除：{str(item)[:80]}"
                )
        if bad_count > 0:
            _logger.warning(f"[CoderToolHandler] 共剔除 {bad_count} 个非法 OCR 元素")

        self._ocr_result = sanitized

    def cleanup(self):
        """删除当前图片相关的所有代码文件"""
        if not self._image_stem:
            return
        pattern = os.path.join(self.tmp_dir, f"{self._image_stem}_code_*.py")
        for path in glob.glob(pattern):
            try:
                os.unlink(path)
            except OSError:
                pass

    def handle(self, tool_name: str, args: dict) -> str:
        """处理工具调用"""
        if tool_name == "write_and_run_code":
            return self._tool_write_and_run_code(args)
        else:
            return f"错误：未知工具 '{tool_name}'"

    def _tool_write_and_run_code(self, args: dict) -> str:
        """将 LLM 生成的 label() 函数代码写入 tmp，拼接 runner 后执行"""
        code = args.get("code", "")
        description = args.get("description", "")

        self._last_code = code

        # 1. 确定代码文件路径：tmp/{stem}_code_{idx}.py
        stem = self._image_stem or "unknown"
        code_path = os.path.join(self.tmp_dir, f"{stem}_code_{self._code_idx}.py")
        self._code_idx += 1

        # 2. 拼接 runner：注入参数并调用 label() 函数
        image_path = self._image_path or ""
        ocr_json_str = json.dumps(self._ocr_result, ensure_ascii=False)
        runner = (
            "\n\n"
            "# === auto runner: 调用 label() 函数并输出 JSON ===\n"
            "if __name__ == \"__main__\":\n"
            "    import json as _json\n"
            "    import sys as _sys\n"
            f"    _image_path = {image_path!r}\n"
            f"    _ocr_result = _json.loads({ocr_json_str!r})\n"
            "    if 'label' not in globals() or not callable(label):\n"
            "        _sys.stderr.write('错误：代码中未定义 label 函数\\n')\n"
            "        _sys.exit(1)\n"
            "    _result = label(_image_path, _ocr_result)\n"
            "    print(_json.dumps(_result, ensure_ascii=False))\n"
        )
        full_code = code + runner

        try:
            with open(code_path, "w", encoding="utf-8") as f:
                f.write(full_code)

            # 3. 执行（不再删除，由 cleanup() 在图片处理完成后统一清理）
            result = subprocess.run(
                [sys.executable, code_path],
                capture_output=True,
                text=True,
                timeout=60,
                env={**os.environ, "PYTHONPATH": os.getcwd()},
            )

            if result.returncode != 0:
                error_output = result.stderr[:1000] if result.stderr else "未知错误"
                return json.dumps({
                    "success": False,
                    "error": error_output,
                    "description": description,
                    "code": code,
                    "code_path": code_path,
                }, ensure_ascii=False)

            stdout = result.stdout.strip()
            self._last_result = stdout

            # 解析 label() 返回的 JSON
            try:
                labels = json.loads(stdout)
            except json.JSONDecodeError:
                labels = {"raw_output": stdout}

            return json.dumps({
                "success": True,
                "labels": labels,
                "description": description,
                "code": code,
                "code_path": code_path,
                "execution_result": stdout[:500] if stdout else "",
            }, ensure_ascii=False)

        except subprocess.TimeoutExpired:
            return json.dumps({
                "success": False,
                "error": "代码执行超时（60秒）",
                "description": description,
                "code": code,
                "code_path": code_path,
            }, ensure_ascii=False)
        except Exception as e:
            return json.dumps({
                "success": False,
                "error": str(e),
                "description": description,
                "code": code,
                "code_path": code_path,
            }, ensure_ascii=False)

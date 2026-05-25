"""图片标注多Agent系统 - CLI入口

顶层流程：
1. 用户输入默认需求 → ClarifyAgent澄清 → 保存default_requirements.json
2. 批 OCR 所有图片 → 并行标注
3. 输出每图一个JSON标注文件 + 一个Markdown过程日志
"""

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from code_label_img.config import Config
from code_label_img.llm.client import LLMClient
from code_label_img.agents.clarify_agent import ClarifyAgent
from code_label_img.agents.master_agent import MasterAgent
from code_label_img.ocr import PaddleOCREngine
from code_label_img.utils import (
    draw_ocr_visualization,
    image_to_ocr_vis_path,
    image_to_ocr_json_path,
    list_images,
    save_default_requirements,
    resize_image_to_max_size,
    split_gap_lines,
    split_colon_lines,
    # split_space_lines,  # 暂时禁用
    split_currency_lines,
    split_language_lines,
    split_bracket_lines,
)
from code_label_img.tools.master_tools import register_clarify_hooks, install_clarify_log_filter


class TqdmLoggingHandler(logging.StreamHandler):
    """通过 tqdm.write() 输出日志，避免进度条覆盖"""

    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg)
            self.flush()
        except Exception:
            self.handleError(record)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
# 替换 root logger 的默认 StreamHandler 为 TqdmLoggingHandler
_root = logging.getLogger()
fmt = logging.Formatter(
    fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
handler = TqdmLoggingHandler()
handler.setFormatter(fmt)
_root.handlers = [handler]
_root.setLevel(logging.INFO)

# 安装"澄清期间抑制其他线程日志"的过滤器（必须在 root.handlers 设置完之后）
install_clarify_log_filter()

logger = logging.getLogger(__name__)


def process_single_image(
    image_path: str,
    folder_path: str,
    llm_client: LLMClient,
    config: Config,
    ask_user_callback=None,
    ocr_result: list = None,
    enable_master_clarify: bool = True,
) -> dict:
    """处理单张图片的标注

    每张图片完全独立：新建 MasterAgent → 新建所有子Agent。
    不携带上张图片的记忆，也不携带首次需求澄清的记忆。
    唯一共享状态是 default_requirements.json（通过 read_default_requirements 工具读取）。

    Args:
        ocr_result: 预计算的 OCR 结果 list。为 None 时由 MasterAgent 内部执行 OCR。
        enable_master_clarify: 是否允许 MasterAgent 在标注过程中调用 ClarifyAgent。
    """
    image_name = os.path.basename(image_path)
    logger.info(f"开始处理图片: {image_name}")

    try:
        master = MasterAgent(
            image_path=image_path,
            folder_path=folder_path,
            llm_client=llm_client,
            config=config,
            ask_user_callback=ask_user_callback,
            enable_master_clarify=enable_master_clarify,
        )

        result = master.process_image(ocr_result)

        return {
            "image": image_name,
            "status": "success" if master._finished else "incomplete",
            "result": result,
        }
    except Exception as e:
        logger.error(f"处理图片 {image_name} 时出错: {e}")

        # 写入 MD 失败标记（ProcessLogger 可能已在 MasterAgent 内部初始化）
        try:
            md_path = str(Path(image_path).with_suffix(".md"))
            from datetime import datetime
            end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            failure_section = f"\n## 标注失败\n- 失败原因: 处理异常: {str(e)}\n- 结束时间: {end_time}\n\n"
            with open(md_path, "a", encoding="utf-8") as f:
                f.write(failure_section)
        except Exception as write_err:
            logger.warning(f"无法写入失败日志: {write_err}")

        return {
            "image": image_name,
            "status": "error",
            "error": str(e),
        }


def main():
    parser = argparse.ArgumentParser(
        description="图片标注多Agent系统 - 使用大模型coding能力标注富文本图片"
    )
    parser.add_argument(
        "--folder", "-f",
        required=True,
        help="图片文件夹路径",
    )
    parser.add_argument(
        "--extract",
        action="append",
        nargs=2,
        dest="extract_pairs",
        metavar=("FIELD", "DESC"),
        help="需要提取的字段名及提取说明（可多次指定）。DESC 可为空字符串 \"\"",
    )
    parser.add_argument(
        "--requirement", "-r",
        default=None,
        help="默认标注需求描述（旧模式，与 --extract 互斥）",
    )
    parser.add_argument(
        "--requirement-json", "-j",
        default=None,
        help="标注需求 JSON 文件路径（与 --extract / --requirement 互斥），设置后跳过需求澄清直接使用该文件",
    )
    parser.add_argument(
        "--clarify-only",
        action="store_true",
        default=False,
        help="仅运行需求澄清，将 default_requirements.json 生成到当前目录后退出",
    )
    parser.add_argument(
        "--enable-master-clarify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="标注过程中 MasterAgent 是否可调用 ClarifyAgent（默认启用）。使用 --no-enable-master-clarify 禁用",
    )
    args = parser.parse_args()

    # 必须提供 --requirement、--extract 或 --requirement-json
    if args.requirement is None and not args.extract_pairs and not args.requirement_json:
        parser.error("必须指定 --requirement、--extract 或 --requirement-json")
    if sum([bool(args.requirement), bool(args.extract_pairs), bool(args.requirement_json)]) > 1:
        parser.error("--requirement、--extract 和 --requirement-json 不能同时使用")
    if args.requirement_json and args.clarify_only:
        parser.error("--requirement-json 与 --clarify-only 不能同时使用（预设 JSON 已跳过澄清）")

    config = Config()
    folder_path = os.path.abspath(args.folder)

    # 构建标注需求
    if args.extract_pairs:
        # 空描述自动填充默认值: "图中XXX后的值及位置"
        for i, (field, desc) in enumerate(args.extract_pairs):
            if not desc or not desc.strip():
                args.extract_pairs[i][1] = f"图中{field}后的值及位置"
        default_requirement = dict(args.extract_pairs)
    elif args.requirement:
        # --requirement 路径：将自由文本包装为 dict
        default_requirement = {"requirement": args.requirement}
    else:
        # --requirement-json 路径：无需构建 default_requirement
        default_requirement = None

    # ---- 仅澄清模式：跳过标注，只生成 default_requirements.json 到当前目录 ----
    if args.clarify_only:
        if not os.path.isdir(folder_path):
            logger.error(f"文件夹不存在: {folder_path}")
            sys.exit(1)

        logger.info("=" * 60)
        logger.info("需求澄清模式：仅生成 default_requirements.json 到当前目录")
        logger.info("=" * 60)

        llm_client = LLMClient(config)
        clarify = ClarifyAgent(
            llm_client=llm_client,
            config=config,
        )
        clarified_requirement = clarify.clarify(default_requirement, folder_path)

        output_path = os.path.join(os.getcwd(), "default_requirements.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(clarified_requirement, f, ensure_ascii=False, indent=2)

        logger.info(f"需求已保存到: {output_path}")
        logger.info(f"标注字段: {list(clarified_requirement.keys())}")
        logger.info(f"字段数量: {len(clarified_requirement)}")
        logger.info(f"澄清后的需求: {json.dumps(clarified_requirement, ensure_ascii=False, indent=2)[:500]}")
        return

    if not os.path.isdir(folder_path):
        logger.error(f"文件夹不存在: {folder_path}")
        sys.exit(1)

    images = list_images(folder_path, config)
    if not images:
        logger.error(f"文件夹中没有找到待标注的图片文件: {folder_path}")
        logger.info("（注意：已有 .json 标注文件的图片会被自动跳过，_ocr / _vis 后缀的可视化产物也会被忽略）")
        sys.exit(1)

    # 统计已跳过数量
    total_in_dir = len([
        f for f in os.listdir(folder_path)
        if os.path.splitext(f)[1].lower() in config.LABEL_SUPPORTED_FORMATS
        and not Path(f).stem.endswith(("_ocr", "_vis", "_ocr_split"))
    ])
    skipped = total_in_dir - len(images)

    logger.info(f"找到 {len(images)} 张图片待标注（共 {total_in_dir} 张，已跳过 {skipped} 张已有标注的图片）")

    # ---- 步骤1: 需求澄清 ----
    llm_client = LLMClient(config)

    clarified_requirement = None

    # 如果使用了 --requirement-json 参数，直接从文件加载需求并跳过澄清（优先级最高）
    if args.requirement_json:
        try:
            with open(args.requirement_json, "r", encoding="utf-8") as f:
                clarified_requirement = json.load(f)
            logger.info("=" * 60)
            logger.info("步骤1: 需求澄清（使用预设需求文件 --requirement-json，跳过澄清）")
            logger.info("=" * 60)
            logger.info(f"从预设文件加载需求: {args.requirement_json}")
            logger.info(f"标注字段: {list(clarified_requirement.keys())}")
            logger.info(f"字段数量: {len(clarified_requirement)}")
            logger.info(f"需求内容: {json.dumps(clarified_requirement, ensure_ascii=False, indent=2)[:500]}")
            req_path = save_default_requirements(folder_path, clarified_requirement)
            logger.info(f"需求已保存到: {req_path}")
        except Exception as e:
            logger.error(f"读取预设需求文件失败 {args.requirement_json}: {e}")
            sys.exit(1)

    if clarified_requirement is None:
        req_path = os.path.join(folder_path, "default_requirements.json")
        if os.path.exists(req_path):
            # 断点续传：已有 default_requirements.json，跳过需求澄清
            try:
                with open(req_path, "r", encoding="utf-8") as f:
                    clarified_requirement = json.load(f)
                logger.info("=" * 60)
                logger.info("步骤1: 需求澄清（断点续传 - 使用已有 default_requirements.json）")
                logger.info("=" * 60)
                logger.info(f"从已有文件加载需求: {req_path}")
                logger.info(f"标注字段: {list(clarified_requirement.keys())}")
                logger.info(f"字段数量: {len(clarified_requirement)}")
                logger.info(f"澄清后的需求: {json.dumps(clarified_requirement, ensure_ascii=False, indent=2)[:500]}")
            except Exception as e:
                logger.warning(f"读取已有 {req_path} 失败: {e}，将重新进行需求澄清")
                if os.path.exists(req_path):
                    os.remove(req_path)
                clarified_requirement = None
        else:
            clarified_requirement = None

    if clarified_requirement is None:
        logger.info("=" * 60)
        logger.info("步骤1: 需求澄清（ClarifyAgent）")
        logger.info("=" * 60)

        clarify = ClarifyAgent(
            llm_client=llm_client,
            config=config,
        )
        clarified_requirement = clarify.clarify(default_requirement, folder_path)

        req_path = save_default_requirements(folder_path, clarified_requirement)
        logger.info(f"需求已保存到: {req_path}")
        logger.info(f"标注字段: {list(clarified_requirement.keys())}")
        logger.info(f"字段数量: {len(clarified_requirement)}（ClarifyAgent 仅可修改描述）")
        logger.info(f"澄清后的需求: {json.dumps(clarified_requirement, ensure_ascii=False, indent=2)[:500]}")

    # ---- 步骤2: 标注图片 ----
    logger.info("=" * 60)
    logger.info(f"步骤2: 标注 {len(images)} 张图片")
    logger.info("=" * 60)

    max_concurrent = config.MAX_CONCURRENT_IMAGES
    results = []

    # ============================================================
    # 2a. 批 OCR：先统一 OCR 所有图片
    # ============================================================
    logger.info("-" * 40)
    logger.info("[批 OCR] 串行处理所有图片的 OCR（字符级，冒号+空格拆分在标注阶段进行）...")
    ocr_results = {}
    ocr_engine = PaddleOCREngine(
        det_model_dir=config.PPOCR_DET_MODEL_DIR,
        rec_model_dir=config.PPOCR_REC_MODEL_DIR,
        cls_model_dir=config.PPOCR_CLS_MODEL_DIR,
        use_gpu=config.PPOCR_USE_GPU,
        use_cls=config.PPOCR_USE_CLS,
    )

    for image_path in tqdm(images, desc="OCR", unit="img", disable=False):
        ocr_json_path = image_to_ocr_json_path(image_path)

        # 断点续传：已有 OCR 结果则直接读取
        if os.path.exists(ocr_json_path):
            try:
                with open(ocr_json_path, "r", encoding="utf-8") as f:
                    result = json.load(f)
                # JSON 中存原始 OCR 结果，标注时再切冒号 + 空格
                ocr_results[image_path] = result
                continue
            except Exception:
                logger.warning(f"  -> OCR 缓存文件损坏，重新识别")

        try:
            # OCR 前统一缩放图片，后续坐标与图片尺寸天然一致
            resize_image_to_max_size(image_path)
            result = ocr_engine.recognize(image_path, char_bbox=True)
            # JSON 中存原始 OCR 结果，标注时再切冒号 + 空格
            ocr_results[image_path] = result
            logger.info(f"  -> {len(result)} 个文本块")

            # 保存 OCR 结果 JSON
            try:
                with open(ocr_json_path, "w", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
            except Exception:
                pass

            # OCR 可视化
            try:
                ocr_vis = image_to_ocr_vis_path(image_path)
                draw_ocr_visualization(image_path, result, ocr_vis)
            except Exception:
                pass
        except Exception as e:
            logger.error(f"  -> OCR 失败: {e}")
            ocr_results[image_path] = None

    # ============================================================
    # 2b. 并行标注
    # ============================================================
    logger.info("-" * 40)
    logger.info(f"[并行标注] {max_concurrent} 路并行处理...")

    def _label_one(image_path):
        ocr = ocr_results.get(image_path)
        if ocr is not None and any(line.get("chars") for line in ocr):
            ocr = split_gap_lines(ocr)
            ocr = split_colon_lines(ocr)
            # ocr = split_space_lines(ocr)  # 暂时禁用
            ocr = split_currency_lines(ocr)
            ocr = split_language_lines(ocr)
            ocr = split_bracket_lines(ocr)
        if ocr is None:
            image_name = os.path.basename(image_path)
            logger.warning(f"跳过 {image_name}（OCR 失败）")
            try:
                md_path = str(Path(image_path).with_suffix(".md"))
                from datetime import datetime
                end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                with open(md_path, "a", encoding="utf-8") as f:
                    f.write(f"\n## 标注失败\n- 失败原因: OCR 识别失败\n- 结束时间: {end_time}\n\n")
            except Exception:
                pass
            return {"image": image_name, "status": "error", "error": "OCR 识别失败"}
        return process_single_image(image_path, folder_path, llm_client, config, ocr_result=ocr, enable_master_clarify=args.enable_master_clarify)

    pbar = tqdm(total=len(images), desc="标注", unit="img", disable=False)
    register_clarify_hooks(
        on_enter=lambda: pbar.clear(),
        on_exit=lambda: pbar.refresh(),
    )

    with ThreadPoolExecutor(max_workers=max_concurrent) as executor:
        futures = {executor.submit(_label_one, ip): ip for ip in images}
        for future in as_completed(futures):
            image_path = futures[future]
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                results.append({
                    "image": os.path.basename(image_path),
                    "status": "error",
                    "error": str(e),
                })
            pbar.update(1)

    pbar.close()

    # ---- 汇总 ----
    logger.info("=" * 60)
    logger.info("标注完成汇总")
    logger.info("=" * 60)

    success_count = sum(1 for r in results if r["status"] == "success")
    incomplete_count = sum(1 for r in results if r["status"] == "incomplete")
    error_count = sum(1 for r in results if r["status"] == "error")

    logger.info(f"总计: {len(results)} 张图片")
    logger.info(f"  成功: {success_count}")
    logger.info(f"  未完成: {incomplete_count}")
    logger.info(f"  错误: {error_count}")


if __name__ == "__main__":
    main()

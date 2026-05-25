import os


class Config:
    """从环境变量读取所有配置"""

    # ---- LLM 配置 ----
    LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
    LLM_API_KEY = os.getenv("LLM_API_KEY", "your-api-key")
    LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "qwen3.5")
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    LLM_ENABLE_THINKING = os.getenv("LLM_ENABLE_THINKING", "true").lower() in ("true", "1", "yes")

    # ---- 各 Agent 独立 think 开关（未设置时回退到 LLM_ENABLE_THINKING） ----
    MASTER_ENABLE_THINKING = os.getenv(
        "MASTER_ENABLE_THINKING",
        str(LLM_ENABLE_THINKING),
    ).lower() in ("true", "1", "yes")
    CODER_ENABLE_THINKING = os.getenv(
        "CODER_ENABLE_THINKING",
        str(LLM_ENABLE_THINKING),
    ).lower() in ("true", "1", "yes")
    VALIDATE_ENABLE_THINKING = os.getenv(
        "VALIDATE_ENABLE_THINKING",
        str(LLM_ENABLE_THINKING),
    ).lower() in ("true", "1", "yes")
    CLARIFY_ENABLE_THINKING = os.getenv(
        "CLARIFY_ENABLE_THINKING",
        str(LLM_ENABLE_THINKING),
    ).lower() in ("true", "1", "yes")

    # ---- Agent 配置 ----
    MASTER_MAX_STEPS = int(os.getenv("MASTER_MAX_STEPS", "50"))
    CLARIFY_MAX_STEPS = int(os.getenv("CLARIFY_MAX_STEPS", "20"))
    CLARIFY_SAMPLE_IMAGES = int(os.getenv("CLARIFY_SAMPLE_IMAGES", "6"))  # 澄清时嵌入的样本图片数量

    # ---- OCR 配置 (PaddleOCR) ----
    PPOCR_DET_MODEL_DIR = os.getenv(
        "PPOCR_DET_MODEL_DIR",
        os.path.join(os.path.dirname(__file__), "..", "pp_weights", "PP-OCRv5_server_det"),
    )
    PPOCR_REC_MODEL_DIR = os.getenv(
        "PPOCR_REC_MODEL_DIR",
        os.path.join(os.path.dirname(__file__), "..", "pp_weights", "PP-OCRv5_server_rec"),
    )
    PPOCR_CLS_MODEL_DIR = os.getenv(
        "PPOCR_CLS_MODEL_DIR",
        os.path.join(os.path.dirname(__file__), "..", "pp_weights", "PP-LCNet_x0_25_textline_ori"),
    )
    PPOCR_USE_GPU = os.getenv("PPOCR_USE_GPU", "false").lower() in ("true", "1", "yes")
    PPOCR_USE_CLS = os.getenv("PPOCR_USE_CLS", "false").lower() in ("true", "1", "yes")

    # ---- 标注配置 ----
    LABEL_SUPPORTED_FORMATS = os.getenv(
        "LABEL_SUPPORTED_FORMATS", ".jpg,.jpeg,.png,.bmp,.webp"
    ).split(",")
    LABEL_OUTPUT_FORMAT = os.getenv("LABEL_OUTPUT_FORMAT", "json")
    LABEL_CN_FONT_PATH = os.getenv("LABEL_CN_FONT_PATH", "")  # 可视化使用的中文字体 ttf 路径，为空则自动探测

    # ---- 并发配置 ----
    MAX_CONCURRENT_IMAGES = int(os.getenv("MAX_CONCURRENT_IMAGES", "1"))

    # ---- 图片配置 ----
    LLM_IMAGE_MAX_SIZE = int(os.getenv("LLM_IMAGE_MAX_SIZE", "960"))  # 发送给 LLM 的图片最长边像素

    # ---- 日志配置 ----
    OCR_LOG_MAX_CHARS = int(os.getenv("OCR_LOG_MAX_CHARS", "20"))

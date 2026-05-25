#!/bin/bash

# ============================================
# 图片标注多Agent系统 - 北京农商银行_type_001 调用脚本
# 由 tools/generate_run_config.py 自动生成
# ============================================

# ---- 通用 LLM 配置，需使用32k及以上序列长度的模型 ----
export LLM_BASE_URL="http://0.0.0.0:9876/v1"
export LLM_API_KEY="EMPTY"
export LLM_MODEL_NAME="qwen3.5-397b"
export LLM_TEMPERATURE="0.7"
export LLM_ENABLE_THINKING="false"  # 是否启用思考模式 (true/false)

# ---- 通用 Agent 配置 ----
export MASTER_MAX_STEPS="12"
export CLARIFY_MAX_STEPS="10"

# ---- 各 Agent 独立 Thinking 开关（未设置时回退到 LLM_ENABLE_THINKING）----
# export MASTER_ENABLE_THINKING="true"   # MasterAgent 思考模式
export CODER_ENABLE_THINKING="true"   # CoderAgent 思考模式
export VALIDATE_ENABLE_THINKING="true" # ValidateAgent 思考模式
# export CLARIFY_ENABLE_THINKING="false" # ClarifyAgent 思考模式

# ---- 通用 标注/并发/图片 配置 ----
export MAX_CONCURRENT_IMAGES="8"      # 并行标注路数
export LLM_IMAGE_MAX_SIZE="1024"  # 发送给 LLM 的图片最长边，0 表示不缩放

# ---- PPOCR 配置 ----
export PPOCR_DET_MODEL_DIR="./pp_weights/PP-OCRv5_server_det"
export PPOCR_REC_MODEL_DIR="./pp_weights/PP-OCRv5_server_rec"
export PPOCR_CLS_MODEL_DIR="./pp_weights/PP-LCNet_x0_25_textline_ori"
export PPOCR_USE_GPU="true"

# ---- 日志配置 ----
export OCR_LOG_MAX_CHARS="20"

code-label-img \
  --folder ./demo_img/增值税普通发票 \
  --requirement-json ./default_requirements.json \
  --no-enable-master-clarify

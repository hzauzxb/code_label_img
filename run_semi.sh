#!/bin/bash

# ============================================
# 图片标注多Agent系统 - 半自动标注模式
#
# 特点：标注过程中可能会进行需求澄清，适用于精度要求非常高的情况
#   - 步骤1: ClarifyAgent 交互式澄清需求 → 生成 default_requirements.json
#   - 步骤2: 并行标注图片，MasterAgent 在必要时可再次调用 ClarifyAgent 澄清
#
# 用法: bash run_semi.sh
# ============================================

# ---- 通用 LLM 配置，需使用32k及以上序列长度的模型 ----
export LLM_BASE_URL="http://0.0.0.0:9876/v1"
export LLM_API_KEY="EMPTY"
export LLM_MODEL_NAME="qwen3.5-397b"
export LLM_TEMPERATURE="0.7"
export LLM_ENABLE_THINKING="false"  # 是否启用思考模式 (true/false)

# ---- 各 Agent 独立 Thinking 开关（未设置时回退到 LLM_ENABLE_THINKING）----
# export MASTER_ENABLE_THINKING="true"   # MasterAgent 思考模式
export CODER_ENABLE_THINKING="true"   # CoderAgent 思考模式
export VALIDATE_ENABLE_THINKING="true" # ValidateAgent 思考模式
# export CLARIFY_ENABLE_THINKING="false" # ClarifyAgent 思考模式

# ---- 通用 Agent 配置 ----
export MASTER_MAX_STEPS="25"
export CLARIFY_MAX_STEPS="15"

# ---- 通用 标注/并发/图片 配置 ----
export MAX_CONCURRENT_IMAGES="8"      # 并行标注路数
export LLM_IMAGE_MAX_SIZE="1024"  # 发送给 LLM 的图片最长边，0 表示不缩放
export CLARIFY_SAMPLE_IMAGES="4"   # 澄清时嵌入的样本图片数量

# ---- PPOCR 配置 ----
export PPOCR_DET_MODEL_DIR="./pp_weights/PP-OCRv5_server_det"
export PPOCR_REC_MODEL_DIR="./pp_weights/PP-OCRv5_server_rec"
export PPOCR_CLS_MODEL_DIR="./pp_weights/PP-LCNet_x0_25_textline_ori"
export PPOCR_USE_GPU="true"

# ---- 日志配置 ----
export OCR_LOG_MAX_CHARS="20"

# 半自动模式：ClarifyAgent 先交互式澄清需求，
# 标注过程中 MasterAgent 也可按需发起澄清
code-label-img \
  --folder ./demo_img/航空行程单 \
  --extract 姓名 "飞机乘客的名字，一般位于行程单的上部" \
  --extract 身份证号 "票据上的乘客的身份证编号" \
  --extract 出发站 "飞机的出发地，一般位于行程单的左侧大单元格的第一行" \
  --extract 到达站 "飞机的到达地，一般位于行程单的左侧大单元格的第二行" \
  --extract 出发日期 "飞机起飞的日期" \
  --extract 出发时间 "飞机在出发日期当天起飞的时间" \
  --extract 合计金额 "是在行程单上的包含了票价，民航发展基金，燃油附加费，其他税费的总金额，一般位于行程单的右部"
  --enable-master-clarify


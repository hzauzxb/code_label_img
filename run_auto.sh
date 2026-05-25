#!/bin/bash

# ============================================
# 图片标注多Agent系统 - 自动化标注模式
#
# 特点：标注开始前 ClarifyAgent 会进行一次需求澄清（交互式优化字段描述），
#       标注过程中全自动运行，不再进行额外交互
#   - 步骤1: ClarifyAgent 交互式澄清需求 → 生成 default_requirements.json
#   - 步骤2: 并行标注图片，全自动完成（MasterAgent 不含 clarify 工具）
#
# 用法: bash run_auto.sh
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

# 自动化模式：标注开始前 ClarifyAgent 进行一次交互式需求澄清，
# 生成 default_requirements.json 后全自动标注，不再进行额外交互
code-label-img \
  --folder ./demo_img/机动车销售发票 \
  --extract 机打号码 "一串8位数字，一般位于发票的上方" \
  --extract 发票代码 "一串12位数字，用于描述发票的类型，经常位于发票的右上角" \
  --extract 发票号码 "一串8位数字，是每张发票的唯一识别码，经常位于发票的右上角" \
  --extract 购买方姓名 "买方的姓名或称谓" \
  --extract 购买方纳税人识别码 "一串18位数字，一般跟在购买方姓名之后" \
  --extract 厂牌型号 "一串字符，用以描述车辆的厂牌和型号，一般跟在车辆类型之后" \
  --extract 价税合计小写 "是包含税额的车辆总金额，用数字书写" \
  --extract 销售单位名称 "销售者的官方名称或称谓" \
  --extract 销售方纳税人识别码 "一串18位数字，一般在销售单位名称下方" \
  --extract 电话 "一串座机数字号码，一般跟在销售单位名称之后" \
  --extract 账号 "一串19位数字，是销售单位的银行账号" \
  --extract 增值税税额 "一个数字，描述所售车辆的税额" \
  --extract 开票人 "开票人的姓名，一般位于发票底部" \
  --no-enable-master-clarify

#!/bin/bash

# ============================================
# 图片标注多Agent系统 - 仅需求澄清（生成 default_requirements.json）
# 用法: bash run_clarify.sh
# 产物: ./default_requirements.json
# ============================================

# ---- 通用 LLM 配置，需使用32k及以上序列长度的模型 ----
export LLM_BASE_URL="http://0.0.0.0:9876/v1"
export LLM_API_KEY="EMPTY"
export LLM_MODEL_NAME="qwen3.5-397b"
export LLM_TEMPERATURE="0.7"
export LLM_ENABLE_THINKING="false"  # 是否启用思考模式 (true/false)

# ---- Clarify Agent 配置 ----
export CLARIFY_MAX_STEPS="15"       # 澄清Agent最大交互轮次
export CLARIFY_SAMPLE_IMAGES="20"   # 澄清时嵌入的样本图片数量（从文件夹随机采样）

# ---- 图片配置 ----
export LLM_IMAGE_MAX_SIZE="1024"     # 发送给 LLM 的图片最长边，0 表示不缩放

# ---- 仅澄清模式 ----
# --clarify-only: 只运行需求澄清交互，生成 default_requirements.json 到当前目录后退出
# --folder:      用于取样的图片文件夹（ClarifyAgent 最多嵌入 CLARIFY_SAMPLE_IMAGES 张为参考）
# --extract:     需要提取的字段名及初始描述（可多次指定）
code-label-img \
--folder ./demo_img/增值税普通发票 \
--extract 开票时间 "开具发票的日期，一般位于发票的左上角" \
--extract 发票代码 "一串12位数字，用于描述发票的类型，经常位于发票的右上角" \
--extract 发票号码 "一串8位数字，是每张发票的唯一识别码，经常位于发票的右上角" \
--extract 购买方纳税人识别码 "一串18位数字" \
--extract 顾客名称 "购买方的姓名或称谓" \
--extract 第一条项目说明中的货物名 "一串中文字符，位于商品列表的第一行" \
--extract 第一条项目说明中的单价 "一个数字，位于商品列表的第一行" \
--extract 合计金额小写 "所有商品的总金额，用数字书写" \
--extract 开票人 "即开票人的姓名，一般位于发票左下角" \
--extract 收款人 "即收款人的姓名，一般位于发票左下角" \
--clarify-only
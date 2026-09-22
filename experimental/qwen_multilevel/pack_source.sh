#!/bin/bash
set -e

PROJECT_NAME=$(basename "$PWD")
OUT="../${PROJECT_NAME}_source_$(date +%Y%m%d).tar.gz"

echo "Packing: $PROJECT_NAME"
echo "Output : $OUT"

{
    # 只获取项目根目录普通文件，不进入任何子目录
    find . -maxdepth 1 -type f \
        ! -name "*.log" \
        ! -name "*.out" \
        ! -name "*.err" \
        ! -name "*.pyc" \
        ! -name "*.pyo" \
        ! -name "*backup*" \
        ! -name "*.pre_*" \
        ! -name "* copy.*" \
        ! -name "*.bak" \
        ! -name "*.old" \
        ! -name "*.orig" \
        -print0

    # 唯一允许递归打包的两个目录
    [ -d "./fla" ] && printf '%s\0' "./fla"
    [ -d "./ds_configs" ] && printf '%s\0' "./ds_configs"

} | tar \
    --null \
    --files-from=- \
    --exclude="*.log" \
    --exclude="*.out" \
    --exclude="*.err" \
    --exclude="__pycache__" \
    --exclude="*/__pycache__/*" \
    --exclude="*.pyc" \
    --exclude="*.pyo" \
    --exclude="*backup*" \
    --exclude="*.pre_*" \
    --exclude="* copy.*" \
    -czf "$OUT"

echo
echo "===================================="
echo "Package finished"
echo "===================================="
du -h "$OUT"
echo "$OUT"
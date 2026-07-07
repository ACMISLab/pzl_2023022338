#!/bin/bash

# 定义编译命令和对应的可执行文件名称
declare -A scalar_compilers=(
    ["gcc"]="gcc -march=rv64gc"
    ["gcco2"]="gcc -O2 -ftree-vectorize -march=rv64gcv"
    ["gcco3"]="gcc -O3 -march=rv64gcv"
    ["clango2"]="clang -O2 -fvectorize -march=rv64gcv"
    ["clango3"]="clang -O3 -fvectorize -march=rv64gcv"
)

declare -A rvv_compilers=(
    ["gcc-rvv"]="gcc -march=rv64gcv"
    ["clang-rvv"]="clang -march=rv64gcv"
    ["gcco3-rvv"]="gcc -O3 -march=rv64gcv"
    ["clango3-rvv"]="clang -O3 -fvectorize -march=rv64gcv"
)

# 输入路径变量（请设置为实际路径）
input_dir="/opt/infer/operation_improve/operations"

# 检查input_dir是否存在
if [ ! -d "$input_dir" ]; then
    echo "错误: 目录 $input_dir 不存在"
    exit 1
fi

# echo "========================================"
# echo "开始编译阶段"
# echo "========================================"

# # 循环处理input_dir中的各个子文件夹
# for subdir in "$input_dir"/*; do
#     # 检查是否是目录
#     if [ ! -d "$subdir" ]; then
#         continue
#     fi

#     subdir_name=$(basename "$subdir")

#     # 跳过隐藏目录和非算子目录
#     if [[ "$subdir_name" == .* ]] || [[ "$subdir_name" == "node_modules" ]]; then
#         continue
#     fi

#     echo "处理子目录: $subdir_name"

#     # 循环处理子目录中的所有.c文件
#     for file in "$subdir"/*.c; do
#         # 检查文件是否存在
#         if [ ! -f "$file" ]; then
#             continue
#         fi

#         # 获取文件名（不含路径和扩展名）
#         filename=$(basename "$file" .c)
#         filepath=$(dirname "$file")

#         echo "  编译文件: $filename.c"

#         # 判断文件名是否包含"rvv"
#         if [[ "$filename" == *rvv* ]]; then
#             # 使用rvv_compilers编译
#             declare -n compile_dict=rvv_compilers
#             echo "    使用 RVV 编译命令"
#         else
#             # 使用scalar_compilers编译
#             declare -n compile_dict=scalar_compilers
#             echo "    使用 Scalar 编译命令"
#         fi

#         # 检查是否需要特殊的-march参数
#         march_flag="-march=rv64gcv"
#         if [[ "$filename" == *"float32Tofloat16"* ]] || [[ "$filename" == *"float16Tofloat32"* ]]; then
#             echo "    检测到特殊文件: 将使用 -march=rv64gcv_zvfhmin"
#             march_flag="-march=rv64gcv_zvfhmin"
#         fi

#         # 使用选定的编译命令进行编译
#         for name in "${!compile_dict[@]}"; do
#             cmd="${compile_dict[$name]}"

#             # 替换march参数（如果需要）
#             if [[ "$march_flag" != "-march=rv64gcv" ]]; then
#                 cmd="${cmd//-march=rv64gcv/$march_flag}"
#             fi

#             output_file="$filepath/${filename}_${name}"

#             echo "    [$name] $cmd"

#             # 执行编译命令
#             if eval "$cmd \"$file\" -o \"$output_file\" -lm" 2>/dev/null; then
#                 echo "    [$name] ✓ 编译成功: ${filename}_${name}"
#             else
#                 echo "    [$name] ✗ 编译失败"
#                 eval "$cmd \"$file\" -o \"$output_file\" -lm" 2>&1 | head -20
#             fi
#         done
#         echo ""
#     done
# done

echo ""
echo "========================================"
echo "开始测试阶段"
echo "========================================"

# 循环运行可执行文件并收集结果
for subdir in "$input_dir"/*; do
    # 检查是否是目录
    if [ ! -d "$subdir" ]; then
        continue
    fi

    # 获取算子名称（子目录名）
    operator_name=$(basename "$subdir")

    # 跳过隐藏目录和非算子目录
    if [[ "$operator_name" == .* ]] || [[ "$operator_name" == "node_modules" ]]; then
        continue
    fi

    output_txt="$subdir/${operator_name}_results.txt"

    echo "运行算子: $operator_name"
    echo "输出文件: ${operator_name}_results.txt"

    # 清空或创建输出文件
    > "$output_txt"

    # 添加文件头
    echo "========================================" >> "$output_txt"
    echo "算子: $operator_name" >> "$output_txt"
    echo "测试时间: $(date '+%Y-%m-%d %H:%M:%S')" >> "$output_txt"
    echo "========================================" >> "$output_txt"
    echo "" >> "$output_txt"

    # 查找该目录下所有可执行文件
    exec_count=0
    for exec_file in "$subdir"/*_gcc "$subdir"/*_gcco* "$subdir"/*_clang*; do
        # 检查文件是否存在且可执行
        if [ ! -f "$exec_file" ] || [ ! -x "$exec_file" ]; then
            # 尝试添加执行权限
            if [ -f "$exec_file" ]; then
                chmod +x "$exec_file" 2>/dev/null
            else
                continue
            fi
        fi

        exec_name=$(basename "$exec_file")

        # 提取编译器名称（去掉文件名前缀）
        compiler_name="${exec_name##*_}"

        echo "  运行: $exec_name"

        # 写入可执行文件信息到输出文件
        echo "----------------------------------------" >> "$output_txt"
        echo "可执行文件: $exec_name" >> "$output_txt"
        echo "编译器: $compiler_name" >> "$output_txt"
        echo "----------------------------------------" >> "$output_txt"

        # 运行可执行文件并捕获输出
        output=$("$exec_file" 2>&1)

        if [ $? -eq 0 ]; then
            echo "  ✓ 运行成功"
            echo "$output" >> "$output_txt"
        else
            echo "  ✗ 运行失败"
            echo "$output" >> "$output_txt"
            echo "运行失败" >> "$output_txt"
        fi

        echo "" >> "$output_txt"
        echo "" >> "$output_txt"

        ((exec_count++))
    done

    echo "  共运行 $exec_count 个可执行文件"
    echo "  结果已保存到: $output_txt"
    echo ""
done

echo "========================================"
echo "所有任务完成"
echo "========================================"

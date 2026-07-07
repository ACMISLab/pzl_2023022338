#!/bin/bash

# ========== 全局变量 ==========
datasets_path="/opt/infer/kv-cache/datasets"
results_path="/opt/infer/kv-cache/results/llama3.2-pyramidkv"
engine_path="/opt/llm/"          # 离线引擎根目录（按 lmul 组织），示例：/opt/llm/<lmul>/build/bin/runq
models_root="/opt/models"        # 模型前缀目录，最终模型路径为 $models_root/$model
kv_cache_file="/opt/llm/llama3.2.c-pyramidkv/kv_cache_manager.c"  # 需要修改的C文件路径

# 模型数组（可按需调整）
models=(
    "Llama-3.2-1B-q8_0.bin"
    "Llama-3.2-3B-q8_0.bin"
)

# lmul数组（不同构建/配置）
lmul_array=(
    #"llama2.c-diff"
    #"llama2.c-scalar"
    #"llama2.c-gccO2"
    #"llama2.c-gccO3"
    #"llama2.c-clangO2"
    #"llama2.c-clangO3"
    "llama3.2.c-pyramidkv"
   
)

# 数据集文件数组（位于 $datasets_path 下，数组类型 JSON）
dataset_file=(
    #"openbookqa-50.json"
    "squad-50.json"
    "metamathqa-50.json"
    "dailymail-50.json"
    "alpaca-50.json"
)

# Cache capacity 数组
cache_capacity_all=(128 256 512 1024)
cache_capacity_openbook=(128 256)

# ========== 函数定义 ==========

# 修改kv_cache_manager.c文件中的max_capacity_prompt变量并重新编译
modify_cache_capacity() {
    local capacity=$1
    local file_path="$kv_cache_file"
    
    if [ ! -f "$file_path" ]; then
        echo "Error: File $file_path not found"
        exit 1
    fi
    
    # 备份原文件
    cp "$file_path" "${file_path}.bak.$(date +%s)"
    
    # 使用sed修改变量值
    sed -i "s/manager->config\.max_capacity_prompt = [0-9]\+;/manager->config.max_capacity_prompt = $capacity;/g" "$file_path"
    
    echo "Modified cache capacity to $capacity in $file_path"
    
    # 保存当前目录
    local current_dir=$(pwd)
    
    # 切换到项目目录进行编译
    local project_dir=$(dirname "$file_path")
    echo "Compiling project in $project_dir..."
    
    cd "$project_dir" || {
        echo "Error: Cannot change to project directory $project_dir"
        exit 1
    }
    
    # 重新编译项目
    clang -O3 -fvectorize -march=rv64gcv -o runq runq.c kv_cache_manager.c -lm -fopenmp -lpcre
    
    if [ $? -eq 0 ]; then
        echo "Project compiled successfully with capacity $capacity"
    else
        echo "Error: Failed to compile project with capacity $capacity"
        exit 1
    fi
    
    # 切换回原来的目录
    cd "$current_dir" || {
        echo "Warning: Cannot return to original directory $current_dir"
    }
    
    echo "Compilation completed for capacity $capacity"
}

mkdir -p "$results_path"

# ========== 主流程 ==========
for lmul in "${lmul_array[@]}"; do
    echo "=================================================="
    echo "Processing lmul configuration: $lmul"
    echo "=================================================="

    # 构建离线引擎可执行路径（示例约定：<engine_path>/<lmul>/build/bin/runq）
    full_engine_path="${engine_path}${lmul}/"

    # 遍历模型数组
    for model in "${models[@]}"; do
        echo "--------------------------------------------------"
        echo "Processing model: $model"
        echo "--------------------------------------------------"

        if [ ! -d "$full_engine_path" ]; then
            echo "Error: engine path not found: $full_engine_path"
            exit 1
        fi
        cd "$full_engine_path" || exit 1

        echo "Results will be saved to: $results_path/$lmul/$model/"

        # 遍历数据集文件
        for dataset in "${dataset_file[@]}"; do
            echo "Processing dataset: $dataset"

            dataset_path="$datasets_path/$dataset"
            if [ ! -f "$dataset_path" ]; then
                echo "Warning: Dataset file $dataset_path not found, skipping..."
                continue
            fi

            dataset_name=$(basename "$dataset" .json)
            
            # 根据数据集确定cache capacity配置
            if [ "$dataset" = "openbookqa-10.json" ]; then
                capacity_array=("${cache_capacity_openbook[@]}")
                echo "Using limited cache capacity values for $dataset: ${capacity_array[*]}"
            else
                capacity_array=("${cache_capacity_all[@]}")
                echo "Using all cache capacity values for $dataset: ${capacity_array[*]}"
            fi
            
            # 遍历cache capacity配置
            for capacity in "${capacity_array[@]}"; do
                echo "---------- Cache Capacity: $capacity ----------"
                
                # 修改C文件中的cache capacity变量
                modify_cache_capacity "$capacity"
                
                # 检查编译后的runq是否存在
                if [ ! -x "$full_engine_path/runq" ]; then
                    echo "Error: runq not found or not executable in $full_engine_path after compilation"
                    exit 1
                fi
                
                result_dir="$results_path/$lmul/$model/$dataset_name/capacity_$capacity"
                mkdir -p "$result_dir"

                echo "Starting perf monitoring for dataset: $dataset_name with capacity: $capacity..."
                
                # 准备临时脚本，包含该数据集的所有推理请求
                temp_script="$result_dir/run_dataset.sh"
                echo "#!/bin/bash" > "$temp_script"
                echo "cd '$full_engine_path'" >> "$temp_script"
                
                index=0
                # 逐条请求（数组 JSON：.[]）
                while IFS= read -r line; do
                    # line 已是精简 JSON 对象字符串
                    prompt=$(echo "$line" | jq -r '.prompt')
               

                    if [ -z "$prompt" ] || [ "$prompt" = "null" ]; then
                        # 跳过无效条目
                        continue
                    fi

                    echo "Adding request $index to batch: prompt length=$(echo -n "$prompt" | wc -c)"
                
                    # 将prompt写入临时文件
                    prompt_file="$result_dir/prompt_$index.txt"
                    echo "$prompt" > "$prompt_file"
                
                    # 将推理命令添加到临时脚本
                    echo "echo 'Running request $index...'" >> "$temp_script"
                    echo "./runq '$models_root/$model' -i \"\$(cat '$prompt_file')\" > '$result_dir/infer_$index.txt' 2>&1" >> "$temp_script"
                    echo "echo 'Request $index completed'" >> "$temp_script"
                    echo "rm -f '$prompt_file'" >> "$temp_script"
                
                    # 释放缓存
                    echo "sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'" >> "$temp_script"
                    echo "sleep 1" >> "$temp_script"

                    ((index++))

                done < <(jq -c '.[]' "$dataset_path")
                
                chmod +x "$temp_script"

                # 启动内存监控（后台运行）
                mem_file="$result_dir/mem.txt"
                > "$mem_file"  # 清空文件
                (
                    while true; do
                        pid=$(pgrep -x runq | head -1)
                        if [ -n "$pid" ]; then
                            ps -p $pid -o %mem --no-headers >> "$mem_file" 2>/dev/null
                        fi
                        sleep 1
                    done
                ) &
                mem_monitor_pid=$!

                # 使用 perf 监控整个数据集的处理过程
                echo "Running perf monitoring for dataset: $dataset_name with capacity: $capacity ($index requests)..."
                OMP_NUM_THREADS=8 perf stat \
                    -e cache-misses,cache-references,L1-dcache-loads,L1-dcache-load-misses,L1-icache-loads,L1-icache-load-misses,instructions,cycles,task-clock \
                    -o "$result_dir/perf_dataset.txt" \
                    -- "$temp_script"
                cmd_rc=$?

                # 停止内存监控
                kill $mem_monitor_pid 2>/dev/null
                wait $mem_monitor_pid 2>/dev/null

                # 删除临时脚本
                rm -f "$temp_script"
            
                # 成功/失败提示
                if [ $cmd_rc -eq 0 ]; then
                    echo "Dataset $dataset_name with capacity $capacity completed successfully ($index requests)"
                else
                    echo "Warning: Dataset $dataset_name with capacity $capacity failed with exit code $cmd_rc"
                fi

                echo "Completed dataset: $dataset with capacity: $capacity (processed $index requests)"

                # 配置间额外释放缓存（可选）
                echo "Clearing cache..."
                sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'
                sleep 2

            done  # 结束cache capacity循环

        done  # 结束数据集循环

        echo "Completed all datasets for model: $model"

    done  # 结束 models 循环

    echo "Completed all models for lmul: $lmul"

done  # 结束 lmul 循环

echo "=================================================="
echo "All offline inference benchmarks completed successfully!"
echo "=================================================="
echo "Results saved in: $results_path/"

echo ""
echo "Result directory structure:"
find "$results_path" -type f -name "*.txt" | head -20
if [ $(find "$results_path" -type f -name "*.txt" | wc -l) -gt 20 ]; then
    echo "... and more files"
fi

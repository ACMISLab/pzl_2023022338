#!/bin/bash
folder="build-fastllm"

# 彻底清理
if [ -d "$folder" ]; then
    rm -rf "$folder"
fi

mkdir "$folder"
cd "$folder"

# 强制使用GCC标准库，显式移除所有libc++痕迹
cmake \
    -DCMAKE_CXX_COMPILER=/usr/bin/clang++-18 \
    -DCMAKE_C_COMPILER=/usr/bin/clang-18 \
    -DCMAKE_CXX_STANDARD=17 \
    -DCMAKE_CXX_FLAGS="-stdlib=libstdc++ -lstdc++fs" \
    -DCMAKE_EXE_LINKER_FLAGS="-stdlib=libstdc++ -lstdc++fs" \
    ..

# 详细编译以查看实际链接命令
make VERBOSE=1 -j$(nproc)

if [ $? != 0 ]; then
    echo "编译失败!"
    exit -1
fi

echo "编译成功!"
cd tools
pip install .[all]

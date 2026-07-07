#!/bin/bash
folder="build-fastllm"

# 创建工作文件夹
if [ ! -d "$folder" ]; then
    mkdir "$folder"
fi

cd $folder
# Ensure we pick up updated IME build options.
rm -rf CMakeCache.txt CMakeFiles

# Determine target by querying the configured compiler (works for cross builds).
cxx=""
for arg in "$@"; do
  case "$arg" in
    -DCMAKE_CXX_COMPILER=*)
      cxx="${arg#*=}"
      ;;
  esac
done
if [ -z "$cxx" ]; then
  cxx="${CXX:-c++}"
fi

target=""
if command -v "$cxx" >/dev/null 2>&1; then
  target="$("$cxx" -dumpmachine 2>/dev/null)"
fi

case "$target" in
  riscv*)
    cmake .. -DENABLE_VMADOT=ON "$@"
    ;;
  *)
    cmake .. "$@"
    ;;
esac
make -j$(nproc)

#编译失败停止执行
if [ $? != 0 ]; then
    exit -1
fi

# CMake's POST_BUILD copy for Python tools only runs when the target rebuilds.
# Keep the build tree tools in sync even when only Python files changed.
mkdir -p tools/ftllm
cp -a ../tools/fastllm_pytools/. tools/ftllm/ 2>/dev/null || true
cp -a ../tools/scripts/. tools/ 2>/dev/null || true

#cd tools
#pip install .[all]
#python3 setup.py sdist build
#python3 setup.py bdist_wheel
#python3 setup.py install --all

llama_add_compile_flags()

#
# libraries
#

# llama

add_library(llama
            ../include/llama.h
            llama.cpp
            llama-adapter.cpp
            llama-arch.cpp
            llama-batch.cpp
            llama-chat.cpp
            llama-context.cpp
            llama-grammar.cpp
            llama-graph.cpp
            llama-hparams.cpp
            llama-impl.cpp
            llama-io.cpp
            llama-kv-cache.cpp
            llama-memory.cpp
            llama-mmap.cpp
            llama-model-loader.cpp
            llama-model.cpp
            llama-quant.cpp
            llama-sampling.cpp
            llama-vocab.cpp
            unicode-data.cpp
            unicode.cpp
            unicode.h
            )

target_include_directories(llama PUBLIC . ../include ../common)
target_compile_features   (llama PUBLIC cxx_std_17) # don't bump

target_link_libraries(llama PUBLIC ggml)

# Keep llama-kv-cache.cpp on the same RISC-V vector ISA path as ggml-cpu.
# ggml-cpu already gets RVV compile flags in ggml/src/ggml-cpu/CMakeLists.txt,
# but the llama target does not inherit those private options. Without matching
# -march/-mabi here, __riscv_vector is not defined while compiling llama, so the
# custom KV policy falls back to kv_dyn_rvv=0 even on RVV-capable machines.
if (${CMAKE_SYSTEM_PROCESSOR} MATCHES "riscv64")
    if (GGML_RVV)
        if (GGML_RV_ZFH)
            target_compile_options(llama PRIVATE -march=rv64gcv_zfhmin -mabi=lp64d)
        else()
            target_compile_options(llama PRIVATE -march=rv64gcv -mabi=lp64d)
        endif()
    endif()
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()

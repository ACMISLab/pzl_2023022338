//
// Created by huangyuyang on 11/4/24.
//

#ifndef ALIVETHREAD_H
#define ALIVETHREAD_H

#include <thread>
#include <vector>
#include <cstdlib>
#include <algorithm>
#include <chrono>
#if defined(_WIN32) || defined(_WIN64)
#include <Windows.h>
#else
#include <unistd.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#endif
#include <cstring>

#ifndef ENABLE_VMADOT
#define ENABLE_VMADOT 0
#endif

namespace fastllm {
    static inline bool ShouldPinImeThreads() {
        const char *v = std::getenv("FASTLLM_IME_PIN");
        if (v == nullptr) {
            return true;
        }
        return !(v[0] == '0' || v[0] == 'n' || v[0] == 'N');
    }

#if defined(__linux__)
    static inline void PinThreadToCpu(std::thread *t, int cpu) {
        if (t == nullptr) {
            return;
        }
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(cpu, &cpuset);
        (void)pthread_setaffinity_np(t->native_handle(), sizeof(cpu_set_t), &cpuset);
    }
#endif

    static void barrier() {
#ifdef __aarch64__
        asm volatile("dmb ish");
#elif defined(_WIN32) || defined(_WIN64)
        MemoryBarrier();
#else
        __asm__ __volatile__("": : :"memory");
#endif
    }
    struct MultiThreadBaseOp {
        virtual void Run() = 0;
    };

    struct AliveThreadTask {
        int signal;
        MultiThreadBaseOp *op;

        AliveThreadTask () {
            signal = 0;
            op = nullptr;
        }
    };

    struct AliveThreadLoop {
        int id;
        AliveThreadTask realTask;
        volatile AliveThreadTask *task;

        AliveThreadLoop(int id)  {
            this->id = id;
            this->task = &this->realTask;
        }

        void operator()() {
            // NOTE:
            // The original implementation polled `std::chrono::system_clock::now()` in a tight loop to decide
            // whether to sleep. On RISC-V Linux this can be very expensive (clock_gettime / vDSO hot),
            // and in a long-running Python server it may consume a large fraction of CPU even when idle.
            //
            // Use a simple backoff without querying the clock to keep idle overhead low while preserving
            // good latency when work arrives frequently.
            int idle = 0;
            while (true) {
                barrier();
                if (task->signal == 1) {
                    task->op->Run();
                    task->signal = 0;
                    barrier();
                    idle = 0;
                    continue;
                }

                // Light-weight idle backoff: short spins first, then sleep a bit.
                idle++;
                if (idle < 64) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386) || defined(_M_IX86)
                    __asm__ __volatile__("pause");
#elif defined(__riscv)
                    __asm__ __volatile__("nop");
#else
                    std::this_thread::yield();
#endif
                } else if (idle < 256) {
                    std::this_thread::sleep_for(std::chrono::microseconds(2));
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                }
            }
        }

        void PushOp(MultiThreadBaseOp *op) {
            this->task->op = op;
            barrier();
            this->task->signal = 1;
            barrier();
        }

        void Wait() {
            while (true) {
                int a = task->signal;
                if (a == 0) {
                    break;
                }
                // Avoid burning a whole core when waiting on long ops.
                std::this_thread::yield();
            }
        }
    };

    struct AliveThreadPool {
        std::vector <AliveThreadLoop*> loops;
        std::vector <std::thread*> threads;
        
        AliveThreadPool (int threadNum) {
            for (int i = 0; i < threadNum; i++) {
                this->loops.push_back(new AliveThreadLoop(i));
                this->threads.push_back(new std::thread(*(this->loops[i])));
            }

#if defined(__linux__) && defined(__riscv) && ENABLE_VMADOT
            // Heterogeneous cores: some SoCs only implement IME (vmadot/vmadotu) on cores 0-3.
            // Pin the first 4 worker threads to CPUs 0-3 so IME kernels never migrate to a non-IME core.
            if (ShouldPinImeThreads()) {
                const int pinN = std::min(threadNum, 4);
                for (int i = 0; i < pinN; i++) {
                    PinThreadToCpu(this->threads[i], i);
                }
            }
#endif
        }

        void PushOp(int tid, MultiThreadBaseOp *op) {
            this->loops[tid]->PushOp(op);
        }

        void Wait(int tid) {
            this->loops[tid]->Wait();
        }

        void Shutdown() {
            /// TODO: shutdown
        }
    };

    struct MultiThreadMultiOps : MultiThreadBaseOp {
        std::vector <MultiThreadBaseOp*> ops;

        void Run() {
            for (int i = 0; i < ops.size(); i++) {
                ops[i]->Run();
            }
        }

        ~MultiThreadMultiOps() {
            for (int i = 0; i < ops.size(); i++) {
                delete[] ops[i];
            }
        }
    };

    struct MultiThreadMemcpyOp : MultiThreadBaseOp {
        uint8_t *input, *output;
        int len;

        MultiThreadMemcpyOp (uint8_t *output, uint8_t *input, int len) : input(input), output(output), len(len) {}

        void Run() {
            memcpy(output, input, len);
        }
    };

    static void RunMultiThreadMemcpy(uint8_t *output, uint8_t *input, int len, AliveThreadPool *pool, bool force = false) {
        if (!force && len < 256 * 1024) {
            memcpy(output, input, len);
            return;
        }
        int threadNum = pool->threads.size();
        threadNum = std::min(4, threadNum);

        int per = len / threadNum;
        int cur = 0;
        std::vector<fastllm::MultiThreadMemcpyOp*> ops;
        for (int i = 0; i < threadNum; i++) {
            int end = (i == threadNum - 1 ? len : cur + per + (cur + per * (threadNum - i) < len));
            ops.push_back(new MultiThreadMemcpyOp(output + cur, input + cur, end - cur));
            cur = end;
        }
        for (int i = 0; i < threadNum; i++) {
            pool->PushOp(i, ops[i]);
        }
        for (int i = 0; i < threadNum; i++) {
            pool->Wait(i);
            delete ops[i];
        }
    }

    struct MultiThreadMemcpyMultiLinesTask {
        uint8_t *output, *input;
        size_t len;

        MultiThreadMemcpyMultiLinesTask (uint8_t *output, uint8_t *input, size_t len) :
            output(output), input(input), len(len) {}
    };

    struct MultiThreadMemcpyMultiLinesOp : MultiThreadBaseOp {
        MultiThreadMemcpyMultiLinesTask *tasks;
        int st, end;

        MultiThreadMemcpyMultiLinesOp (MultiThreadMemcpyMultiLinesTask *tasks, int st, int end) : 
            tasks(tasks), st(st), end(end) {}

        void Run() {
            for (int i = st; i < end; i++) {
                memcpy(tasks[i].output, tasks[i].input, tasks[i].len);
            }            
        }
    };

    static void RunMultiThreadMemcpyMultiLines(std::vector <MultiThreadMemcpyMultiLinesTask> &tasks, AliveThreadPool *pool) {
        int threadNum = pool->threads.size();
        int n = tasks.size();
        int per = n / pool->threads.size();
        int cur = 0;
        std::vector<fastllm::MultiThreadMemcpyMultiLinesOp*> ops;
        for (int i = 0; i < threadNum; i++) {
            int end = (i == threadNum - 1 ? n : cur + per + (cur + per * (threadNum - i) < n));
            ops.push_back(new MultiThreadMemcpyMultiLinesOp(
                tasks.data(), cur, end));
            cur = end;
        }
        for (int i = 0; i < threadNum; i++) {
            pool->PushOp(i, ops[i]);
        }
        for (int i = 0; i < threadNum; i++) {
            pool->Wait(i);
            delete ops[i];
        }
    }

    // [n, m, k] -> [m, n, k], 以k个元素为单位做转置 
    struct MultiThreadTransposeByLineOp : MultiThreadBaseOp {
        uint8_t *input, *output;
        int n, m, k, st, end;

        MultiThreadTransposeByLineOp (uint8_t *output, uint8_t *input, int n, int m, int k, int st, int end) : 
            input(input), output(output), n(n), m(m), k(k), st(st), end(end) {}

        void Run() {
            for (int x = st; x < end; x++) {
                int i = x / m, j = x % m;
                memcpy(output + (j * n + i) * k, input + (i * m + j) * k, k);
            }
        }
    };

    // [n, m, k] -> [m, n, k], 以k个元素为单位做转置 
    static void RunMultiThreadTransposeByLine(uint8_t *output, uint8_t *input, int n, int m, int k, AliveThreadPool *pool) {
        /*if (len < 256 * 1024) {
            memcpy(output, input, len);
            return;
        }*/
        int threadNum = pool->threads.size();
        int len = n * m;
        int per = len / pool->threads.size();
        int cur = 0;
        std::vector<fastllm::MultiThreadTransposeByLineOp*> ops;
        for (int i = 0; i < threadNum; i++) {
            int end = (i == threadNum - 1 ? len : cur + per + (cur + per * (threadNum - i) < len));
            ops.push_back(new MultiThreadTransposeByLineOp(output, input, n, m, k, cur, end));
            cur = end;
        }
        for (int i = 0; i < threadNum; i++) {
            pool->PushOp(i, ops[i]);
        }
        for (int i = 0; i < threadNum; i++) {
            pool->Wait(i);
            delete ops[i];
        }
    }
}

#endif 

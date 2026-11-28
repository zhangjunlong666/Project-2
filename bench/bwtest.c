/* 单线程内存读带宽微基准：用于估计本平台“流式读取”可达带宽，
 * 与推理时每 token 需读取的权重量（约 116 MB）相除，判断实现是否已接近带宽上界。
 *
 * 编译：gcc -O3 -march=native -o build/bwtest.exe bench/bwtest.c
 * 运行：build/bwtest.exe [字节数 MB] [重复次数]
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
static double now_s(void) {
    static LARGE_INTEGER f = { 0, 0 };
    LARGE_INTEGER c;
    if (f.QuadPart == 0) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
#endif

int main(int argc, char** argv) {
    int mb = argc > 1 ? atoi(argv[1]) : 116;   // 默认与模型文件同量级
    int reps = argc > 2 ? atoi(argv[2]) : 10;
    size_t n = (size_t)mb * 1024 * 1024;
    int8_t* buf = (int8_t*)malloc(n);
    if (!buf) { fprintf(stderr, "alloc failed\n"); return 1; }
    for (size_t i = 0; i < n; i++) { buf[i] = (int8_t)(i * 31 + 7); }

    double best = 1e30;
    volatile int64_t sink = 0;   // 防止整段读取被优化掉
    const int32_t* b32 = (const int32_t*)buf;   // 按 32 位字读取，便于 SIMD 向量化
    size_t n32 = n / 4;
    for (int r = 0; r < reps; r++) {
        int64_t sum = 0;
        double t0 = now_s();
        for (size_t i = 0; i < n32; i++) { sum += b32[i]; }
        double dt = now_s() - t0;
        sink += sum;
        if (dt < best) { best = dt; }
    }
    printf("BWTEST,mb=%d,reps=%d,best_s=%.4f,gb_per_s=%.2f\n", mb, reps, best, mb / 1024.0 / best);
    free(buf);
    return 0;
}

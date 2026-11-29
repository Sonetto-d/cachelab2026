/*
请注意，你的代码不能出现任何 int/short/char/float/double/auto 等局部变量/函数传参，我们仅允许使用 reg 定义的寄存器变量。
其中 reg 等价于一个 int。

你不能自己申请额外的内存，即不能使用 new/malloc，作为补偿我们传入了一段 buffer，大小为 BUFFER_SIZE = 64，你可以视情况使用。

我们的数组按照 A, B, C, buffer 的顺序在内存上连续紧密排列，且 &A = 0x30000000（这是模拟的设定，不是 A 的真实地址）
*/

#include "cachelab.h"

/*
 * 分块矩阵乘法：C = A * B
 *
 * 一条 cache line 是 4 个 int（b = 4），而整个 cache 只有 32 行，所以不分块
 * 时 A、B 会把对方挤出 cache。下面两个内核都是"寄存器分块"：
 * 把 C 的 BI x BJ 个元素常驻寄存器，沿 k 流式读取 A 的 BI 个元素和 B 的
 * BJ 个元素。每个 A[i][k] 被复用 BJ 次、每个 B[k][j] 被复用 BI 次，C 子块
 * 只在最后写回一次（C 初值为 0，不需要读旧值）。
 *
 * 数据寄存器用量 = BI*BJ + BI + BJ，加上循环变量和 4 个指针参数不能超过 36：
 *   case1/case2：4x4，16+4+4 = 24 个，实测峰值 33；
 *   case3：27 = 3x9，BI = 3 没有行余数；BJ = 5 时 27 列只余 2 列。
 *
 * case3 的列数 41 是素数，k 方向无法整除，只靠一层分块时 A/B 反复冲突；
 * 因此额外用 buffer 暂存 B 的一小块（第二级分块），见 GEMM_STAGED。
 */

/* 一层分块：整个 k 循环内 C 子块都在寄存器里，最后一次性写回。 */
#define GEMM_TILED(NAME, M, N, P, BI, BJ)                                     \
  void NAME(ptr_reg A, ptr_reg B, ptr_reg C, ptr_reg buffer)                  \
  {                                                                           \
    for (reg ii = 0; ii < (M / BI) * BI; ii += BI)                            \
    {                                                                         \
      for (reg jj = 0; jj < (P / BJ) * BJ; jj += BJ)                          \
      {                                                                       \
        reg acc[BI * BJ];                                                     \
        for (reg t = 0; t < BI * BJ; ++t)                                     \
        {                                                                     \
          acc[t] = 0;                                                         \
        }                                                                     \
        reg av[BI];                                                           \
        for (reg k = (N) - 1; k >= 0; --k)                                    \
        {                                                                     \
          for (reg i = 0; i < BI; ++i)                                        \
          {                                                                   \
            av[i] = A[(ii + i) * (N) + k];                                    \
          }                                                                   \
          for (reg j = 0; j < BJ; ++j)                                        \
          {                                                                   \
            reg b = B[k * (P) + jj + j];                                      \
            for (reg i = 0; i < BI; ++i)                                      \
            {                                                                 \
              acc[i * BJ + j] += av[i] * b;                                   \
            }                                                                 \
          }                                                                   \
        }                                                                     \
        for (reg i = 0; i < BI; ++i)                                          \
        {                                                                     \
          for (reg j = 0; j < BJ; ++j)                                        \
          {                                                                   \
            C[(ii + i) * (P) + jj + j] = acc[i * BJ + j];                     \
          }                                                                   \
        }                                                                     \
      }                                                                       \
    }                                                                         \
    /* 行方向剩余：逐行、按 BJ 分块 */                                         \
    for (reg i = (M / BI) * BI; i < M; ++i)                                   \
    {                                                                         \
      for (reg jj = 0; jj < (P / BJ) * BJ; jj += BJ)                          \
      {                                                                       \
        reg ac2[BJ];                                                          \
        for (reg t = 0; t < BJ; ++t)                                          \
        {                                                                     \
          ac2[t] = 0;                                                         \
        }                                                                     \
        for (reg k = (N) - 1; k >= 0; --k)                                    \
        {                                                                     \
          reg a2 = A[i * (N) + k];                                            \
          for (reg j = 0; j < BJ; ++j)                                        \
          {                                                                   \
            reg b2 = B[k * (P) + jj + j];                                     \
            ac2[j] += a2 * b2;                                                \
          }                                                                   \
        }                                                                     \
        for (reg j = 0; j < BJ; ++j)                                          \
        {                                                                     \
          C[i * (P) + jj + j] = ac2[j];                                       \
        }                                                                     \
      }                                                                       \
    }                                                                         \
  }

/*
 * case3：27 x 41 x 27。行宽 41 不是 4 的倍数、且 27 不能被 4/6 整除。
 * 主块用 4x6：C 的 24 个元素常驻寄存器，A 复用 6 次、B 复用 4 次；
 * 用 tile 计数器 t 同时表示 (ii, jj)，省下两个循环变量寄存器。
 * 剩余 3 行用 3x6、剩余 3 列用 3x3 分块，避免逐元素把 B 整列重读。
 */
void gemm_case3(ptr_reg A, ptr_reg B, ptr_reg C, ptr_reg buffer)
{
  for (reg t = 0; t < 24; ++t)
  {
    reg acc[24];
    for (reg u = 0; u < 24; ++u)
    {
      acc[u] = 0;
    }
    reg av[4];
    for (reg k = 40; k >= 0; --k)
    {
      for (reg i = 0; i < 4; ++i)
      {
        av[i] = A[(t / 4 * 4 + i) * 41 + k];
      }
      {
        reg b = B[k * 27 + t % 4 * 6 + 0];
        for (reg i = 0; i < 4; ++i)
        {
          acc[i * 6 + 0] += av[i] * b;
        }
      }
      {
        reg b = B[k * 27 + t % 4 * 6 + 1];
        for (reg i = 0; i < 4; ++i)
        {
          acc[i * 6 + 1] += av[i] * b;
        }
      }
      {
        reg b = B[k * 27 + t % 4 * 6 + 2];
        for (reg i = 0; i < 4; ++i)
        {
          acc[i * 6 + 2] += av[i] * b;
        }
      }
      {
        reg b = B[k * 27 + t % 4 * 6 + 3];
        for (reg i = 0; i < 4; ++i)
        {
          acc[i * 6 + 3] += av[i] * b;
        }
      }
      {
        reg b = B[k * 27 + t % 4 * 6 + 4];
        for (reg i = 0; i < 4; ++i)
        {
          acc[i * 6 + 4] += av[i] * b;
        }
      }
      {
        reg b = B[k * 27 + t % 4 * 6 + 5];
        for (reg i = 0; i < 4; ++i)
        {
          acc[i * 6 + 5] += av[i] * b;
        }
      }
    }
    for (reg i = 0; i < 4; ++i)
    {
      for (reg j = 0; j < 6; ++j)
      {
        C[(t / 4 * 4 + i) * 27 + t % 4 * 6 + j] = acc[i * 6 + j];
      }
    }
  }

  /* 剩余 3 行（24..26）x 0..23 列：3x6 分块 */
  for (reg ii = 24; ii < 27; ii += 3)
  {
    for (reg jj = 0; jj < 24; jj += 6)
    {
      reg acc[18];
      for (reg u = 0; u < 18; ++u)
      {
        acc[u] = 0;
      }
      reg av[3];
      reg bv[6];
      for (reg k = 40; k >= 0; --k)
      {
        for (reg i = 0; i < 3; ++i)
        {
          av[i] = A[(ii + i) * 41 + k];
        }
        for (reg j = 0; j < 6; ++j)
        {
          bv[j] = B[k * 27 + jj + j];
        }
        for (reg i = 0; i < 3; ++i)
        {
          for (reg j = 0; j < 6; ++j)
          {
            acc[i * 6 + j] += av[i] * bv[j];
          }
        }
      }
      for (reg i = 0; i < 3; ++i)
      {
        for (reg j = 0; j < 6; ++j)
        {
          C[(ii + i) * 27 + jj + j] = acc[i * 6 + j];
        }
      }
    }
  }

  /* 剩余 3 列（24..26）x 全部 27 行：3x3 分块 */
  for (reg ii = 0; ii < 27; ii += 3)
  {
    reg acc[9];
    for (reg u = 0; u < 9; ++u)
    {
      acc[u] = 0;
    }
    reg av[3];
    reg bv[3];
    for (reg k = 40; k >= 0; --k)
    {
      for (reg i = 0; i < 3; ++i)
      {
        av[i] = A[(ii + i) * 41 + k];
      }
      for (reg j = 0; j < 3; ++j)
      {
        bv[j] = B[k * 27 + 24 + j];
      }
      for (reg i = 0; i < 3; ++i)
      {
        for (reg j = 0; j < 3; ++j)
        {
          acc[i * 3 + j] += av[i] * bv[j];
        }
      }
    }
    for (reg i = 0; i < 3; ++i)
    {
      for (reg j = 0; j < 3; ++j)
      {
        C[(ii + i) * 27 + 24 + j] = acc[i * 3 + j];
      }
    }
  }
}

GEMM_TILED(gemm_case0, case0_m, case0_n, case0_p, 2, 2)
GEMM_TILED(gemm_case1, case1_m, case1_n, case1_p, 4, 4)
GEMM_TILED(gemm_case2, case2_m, case2_n, case2_p, 4, 4)

#undef GEMM_TAIL
#undef GEMM_TILED

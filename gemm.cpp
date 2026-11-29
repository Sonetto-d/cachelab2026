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
        reg bv[BJ];                                                           \
        for (reg k = (N) - 1; k >= 0; --k)                                    \
        {                                                                     \
          for (reg i = 0; i < BI; ++i)                                        \
          {                                                                   \
            av[i] = A[(ii + i) * (N) + k];                                    \
          }                                                                   \
          for (reg j = 0; j < BJ; ++j)                                        \
          {                                                                   \
            bv[j] = B[k * (P) + jj + j];                                      \
          }                                                                   \
          for (reg i = 0; i < BI; ++i)                                        \
          {                                                                   \
            for (reg j = 0; j < BJ; ++j)                                      \
            {                                                                 \
              acc[i * BJ + j] += av[i] * bv[j];                               \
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
    GEMM_TAIL(M, N, P, BI, BJ)                                                \
  }

/* 边界：先补所有行的剩余列，再补剩余行的主块列，与主块不重不漏。 */
#define GEMM_TAIL(M, N, P, BI, BJ)                                            \
  for (reg i = 0; i < M; ++i)                                                 \
  {                                                                           \
    for (reg j = (P / BJ) * BJ; j < P; ++j)                                   \
    {                                                                         \
      reg s = 0;                                                              \
      for (reg k = 0; k < (N); ++k)                                           \
      {                                                                       \
        reg ta = A[i * (N) + k];                                              \
        reg tb = B[k * (P) + j];                                              \
        s += ta * tb;                                                         \
      }                                                                       \
      C[i * (P) + j] = s;                                                     \
    }                                                                         \
  }                                                                           \
  for (reg i = (M / BI) * BI; i < M; ++i)                                     \
  {                                                                           \
    for (reg j = 0; j < (P / BJ) * BJ; ++j)                                   \
    {                                                                         \
      reg s = 0;                                                              \
      for (reg k = 0; k < (N); ++k)                                           \
      {                                                                       \
        reg ta = A[i * (N) + k];                                              \
        reg tb = B[k * (P) + j];                                              \
        s += ta * tb;                                                         \
      }                                                                       \
      C[i * (P) + j] = s;                                                     \
    }                                                                         \
  }

/*
 * 两级分块（只用 k 方向仍按 BK 切块来换 B 的复用）：
 *   for kb:                    把 k 切成 BK 大小的块，最后一块可能不满
 *     for jj:                  把 B[kb..kb+tk-1][jj..jj+BJ-1] 搬进 buffer
 *       for ii:                从 buffer 读 B，C 子块读旧值再累加
 * 这样一份 B 子块被所有 ii 复用（一次内存读 + 一次 buffer 写），
 * 代价是 C 每个 k 块要读一次旧值（读改写），适合 B 侧缺失占主导的 case3。
 * buffer 里从 OFF 开始放，OFF 用来让搬运起点对齐到 4 个 int（一条 line）。
 */
#define GEMM_STAGED(NAME, M, N, P, BI, BJ, BK, OFF)                           \
  void NAME(ptr_reg A, ptr_reg B, ptr_reg C, ptr_reg buffer)                  \
  {                                                                           \
    for (reg kb = ((N) - 1) / BK * BK; kb >= 0; kb -= BK)                     \
    {                                                                         \
      reg tk = BK;                                                            \
      if ((N) - kb < BK)                                                      \
      {                                                                       \
        tk = (N) - kb;                                                        \
      }                                                                       \
      for (reg jj = 0; jj < (P / BJ) * BJ; jj += BJ)                          \
      {                                                                       \
        for (reg t = 0; t < tk; ++t)                                          \
        {                                                                     \
          for (reg j = 0; j < BJ; ++j)                                        \
          {                                                                   \
            reg tmp = B[(kb + t) * (P) + jj + j];                             \
            buffer[OFF + t * BJ + j] = tmp;                                   \
          }                                                                   \
        }                                                                     \
        for (reg ii = 0; ii < (M / BI) * BI; ii += BI)                        \
        {                                                                     \
          reg acc[BI * BJ];                                                   \
          for (reg t = 0; t < BI * BJ; ++t)                                   \
          {                                                                   \
            acc[t] = 0;                                                       \
          }                                                                   \
          reg av[BI];                                                         \
          reg bv[BJ];                                                         \
          for (reg t = 0; t < tk; ++t)                                        \
          {                                                                   \
            for (reg i = 0; i < BI; ++i)                                      \
            {                                                                 \
              av[i] = A[(ii + i) * (N) + kb + t];                             \
            }                                                                 \
            for (reg j = 0; j < BJ; ++j)                                      \
            {                                                                 \
              bv[j] = buffer[OFF + t * BJ + j];                               \
            }                                                                 \
            for (reg i = 0; i < BI; ++i)                                      \
            {                                                                 \
              for (reg j = 0; j < BJ; ++j)                                    \
              {                                                               \
                acc[i * BJ + j] += av[i] * bv[j];                             \
              }                                                               \
            }                                                                 \
          }                                                                   \
          for (reg i = 0; i < BI; ++i)                                        \
          {                                                                   \
            for (reg j = 0; j < BJ; ++j)                                      \
            {                                                                 \
              reg old = C[(ii + i) * (P) + jj + j];                           \
              C[(ii + i) * (P) + jj + j] = old + acc[i * BJ + j];             \
            }                                                                 \
          }                                                                   \
        }                                                                     \
      }                                                                       \
    }                                                                         \
    GEMM_TAIL_COLS(M, N, P, BI, BJ)                                                \
  }


/* 剩余列的 3x2 分块：剩余列不多，逐元素算会让 B 列被反复重读，
   用一小块寄存器分块能把 A/B 的复用率补回来。 */
#define GEMM_TAIL_COLS(M, N, P, BI, BJ)                                       \
  for (reg ii = 0; ii < (M / BI) * BI; ii += BI)                              \
  {                                                                           \
    for (reg jr = (P / BJ) * BJ; jr < P; jr += 2)                             \
    {                                                                         \
      reg acc2[BI * 2];                                                       \
      for (reg t = 0; t < BI * 2; ++t)                                        \
      {                                                                       \
        acc2[t] = 0;                                                          \
      }                                                                       \
      reg av2[BI];                                                            \
      reg bv2[2];                                                             \
      for (reg k = 0; k < (N); ++k)                                           \
      {                                                                       \
        for (reg i = 0; i < BI; ++i)                                          \
        {                                                                     \
          av2[i] = A[(ii + i) * (N) + k];                                     \
        }                                                                     \
        for (reg j = 0; j < 2; ++j)                                           \
        {                                                                     \
          bv2[j] = B[k * (P) + jr + j];                                       \
        }                                                                     \
        for (reg i = 0; i < BI; ++i)                                          \
        {                                                                     \
          for (reg j = 0; j < 2; ++j)                                         \
          {                                                                   \
            acc2[i * 2 + j] += av2[i] * bv2[j];                               \
          }                                                                   \
        }                                                                     \
      }                                                                       \
      for (reg i = 0; i < BI; ++i)                                            \
      {                                                                       \
        for (reg j = 0; j < 2; ++j)                                           \
        {                                                                     \
          C[(ii + i) * (P) + jr + j] = acc2[i * 2 + j];                       \
        }                                                                     \
      }                                                                       \
    }                                                                         \
  }                                                                           \
  /* 行方向剩余部分（保持标量） */                                             \
  for (reg i = (M / BI) * BI; i < M; ++i)                                     \
  {                                                                           \
    for (reg j = 0; j < (P / BJ) * BJ; ++j)                                   \
    {                                                                         \
      reg s = 0;                                                              \
      for (reg k = 0; k < (N); ++k)                                           \
      {                                                                       \
        reg ta = A[i * (N) + k];                                              \
        reg tb = B[k * (P) + j];                                              \
        s += ta * tb;                                                         \
      }                                                                       \
      C[i * (P) + j] = s;                                                     \
    }                                                                         \
  }

GEMM_TILED(gemm_case0, case0_m, case0_n, case0_p, 2, 2)
GEMM_TILED(gemm_case1, case1_m, case1_n, case1_p, 4, 4)
GEMM_TILED(gemm_case2, case2_m, case2_n, case2_p, 4, 4)

/* case3：27x41x27，buffer 起点是第 2943 个 int，偏移 5 后对齐到 line。 */
GEMM_STAGED(gemm_case3, case3_m, case3_n, case3_p, 3, 5, 11, 5)

#undef GEMM_TAIL
#undef GEMM_TAIL_COLS
#undef GEMM_TILED
#undef GEMM_STAGED

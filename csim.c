// student id: 2025201713
// please change the above line to your student id

#include <assert.h>
#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>

typedef unsigned long long address_t;

/* 一条 cache line：tag + 有效位 + LRU 时间戳 */
typedef struct
{
  address_t tag;
  address_t stamp;
  int valid;
} cache_line;

static cache_line *cache = NULL;
static long long set_count = 0;
static int set_bits = -1;
static int line_per_set = -1;
static int block_bits = -1;
static address_t stamp_now = 0;

static int hits = 0;
static int misses = 0;
static int evictions = 0;
static int verbose = 0;

void printSummary(int hits, int misses, int evictions)
{
  printf("hits:%d misses:%d evictions:%d\n", hits, misses, evictions);
  FILE *output_fp = fopen(".csim_results", "w");
  assert(output_fp);
  fprintf(output_fp, "%d %d %d\n", hits, misses, evictions);
  fclose(output_fp);
}

void printHelp(const char *name)
{
  printf(
      "Usage: %s [-hv] -s <num> -E <num> -b <num> -t <file>\n"
      "Options:\n"
      "  -h         Print this help message.\n"
      "  -v         Optional verbose flag.\n"
      "  -s <num>   Number of set index bits.\n"
      "  -E <num>   Number of lines per set.\n"
      "  -b <num>   Number of block offset bits.\n"
      "  -t <file>  Trace file.\n\n"
      "Examples:\n"
      "  linux>  %s -s 4 -E 1 -b 4 -t traces/yi.trace\n"
      "  linux>  %s -v -s 8 -E 2 -b 4 -t traces/yi.trace\n",
      name, name, name);
}

/* 访问一个已经换算好的块地址：命中则刷新 LRU，缺失则插入或替换 */
static void access_block(address_t block)
{
  long long set = (long long)(block % (address_t)set_count);
  address_t tag = block / (address_t)set_count;
  cache_line *group = cache + set * (long long)line_per_set;
  int i;
  int victim = -1;

  for (i = 0; i < line_per_set; i++)
  {
    if (group[i].valid && group[i].tag == tag)
    {
      group[i].stamp = ++stamp_now;
      hits++;
      return;
    }
  }

  misses++;
  for (i = 0; i < line_per_set; i++)
  {
    if (!group[i].valid)
    {
      victim = i;
      break;
    }
  }
  if (victim < 0)
  {
    /* 组已满，按 LRU 替换最久未使用的一条 */
    victim = 0;
    for (i = 1; i < line_per_set; i++)
    {
      if (group[i].stamp < group[victim].stamp)
      {
        victim = i;
      }
    }
    evictions++;
  }

  group[victim].valid = 1;
  group[victim].tag = tag;
  group[victim].stamp = ++stamp_now;
}

/* 与参考实现保持一致：一次访问只计入起始地址所在的那个块 */
static void access_memory(address_t address)
{
  access_block(address >> block_bits);
}

int main(int argc, char *argv[])
{
  const char *trace_file = NULL;
  FILE *trace = NULL;
  char line[256];
  int opt;

  while ((opt = getopt(argc, argv, "hvs:E:b:t:")) != -1)
  {
    switch (opt)
    {
    case 'h':
      printHelp(argv[0]);
      return 0;
    case 'v':
      verbose = 1;
      break;
    case 's':
      set_bits = atoi(optarg);
      break;
    case 'E':
      line_per_set = atoi(optarg);
      break;
    case 'b':
      block_bits = atoi(optarg);
      break;
    case 't':
      trace_file = optarg;
      break;
    default:
      printHelp(argv[0]);
      return 1;
    }
  }

  if (set_bits < 0 || set_bits > 30 || line_per_set <= 0 || block_bits < 0 ||
      block_bits > 30 || trace_file == NULL)
  {
    printHelp(argv[0]);
    return 1;
  }

  set_count = 1LL << set_bits;
  cache = calloc((size_t)(set_count * line_per_set), sizeof(cache_line));
  if (cache == NULL)
  {
    fprintf(stderr, "csim: out of memory\n");
    return 1;
  }

  trace = fopen(trace_file, "r");
  if (trace == NULL)
  {
    fprintf(stderr, "csim: cannot open trace file %s\n", trace_file);
    free(cache);
    return 1;
  }

  while (fgets(line, sizeof(line), trace) != NULL)
  {
    char type = 0;
    unsigned long long address = 0;
    int size = 0;
    int reg_id = 0;

    if (line[0] == '#' || line[0] == '\n')
    {
      continue;
    }
    if (sscanf(line, " %c %llx,%d %d", &type, &address, &size, &reg_id) < 3)
    {
      continue;
    }
    if (type != 'L' && type != 'S' && type != 'M')
    {
      /* 忽略 I 等指令访问 */
      continue;
    }
    if (size <= 0)
    {
      size = 1;
    }

    access_memory((address_t)address);
    if (type == 'M')
    {
      /* M 是一次读 + 一次写，写命中后不再产生缺失 */
      access_memory((address_t)address);
    }

    if (verbose)
    {
      printf(" %c %llx,%d\n", type, address, size);
    }
  }

  fclose(trace);
  printSummary(hits, misses, evictions);
  free(cache);
  return 0;
}

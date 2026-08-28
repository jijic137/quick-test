# Token 接口快速测试工具

针对 OpenAI 兼容 Chat Completions API 的自动化测试套件。覆盖功能验证、性能压测、上下文容量、异常处理、流式性能、缓存命中、IO 档位扫描等 10 项用例。每次运行生成 CSV 详情 + MD 报告 + **深色主题 Chart.js 仪表盘 HTML**，并追加累积汇总表方便横向对比。

## 快速开始

```bash
# 1. 安装依赖
pip install requests markdown

# 2. 命令行运行
python token_test.py \
  -u https://your-api.example.com/v1/chat/completions \
  -k sk-your-api-key \
  -m gpt-4o

# 3. 查看结果
#    仪表盘: result_md/20260723_150000/<模型>-<IP>-<时间>.html  ← 浏览器打开
#    详情:   results/<模型>-<IP>-<时间>.csv
#    MD:     result_md/20260723_150000/<模型>-<IP>-<时间>.md
#    汇总:   test_summary.csv  （累积对比，每次追加一行）
```

也可以编辑 `test_config.json` 设置默认值后直接运行：

```bash
python token_test.py
```

## 命令行参数

### 基础配置

| 参数 | 简写 | 说明 | 默认值来源 |
|---|---|---|---|
| `--url` | `-u` | API 接口地址 | test_config.json |
| `--key` | `-k` | API Key | test_config.json |
| `--model` | `-m` | 模型名称 | test_config.json |
| `--timeout` | `-t` | 请求超时（秒） | test_config.json (60) |
| `--platform` | | 平台信息备注（如 `GPU: A100×8`），写入报告 | — |

### 通用压测参数

| 参数 | 简写 | 说明 | 默认值 |
|---|---|---|---|
| `--concurrency` | `-c` | 并发数 | 4 |
| `--requests` | `-n` | 总请求数 | 20 |
| `--input-tokens` | | 输入 token 数（支持 k/m 后缀，如 `1k`, `50k`） | 1k |
| `--max-workers` | | 线程池上限 | 50 |

### 上下文测试

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--context-tokens` | 上下文验收阈值（支持 k/m 后缀） | 512k |
| `--probe-context` | 启用渐进式探测：从小量递增直到找到实际上限 | 关闭 |

### 梯度压测

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--g-start` | 起始并发数 | 100 |
| `--g-step` | 并发步长 | 200 |
| `--g-max` | 最大并发数 | 取 `-c` 的值 |

### 用例筛选

| 参数 | 说明 |
|---|---|
| `--tc-filter` | 仅运行指定用例，逗号分隔。例: `TC-01,TC-02,TC-08` |
| `--tc-exclude` | 跳过指定用例，逗号分隔。例: `TC-04,TC-06`。可与 `--tc-filter` 联用 |

```bash
# 只跑 TC-01 和 TC-08
python token_test.py --tc-filter TC-01,TC-08 ...

# 除 TC-04、TC-06 外全跑
python token_test.py --tc-exclude TC-04,TC-06 ...
```

### 输出路径

| 参数 | 简写 | 说明 | 默认值 |
|---|---|---|---|
| `--output` | `-o` | 详情 CSV 路径 | 自动生成：`results/{模型}-{IP}-{时间戳}.csv` |
| `--summary` | | 累积汇总 CSV 路径 | test_summary.csv |
| `--cases` | | 用例 JSON 路径 | test_cases.json |

### TC-10 分输入输出档位性能（专用）

| 参数 | 说明 |
|---|---|
| `--io-benchmark` | 独立开关：仅运行 TC-10，忽略其他用例 |
| `--io-tiers` | 自定义档位，格式 `in:out` 逗号分隔。例: `1k:300,8k:1000,32k:2000` |
| `--io-concurrency` | 并发数（混合分布模式统一并发；朴素模式默认串行，N>1 每步×N 按步依次并发） |
| `--io-requests` | 总请求数（混合分布默认 100；朴素模式默认 38 步） |
| `--io-max-context` | 最大上下文上限。混合分布：超出跳过；朴素扫描：决定扫描终点（默认 380K） |
| `--io-step` | 朴素扫描步长（支持 k/m 后缀）。默认 10k。例: `5k`, `20k` |
| `--naive-io-tier` | 朴素扫描模式：10K→上限 步长 10K，输出按档位固定。默认串行 |
| `--resume` | 从断点文件续跑。传入 checkpoint JSON 路径，自动跳过已完成步骤 |

### TC-10 朴素扫描模式详解

```
输入:  10K  20K  30K  ...  上限（--io-max-context 指定，默认 380K）
输出:  0.2K (≤50K) | 0.6K (60~80K) | 1.3K (90~160K) | 7K (>160K)
步长:  默认 10K，--io-step 可调
```

三种执行方式：

```bash
# 串行（默认）：逐条发出，测纯输入→性能曲线
python token_test.py --io-benchmark --naive-io-tier

# 串行 + 自定义步长和上限
python token_test.py --io-benchmark --naive-io-tier --io-step 5k --io-max-context 700k

# 并发×N：每步 N 条同时发出取均值 ± 标准差，不同步串行依次执行
python token_test.py --io-benchmark --naive-io-tier --io-concurrency 10
```

**断点续跑**：朴素扫描自动保存 checkpoint（`results/{模型}-{IP}-checkpoint_{时间}.json`），每步完成后原子写入。中断后：

```bash
python token_test.py --io-benchmark --naive-io-tier \
  --resume results/hy3-192.168.1.1-checkpoint_20260727_150000.json
```

已完成的步骤自动跳过，raw_results 直接合并，最终聚合新旧数据一起算。

## 测试用例

所有用例定义在 [test_cases.json](test_cases.json)，可编辑扩展。

| 编号 | 名称 | 类型 | 方法 | 说明 |
|---|---|---|---|---|
| TC-01 | 接口连通性 | 功能 | `connectivity` | 单次请求，验证 HTTP 200 + usage 返回 |
| TC-02 | TPS 压测 | 性能 | `tps_benchmark` | 多并发请求，计算 TPS / 每并发 TPS |
| TC-03 | TPM 换算 | 性能 | `tpm_calc` | 验证 TPM = TPS × 60 |
| TC-04 | 上下文验收 | 容量 | `context_limit` | 发送指定长度上下文，验证不超限 |
| TC-05 | 鉴权失败 | 异常 | `auth_failure` | 无效 Key 应返回 401/403 |
| TC-06 | 限流/超时 | 异常 | `rate_limit` | 高频并发，观察 429 / 超时处理 |
| TC-07 | 工具调用 | 功能 | `tool_calling` | 验证 function calling 是否可用 |
| TC-08 | 流式性能 | 性能 | `streaming_benchmark` | 流式请求，测 TTFT / Decode TPS / TPOT / ITL |
| TC-09 | 缓存命中 | 性能 | `cache_hit_multiturn` | 多会话多轮：会话内串行追加上下文，会话间并发，分别统计请求命中率与 Token 覆盖率 |
| TC-10 | IO 档位性能 | 性能 | `io_mix_benchmark` / `io_tier_benchmark` / `io_sweep_benchmark` | 分输入输出档位压测，支持混合分布 / 分档位 / 朴素扫描三种模式 |

### TC-09 多会话多轮模式

TC-09 默认使用 `cache_hit_multiturn`：每个会话先完成一条预热请求，随后在该会话内串行追加真实 assistant 输出和新的 user turn；多个会话之间并发。它只使用标准 `messages` 字段，不依赖特定网关的会话请求头。

可在 `test_cases.json` 的 TC-09 参数中调整：

| 参数 | 说明 |
| --- | --- |
| `session_count` | 独立会话数量，同时也是潜在的并发会话上限 |
| `turns_per_session` | 每个会话的验证轮数，不含预热请求 |
| `concurrency` | 同时执行的会话数；会话内部始终串行 |
| `warmup_concurrency` | 预热阶段并发会话数，默认 `1`，避免缓存建立阶段产生竞争 |

报告同时展示两种口径：请求命中率（`cached_tokens > 0` 的验证请求比例）和 Token 覆盖率（缓存读取 Token / 验证请求输入 Token）。预热请求不计入验证命中率。

### TC-10 三种模式

| 模式 | 方法 | 触发方式 | 说明 |
|---|---|---|---|
| 混合分布 | `io_mix_benchmark` | `--io-benchmark`（默认） | 按 P50/P90/P99 锚点线性插值生成 N 条 (in, out) 请求，并发执行 |
| 分档位 | `io_tier_benchmark` | `--io-benchmark --io-tiers 1k:300,8k:1000` | 自定义多个固定 (in, out) 档位，每档独立并发 |
| 朴素扫描 | `io_sweep_benchmark` | `--io-benchmark --naive-io-tier` | 输入从步长值开始递增至上限，输出按档位固定。支持断点续跑 |

## 输出文件

每次运行生成以下文件（文件名格式：`{模型名}-{IP}-{时间戳}.{后缀}`，文件夹名保持纯时间戳）：

```
result_md/20260723_150000/
├── hy3-36.150.116.130-20260723_150000.md     ← Markdown 验收报告
├── hy3-36.150.116.130-20260723_150000.html   ← Chart.js 深色仪表盘（浏览器打开）
└── hy3-36.150.116.130-20260723_150000.pdf    ← PDF 导出（自动，需 Chrome/Edge）

results/
├── hy3-36.150.116.130-20260723_150000.csv    ← 详情 CSV（每次独立文件）
└── hy3-36.150.116.130-checkpoint_20260723_150000.json  ← 朴素扫描断点

test_summary.csv                               ← 累积汇总（每次追加一行）
```

### HTML 仪表盘

深色主题，Chart.js 渲染，包含：

- **KPI 卡片**（7 个）：通过率、失败数、TC-10 请求数/成功率/TTFT/TPOT/Decode TPS
- **TC-10 混合分布图表**：Input/Output Tokens 分位数柱状图、TTFT / TPOT 分位数 vs SLO
- **TC-10 朴素扫描图表**：TTFT / Decode TPS / TPOT 随输入增长曲线，按档位着色，并发模式显示 ±1σ 误差
- **TC-02 并发梯度图表**：TPS + Decode TPS 双轴对比
- **全部用例汇总表**：ID / 名称 / 类型 / 状态 / 关键指标
- **TC-10 请求明细表**：分页（每页 20 条），扫描模式显示档位 + 标准差

### CSV 详情文件

单文件分上下两部分：

```
┌──────────────────────────────────────────────┐
│  Token 接口测试报告                           │  ← 报告区（2 列：指标 | 值）
│  被测接口 URL, https://...                    │
│  TPS (tokens/秒), 86.9                       │
│  ...                                         │
├──────────────────────────────────────────────┤
│  (空行)                                      │
├──────────────────────────────────────────────┤
│  编号, 用例名称, 测试类型, ..., 是否通过       │  ← 用例表（7 列）
│  TC-01, 接口连通性, 功能, ..., 通过           │
└──────────────────────────────────────────────┘
```

### 累积汇总 CSV

每次运行追加一行，字段包括：模型名、测试时间、并发数、总请求数、TPS、TPM、成功率、Token 总数、平均延迟、各 TC 状态、总通过/失败、测试结论。

## 流式性能指标说明

流式请求使用 `api_request_stream()` 采集逐 token 时间戳，计算以下指标。

支持标准 `delta.content` 以及思考模型（如 GLM）的 `delta.reasoning` 字段。TTFT 输出含 `⚠️` 标记表示 streaming 解析兜底（次优但真实的测量值）。

| 指标 | 公式 | 单位 | 说明 |
|---|---|---|---|
| **TTFT** | t₁ − t_start | 秒 (s) | Time To First Token，prefill 阶段耗时 |
| **Decode Time** | total_latency − TTFT | 秒 (s) | 纯 token 生成时间 |
| **Decode TPS** | completion_tokens ÷ Decode Time | tok/s | 单请求解码吞吐 |
| **Prefill TPS** | prompt_tokens ÷ TTFT | tok/s | prefill 阶段吞吐 |
| **TPOT** | Decode Time ÷ completion_tokens × 1000 | 毫秒 (ms) | Time Per Output Token，每 token 平均生成延迟 |
| **ITL** | tᵢ − tᵢ₋₁ | 秒 (s) | Inter-Token Latency，相邻 token 间隔 |

```
t_start                                                     t_end
  │                                                           │
  ├────────── Prefill ──────────┬────────── Decode ────────────┤
  │                             │                              │
  │<───────── TTFT ────────────>│                              │
  │                             │<────── Decode Time ─────────>│
  │                             t₁   t₂   t₃   ...   tₙ       │
  │                             │<ITL>│                        │
```

## 项目结构

```
quick-test/
├── README.md                          ← 本文件
├── token_test.py                      ← 主测试脚本
├── generate_report.py                 ← 报告生成模块（MD→HTML/PDF）
├── template.html                      ← HTML 模板（generate_report.py CLI 用）
├── test_config.json                   ← 默认配置（URL/Key/模型/参数）
├── test_cases.json                    ← 测试用例持久化定义
├── test_summary.csv                   ← 累积汇总（每次追加一行）
├── results/
│   ├── {模型}-{IP}-{时间}.csv          ← 各次运行详情 CSV
│   └── {模型}-{IP}-checkpoint_*.json  ← 朴素扫描断点
└── result_md/
    └── YYYYMMDD_HHMMSS/
        ├── {模型}-{IP}-{时间}.md       ← Markdown 报告
        ├── {模型}-{IP}-{时间}.html     ← Chart.js 仪表盘
        └── {模型}-{IP}-{时间}.pdf      ← PDF 导出
```

## 可复现性

- 用例定义在 `test_cases.json`，参数固定，可纳入 Git
- 配置通过 `test_config.json` 或命令行传入，相同输入 → 相同流程
- 每次运行生成独立时间戳目录，历史结果不丢失
- 汇总 CSV 累积所有运行记录，支持跨版本对比
- 朴素扫描每步自动保存断点，支持中断后续跑

## 自定义用例

编辑 `test_cases.json`，按以下结构添加用例：

```json
{
  "id": "TC-11",
  "name": "我的用例",
  "type": "功能",
  "input": "输入描述，支持 {{变量}}",
  "expected": "预期结果",
  "method": "connectivity",
  "params": {
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "Hello"}]
  }
}
```

可用的 `method` 值：

| method | 对应测试函数 |
|---|---|
| `connectivity` | 基本连通性 |
| `tps_benchmark` | TPS 并发压测 |
| `tpm_calc` | TPM 换算验证 |
| `context_limit` | 上下文上限 |
| `auth_failure` | 鉴权失败 |
| `rate_limit` | 限流/超时 |
| `tool_calling` | 工具调用 |
| `streaming_benchmark` | 流式性能 |
| `cache_hit` | 单次预热 + 并发前缀探针（旧版对照） |
| `cache_hit_multiturn` | 多会话多轮缓存测试 |
| `io_tier_benchmark` | TC-10 分档位模式 |
| `io_mix_benchmark` | TC-10 混合分布模式 |
| `io_sweep_benchmark` | TC-10 朴素扫描模式 |

## 配置项说明

`test_config.json` 中可配置的完整字段：

```json
{
  "api": {
    "url": "https://your-api.example.com/v1/chat/completions",
    "key": "sk-...",
    "model": "your-model",
    "timeout": 120
  },
  "benchmark": {
    "concurrency": 4,
    "total_requests": 20,
    "input_tokens": 1000
  },
  "context_test": {
    "target_tokens": [512000, 256000, 128000],
    "chunk_size": 4000,
    "chars_per_token_estimate": 4.8,
    "timeout": 900
  }
}
```

`chars_per_token_estimate` 默认值 4.8（英文 ~4.8 chars/token，用于上下文 padding 估算）。

## License

MIT

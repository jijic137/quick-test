# LLM API 性能基准测试 v1

> 一键运行 5 项核心测试，输出 HTML 仪表盘。

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行（替换为你的接口信息）
python main.py \
  -u https://your-api.example.com/v1/chat/completions \
  -k sk-your-api-key \
  -m your-model-name

# 3. 浏览器打开 output/ 目录下生成的 HTML
```

也可以用配置文件（推荐）：

```bash
cp config.example.json config.json   # 编辑填写 url/key/model
python main.py
```

## 5 项核心测试

| # | 测试 | 内容 |
|---|------|------|
| TC-01 | 接口连通性 | 单次请求，验证 HTTP 200 |
| TC-02 | 并发梯度 + 流式性能 | 8 档并发 (62→500)，1000 条请求，10K 入/200 出，每档输出 TPS/TTFT/TPOT/Decode TPS 分位数 |
| TC-03 | 上下文窗口 | 1M → 512K → 256K → 128K 阶梯验证 |
| TC-04 | IO 混合分布 | 100 条串行，P50(50K/200) → P99(380K/7000) 连续分布 |
| TC-05 | MMLU-Pro 评测 | 500 道多选题，准确率 + 各学科明细 |

## 命令行参数

| 参数 | 简写 | 说明 | 默认值 |
|------|------|------|--------|
| `--url` | `-u` | API 地址 | config.json |
| `--key` | `-k` | API Key | config.json |
| `--model` | `-m` | 模型名称 | config.json |
| `--config` | | 配置文件路径 | `config.json` |
| `--concurrency` | `-c` | 并发数 | `500` |
| `--requests` | `-n` | 总请求数 | `1000` |
| `--timeout` | `-t` | 请求超时（秒） | `600` |
| `--input-tokens` | `-i` | 输入 token 数（支持 k/m） | `10k` |
| `--output` | `-o` | 输出 HTML 路径 | 自动生成 |

CLI 参数优先级高于配置文件。

## 输出

运行后在 `v1/output/` 下生成一个自包含的 HTML 仪表盘：

- 🌙 深色主题 + Chart.js 交互图表
- 📈 KPI 卡片：通过率、最高 TPS、TTFT P50、TPOT P50、Decode TPS、MMLU-Pro 准确率
- 📉 并发梯度 TPS 曲线 + Decode TPS 双轴图
- 📊 流式性能 TTFT/TPOT 分位数柱状图
- 📈 IO 扩展性散点图（TTFT vs 输入规模）
- 📊 MMLU-Pro 各学科准确率横向柱状图
- 📋 全部测试汇总表

## 项目结构

```
v1/
├── main.py              # 入口 + CLI
├── config.py            # 配置 dataclass
├── http_client.py       # HTTP 请求（流式/非流式）
├── metrics.py           # 统计函数
├── benchmark.py         # 并发压测引擎
├── test_suite.py        # 5 个核心测试
├── dataset_loader.py    # MMLU-Pro 数据集下载加载
├── reporter.py          # HTML 报告生成
├── dashboard.html       # Jinja2 仪表盘模板
├── config.example.json  # 配置文件示例
├── datasets/            # 数据集缓存目录
├── output/              # HTML 报告输出
├── requirements.txt
└── README.md
```

# 数据中心 AI 通信的 SimAI 实验

本项目把定时流和按轮次依赖的通信输入接入 [SimAI](https://github.com/aliyun/SimAI/tree/cef83f9ddd96540e3e9f48934f11335d52d54fce) 的包级仿真后端，研究跨机架数据传输中的路径碰撞与接收端竞争。研究范围、复现偏差和评估规则见[实验协议](docs/experiment_protocol.md)。所有结果都是网络仿真结果。

## 主要发现

[主实验报告](reports/primary.md)给出了 64 端点下 28 种策略、12 个配对种子的 336 次仿真结果。[离线交互图表](reports/explorer.html)下载后用浏览器打开，可切换策略、条件和平均或尾部指标。单个样本可用[重放核对命令](docs/receipts.md)复查。

在名义负载 0.65、字节量与请求间隔同除以 128 的条件下，按有向链路剩余需求选路比随机空闲预留缩短平均 FCT 16.37%，比逐链路计数缩短 2.68%。相对计数，短请求平均变慢 2.07%。允许同样四个候选接收端后，联合选择比先选端再选路缩短平均 FCT 8.40%。效果限定于对应的网络设置。

## 准备

适用于 Linux、Python 3.10+、GCC 11、CMake、Ninja。模拟网络无需 GPU。将已初始化子模块的 SimAI 放在本项目的相邻目录，或通过 SIMAI_SOURCE 指定其绝对路径。

```bash
git clone https://github.com/aliyun/SimAI.git ../SimAI-clean
git -C ../SimAI-clean checkout cef83f9ddd96540e3e9f48934f11335d52d54fce
git -C ../SimAI-clean submodule update --init SimCCL ns-3-alibabacloud
python3 -m pip install -r requirements.txt
JOBS=4 ./tools/build.sh
./tools/native_smoke.sh
python3 -m pytest -q
```

如果已有对应 SimAI 源码，从安装 Python 包开始即可。构建只在本项目内写入 build 和 bin。原生 8 卡样例的字节核对见[验证记录](docs/native-smoke.md)。回放入口沿用 SimAI 的 sim_send、SendFlow、RDMA、交换机、QP 完成事件。研究脚本负责生成输入和读取结果。修正及内存配置见 tools/patch.py 和 tools/compat.py，使用单个顺序事件队列，跨实验并发。

## 运行

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
# 小样，约 1 分钟量级，实际用时取决于 CPU
python3 -m src.study --tag pilot_ark --seeds 71 72 73 --rates 1 5 15 25 30 --count 384 --scale 256 --workers 3 --audit
python3 -m src.pilots --workers 3
# 论文规模。每个负载与策略组合模拟约 1.7 TB，可能需要数小时
python3 -m src.study --tag paper --seeds 20261212 --rates 25 5 30 1 10 15 20 --workers 6
```

每次完成的实验在 runs 下保留输入、QP 完成日志、流表和含 SHA-256 的清单，results 中为汇总表。使用新标签可以隔离不同实验，修改代码后请在空的运行目录中重跑。论文 PDF、模拟器源码副本、编译产物和逐包日志不随版本库分发。

## 研究资料

- [硕士论文六章结构、两项贡献与答辩证据](docs/thesis.md)
- [选题依据与实验设计 PDF](reports/proposal.pdf)和[在线可读版](reports/proposal.md)
- [文献地图与备选方向](docs/literature.md)和 [37 条 BibTeX](papers/references.bib)
- [五条实验线的预实验](docs/pilots.md)、[控制器机制和消融](docs/model.md)
- [事先确定的比较规则](docs/experiment_protocol.md)、[Mooncake 请求轨迹的用法](docs/traces.md)
- [BWR 直接先例和额外强基线](docs/neighbors.md)、[独立重算与混合业务](docs/diagnostics.md)

## 复现主实验

在空的 runs 目录中运行。每个命令可独立执行。已有原始记录时默认核对哈希后复用，变更输入或可执行文件会拒绝复用。完整实验计算量高，可先只跑测试和上面的缩小样例。下面的 --raw 还会逐个复核 SimAI 的 QP 完成日志和输入。只下载 GitHub 汇总表时可以省略 --raw，使用已完成的组名重新计算统计量。

```bash
python3 -m src.baseline pilots pilot_ark paper
python3 -m src.design discover refine --workers 4
python3 -m src.design primary --workers 8
python3 -m src.evaluate primary --raw
python3 -m src.design load shape choices timing fabric --workers 8
python3 -m src.design scale --workers 5
python3 -m src.design scale2k --workers 2
python3 -m src.design unscaled16 unscaled64 --workers 10
python3 -m tools.traces
python3 -m src.real natural timestamp mixedcache --workers 8
python3 -m src.evaluate discover refine load shape choices timing fabric scale scale2k unscaled16 unscaled64 natural timestamp mixedcache --raw
```

只需查询实验数量时可执行 `python3 -m src.design primary scale --describe`。若要下载并提取论文，另安装 requirements-report.txt，执行 `python3 tools/papers.py`。需要联网访问原文，读取失败会记录在 papers/retrieval.tsv，不影响仿真。

[独立误差检查与训练背景流协议](docs/diagnostics.md)提供可选的进度观察器和混合业务实验。浏览本地表格可以生成无需服务器的交互页面。

```bash
python3 -m src.explorer --tags dev pilot_ark --name development.html
```

用浏览器打开 reports/development.html 即可切换基线、指标和条件，并下载当前条件的逐种子 CSV。

生成选题依据只需要随仓库提供的预实验表。PDF 使用 Noto Sans CJK SC。字体与授权文件经 SHA-256 校验后留在本地。

```bash
python3 -m pip install -r requirements-report.txt
python3 tools/fonts.py
python3 -m src.review --pdf
```

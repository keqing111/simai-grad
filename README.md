# 数据中心 AI 通信的 SimAI 实验

本项目把定时流和按轮次依赖的通信输入接入 [SimAI](https://github.com/aliyun/SimAI/tree/cef83f9ddd96540e3e9f48934f11335d52d54fce) 的包级仿真后端，研究跨机架数据传输中的路径碰撞与接收端竞争。研究范围、复现偏差和评估规则见[实验协议](docs/experiment_protocol.md)。所有结果都是网络仿真结果。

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

# SimAI 原生网络后端验证

本记录用于核对实验环境、消息量和日志完整性。结果来自本地 CPU 上的包级仿真，不涉及 GPU 实测。

| 检查项 | 设置或结果 |
|---|---|
| SimAI | [cef83f9](https://github.com/aliyun/SimAI/tree/cef83f9ddd96540e3e9f48934f11335d52d54fce) |
| SimCCL | fd7cd57，mock v2.30 |
| ns-3-alibabacloud | 3e0c7c1 |
| 工作负载 | 仓库自带的 example/microAllReduce.txt |
| 拓扑 | Spectrum-X 模板，2 台服务器，每台 4 个端点，4 个叶交换机，2 个脊交换机 |
| 速率 | 端点至叶、叶至脊均为 100 Gbit/s，机内链路 1600 Gbit/s |
| 参数 | 单仿真线程，AS_SEND_LAT=3，AS_NVLS_ENABLE=0 |
| 完成情况 | 两次 AllReduce 均完成，FCT 日志共 896 行 |

对 8 个参与者的 Ring AllReduce，单端点总发送量为
`2 × 7/8 × (16 + 64) MiB = 140 MiB = 146800640 B`。
日志中各端点的总发送量、总接收量都等于该值。把 FCT 日志第五列求和得到 1174405120 B，与 8 个端点的发送总量一致。

这项检查只能说明原生样例能跑通、收发总量守恒。后续的路径控制、到达时间和拥塞实验仍需分别验证。

## 修正后端的独立交叉验证

在两套隔离的 SimAI 副本里，均使用同一个定时流驱动和单一事件队列。一套保留原版交换机，另一套修正 INT 偏移并限制端口计数数组上界。我们比较了 18 组非 INT 拥入和分散流、12 组集合通信、3 组并行作业，共 33 组，3,196 条流。每组的逐流表、QP 完成记录和 PFC 记录都逐字节相同。原版 HPCC 会在 INT 模式下异常退出，因此不计入该等价性判断。修正版本的 HPCC 控制组只作为敏感性探索。

```bash
STOCK=1 ./tools/build.sh
cp -pL bin/SimAIReplay bin/stock-seq
./tools/build.sh
python3 -m src.pilots
python3 tools/compare_stock.py
```

修正依据可核对 SimAI 子模块的 SimpleSeqTsHeader、CustomHeader 及 SwitchNode。前两者使用 8 字节序号和 2 字节优先组标识，旧偏移常量仍按 6 字节计算。修正从序列化长度推导 INT 起点，使用安全的内存拷贝。实验限制交换机物理端口最多 128 个，越界会报错。回放驱动另外将本地发送回调的清理放到最终 ACK，以兼容整除包长的报文。统计使用 QP 完成时间，没有用本地发送事件替代完成时间。

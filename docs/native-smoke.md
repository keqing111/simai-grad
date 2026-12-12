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

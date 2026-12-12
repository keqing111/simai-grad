# MCCL 双机 Fail2 计划的 GPU 重标记

当降速链路由 GPU 0 ↔ ToR 18 移到 GPU k ↔ ToR 18+k 时，原计划让第 0 条 rail 少发数据的安排会错位。[重标记模块](../src/rail_xml.py)把两台机器内的 GPU 角色同时置换，使低负载出口跟随故障位置。该方法假设运行前已知故障，适用于两机各 8 个 GPU、按物理编号 0–15 排列的单集合组。与[作者实验](mccl_plan.md)使用同一组[预生成 XML](https://github.com/NetMeasurements-Team/SimAI/tree/3808dd2e0a2dc9d17b4e22a2cad5653061419102/astra-sim-alibabacloud/inputs/msccl/mccl/failure_2/priority-9)。

## 只改变计划中的角色

令 P 同时交换 0 与 k、8 与 8+k。调用方单独准备故障拓扑，同一拓扑上的对照和重标记方案保持相同的物理 GPU、NVSwitch 与 ToR 编号。重标记函数只读写内存中的 XML 字节。它置换 `gpu.id`、非负 `tb.send` 与 `tb.recv`，按物理 GPU 编号排列输出。线程块编号、通道、步序和所有本地依赖随角色整体移动，数值不变。

| 集合 | 各槽位的物理含义 | 置换收发两侧及本地拷贝的偏移 |
|---|---|---|
| AllGather | 输入位于本机输出数组的自有位置。每个 GPU 最终拥有 16 个来源各 4 块 | 输出偏移 4r+j 变为 4P(r)+j，组内顺序 j 保持 0–3 |
| AllToAll | GPU u 的第 v 个输入最终落到 GPU v 的第 u 个输出 | 输入槽按目的 rank 置换，输出槽按来源 rank 置换。私有暂存槽 `s` 的编号及容量随所属 GPU 保留 |

例如，将 GPU 0 发往 GPU 9 的输入重标到 k=1 时，该角色变为 GPU 1 发往 GPU 8。源端读输入槽 8，最终在 GPU 8 写输出槽 1。对每一对物理 GPU 都做此置换后，实际数据归属仍满足原集合语义。

## 如何核对作者实现

[SimCCL v2.30 解析器](https://github.com/NetMeasurements-Team/SimCCL/blob/99b2f3874ace45ca34257a941b05091f05c244e9/src/mock/v2.30/XmlReader.cc#L157-L225)读取 GPU、线程块与步骤，再按本地编号排序。[流生成器](https://github.com/NetMeasurements-Team/SimCCL/blob/99b2f3874ace45ca34257a941b05091f05c244e9/src/mock/v2.30/MockNcclGroup.cc#L1006-L1029)通过当前集合组的 rank 列表映射端点。[递归跟踪](https://github.com/NetMeasurements-Team/SimCCL/blob/99b2f3874ace45ca34257a941b05091f05c244e9/src/mock/v2.30/MockNcclGroup.cc#L655-L697)在接收方按目标缓冲区和偏移查找后续转发。因此，改 GPU 编号时必须同步修改每条消息的收发描述。

检查器仅接受这类计划使用的单块步骤，分别为纯发、纯收及本地拷贝。它按来源、目的、通道和块内步号匹配消息，在消息的两端核对缓冲区及偏移。对每块记录唯一写入者，检查显式依赖正好指向转发所需的本地接收步骤。将收发边、块内先后顺序与显式依赖组成有向图，再按拓扑序传递数据来源标签。最后逐槽验证 16 个物理 GPU 上的所有输出。重标记后再次校验，检查出口负载也按 P 置换，反向置换后与规范化原计划逐字节比较。

作者的[线程块顺序处理](https://github.com/NetMeasurements-Team/SimCCL/blob/99b2f3874ace45ca34257a941b05091f05c244e9/src/mock/v2.30/MockNcclGroup.cc#L1272-L1318)用数值偏移索引到达记录。AllToAll 的暂存和输出缓冲区可以有同号槽位。本组接收线程块内没有后续发送，不会将该前沿用于同一线程块的发送。混合收发、暂存槽复用、多块操作和跨组 rank 编号均超出此检查器范围。静态验证只证明符号数据归属与计划依赖，未验证真实 GPU 上原地缓冲区的读写时序。

## 每个出口的发送量

`describe(data)` 返回 16 个物理 GPU 的跨机发送块数，包含两个方向。按作者开启的 [PXN 代理规则](https://github.com/NetMeasurements-Team/SimCCL/blob/99b2f3874ace45ca34257a941b05091f05c244e9/src/mock/v2.30/MockNcclGroup.cc#L1218-L1236)，出口是发送方机器上与目的 GPU 本地编号相同的 GPU。两份原始计划中的跨机发送已经按相同本地编号配对，同时置换两端仍保持这一性质。

| 作者 E3，名义 2 GiB | 每块净荷 | 每台机器第 k 个出口 | 每台机器其余每个出口 | 单向总块数 |
|---|---|---|---|---|
| AllGather | 32 MiB | 1 块 | 8 块 | 57 |
| AllToAll | 128 MiB | 1 块 | 9 块 | 64 |

这里按 XML 单次循环计算，未展开流水片，也未计入包头和确认。故障只发生在首台机器，另一台也要同时交换角色以保持跨机同编号配对。净荷分布能验证低负载角色随置换移动，完成时间仍需单独仿真。

## 无需仿真的检查

在本项目根目录执行下列命令。没有作者 XML 时，手工构造的两类计划与损坏样本仍可运行，两个作者文件测试将跳过。若本地存在对应文件，测试还会核对[固定输入摘要](../tests/test_rail_xml.py)，对每份 XML 和 k=0–7 校验负载以及两次置换后原始字节完全一致。

```bash
python3 -m pytest -q tests/test_rail_xml.py
```

已有作者文件时，可在 Python 中直接读取和核对内存结果。

```python
from pathlib import Path
from src.rail_xml import describe, remap

plans = Path("build/mccl/astra-sim-alibabacloud/inputs/msccl/mccl/failure_2/priority-9")
files = sorted(plans.glob("*.xml"))
assert len(files) == 2
for path in files:
    data = path.read_bytes()
    for k in range(8):
        moved = remap(data, k)
        print(path.name, k, describe(moved))
        assert remap(moved, k) == data
```

回放时应在独立的计划目录中只放本次两份文件。作者程序按[目录深度和路径顺序](https://github.com/NetMeasurements-Team/SimCCL/blob/99b2f3874ace45ca34257a941b05091f05c244e9/src/mock/v2.30/MockNcclGroup.cc#L949-L988)选择第一份匹配的计划。应检查实际命中的文件路径和摘要，避免误用旧文件。

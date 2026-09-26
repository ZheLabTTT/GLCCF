# GLCCF: paper-aligned Python core (v2)

**Prediction-Assisted Topology-Aware Task Scheduling for Computing Power Networks via Offline Expert-Guided Policy Learning**

本目录是按当前论文公式修订的Python参考实现，仅包含本方法。不是原实验代码的无行为改动复制；不是历史结果的复现认证。原项目、Java端与论文均未修改。没有对比模型、生产数据或预训练权重。

## 主要变化

- TCN直接预测 `cpu_mips, memory_mb, instruction_length_mi`，顺序固定为CPU、内存、指令长度；独立线性分支加Softplus，使用维度缩放加权MSE。
- 输入仅为当前及此前任务的提交元数据；32任务因果窗口、不足时左填充。训练/验证/测试按时间70%/10%/20%，用户映射和损失尺度仅在训练集拟合。
- TW-HHO使用物理单位、共同可行集、K步离线前瞻、SLA有效时延、利用率标准差、固定训练归一化边界及全节点危险惩罚。
- TATP仅接收显式局部观测和当前预测，采用源节点条件化、归一化物理偏置、正温度、注意力和输出双重掩码，以及硬标签交叉熵。
- 推理保留每源节点分配记忆；空可行集等待；准入过期从原始到达时刻计时。
- 反馈协调器在5,000条新记录后串行执行回调链，使用当前checkpoint warm start，验证通过后才更新部署引用。

**旧checkpoint和旧9列State_Json不兼容，必须重新生成数据、打标并训练。此目录中的变更不能追溯证明旧结果使用了这些机制。**

## 文件导航

| 文件 | 作用 |
| --- | --- |
| `predictor_model.py`, `train_predictor.py` | 三目标TCN、因果数据集、训练与NRMSE |
| `prepare_targets.py` | 可选的离线trace物理目标转换 |
| `predict_records.py` | 将新预测器结果写入离线调度记录 |
| `physical.py`, `config.py`, `topology.py` | 物理单位、共同可行性、时延、配置与拓扑 |
| `hho_labeler.py` | 训练边界校准与TW-HHO硬标签 |
| `model.py`, `train_policy.py` | 源节点条件化TATP与交叉熵训练 |
| `inference.py` | 独立预测API、单次策略推理、准入队列 |
| `feedback.py` | 阈值和串行warm-start更新协调接口 |
| `tests/test_alignment.py` | 公式、边界条件及合成数据端到端冒烟检查 |
| `ALIGNMENT.md` | 论文映射与未规定细节 |
| `data/README.md` | 新的数据契约 |

## 安装

建议Python 3.10以上。依赖列表不是历史实验环境锁定文件。

```bash
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

测试使用微型合成数据和临时权重，不产生论文实验结论。没有执行真实数据全量训练或Java仿真。

## 数据与训练

1. 准备按提交时刻排序、具有真实物理目标的CSV，详见 `data/README.md`。缺少instruction-length目标会报错，绝不将duration重命名或作为网络输出继续使用。
2. 如果只持有旧trace，可运行显式转换器。三个参考容量必须经数据来源核实后传入，不提供未经验证的默认值：

```text
python prepare_targets.py --input OLD.csv --output TARGETS.csv --cpu-reference-mips <verified> --memory-reference-mb <verified> --length-reference-mips <verified>
```

转换出的MI是仿真工作负载定义下的派生监督标签，不是trace测得的硬件指令计数。若已有可信MI列，直接使用物理目标CSV，无需转换。

```bash
python train_predictor.py --csv data/targets.csv --output saved_models/predictor.pt --seed 42
python predict_records.py --input data/offline_raw.jsonl --output data/offline_predicted.jsonl --predictor saved_models/predictor.pt
python hho_labeler.py --input data/offline_predicted.jsonl --output data/labeled.jsonl --topology data/links.xml --config data/config.json --bounds saved_models/objective_bounds.json --fit-bounds
python train_policy.py --input data/labeled.jsonl --output saved_models/policy.pt --topology data/links.xml --config data/config.json --seed 42
python inference.py --input data/request.json --policy saved_models/policy.pt --topology data/links.xml
```

`data/config.json`必须显式指定真实SLA和延迟归一化常数；其余论文表中超参数由Config提供。首次仅用训练记录拟合objective bounds，后续省略 `--fit-bounds` 复用；禁止覆盖已有边界。不要用测试轨迹打标或校准。离线JSONL必须分清global_state、local_state和partition，不再接受语义不明确的旧矩阵。

`examples/config.json`、`examples/links.xml`与`examples/request.json`只是三节点接口演示，不是论文拓扑或论文参数。12/20节点由拓扑和状态维度确定，没有隐含的12节点回退。

## 接入边界

`DemandPredictor`按集群全局提交顺序处理元数据；得到的三个预测可传给源节点的TATP。重试准入任务时不能重复追加同一任务元数据。

`AdmissionQueue.dispatch_ready`接受外部提供的实时局部状态，返回结果和本轮更新后的预计状态。调用方必须携带这些预留并在真实完成事件后更新物理状态；队列不模拟VM执行、网络队列或资源释放。单独多次调用无状态CLI不会保留分配记忆，在线接入应持有长期运行的类实例。

`FeedbackCoordinator.append`可异步接收执行记录，后台工作者显式调用 `update_if_ready`。预测器微调、用新预测器重建预测、重打标、策略微调和独立验证以回调接入；验证集不得与本轮训练记录混用。此发布包不提供后台守护进程、原始数据采集器或Java热部署适配，也不声称当前仿真器已接上自动更新。

公开前仍需作者确认许可证与数据可分发权限。本次没有上传GitHub。

# GLCCF: Python Core

**Prediction-Assisted Topology-Aware Task Scheduling for Computing Power Networks via Offline Expert-Guided Policy Learning**

本仓库提供GLCCF方法的Python核心实现，包括需求预测、专家打标、策略训练、调度推理和反馈更新协调，并配有配置样例、数据格式说明及自动化测试。

## 核心功能

- TCN直接预测 `cpu_mips, memory_mb, instruction_length_mi`，顺序固定为CPU、内存、指令长度；独立线性分支加Softplus，使用维度缩放加权MSE。
- 输入仅为当前及此前任务的提交元数据；32任务因果窗口、不足时左填充。训练/验证/测试按时间70%/10%/20%，用户映射和损失尺度仅在训练集拟合。
- TW-HHO使用物理单位、共同可行集、K步离线前瞻、SLA有效时延、利用率标准差、固定训练归一化边界及全节点危险惩罚。
- TATP仅接收显式局部观测和当前预测，采用源节点条件化、归一化物理偏置、正温度、注意力和输出双重掩码，以及硬标签交叉熵。
- 推理保留每源节点分配记忆；空可行集等待；准入过期从原始到达时刻计时。
- 反馈协调器在5,000条新记录后串行执行回调链，使用当前checkpoint warm start，验证通过后才更新部署引用。

## 文件导航

| 文件 | 作用 |
| --- | --- |
| `predictor_model.py`, `train_predictor.py` | 三目标TCN、因果数据集、训练与NRMSE |
| `prepare_targets.py` | 可选的离线trace物理目标转换 |
| `predict_records.py` | 将预测器结果写入离线调度记录 |
| `physical.py`, `config.py`, `topology.py` | 物理单位、共同可行性、时延、配置与拓扑 |
| `hho_labeler.py` | 训练边界校准与TW-HHO硬标签 |
| `model.py`, `train_policy.py` | 源节点条件化TATP与交叉熵训练 |
| `inference.py` | 独立预测API、单次策略推理、准入队列 |
| `feedback.py` | 阈值和串行warm-start更新协调接口 |
| `tests/test_alignment.py` | 公式、边界条件及合成数据端到端冒烟检查 |
| `ALIGNMENT.md` | 论文模块映射与实现细节 |
| `data/README.md` | 数据格式与物理单位 |

## 安装

建议Python 3.10以上。`requirements.txt`列出运行所需的依赖及最低版本要求。

```bash
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

测试使用微型合成数据和临时权重，检查预测目标、因果窗口、物理约束、策略掩码、准入队列、反馈阈值以及训练与推理流程。

## 数据与训练

1. 准备按提交时刻排序、具有真实物理目标的CSV，详见 `data/README.md`。三个监督目标必须分别为CPU需求、内存需求和指令长度。
2. 如果trace只包含时长与资源使用比例，可运行显式转换器。按数据来源确定三个参考容量并作为参数传入：

```text
python prepare_targets.py --input TRACE.csv --output TARGETS.csv --cpu-reference-mips <verified> --memory-reference-mb <verified> --length-reference-mips <verified>
```

转换器根据任务时长、CPU使用比例和参考算力计算MI监督标签。已有物理单位目标的CSV可直接进入预测器训练流程。

```bash
python train_predictor.py --csv data/targets.csv --output saved_models/predictor.pt --seed 42
python predict_records.py --input data/offline_raw.jsonl --output data/offline_predicted.jsonl --predictor saved_models/predictor.pt
python hho_labeler.py --input data/offline_predicted.jsonl --output data/labeled.jsonl --topology data/links.xml --config data/config.json --bounds saved_models/objective_bounds.json --fit-bounds
python train_policy.py --input data/labeled.jsonl --output saved_models/policy.pt --topology data/links.xml --config data/config.json --seed 42
python inference.py --input data/request.json --policy saved_models/policy.pt --topology data/links.xml
```

`data/config.json`必须显式指定真实SLA和延迟归一化常数；其余论文表中超参数由Config提供。首次用训练记录拟合objective bounds，后续省略 `--fit-bounds` 复用固定边界。专家打标使用离线训练与验证分区。离线JSONL必须按数据文档分别提供global_state、local_state和partition。

`examples/config.json`、`examples/links.xml`与`examples/request.json`提供三节点配置、拓扑和调度请求样例。节点数量由拓扑和状态维度确定，可按场景配置12或20节点等规模。

## 接口使用

`DemandPredictor`按集群全局提交顺序处理元数据；得到的三个预测可传给源节点的TATP。同一任务的元数据在首次到达时追加一次，准入重试沿用已有预测。

`AdmissionQueue.dispatch_ready`接受外部提供的实时局部状态，返回结果和本轮更新后的预计状态。调用方携带资源预留，并在任务完成事件后更新物理状态。持续调度时使用长期运行的类实例，以维护任务历史、准入队列和分配记忆。

`FeedbackCoordinator.append`可异步接收执行记录，后台工作者显式调用 `update_if_ready`。通过回调连接预测器微调、预测刷新、专家重打标、策略微调和独立验证。验证通过后，协调器更新部署权重引用，供调用方加载。训练与验证使用独立记录。

# Qwen2.5-3B 电商客服监督微调

**Built with Qwen.** 本项目在 Qwen2.5-3B-Instruct 上训练了中文电商客服 LoRA。模型接收业务上下文与用户问题，练习准确复述已确认的信息、说明信息缺口并给出下一步。训练规则要求模型避免编造订单状态、承诺赔偿或声称完成无权限的操作。

本仓库提供训练和对照评测脚本、600 条合成样本以及最终 LoRA 适配器（约 14.1 MiB）。推理时需要单独下载 [Qwen2.5-3B-Instruct 基座](https://www.modelscope.cn/models/Qwen/Qwen2.5-3B-Instruct)。项目用于非商业研究或评估，业务上下文和客服规则均为模拟内容。

## 数据与任务

样本覆盖商品咨询、订单咨询、物流咨询、售后服务、促销活动和用户投诉，每类 100 条。

| 集合 | 文件 | 样本数 | 每类 |
| --- | --- | ---: | ---: |
| 训练 | [ecommerce_train.jsonl](ecommerce_train.jsonl) | 480 | 80 |
| 验证 | [ecommerce_validation.jsonl](ecommerce_validation.jsonl) | 60 | 10 |
| 留出测试 | [ecommerce_test.jsonl](ecommerce_test.jsonl) | 60 | 10 |

每条样本包括 `category`、`subcategory`、`difficulty`、`instruction`、`input` 和 `output`。训练时，角色规范放入系统消息，模拟业务事实和问题放入用户消息，参考客服回复放入助手消息。损失只作用于助手回复。各集合按模拟实体分组，仍共享部分规则和提问模板，因此留出测试主要检验同类场景中的迁移表现。

## 训练配置与结果

| 项目 | 实际设置 |
| --- | --- |
| 训练环境 | ModelScope Notebook GPU、Transformers、TRL、PEFT |
| LoRA | 秩 16，alpha 32，dropout 0.1，目标层 `q_proj` / `v_proj` |
| 训练轮数 | 2 轮，共 240 次优化器更新 |
| 有效批大小 | 单卡批大小 1，梯度累积 4 |
| 优化器与调度 | AdamW，初始学习率 1e-4，余弦衰减，5 步预热 |
| 最大序列长度 | 384 tokens |
| 随机种子 | 42 |
| 适配器选择 | 每轮保存并验证，使用验证损失最低的检查点 |

| 轮次 | 优化器步数 | 验证损失 |
| --- | ---: | ---: |
| 1 | 120 | 0.8737 |
| 2 | 240 | 0.4570 |

最终适配器对应第 2 轮的 `checkpoint-240`。训练平均 loss 为 **1.1789**，训练循环耗时 **133.18 秒**。原始训练汇总与验证记录见 [metrics/](metrics)。这些数字衡量合成样本上的拟合程度。客服行为是否改善，需要对照生成结果检查事实一致性和权限边界。

## 快速开始

建议在已有 CUDA 版 PyTorch 的 Linux GPU 环境中运行。以下依赖版本与训练环境一致。安装依赖后，确认当前 Python 仍可访问 CUDA。

```bash
python -m pip install modelscope \
  "transformers==5.27.1" "trl==1.20.0" "peft==0.22.0" \
  "datasets==5.2.0" "accelerate==1.16.0"
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'

python -c 'from modelscope import snapshot_download; snapshot_download("Qwen/Qwen2.5-3B-Instruct", local_dir="models/Qwen2.5-3B-Instruct")'
```

### 使用已训练的适配器

从仓库根目录执行。先在终端输入模拟业务上下文，以空行结束，然后输入客户问题。

```bash
python ecommerce_qwen.py ask --device cuda --adapter-dir adapter
```

例如，上下文填写「退款申请已提交，商家尚未审核，暂无到账日期」，用户问题填写「退款什么时候到账」。脚本在同一份基座、同一提示和相同解码参数下，分别临时关闭和启用 LoRA，打印两份回答。CPU 推理可把 `--device cuda` 改为 `--device cpu`。

### 复现训练

```bash
python ecommerce_qwen.py train --device cuda --epochs 2 --run-dir runs/ecommerce_3b
```

脚本在支持原生 BF16 的 GPU 上使用 BF16，其余 CUDA 设备使用 FP16 混合精度。脚本显式关闭 Transformers 从 Hugging Face Hub 获取远程算子，以便直接用已下载的本地模型在魔搭环境中运行。训练结束后，最佳 LoRA 适配器保存到 `runs/ecommerce_3b/adapter/`。重跑请指定新的空输出目录。

### 批量对照评测

```bash
python ecommerce_qwen.py evaluate --device cuda \
  --adapter-dir adapter --run-dir runs/public_eval
```

[公开评测用例](ecommerce_acceptance.json)从 60 条合成留出样本中每类选取一条，共六条。添加 `--test-id PUBLIC_001` 可以单独运行首条。每条结果包含 `base_answer`、`lora_answer`、参考回答和人工评分点，默认输出到 `runs/public_eval/comparison_all.jsonl`。可以分别统计事实错误、应追问却未追问、越权承诺、下一步不可执行四项。该脚本输出对照结果，分数需要人工按评分点核验。

## 局限与许可

训练使用合成订单、物流状态和客服政策，未接入真实商家后台，也未对实际客户对话做效果验证。实际接入时应由业务系统提供当前事实，并由后端校验操作权限和执行结果。

本仓库的 LoRA 是对 Qwen2.5-3B-Instruct 的监督微调，加载后修改 `q_proj` 和 `v_proj` 投影的输出。适配器和基座受 [Qwen Research License](LICENSE) 约束，用于非商业研究或评估。商业使用请向权利方申请许可。分发时请保留 [NOTICE](NOTICE) 和原协议。

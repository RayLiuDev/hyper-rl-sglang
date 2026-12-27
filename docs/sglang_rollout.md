# SGLang 接入文档

首个配方使用单机 16 张 Ascend NPU 和完整 Qwen3-30B-A3B。该路径处于实验阶段，尚未在 NPU 上验收。
架构方面，训练沿用 HyperParallel 的 DP Shard 8、TP 2、EP 8、EDP Shard 2。每个训练 DP 组的 TP rank 0。推理侧管理一个独立的 SGLang TP 2 进程组，共 8 个本机服务。

## 相关说明

- 本运行环境目前在内部镜像实施，安装固定的 HyperParallel 官方 wheel、匹配的 CANN、Torch 和 torch_npu。
- 原镜像仅支持VLLM推理，该环境在原镜像基础上在独立推理环境中安装兼容 Ascend 的 SGLang（v0.5.21 ）、sgl-kernel-npu、safetensors。
- 模型使用：HF模型含 config.json、tokenizer、model.safetensors.index.json 和全部原始分片的。
- 数据集使用：GSM8K需包含 train.parquet 和 test.parquet，使用 prompt、extra_info 字段。
- 服务端口： HTTP 端口为 30000、30100 至 30700。每个副本独占 100 个 HCCL 端口，合计 62000–62799。启动器默认训练通信端口为 64600–64799。更换范围时请保持隔离。
- 系统启动与环境变量：训练由 `torch.distributed.run` 启动。客户端启动 SGLang 前会清除训练侧的 `RANK`、`MASTER_*`及全部 `TORCHELASTIC_*` 环境变量，并重新设置环境变量，避免环境变量污染。
- 权重更新：每步写入全量权重，新旧两版短暂共存，按 BF16 约 60 GB/版估算，至少预留两版空间并留出余量。实际使用量随 Actor 参数类型变化，另需考虑训练检查点和日志。

## 准备环境

当前已在一台单机910C 16 卡 Linux 主机上开展验证，2步全流程测试通过，日志参数正常。本测试环境搭建如下：

1. 在目标容器中准备独立的推理 Python 环境和对应 CANN。**不要下载其他版本 CANN，也不要降级现有 CANN**。本项目统一使用源码目录 `/runtime/sources/sglang-0.5.21`，并基于现有 CANN 9.2.1 从`/runtime/sources/sgl-kernel-npu` 源码编译算子包：`python3 setup.py --arch-version 2201`。
2. 设置 HYPER_RL_SGLANG_PYTHON 为推理环境的 Python 路径或可执行包装脚本路径。

```bash
#!/usr/bin/env bash
set -eo pipefail
unset PYTHONHOME PYTHONPATH CONDA_PREFIX VIRTUAL_ENV ASCEND_HOME_PATH ASCEND_OPP_PATH
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver
source /opt/inference/ascend-toolkit/set_env.sh
exec /your_venv_path/venv/bin/python "$@"
```

注意本次没有在[SGLang v0.5.21 的官方环境](https://github.com/sgl-project/sglang/blob/v0.5.21/docker/npu.Dockerfile)开展验证。

## 测试运行

在已准备 16 张可见 NPU、完整 Qwen3-30B-A3B 和 GSM8K parquet 的 Linux 训练环境中执行。先将 `HYPER_RL_SGLANG_PYTHON` 设为推理环境 Python 或包装脚本的绝对路径，再按实际模型、数据和结果目录替换下面命令中的路径。示例从当前目录的上一级定位启动脚本，结果写入 `../results`。启动器默认跑 2 步，每次在结果目录下新建 `sglang-2step-<时间戳>`，保存 `launcher.log`、`train.log`、`run-info.txt`、`resources.log` 和 `sglang/` 服务日志。示例里的 `--data.prompt_column=question` 与 `--data.answer_column=answer` 用于匹配当前数据列名；若数据仍使用配方默认的 `prompt`、`extra_info`，可去掉这两项覆盖。

```bash
source ./runtime/venv/bin/activate
GSM8K_MODEL=/workspace/model/Qwen3-30B-A3B \
GSM8K_DATA=/workspace/data/gsm8k \
GSM8K_RESULTS=./results \
bash ./examples/gsm8k/scripts/run_qwen3_moe_16npu-sglang.sh 2 \
  --data.prompt_column=question \
  --data.answer_column=answer
```

## 当前配方限制

只支持单轮内部环境、规则奖励、同步 GRPO 和磁盘发布。暂不支持异步、分离部署、R3、Unified 和蒸馏。
需要在目标环境验证内存池的实际释放量、HCCL 集合通信、MoE 权重更新数值、第二步采样版本及训练稳定性。
两步运行只能验证链路，学习效果需另看同题奖励差异、梯度和独立评估。

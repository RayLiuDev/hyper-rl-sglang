# 多机启动四文件（可合入版）

本目录是把 v41-flash 实验中的多机启动代码，按 `hyper_rl` 仓库的打包约定整理后的
可合入文件树。原始版本保留在 `_originals/` 下（行为等价，含本环境硬编码）。

## 目录结构

```text
hyper_rl/launcher/
├── __init__.py            # 子包说明
├── launch_multinode.py    # 启动器：Ray 逐节点起 torchrun 端点
├── multinode_entry.py     # torchrun 入口：install() 后调 hyper_rl.cli.main
├── multinode_patch.py     # 运行时适配层（校验/拓扑/屏障/服务启动细节）
└── tcp_proxy.py           # relay 拓扑的 loopback TCP 中继
```

放在 `hyper_rl/launcher/` 而不是仓库根/`scripts/`：`pyproject.toml` 只打包
`hyper_rl` 与 `hyper_rl.*`，只有放进包内才能随 wheel 安装到每个节点；torchrun
`--module hyper_rl.launcher.multinode_entry` 因此无需 repo checkout 或 PYTHONPATH 注入。

## 相对原始版本的改动

1. **`multinode_entry.py`**：去掉 `REPO_ROOT=/home/hyper-rl-v41/...` 硬编码与
   `runpy` 调用，改为 `install()` 后直接 `from hyper_rl.cli import main; main()`
   （上游 `scripts/train_rl.py` 同款语义：sys.argv 里的 config + overrides 原样透传）。
2. **`launch_multinode.py`** 参数化：
   - 新增 `--workdir`（torchrun cwd、`runs/`、日志的根目录，默认 cwd）；
   - 新增 `--master-addr`（缺省取 `HYPER_RL_MASTER_ADDR`，再缺省取本机首 IP），
     移除 `/home/rl/masterip-ray.bin` 硬编码；
   - 新增 `--resource-prefix`（默认 `rl_node_`），placement 校验与资源申请跟随；
   - `--config` 改为必填（去掉 `config_8x8.yaml` 环境相关默认）；
   - 默认 `--module hyper_rl.launcher.multinode_entry`；
   - tcp_proxy 改为 `python -m hyper_rl.launcher.tcp_proxy` 启动；
   - cleanup 模式改为模块名（`hyper_rl.launcher.*`），移除实验目录绝对路径与
     vLLM serve 路径模式（cluster 模式的服务是外部所有，trainer 清理不应动它）；
   - 不再注入 PYTHONPATH（wheel 安装即可导入包）；
   - CANN `set_env.sh` 变为存在才 source（非 Ascend 环境直接 exec）。
3. **`multinode_patch.py`**：
   - barrier 目录由 `/home/rl/v41-flash/runs/.barrier` 改为
     `HX_BARRIER_DIR` → `HYPER_RL_FAILURE_DIR/.barrier` → 本地临时目录 三级回退；
   - 文件头 docstring 更新。
   - 其余补丁语义不变（含 cluster/disjoint 校验放行、拓扑解析、IPC 作用域、
     服务启动参数覆盖、Host Engram 接线与 optimizer 非有限安全闸）。
4. **`tcp_proxy.py`**：仅更新 docstring（模块调用方式），实现不变。

## 使用方式

```bash
# cluster 部署（外部 8 节点 vLLM 服务，直连，无 relay）
python -m hyper_rl.launcher.launch_multinode \
  --nodes 8 --nproc 8 --device-base 8 --no-relay \
  --config config.yaml --run-id demo-001 --train.max_steps=100

# colocated 单节点服务 + 多机 trainer（默认带 relay）
python -m hyper_rl.launcher.launch_multinode \
  --nodes 8 --nproc 8 --config config.yaml --run-id demo-001
```

环境契约

- 每个节点需在 Ray 中注册 `<resource-prefix><rank>` 自定义资源，且本 launcher
  以 `ray.init(address="auto")` 连接现有集群；
- 各节点共享一个可写文件系统目录（run 日志 + barrier rendezvous）；
- 每节点 NPU 数 ≥ `--nproc`，trainer 使用 `--device-base..--device-base+nproc-1`；
- `HX_*` 环境变量语义保持不变（`HX_MULTINODE`/`HX_BARRIER_TOKEN` 由 launcher 注入，
  `HX_FREEZE_PATTERNS`、`HX_MODEL_INIT_DTYPE` 等由用户按需设置，launcher 转发）。

## SGLang V4-P0 原生入口

使用 `hyper_rl.launcher.sglang_native`。每个作业节点各启动一次，首节点额外管理 CPU 控制进程。
入口读取与训练相同的 YAML 和覆盖项，注册完成后逐节点启动 torchrun。此入口不使用 Ray、
`multinode_patch` 或 vLLM relay。原有 Ray 启动器没有接管这套控制协议。
单机也可用现有 `examples/gsm8k/scripts/run_qwen3_moe_16npu-sglang.sh`，该脚本继续采集资源和训练日志。

| 部署 | 传给 `--layout` 的清单 | 训练配方 |
| --- | --- | --- |
| 单机 16 卡 | `examples/gsm8k/configs/sglang_1x16.json` | `examples/gsm8k/configs/qwen3_30b_a3b_gsm8k_sglang_16npu.yaml` |
| 双机各 8 卡 | `examples/gsm8k/configs/sglang_2x8.json` | 同一配方，保持 DP8、TP2、CP1、PP1 |

清单按节点号列出物理卡号，每连续两卡组成一个实例。各节点的 `ASCEND_RT_VISIBLE_DEVICES` 必须与本行顺序一致。
可按实际分配另存清单。省略清单仅适用于单机。准备以下环境后，在各节点用相同参数执行。

- 设置本节点的 `NODE_RANK`（从 0 开始）、`HYPER_RL_SGLANG_PYTHON`（推理环境解释器或包装脚本绝对路径）、
  训练专用的 `HCCL_IF_BASE_PORT` 和 `HCCL_NPU_SOCKET_PORT_RANGE`（单个闭区间，基址须在区间内）。可设置节点独立的 `HYPER_RL_SGLANG_LOG_DIR`。
- 双机需统一 `MASTER_ADDR`（可绑定到首节点且其他节点可达）、`MASTER_PORT`、`HYPER_RL_SGLANG_CONTROL_PORT`。
  控制端口、训练通信范围和配方指定的推理 HTTP、HCCL 范围必须分开。数据仅走节点内回环。
- 双机由作业系统生成一次唯一 `HYPER_RL_SGLANG_CONTROL_JOB` 和随机 `HYPER_RL_SGLANG_CONTROL_TOKEN`
  （建议 32 字节随机数的十六进制编码），以 Secret 分发至本作业节点。单机自动生成。
  控制接口使用 HTTP JSON 和按作业、角色及节点派生的 Bearer 凭据，不提供 TLS，仅可在隔离可信作业网络内使用。
  各节点 Launcher 持有根密钥，必须互信。训练协调凭据仅向首节点本次 torchrun 的 Rank 0 发放。
- 使用 Linux 同一节点内的 PID 和网络命名空间，允许同 UID 访问本作业的 `/proc` 进程信息、fd、TCP 表、
  Unix 抽象套接字及 `PR_SET_CHILD_SUBREAPER`。每个受管进程有独立回收进程，Launcher 退出后由管道 EOF 触发清理。
  Pod 需有能回收孤儿进程的 init，保留充足的终止宽限期，并由作业系统在节点失联时清理整个作业。
- 预建各节点同路径可读的共享快照目录，首节点可写，保持相同 UID。预留两份完整权重、临时空间和独立的检查点空间。
  各节点需有同一份带索引的 Qwen3-30B-A3B、GSM8K parquet、训练环境和 SGLang 0.5.21 Ascend 环境。
  各节点的解析后配方、部署清单、模式、通信端口、原始索引、配置和所有分片内容须一致。注册和每次加载都会流式校验文件。
  对齐网卡和数据列名。长控制请求和生成期间训练主线程定期同步，训练集合通信超时仍须覆盖单桶聚合和写盘。

```bash
recipe=examples/gsm8k/configs/qwen3_30b_a3b_gsm8k_sglang_16npu.yaml
args=("$recipe" --layout "$SGLANG_LAYOUT"
      "--model.weights_path=$GSM8K_MODEL" "--model.tokenizer_path=$GSM8K_MODEL"
      "--data.train_path=$GSM8K_DATA/train.parquet" "--data.test_path=$GSM8K_DATA/test.parquet"
      "--train.checkpoint.output_dir=$GSM8K_RESULTS/checkpoints"
      "--rollout.sglang.weight_sync.staging_dir=$SGLANG_STAGING")
# 独立服务验收，仅在设备空闲时执行
python -m hyper_rl.launcher.sglang_native "${args[@]}" --probe
# 独立验收退出并为训练作业换用新的作业标识和令牌后执行
python -m hyper_rl.launcher.sglang_native "${args[@]}"
```

`--probe` 会启动全部实例，验证短生成、释放、同版本恢复和关闭。训练模式等待训练组完成卸载才启动服务。
配置的 `startup_timeout` 限制注册等待和集群加载，`request_timeout` 限制生成、释放或关闭。
Launcher 每约半秒轮询，控制进程按 30 秒失联判定作业失败。故障后按作业日志核对各节点进程组、端口和快照。
确认没有读者后再处理保留目录。恢复训练从持久检查点重新发布。

### 集群验证输入

`tests/st/test_sglang_native.py` 的 CPU 多进程用例需要 Linux、可执行临时目录、项目测试依赖、支持 Gloo 的
PyTorch、四个本地进程和空闲的配方端口。故障注入只针对用例创建的进程，包括释放期间终止和强杀。
NPU 用例在每台节点上按相同顺序单独选择，禁用并发调度。设置 `RL_ST_SGLANG=1`、
`RL_ST_SGLANG_LAYOUT`、`RL_ST_SGLANG_OUTPUT`（全新共享目录）、`RL_ST_TIMEOUT`（每次作业秒数）及上述节点环境。
`RL_ST_SGLANG_CONFIG` 可替换默认配方，`RL_ST_SGLANG_OVERRIDES` 为 JSON 字符串数组，按上例传入路径和列名覆盖。
每个用例保留节点日志、服务日志和适用的检查点。单独采集各节点显存曲线及软硬件版本，核对阶段日志和退出后的资源。

测试专用入口 `tests.st._sglang_audit` 在每次发布后、卸载前重新读取 Actor 参数，逐张量核对快照。
需为这次额外的权重聚合和共享盘读取留出时间。`test_fixed_evaluation` 需要 `RL_ST_SGLANG_REFERENCE` 指向事先确认的 JSON 基线。固定模型、数据顺序、采样及软件版本。
`seed` 为采样种子，`sha256` 为两次按发布端张量顺序计算的参考指纹列表，`metrics` 包含
`train/gradient_norm`、`train/total_loss`、`validation/accuracy` 各自按时间排序的参考值列表，
`probes` 以版本字符串 0、1、2 为键保存短生成 `tokens` 与 `logprobs`，
`atol` 分别为上述三个指标及 `logprobs` 指定绝对容差。缺少基线时跳过该项。两次重复短流程不能替代收敛或长稳验收。

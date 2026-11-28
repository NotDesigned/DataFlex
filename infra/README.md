# OSS / CPFS 资产准备

这套实验把 OSS 当作不可变的长期资产库，把 CPFS 当作训练时的共享高速工作区。训练 worker 不直接通过 OSS 或 `s3fs` 做高频随机读取；启动前先把固定版本的数据、tokenized snapshot 和需要的 checkpoint 放到 CPFS。四个 node 必须看到相同的 CPFS 路径。

## 1. 资产版本和目录

先固定一个版本名，例如 `slimpajama-100b-v1`。OSS 使用版本化 prefix，不覆盖已有对象：

```text
oss://<bucket>/dataflex/qwen25-0.5b/slimpajama-100b-v1/
├── raw/
│   ├── common_crawl/part-*.parquet
│   ├── c4/part-*.parquet
│   ├── stackexchange/part-*.parquet
│   ├── wikipedia/part-*.parquet
│   ├── github/part-*.parquet
│   ├── arxiv/part-*.parquet
│   ├── book/part-*.parquet
│   └── dataset_info.json
├── manifests/
│   ├── raw.json
│   ├── tokenized.json
│   └── checkpoints/*.json
├── tokenized/qwen25-0.5b-c2048-v1/
├── models/qwen25-0.5b-from-scratch/
├── checkpoints/
│   ├── doremi/step1/reference/
│   ├── doremi/step2/
│   ├── doremi/step3/final/
│   └── odm/final/
└── results/
```

CPFS 使用相同的相对布局，例如：

```text
/cpfs/dataflex/qwen25-0.5b/slimpajama-100b-v1/
├── raw/
├── tokenized/qwen25-0.5b-c2048-v1/
├── models/qwen25-0.5b-from-scratch/
├── checkpoints/
└── results/
```

`raw/` 下的每个 domain 可以包含多个同类型 Parquet 分片，列中至少有一个 `text` 字段。Parquet 内部使用 Zstandard 压缩，避免把 `.jsonl.zst` 直接交给 LlamaFactory：当前 loader 按扩展名识别 `json/jsonl/parquet/arrow/csv/txt`，不会把 `.zst` 当成可读数据集。若必须用 JSONL，请使用未压缩的 `.jsonl` 分片。`infra/slimpajama_dataset_info.json` 已经把七个 domain 注册成 DataFlex/LlamaFactory 可读的数据集名称。七个名称的顺序必须保持为：

```text
slimpajama_common_crawl, slimpajama_c4, slimpajama_stackexchange,
slimpajama_wikipedia, slimpajama_github, slimpajama_arxiv, slimpajama_book
```

这和 `init_mixture_proportions`、DoReMi/ODM 权重向量按位置对齐。不要按目录名重新排序，也不要在不同 stage 使用不同顺序。

七域配置不能沿用 smoke run 的 `[0.5, 0.5]`：静态 baseline 应从发布 manifest 中的七域 token 计数计算自然比例；DoReMi Step 1 若按算法协议做 reference，使用明确记录的 uniform 七域比例；ODM 的初始比例也要在实验表中单独记录。比例向量和 token-count manifest 一起归档。

## 2. 数据准备顺序

1. 从 SlimPajama 固定一个 revision，按七个 domain 导出为 Parquet 分片到 `raw/<domain>/`。不要在训练 worker 中临时从 Hub 流式拉取。当前环境查询 `cerebras/SlimPajama-627B` 返回 dataset not found；可核验的镜像 `AlppAI/SlimPajama-chunked` 的 revision 是 `ad5a9f85ce0fa397f8167dd6dede38703a33b9e8`，其记录带有 `meta.redpajama_set_name`，可以据此拆成七个 domain。正式实验应把实际采用的来源和 revision 写进 `raw.json`，不要无记录地替换数据源。
2. 为每个分片记录来源 revision、原始字节数、压缩格式和 SHA-256。把 `infra/slimpajama_dataset_info.json` 复制为 CPFS `raw/dataset_info.json`，或合并到已有的 `dataset_info.json`。
3. 用 DataFlex 在 CPFS 上第一次生成 tokenized snapshot。配置中设置：

   ```yaml
   dataset: slimpajama_common_crawl,slimpajama_c4,slimpajama_stackexchange,slimpajama_wikipedia,slimpajama_github,slimpajama_arxiv,slimpajama_book
   dataset_dir: /cpfs/dataflex/qwen25-0.5b/slimpajama-100b-v1/raw
   tokenized_path: /cpfs/dataflex/qwen25-0.5b/slimpajama-100b-v1/tokenized/qwen25-0.5b-c2048-v1
   data_shared_file_system: true
   cutoff_len: 2048
   ```

   首次运行必须让 `tokenized_path` 不存在；完成后应有 `dataflex_tokenized.json`、`domains/0` 到 `domains/6`，以及可选的 `eval/`。后续四个 node 直接读取这个 snapshot，不要再次 tokenization。
4. 对 raw 和 tokenized 目录生成 manifest，再把同一份内容归档到 OSS。tokenized snapshot 是训练输入的一部分，不能只保存 raw 数据。

正式训练时，所有 config 都应把 `max_samples` 去掉或设为 `null`，并把 `cutoff_len`、`tokenized_path` 和七域 `dataset` 列表固定下来。`tokenized_path` 一旦生成，不能在不同 stage 之间复用不同 tokenizer、顺序或 cutoff 的 snapshot。

本仓库的 manifest 工具不依赖云厂商：

```bash
python tools/build_asset_manifest.py \
  --root /cpfs/dataflex/qwen25-0.5b/slimpajama-100b-v1 \
  --output /cpfs/dataflex/qwen25-0.5b/slimpajama-100b-v1/manifests/assets.json

python tools/verify_asset_manifest.py \
  --root /cpfs/dataflex/qwen25-0.5b/slimpajama-100b-v1 \
  --manifest /cpfs/dataflex/qwen25-0.5b/slimpajama-100b-v1/manifests/assets.json
```

对 100B-token 语料做 SHA-256 会花时间，但只应在版本发布和 OSS→CPFS 同步后各做一次。临时盘检查可以先加 `--no-sha256`/`--no-hash`，不能把无 hash 的清单当成最终发布清单。

## 3. 模型和 checkpoint

当前实验按 DataFlow README 的 baseline 采用 Qwen2.5-0.5B 从头训练。仓库现有的 `models/Qwen2.5-0.5B` 目录包含一个 943MB 的预训练 `model.safetensors`；它可以继续作为 `model_name_or_path` 的配置/tokenizer 来源，但配置必须显式写 `train_from_scratch: true`，这样 LlamaFactory 会调用 `from_config` 随机初始化并忽略该权重。不要把现有 smoke checkpoint 当作论文 reference，它们是在旧配置下产生的，必须在修正后的配置上重跑。

初始化目录至少需要模型配置和 tokenizer：

```text
models/qwen25-0.5b-from-scratch/
├── config.json
├── tokenizer.json
├── tokenizer_config.json
├── vocab.json
└── generation_config.json
```

可以从仓库里现有的 Qwen 目录导出一个不含权重的初始化目录：

```bash
python tools/export_scratch_init.py \
  --source models/Qwen2.5-0.5B \
  --output /cpfs/dataflex/qwen25-0.5b/slimpajama-100b-v1/models/qwen25-0.5b-from-scratch
```

不要把这个目录和“已经训练过的权重”混用。DoReMi 的阶段依赖如下：

```text
Step 1: 静态均匀混合训练
  -> checkpoints/doremi/step1/reference/checkpoint-<step>/model.safetensors
Step 2: 读取 Step 1 reference，动态更新 domain 权重
  -> checkpoints/doremi/step2/doremi_weights.jsonl
  -> checkpoints/doremi/step2/doremi_average_weights.json
Step 3: 用 average_weights 固定比例训练最终模型
  -> checkpoints/doremi/step3/final/
```

Step 2 的 `reference_model_path` 必须指向 CPFS 上的 Step 1 checkpoint；不能指向某个 node 的本地磁盘。Step 3 的 `init_mixture_proportions` 要从 Step 2 的 `doremi_average_weights.json` 生成，不能继续使用 smoke config 中的 `[0.5, 0.5]`。

ODM 不需要 reference model，但要保存 `odm_weights.jsonl` 和最终 checkpoint：

```text
checkpoints/odm/final/
├── model.safetensors
├── config.json
├── tokenizer.json
├── tokenizer_config.json
├── trainer_state.json
└── odm_weights.jsonl
```

如果只把 checkpoint 当作 DoReMi reference，`save_only_model: true` 可以节省空间；如果希望云任务中断后从同一个 global step 继续，必须使用 `save_only_model: false`，保留 optimizer、scheduler、RNG 和 `trainer_state.json`。最终发布目录至少要有 safetensors、config、tokenizer、训练配置、数据 manifest 指纹和 checkpoint manifest。

每个 checkpoint manifest 至少记录：

```json
{
  "run_id": "doremi-step1-qwen25-0.5b-100b-v1",
  "data_version": "slimpajama-100b-v1",
  "tokenized_fingerprint": "...",
  "model_init": "qwen25-0.5b-from-scratch",
  "global_step": 12345,
  "tokens_seen": 30000000000,
  "world_size": 16,
  "cutoff_len": 2048,
  "git_commit": "...",
  "image_digest": "sha256:..."
}
```

## 4. OSS → CPFS 的发布规则

- OSS 是不可变源；每个 `data_version`、tokenizer/cutoff、模型初始化和训练 stage 使用新的 prefix。
- CPFS 是可写工作区。训练前由一个准备步骤完成 OSS→CPFS，完成后所有 node 做 manifest 校验，再启动 `torchrun`。
- 数据和 reference checkpoint 在训练期间挂载为只读；只有 `results/`、当前 output checkpoint 和日志可写。
- 多 node 任务不要让每个 rank 各自从 OSS 下载一份。由准备步骤下载一次到共享 CPFS；必要时再用每 node 本地 NVMe 做只读 cache。
- Docker 镜像只放代码、依赖、启动脚本和评测；不要把 100B-token 数据、tokenized Arrow 或 checkpoint 打进镜像。

`ml-exp` 原生客户端已经支持 `data upload`、`data import-oss`、`data publish`、`data list` 和 `data show`。真正上传前还需要云平台给出 project、executor、OSS bucket/prefix 和 CPFS 挂载点；在这些值确定之前不要提交上传，避免把同一批数据重复注册成多个 asset。

## 5. PAI DLC 4 × 4 提交

项目根目录的 `.pai-cli/pai-linux-amd64` 是官方 PAI CLI，凭证仍从
`~/secret/AccessKey` 读取。账号当前可用配置已经探测到：region
`us-southeast-1`、workspace `253`、H200 quota `quota6ansazrfpce`。这个 quota
有 64 张 H200，其中 29 张已经在使用；提交前仍应运行 precheck，让 PAI 再次确认库存和权限。

`pai_job_4x4.yaml` 和 `submit_pai_4x4.sh` 会申请 4 个 worker，每个 worker 4 张
H200、64 CPU、512 GiB 内存和 256 GiB shared memory。H200 类型由
`quota6ansazrfpce` 固定；CreateJob 不接受额外的 `gpu-type` 字段。DLC 调度策略使用
`Auto`，这是该 Lingjun quota 的 CreateJob 取值。DataFlex 的 `dataflex-cli`
会读取 `NNODES=4`、`NPROC_PER_NODE=4` 以及 DLC 注入的 `NODE_RANK`、`MASTER_ADDR`
和 `MASTER_PORT`，再由它自己的 launcher 启动 torchrun。

账号中已发现一套可用的 BMCPFS：文件系统
`bmcpfs-450013d67spyphid5xwud`，VPC `vpc-3uftr9dfv0rd5dtncu784`，挂载域名为
`cpfs-450013d67spyphid5xwud-vpc-hzshve.us-southeast-1.cpfs.aliyuncs.com`。DLC
要求训练任务的 VPC 与 CPFS 一致，所以脚本会自动提交这个 VPC、vSwitch 和安全组。
建议先在 PAI 资产管理中把 CPFS 目录注册成 dataset，再把 dataset ID 传给
`PAI_DATA_SOURCE`；这样由 PAI 管理 access point、挂载权限和版本，避免把 CPFS
内部挂载参数写死在训练命令里。

先只检查请求：

```bash
PAI_IMAGE=registry.example/dataflex:tag \
  ./infra/submit_pai_4x4.sh precheck baseline
```

如果数据已经注册为 PAI data source，加入 `PAI_DATA_SOURCE=<id>`；如果使用 OSS
URI，加入 `PAI_DATA_SOURCE=oss://<bucket>/<prefix>`。提交脚本会自动补上
`oss-<region>-internal.aliyuncs.com` endpoint，也可以直接传完整的内部 endpoint URI。
这些参数只负责把共享资产挂载到
`/mnt/workspace`，不会把数据复制进镜像。确认镜像、数据挂载和 precheck 都成功后，才使用
`submit`；DoReMi 的三个 stage 必须按 `step1 → step2 → step3` 顺序提交，ODM 可以单独提交。

### PAI 闲时资源的 NCCL 配置

在 H200 `AcceptQuotaOverSold` 资源上，PAI 允许 pod 共置；`--allow-nodes` 只能限制候选节点，不能保证一个 pod 占一台物理机。节点绑定在 `AcceptQuotaOverSold` 模式下会被服务拒绝。经过 4 pod × 4 GPU 的实际 `all_reduce` 验证，跨 pod 通信应使用 RDMA/RoCE：

```text
EnableTideResource=true
EnableRDMA=true
NCCL_IB_DISABLE=0
NCCL_P2P_DISABLE=1
NCCL_SHM_DISABLE=1
NCCL_NET=IB
NCCL_IB_HCA=mlx5
NCCL_SOCKET_IFNAME=net0
```

`DataFlex/infra/submit_pai_nccl_diag.sh` 会启动独立的 NCCL `all_reduce` 诊断，不加载模型或数据；只有诊断成功后才应提交正式训练。Smoke 默认使用 v5 bundle，并设置 `DATAFLEX_SKIP_MODEL_SAVE=1`，用于验证训练和通信退出路径。正式训练应清除此变量，让 global rank 0 将模型保存到 CPFS；共享 CPFS 写盘可能比训练 step 慢，需为任务设置足够的运行时限。

### ODM forward 反馈后的 CPU 预取

`DATAFLEX_ODM_FORWARD_PREFETCH=1` 将下一窗口的 ODM 反馈、采样计划生成和
CPU worker 请求提前到当前窗口最后一次 forward 之后，随后执行当前 batch 的
backward/optimizer。下一窗口仍使用这次 forward 的反馈，没有额外一批的策略延迟。
只有数据读取、collation 和 pin-memory 有机会与 backward 重叠；策略计算和计划构建
仍在主线程执行。保留既有窗口边界的 barrier 和 empty-cache 操作。

首版支持单进程或 DDP，要求每进程至多一张 GPU、gradient accumulation=1、
`dataloader_num_workers>0`，并开启 `DATAFLEX_REUSE_MIXTURE_LOADER=1` 和
Accelerate 的 seedable sampler。其他配置明确报错。默认关闭该优化。

实现会直接启动 PyTorch 的 CPU iterator，将任务送到 workers；Accelerate 下次消费
该窗口时领取同一个 iterator，不会再次 reset 并丢弃已预取的数据。后台线程不执行
CUDA 或分布式 collective。对照脚本为 `reports/reproduce_odm_forward_prefetch.sh`，
分开测试 update=1 和 update=10，并按 AB/BA/AB 顺序各重复三次。

本地正确性检查：

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -p 'test_odm_forward_prefetch.py'
OMP_NUM_THREADS=1 .venv/bin/torchrun --standalone --nproc_per_node=2 tests/check_odm_forward_prefetch_distributed.py
```

已完成的云端短测使用 `reports/reproduce_odm_forward_1x4.sh`：单节点 4×H200、
Qwen2.5-0.5B（494,032,768 参数）、2048 tokens、global batch=4、每 rank 4 个
workers；两个预分词 demo 域，每次 100 步、排除前 20 步，每种配置三次。
任务 `dlcn13x8rzr75yzo` 已成功结束并释放资源。两侧均复用 workers，仅切换
forward 后的提前预取；U=1 的吞吐中位数为 27.36→29.70 samples/s（+8.56%），
U=10 为 36.50→37.04（+1.48%）。逐轮配对提升分别为
11.13%/3.87%/6.03% 和 2.30%/0.24%/4.71%，与“吞吐中位数之比”口径不同。
更新边界、反馈计数和同步次数一致，GPU 数值轨迹并非逐位相同；最大训练 loss
差为 6.81e-5，最大策略权重差为 6.53e-4。这是 demo 数据上的速度短测。
完整结果见 `reports/evidence/odm-forward-1x4-v22-summary.json`，校验与资源状态见
`reports/evidence/odm-forward-1x4-v22-validation.json`。

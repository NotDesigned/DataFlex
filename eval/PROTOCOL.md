# DataFlex 动态数据混合解耦评测协议（Evaluation Protocol v2.0）

本协议规定了针对 **DataFlex** 框架中 **Baseline（静态混合）**、**ODM（在线多臂老虎机混合）**、**DoReMi（代理分布鲁棒重加权混合）** 与 **ADO（在线缩放定律自适应混合，ICLR 2025）** 及其系统/算法优化的标准化评测体系。

为确保**重型/未优化的基线变体在无法跑完长程训练或显存受限时，仍能独立完成单步剖析与迭代优化**，本协议将整套管线物理拆分为两个完全独立、可单独执行的子系统：

1. **Module S — 单步性能、延迟与显存微基准管线**（[`run_step_bench.sh`](./run_step_bench.sh) / [`bench_step_pipeline.py`](./bench_step_pipeline.py)）：
   * **零前置等待**：若评测 DoReMi Stage 2 单步性能且未提供预训练 Reference 模型，1 秒内自动生成确定性同构 Reference 权重，无需等待长程 Stage 1 训练；
   * **短窗口零保存**：仅运行短稳态窗口（如 `12–100` 步），跳过模型保存（`DATAFLEX_SKIP_MODEL_SAVE=1`），支持按 `--variants` 或 `--methods` 单独评测任意一个优化点；
   * **故障隔离容错**：默认捕获慢速/高显存变体的 `OOM` 与 `TIMEOUT` 并记录入表，绝不阻塞其余优化变体的跑分对比。
2. **Module Q — 整体留出集困惑度（Held-Out PPL）与效果非退化管线**（[`run_ppl_eval.sh`](./run_ppl_eval.sh) / [`ppl_eval_pipeline.py`](./ppl_eval_pipeline.py) / [`eval_domain_ppl.py`](./eval_domain_ppl.py)）：
   * **支持跳过跑不完的慢速未优化对照**：提供 `--suite optimized` 模式（仅运行优化后高速路径：`Baseline_Static`、`ODM_P0P1_Window_Stream`、`DoReMi Stage 1 → Stage 2 Opt → Stage 3 Final`），以及 `--suite full` 模式（额外包含未优化对照以执行 Track Q1 数值等价门禁审计）；
   * **支持已有检查点独立评估**：任意训练产出的检查点均可直接调用 `eval_domain_ppl.py` 独立测算各域 NLL / PPL。

---

## 1. 解耦双模块架构与阶段流转

```text
                 ┌──► [Module S: run_step_bench.sh]（秒级/分钟级独立运行，支持单变体调优 & OOM/超时隔离）
                 │       ├─ 自动合成同构 Reference（无需等待 Stage-1 收敛）
                 │       ├─ 多轮轮换短窗口稳态测速（Baseline / ODM 梯队 / DoReMi 梯队）
[Stage 0: 数据集 │       └─ 产出 reports_step/step_bench_{summary.json, report.md, report.html}
 防泄漏切分与    ─┤
 分词快照固化]   │
                 └──► [Module Q: run_ppl_eval.sh]（收敛质量与非退化闭环，支持 --suite optimized 跳过慢基线）
                         ├─ 共享 DoReMi Stage-1 Reference 训练
                         ├─ Baseline / ODM / DoReMi Stage-2 → Stage-3 最终模型训练
                         ├─ 独立留出集各域 Token 加权 NLL & PPL 评测（eval_domain_ppl.py）
                         └─ 产出 reports_ppl/ppl_eval_{summary.json, report.md, report.html}
```

### Stage 0：环境锁定与防泄漏数据准备（`eval/prepare_eval_data.py`，由 S/Q 模块自动幂等调用）
* **模型与精度**：`Qwen2.5-0.5B`（约 494M 参数，`train_from_scratch=true`，固定 `seed=42`），`BF16 + TF32`。
* **严格防泄漏切分**：按固定种子将每个数据域 $D_k$ 切分为**互斥的训练集（`*_train.jsonl`）与留出验证集（`*_val.jsonl`）**，并生成带哈希签名的 `eval_data_manifest.json` 与预分词快照 `dataflex_tokenized.json`。

---

## 2. 测量指标体系与精确定义（Metrics Specification）

### 2.1 Module S：单步速度、延迟分布与显存指标（源于 `SteadyStateTimingCallback`）
设总步数为 $T$，预热排除步数为 $W$，测量步数 $M = T - W$，全局批次序列数 $B_{\text{global}} = b \cdot g \cdot P$，序列长度 $L$：

| 指标类别 | 字段名 | 定义与物理含义 |
|---|---|---|
| **稳态最慢卡耗时** | `max_rank_elapsed_seconds` | $\Delta t = \max_{r \in [0, P)} (t_{r, T} - t_{r, W})$，仅在窗口首尾各同步一次 |
| **平均单步墙钟耗时** | `mean_step_wall_ms` | $1000 \cdot \Delta t / M$（ms/step） |
| **GPU 单步延迟分位数** | `step_latency.gpu_{p50, p95, p99, max}_ms` | 基于异步 `torch.cuda.Event` 测得的零同步干扰单步硬件耗时分布 |
| **普通步 vs 更新边界步** | `normal_step_p50_ms` / `boundary_step_p50_ms` | 直接拆解混合比例更新边界步相对普通训练步的停顿开销 |
| **全局吞吐** | `samples_per_second` / `nominal_tokens_per_second` | $M \cdot B_{\text{global}} / \Delta t$ 与 $M \cdot B_{\text{global}} \cdot L / \Delta t$ |
| **单卡归一化吞吐** | `tokens_per_second_per_gpu` | $\text{nominal\_tokens\_per\_second} / P$（跨卡数横向对比扩展效率） |
| **启动期峰值显存** | `memory_mib.startup_peak_allocated_mib` | 前 $W$ 步跨全卡 `MAX` 已分配显存（含初始化、惰性加载与 Triton 编译） |
| **稳态峰值显存** | `memory_mib.steady_peak_{allocated, reserved}_mib` | 步骤 $W$ 重置峰值统计后，稳态区间 $[W+1, T]$ 跨全卡 `MAX` 实际占用与缓存池预留显存 |

### 2.2 Module Q：整体留出集 PPL 与效果非退化指标

#### （A）Track Q1：系统等价优化的数值与轨迹非退化门禁（`--suite full`，固定 `seed=42`）
1. **训练末步损失绝对偏差**：$|\Delta \mathcal{L}_{\text{train}}| \le 1.0 \times 10^{-2}$（同采样序列下通常 $< 10^{-3}$）。
2. **动态策略权重一致性**（ODM $\pi_T$ / DoReMi $\bar{\alpha}$）：
   * 最大绝对偏差 $\|\Delta w\|_\infty = \max_k |w_k^{\text{opt}} - w_k^{\text{ctrl}}| \le 1.0 \times 10^{-2}$；
   * 权重余弦相似度 $\cos(w^{\text{opt}}, w^{\text{ctrl}}) \ge 0.999$，Jensen-Shannon 散度 $\text{JSD}(w^{\text{opt}} \parallel w^{\text{ctrl}})$。
3. **验证集困惑度非退化**：$\Delta \text{MacroPPL}\% = \frac{\text{MacroPPL}_{\text{opt}} - \text{MacroPPL}_{\text{ctrl}}}{\text{MacroPPL}_{\text{ctrl}}} \le +0.5\%$。

#### （B）Track Q2：端到端多域整体困惑度与策略健康度（`--suite optimized` 或 `full`）
* **分域留出集困惑度 $\text{PPL}_k = \exp(\text{NLL}_k)$**：在互斥留出集 `*_val.jsonl` 上按有效预测 Token 数精确加权计算。
* **Macro-Avg PPL**（$\frac{1}{K}\sum_k \text{PPL}_k$，衡量多域均衡泛化）与 **Worst-Domain PPL**（$\max_k \text{PPL}_k$，衡量 Group DRO 最差域表现）。
* **DoReMi 全三阶段闭环**：自动完成 `Stage 1 Reference -> Stage 2 Proxy (导出 doremi_average_weights.json) -> Stage 3 Final Static Model`，以 Stage 3 最终模型与 `Baseline_Static` 及 `ODM_P0P1_Window_Stream` 公平对比整体 PPL。
* **策略健康度**：末端策略熵 $H(w) = -\sum_k w_k \ln w_k$（防坍缩）与步间总变差波动率 $\text{TV Volatility} = \frac{1}{U-1}\sum_u \frac{1}{2}\|w^{(u)} - w^{(u-1)}\|_1$。

---

## 3. 常用运行命令速查

### 场景 1：单独运行「单步速度 / 延迟 / 显存」基准（无需跑完全程训练，支持单点调优）
```bash
# 查看所有可单独评测的消融变体（B0..B1, O0..O5, D0..D5）
bash eval/run_step_bench.sh --list-variants

# 双卡快速跑核心单步消融梯队（自动合成 Reference，约 1 分钟出报告）
bash eval/run_step_bench.sh --tier smoke --preset core --gpus 0,1

# 仅针对某个跑不完全程的重型变体与优化变体做单步对比（如序列长度 2048 跑 20 步）
bash eval/run_step_bench.sh --variants D0_recompute_fp32ref,D5_p0_p1_full --cutoff-len 2048 --steps 20 --warmup 4 --gpus 1
```

### 场景 2：单独运行「整体留出集 PPL 与收敛效果」管线
```bash
# 仅跑优化后快速路径（跳过慢速未优化对照，直接对比 Baseline vs ODM_P0P1 vs DoReMi 全三阶段 PPL）
bash eval/run_ppl_eval.sh --tier smoke --suite optimized --gpus 0,1

# 跑完整 Q1 等价非退化门禁 + Q2 整体 PPL 审计
bash eval/run_ppl_eval.sh --tier standard --suite full --gpus 0,1

# 对任意已有 Checkpoint 单独测算各域留出集 PPL（无需重新训练）
DataFlex/.venv/bin/python eval/eval_domain_ppl.py \
  --checkpoint runs/eval_suite_smoke/track_q/ODM_P0P1_Window_Stream \
  --tokenizer-dir docker/assets/qwen25-0.5b-from-scratch \
  --data-manifest runs/eval_suite_smoke/eval_data_manifest.json \
  --output runs/custom_ppl.json
```

### 场景 3：一键串联单步评测 + 整体 PPL 评测并汇总
```bash
bash eval/run_eval.sh --mode all --tier smoke --gpus 0,1
```

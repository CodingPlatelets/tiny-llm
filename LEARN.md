# 学习日志

记录我在 tiny-llm 课程里的学习过程：踩过的坑、想清楚的问题、每天跑通的测试。

---

## 2026-08-17 — 项目调研与环境搭建

**做了什么：**

- 通读了项目结构：`tiny_llm`（学员骨架，函数体是 `pass`/`TODO`）与 `tiny_llm_ref`（参考解答）两套并行代码，测试统一从 `tests_refsol/` 拷贝到 `tests/` 运行。
- 硬件与软件环境实测：Mac mini M4 / 16 GB 统一内存 / macOS 26.6.1。
  - Python 3.10–3.12 缺失（系统只有 3.13/3.14）→ 用 `uv python install 3.12` 补齐。
  - `pdm` 未安装 → `brew install pdm`，`pdm use` 绑定到 3.12。
  - Metal 编译器缺失（只有 Command Line Tools，没有完整 Xcode）→ Week 2 Day 3–7 / Week 3 Day 3–5 的 C++/Metal 内核暂时跑不了，Week 1 和 Week 4（纯 Python）不受影响。
  - 根盘剩余空间紧张（~30 GB），装 Xcode 前需要先清理。
- 下载 `Qwen/Qwen3-0.6B-MLX-4bit` 权重（~317 MB）。
- 踩坑：Bash 工具在会话开始时快照 shell 环境，`~/.zshrc` 里配置的 `HF_ENDPOINT`/`HF_HOME`（走国内镜像、缓存放在 `/Volumes/base/code/hf`）没有被继承，导致误判"模型没下好"并在根盘重复下载了一份。发现后删除了根盘的重复副本，改用 `env HF_HOME=... HF_ENDPOINT=... pdm run ...` 显式传参。
- 基线验证：`pdm run test-refsol -- -- -k week_1` → **148 passed, 6 skipped, 0 failed**（跳过的是未下载的 4B/1.7B 模型和无单元测试的 Day 6/7）。参考解答在这台机器上确认全绿。

**结论：** Week 1、Week 4 现在就能完整做；Week 2/3 的内核部分要等装完 Xcode。

---

## 2026-08-18 — Week 1 Day 1: Attention and Multi-Head Attention

用 Socratic 方式（不直接给答案，自己写、报错、再纠正）实现了 `src/tiny_llm/attention.py` 和 `src/tiny_llm/basics.py` 里 Day 1 涉及的部分。

### Task 1: `scaled_dot_product_attention_simple`

公式：`Attention = softmax(QK^T / sqrt(d_k) + M) V`

学到 / 踩到的点：

- **只转置最后两维，不管前面有几个批次维度。** 输入形状是 `N.. x L x D`，`N..` 可以是任意数量的前导维度。不能像 `torch.permute` 那样写死完整的维度重排列表；`mx.swapaxes(x, -1, -2)` 用负数索引，天然兼容任意维数。
- **`scale` 参数本身就是 `1/sqrt(d_k)`，不是 `d_k` 本身。** 第一次写成 `mx.sqrt(scale)`（对 `scale` 又开了一次方，逻辑错了）；后来又写成 `mx.sqrt(query)`（对整个张量开方，混淆了"张量"和"张量的某一维大小"两个概念）。最终应该是 `1.0 / mx.sqrt(query.shape[-1]) if scale is None else scale`，用 `query.shape[-1]` 取出 `D`（普通 Python `int`，不是 `mx.array`）。
- **`mask` 是可选的（`None` 默认），不能直接相加。** 用 `out + mask if mask is not None else out` 处理，`else` 分支必须退回"没加 mask 前的值"，而不能返回一个无关的默认值（比如 `0`）——这个错误在写 `linear` 的 `bias` 处理时又犯了一次，改成了 `x + (bias if bias is not None else 0)`，用"让加数变成 0"来代替"跳过整个加法"，效果等价但避免了同一个 bug。

结果：`pdm run test --week 1 --day 1 -- -k task_1` → 28 passed（cpu/gpu × f32/f16 × 多种 batch 维度，含 mask/no-mask）。

### Task 2: `linear` + `SimpleMultiHeadAttention`

**`linear(x, w, bias)`：** `w` 是 `O x I`，要先转置成 `I x O` 才能和 `x`（`N.. x I`）做矩阵乘法，跟 Task 1 转置 `key` 是同一个套路。

**`SimpleMultiHeadAttention.__init__`：** 一开始想按 PyTorch 的思维用 `mx.random`/`torch.empty` 去"初始化"权重——想错了。`wq/wk/wv/wo` 是构造函数直接传入的现成权重（推理任务不训练模型），`__init__` 只需要把它们存成 `self.` 属性，再从 `hidden_size`、`num_heads` 推出 `D = hidden_size // num_heads`。

**`__call__` 里的形状变换，踩了三个坑：**

1. **漏掉了"拆分头"的 reshape。** 投影后（`linear(query, self.wq)`）形状是 `N x L x (H*D)`，`H` 和 `D` 还揉在一起。第一次直接对这个三维张量做 `swapaxes(-2, -3)`，结果只是把 `N` 和 `L` 换了位置，`H`、`D` 根本没拆开。必须先 `reshape` 成四维 `N x L x H x D`，再转置成 `N x H x L x D`。
2. **`reshape` 里不能用 `...`（Ellipsis）当占位符。** MLX 的 `reshape` 要具体的整数元组，不会像某些库那样自动展开"其余维度不变"。改用 `*query.shape[:-1]` 把 `(N, L)` 解包成两个位置参数，拼上 `self.H, self.D`。
3. **同一行内先转置、再用转置前的 `shape` 去 reshape，读到的是旧形状。** `out = mx.swapaxes(out, -2, -3).reshape(*out.shape[:2], ...)` 这一行里，赋值语句的右边会用当前（未更新）的 `out` 完整求值，所以 `out.shape` 读到的还是转置前的形状（`N x H x L x D` 的前两维是 `(N, H)`，不是想要的 `(N, L)`）。拆成两条语句（先转置赋值、再基于新形状 reshape）解决了这个问题。

结果：`pdm run test --week 1 --day 1 -- -k task_2` → 8 passed；`pdm run test --week 1 --day 1`（全天）→ **36 passed**。

**这一天最大的收获：** 形状不对的 bug 往往不会报错（`reshape(-1, ...)`、维度换位都能"跑起来"），但结果是错的——写完一步一定要在脑子里把 tensor 的形状显式过一遍，而不是只看代码能不能执行。

---

## 2026-08-21 & 2026-09-03 — Week 1 Day 2: Positional Encodings and RoPE（基于 Git 提交补录）

> 本节根据提交 `2fd372a`、`c2bd0b8` 与 `src/tiny_llm/positional_encoding.py` 源码补录，不编造未记录的交互式调试细节；测试结果由 2026-11-16 实测确认。

- **提交记录：**
  - `2fd372a`（2026-08-21，`d2`）：完成 `RoPE.__init__` 与初版 `RoPE.__call__`。
  - `c2bd0b8`（2026-09-03，`week1 day2`）：补充 `self.traditional` 分支，修正非传统（前后半切分）RoPE 实现。
- **实现要点（`src/tiny_llm/positional_encoding.py`）：**
  - `RoPE.__init__`：用 `mx.arange(0, self.dims // 2)`（对应 `torch.arange`，注意 MLX 默认整数类型为 `int32` 而 PyTorch 为 `int64`）计算逆频率 `theta = self.base ** (-2 * i / self.dims)`，再与位置索引 `m = mx.arange(0, self.max_seq_len)` 做广播外积 `angle = m[:, None] * theta[None, :]`，预计算 `self.sin` 和 `self.cos`（`mx.sin` / `mx.cos` 对应 `torch.sin` / `torch.cos`）。
  - `RoPE.__call__` 的两次演进：初版 `2fd372a` 仅处理相邻元素配对（`reshape(..., self.dims // 2, 2)`）；`c2bd0b8` 将 `cos_offset` / `sin_offset` reshape 为 `(1, L, 1, D // 2)`，并区分两种配对方式：
    - `traditional=True`：reshape 为 `(N, L, H, D // 2, 2)` 取偶/奇位 `x[..., 0]`、`x[..., 1]`，旋转后用 `mx.stack([out0, out1], axis=-1).reshape(N, L, H, D)`（对应 `torch.stack(..., dim=-1)`，参数名从 `dim` 变为 `axis`）。
    - `traditional=False`：按前后半切分 `x[..., :self.dims // 2]` 与 `x[..., self.dims // 2:]`，旋转后用 `mx.concatenate([out0, out1], axis=-1)`（对应 `torch.cat(..., dim=-1)`）拼接。
- **实测结果（2026-11-16）：** `scripts/external-run pdm run test --week 1 --day 2` → **16 passed**（f32/f16 × cpu/gpu × with_offset/without_offset × traditional/non_traditional）。

---

## 2026-09-03 & 2026-09-11 — Week 1 Day 3: Grouped-Query Attention（基于 Git 提交补录）

> 本节根据提交 `9e31394`、`1d2a4d6`（及后续 `4bc3ef7` 的 norm 替换）与对应源码补录，不编造未记录的交互式调试细节；测试结果由 2026-11-16 实测确认。

- **提交记录：**
  - `9e31394`（2026-09-03，`casual`）：实现 `causal_mask` 与 `scaled_dot_product_attention_grouped`。
  - `1d2a4d6`（2026-09-11，`week1.3`）：实现 `Qwen3MultiHeadAttention`（同时在 `AGENTS.md` 补充了学习工作流约定）。
- **实现要点（`src/tiny_llm/attention.py`、`src/tiny_llm/qwen3_week1.py`）：**
  - **Task 1 & 2（`attention.py`）：**
    - `causal_mask(L, S, dtype)`：构造 `row = mx.arange(0, L)` 与 `col = mx.arange(0, S)`，按 `col[None, :] <= row[:, None] + S - L` 配合 `mx.where(..., mx.array(0, dtype=dtype), mx.array(-mx.inf, dtype=dtype))` 生成掩码（三参数 `mx.where` 对应 `torch.where(cond, x, y)`，但 `mx.where` 不支持 `torch.where(cond)` 单参数返回非零索引；`mx.array` 对应 `torch.tensor`）。
    - `scaled_dot_product_attention_grouped`：令 `n_repeats = Hq // H`，将 `query` reshape 为 `(*batch, H, n_repeats, L, D)`、`key` / `value` reshape 为 `(*batch, H, 1, S, D)` 借助广播实现 GQA；`real_scale = 1.0 / mx.sqrt(D) if scale is None else scale`（`mx.sqrt` 可直接接收 Python `int`，而 `torch.sqrt` 要求传入 `Tensor`）；同时支持 `mask == 'causal'` 与显式 mask 张量，输出还原为 `(*batch_shap, Hq, L, D)`。
  - **Task 3（`qwen3_week1.py`）：**
    - `Qwen3MultiHeadAttention`：将输入 `x` 经 `wq` / `wk` / `wv` 投影并拆头为 `(..., Hq/H, D)`，对 `q` / `k` 逐头做 RMSNorm（`1d2a4d6` 中最初调用 `mx.fast.rms_norm`，对应 `torch.nn.functional.rms_norm`；后在 Day 5 提交 `4bc3ef7` 中替换为自实现的 `RMSNorm`），应用 `RoPE(..., offset=slice(0, x.shape[-2]))` 并转为 `mx.float32`，用 `mx.swapaxes(..., -3, -2)`（对应 `torch.transpose`）交换序列维与头维后调用 `scaled_dot_product_attention_grouped`，再转回原 dtype 经 `wo` 输出。
- **实测结果（2026-11-16）：** `scripts/external-run pdm run test --week 1 --day 3` → **60 passed**。

---

## 2026-09-11 & 2026-09-12 — Week 1 Day 4: RMSNorm and MLP（基于 Git 提交补录）

> 本节根据提交 `dd55157`、`a9931e4` 与对应源码补录，不编造未记录的交互式调试细节；测试结果由 2026-11-16 实测确认。

- **提交记录：**
  - `dd55157`（2026-09-11，`layer_norm slow`）：实现 `RMSNorm`。
  - `a9931e4`（2026-09-12，`day 4`）：实现 `silu` 与 `Qwen3MLP`。
- **实现要点（`src/tiny_llm/layer_norm.py`、`src/tiny_llm/basics.py`、`src/tiny_llm/qwen3_week1.py`）：**
  - **Task 1（`RMSNorm`）：** 记录 `original_type = x.dtype` 并升精度为 `mx.float32`，计算 `mean = mx.mean(x**2, axis=-1, keepdims=True)`（对应 `torch.mean(x**2, dim=-1, keepdim=True)`，参数名从 `dim`/`keepdim` 变为 `axis`/`keepdims`）和 `sq = mx.sqrt(mean + self.eps)`，归一化后转回 `original_type` 再乘 `self.weight`。
  - **Task 2（`silu` 与 `Qwen3MLP`）：** `silu(x)` 使用 `z = mx.exp(-mx.abs(x))` 与 `x * mx.where(x >= 0, 1/(1+z), z/(1+z))` 分段计算（`mx.exp`/`mx.abs` 对应 `torch.exp`/`torch.abs`），避免大负数下 `exp(-x)` 溢出；`Qwen3MLP` 按 SwiGLU 结构计算 `linear(silu(linear(x, self.gate)) * linear(x, self.up), self.down)`。
- **实测结果（2026-11-16）：** `scripts/external-run pdm run test --week 1 --day 4` → **24 passed**（包含 `RMSNorm` 升精度验证、f32/f16/bf16 `silu` 以及小/大维度/单 token `Qwen3MLP`）。

---

## 2026-09-13 — Week 1 Day 5: The Qwen3 Model（基于 Git 提交补录）

> 本节根据提交 `4bc3ef7` 与对应源码补录，不编造未记录的交互式调试细节；测试结果由 2026-11-16 实测确认。

- **提交记录：** `4bc3ef7`（2026-09-13，`week1 day5`）
- **实现要点（`src/tiny_llm/embedding.py`、`src/tiny_llm/qwen3_week1.py`）：**
  - `Embedding`：`__call__` 通过 `self.weight[x]` 按 token ID 查表；`as_linear` 通过 `mx.matmul(x, mx.swapaxes(self.weight, -1, -2))`（对应 `torch.matmul`）复用词嵌入矩阵作输出线性层。
  - 将 `Qwen3MultiHeadAttention` 中的 `mx.fast.rms_norm` 替换为自实现的 `self.q_rms_norm` 与 `self.k_rms_norm`（`RMSNorm`）。
  - `Qwen3TransformerBlock`：实现 Pre-Norm 残差结构（`input_rms_norm` → `attention` + 残差 → `post_rms_norm` → `mlp` + 残差）。
  - `Qwen3ModelWeek1`：通过 `dequantize_linear` 将量化后的嵌入层与各层线性投影反量化加载，`RMSNorm` 权重直接复用原数组；前向依次经过 `embedding`、`num_hidden_layers` 个 `Qwen3TransformerBlock`（传入 `mask='causal'`）与末层 `self.norm`，再按 `tie_word_embeddings` 选择 `self.embedding.as_linear(x)` 或 `linear(x, self.w_lm_head)`。
- **实测结果（2026-11-16）：** `scripts/external-run pdm run test --week 1 --day 5` → **12 passed, 4 skipped**（跳过项为本地未下载的 `Qwen3-1.7B-MLX-4bit` 与 `Qwen3-4B-MLX-4bit`）。

---

## 2026-10-08 — 外置环境迁移与当前进度核验

这是环境与代码状态核验，没有代写课程实现，也没有补记未观察到的学习推导。

- 已读取原 Codex 学习聊天 `01a08754-7619-7521-a39a-5c3c3235d295`。聊天当时停在 Week 1 Day 3 Task 3；当前代码已包含注意力层、MLP、TransformerBlock、Embedding 和 Week 1 模型实现，不能再按旧聊天重做 Day 3。
- 当时本地与 origin HEAD 一致：`4bc3ef71bb1c27266b4d1e4a0584d34eba1ee467`，提交说明 `week1 day5`（注：本次环境迁移产生的 `docs/external-environment.md`、`scripts/*`、`.appcontainer/*` 等配置随后在 2026-11-15 与 Day 6 代码一并提交于 `40669f2`）。
- 使用外置 Python 3.12.10 与 PDM，在 macOS 主机核验 CPU / Metal GPU 基础运算通过。
- 当时 `HF_HUB_OFFLINE=1 scripts/external-run pdm run test --week 1 --day 5`：**12 passed、4 skipped**。其中 TransformerBlock 的 CPU/GPU、f32/f16、因果/非因果组合均通过；0.6B Embedding 和模型比较通过。1.7B/4B 未下载而跳过。
- 当时记录的下一步为 Week 1 Day 6 Task 1（`simple_generate`），现已完成（见下节）。
- Apple container 1.5.0 的安装、镜像、内核、容器和卷数据存于移动硬盘上的独立 APFS 稀疏映像。Linux 容器 `tiny-llm` 共享现有项目和模型缓存；MLX 的 Metal 运算继续在 macOS 主机执行。
- 迁移、启动和拔盘说明见 `docs/external-environment.md`；原聊天导出见 Git 忽略的 `.tiny-llm/original-thread.json`。

---

## 2026-11-15 & 2026-11-16 — Week 1 Day 6: Generating the Response & Day 1–6 全量验证

- **提交记录：** `40669f2`（2026-11-15，`week1 day6`）
- **实现要点（`src/tiny_llm/generate.py` 中的 `simple_generate`）：**
  - 内部 `_step(model, y)`：用 `y[None]` 补上 batch 维 `(1, S)` 送入 `model`，切片取最后一个 token 的 logits `output[:, -1, :]`，通过 `output - mx.logsumexp(output, axis=-1, keepdims=True)` 归一化为对数概率（对应 `torch.logsumexp(output, dim=-1, keepdim=True)`；`mx.logsumexp` 的 `axis` 可省略而 `torch.logsumexp` 必须显式传 `dim`）；当 `sampler` 非空时调用 `sampler(logprobe)`，否则使用 `mx.argmax(logprobe, axis=-1)`（对应 `torch.argmax(..., dim=-1)`）贪心解码。
  - 外层生成循环：使用 `tokenizer.encode(prompt)` 转成 `mx.array` 先做一次 prefill，随后循环以 `mx.concatenate([seq, x], axis=0)` 拼接新 token 送入下一轮 `_step`（无 KV cache，每步重算全序列），配合 `tokenizer.detokenizer` 的 `reset()` / `add_token()` / `finalize()` 流式打印增量文本，遇到 `x.item() in tokenizer.eos_token_ids` 时结束。
- **2026-11-16 Day 1–6 全量验证结果（均通过 `scripts/external-run` 在 macOS 主机运行）：**
  - Day 1：`pdm run test --week 1 --day 1` → **36 passed**
  - Day 2：`pdm run test --week 1 --day 2` → **16 passed**
  - Day 3：`pdm run test --week 1 --day 3` → **60 passed**
  - Day 4：`pdm run test --week 1 --day 4` → **24 passed**
  - Day 5：`pdm run test --week 1 --day 5` → **12 passed, 4 skipped**（跳过未下载的 `Qwen3-1.7B-MLX-4bit` 与 `Qwen3-4B-MLX-4bit`）
  - Day 6（无 pytest 单元测试，使用 `main.py` 端到端生成核验）：
    `pdm run main --solution tiny_llm --loader week1 --model qwen3-0.6b --prompt "Give me a short introduction to large language model"` → **exit code 0**，加载 `Qwen/Qwen3-0.6B-MLX-4bit` 成功流式生成完整且语义连贯的英文介绍。
- **下一步：** **Week 1 Day 7 Task 1**，阅读 `book/src/week1-07-sampling-prepare.md`，在 `src/tiny_llm/sampler.py` 中实现 `make_sampler`（temperature / top-k / top-p sampling）。

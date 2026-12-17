# 第 3 章：`nano-vllm` 源码精读

> 本笔记严格对照 **AIInfraGuide 第 3 章（3.1～3.4）** 与 **`GeeeekExplorer/nano-vllm` 真实源码**（`~/code/nano-vllm`）整理，并结合个人 Transformer 笔记补全**底层原理、架构映射、全量逐行中文注释、魔鬼工程细节与面试自我检验清单**。

---

## 3.1 项目全景、四层架构与全项目大局观

### 一、为什么先啃 `nano-vllm`，而不是直接硬刚官方 vLLM？

- **直接读官方 vLLM 的痛点**：vLLM / SGLang 这类生产框架已膨胀到**十万行以上**，里三层外三层包着上百种模型适配、多种量化后端、多节点分布式集群编排与异步 API Server 胶水代码——初学者硬啃三天往往还指不出“连续批处理和 PagedAttention 到底是在哪一行拼起来的”。
- **`nano-vllm` 的破局定位（思想同源，工程裁剪）**：作者 Xingkai Yu（`GeeeekExplorer`）用约 **1200 行**（含空行 1385 行）极简 Python，把现代推理引擎最核心的骨血原汁原味裸露出来：
  - ✅ **PagedAttention**（物理块池 + `block_table` 页表 + Triton 离散写 KV）
  - ✅ **链式哈希 Prefix Caching**（`xxhash` 块级哈希链 + `ref_count` 零拷贝共享 + 近似 LRU 幽灵缓存）
  - ✅ **Continuous Batching + Chunked Prefill + Preemption**（`waiting/running` 双队列 + 队头长 Prompt 分块 + 显存不足抢占重算）
  - ✅ **Ragged Batching**（零 Padding 扁平张量 + `cu_seqlens`）
  - ✅ **Triton Kernel + FlashAttention + `@torch.compile` + CUDA Graph + Megatron Tensor Parallel**

| 维度 | `nano-vllm` | 官方 vLLM |
|---|---|---|
| **代码量** | ~1200 行，单仓库可完整通读 | 十万行量级、多模块 |
| **核心思想** | 分块 KV、连续批处理、前缀缓存、FlashAttention、张量并行 | 思想完全同源 + 更完整的生产特性 |
| **功能覆盖** | Qwen3 单模型路径 + 教学向最小闭环 | 多模型生态、量化、API Server、多机编排 |
| **面试推荐表述** | 把 vLLM 的算法与工程主干压缩到可读范围，用于源码级学习与二次实验（**不要说成“简陋/落后”**） | 生产级高并发 Serving 框架 |

---

### 二、目录结构与四层架构图

整个 `nanovllm/` 包只有十几个小文件，最大的四个核心文件恰好对应推理引擎四大支柱：`model_runner.py`（257 行）、`qwen3.py`（216 行）、`linear.py`（156 行）、`block_manager.py`（120 行）：

```text
nanovllm/
├── __init__.py / llm.py / config.py / sampling_params.py   ← 【第 1 层：接口与配置层】
├── engine/
│   ├── llm_engine.py                                       ← 【第 2 层：引擎总控主循环】
│   ├── scheduler.py                                        ← 【第 3 层：调度层 — 批处理、Chunked Prefill、抢占】
│   ├── sequence.py                                         ← 【第 3 层：调度层 — 单条请求状态机 & 页表】
│   ├── block_manager.py                                    ← 【第 3 层：调度层 — Paged KV 账本 & 前缀哈希】
│   └── model_runner.py                                     ← 【第 4 层：执行层 — GPU 池、Context、CUDA Graph、TP IPC】
├── utils/
│   ├── context.py                                          ← 【第 4 层：执行层 — 进程级全局黑板】
│   └── loader.py                                           ← 【第 4 层：执行层 — safetensors 权重加载】
├── models/
│   └── qwen3.py                                            ← 【第 4 层：执行层 — Qwen3 Transformer 骨架】
└── layers/
    ├── attention.py                                        ← 【第 4 层：执行层 — 10 行 Triton 写 KV + FlashAttention】
    ├── linear.py / embed_head.py                           ← 【第 4 层：执行层 — TP 列/行并行 Linear、词表并行】
    └── layernorm.py / rotary_embedding.py / activation.py / sampler.py
```

把 1200 行剥掉外壳，整座引擎其实是**「6 个核心 Class + 2 个轻量传话筒」**，且**CPU 控制面**与**GPU 数据面**彻底解耦：

```text
【两个轻量传话筒（纯数据结构，没复杂逻辑）】
  • Config      (config.py)   : 全局配置单（块大小 256、总块数、Token Budget、TP 度、EOS 等）
  • Context     (context.py)  : 车间公共黑板（每步前向由 ModelRunner 写上去，Attention/LMHead 抬头直接读）

================================================================================
【CPU 控制面（接口层 + 引擎层 + 调度层）：只管订单、排班和整数块号，一丁点 GPU Tensor 都不碰！】
  1. LLMEngine    (llm_engine.py)    : 厂长 —— 对外接请求，循环喊 step()，收割结果
  2. Sequence     (sequence.py)      : 订单档案袋 —— 每条请求 1 个对象，记状态 / token / 进度 / block_table
  3. BlockManager (block_manager.py) : 仓库账房 —— 管整数块号 [0..N-1]、空闲池、ref_count、链式 Prefix Hash
  4. Scheduler    (scheduler.py)     : 排班主任 —— 管 waiting/running 队列，定本轮跑 Prefill 还是 Decode、抢占踢谁
================================================================================
                          ▲                 │
          返回新 token_ids │                 │ 下发本轮 (seqs, is_prefill)
                          │                 ▼
================================================================================
【GPU 数据面（执行层）：真正握着模型权重、巨型物理 KV 池和底层算子！】
  5. ModelRunner  (model_runner.py)  : GPU 车间主任 —— 建模型、warmup 测显存、切物理 KV 池、录 CUDA Graph、
                                       把订单翻译成 Ragged GPU 张量挂上黑板 Context、驱动前向与采样
  6. Qwen3ForCausalLM + Attention + Sampler (models/ & layers/)
                                     : 流水线算子工人 —— 吃进张量 + 读黑板 Context → 写 KV + 算注意力 → 采新字
================================================================================
```

> **为什么 `BlockManager` 放在 `engine/`（调度层）而不是 `layers/`（执行层）？**
> 因为它**只做纯 CPU 的资源分配与生命周期管理，不碰任何矩阵乘法或 GPU 显存**；把“管账（CPU）”和“算矩阵（GPU）”拆开，调度循环零 GPU 同步、逻辑极易调试。

---

### 三、核心 Class 与 Function 名片表（上帝视角速查）

读 3.2～3.6 具体源码前，先记住每个核心类有哪些按钮、各干什么活：

1. **`LLMEngine`（厂长，`engine/llm_engine.py`）**
   - `__init__`：建 `Config` → 拉多卡 TP 子进程 & 主进程 `ModelRunner`（测显存回填 `num_kvcache_blocks`）→ 载 Tokenizer（回填 `eos`）→ 建 `Scheduler` → 注册 `atexit`
   - `add_request`：把 1 条 prompt 编成 `Sequence` 扔进 `scheduler.waiting`
   - `step`：**全场 4 拍心跳**：`scheduler.schedule()` → `model_runner.call("run")` → `scheduler.postprocess()` → 收割本拍刚 `FINISHED` 的请求
   - `generate`：批量 `add_request` → `while not is_finished(): step()` → 按 `seq_id` 排序还原提交顺序并 decode 返回
2. **`Sequence`（订单档案袋，`engine/sequence.py`）**
   - 存 `status`（`WAITING/RUNNING/FINISHED`）、`token_ids`、`last_token`、`num_cached_tokens`、`num_scheduled_tokens`、`is_prefill`、`block_table`（页表）
   - `block(i)` 切第 `i` 个逻辑块；`append_token()` 追加新字；`__getstate__` 在多卡 Decode 时只传 `last_token` 省 IPC 带宽
3. **`BlockManager`（CPU 账房，`engine/block_manager.py`）**
   - `can_allocate` / `allocate`：Prefill 前查 Prefix Hash 命中块数、判断空块够不够、挂载物理块填进 `block_table`
   - `can_append` / `may_append`：Decode 时按 `len(seq) % 256 == 1` 判断跨块并懒开新块
   - `hash_blocks`：`postprocess` 中给本拍刚填满的 256-token 块算 `xxhash` 链式指纹入缓存
   - `deallocate`：倒序释放 `block_table`，`ref_count == 0` 才放回 `free_block_ids` 队尾（保留哈希充当幽灵热缓存）
4. **`Scheduler`（排班主任，`engine/scheduler.py`）**
   - `schedule`：**Prefill 与 Decode 分批不混跑**（同 vLLM V0）：优先看 `waiting` 组 Prefill batch（队头超长支持切 Chunked Prefill）；若无 Prefill 则组 Decode batch，块不够调 `preempt` 踢队尾释放显存
   - `preempt`：回收被踢序列全部 KV 块、重置 `is_prefill = True`、插回 `waiting` 队头
   - `postprocess`：调 `hash_blocks` → 推进 `num_cached_tokens` → 追加新 token → 判 `EOS / max_tokens` 回收完成请求
5. **`ModelRunner`（GPU 车间主任，`engine/model_runner.py`）**
   - **启动期（只跑 1 次）**：`load_model`（加载合并权重）→ `warmup_model`（假数据跑最大 Prefill 测峰值激活显存）→ `allocate_kv_cache`（倒推 `num_kvcache_blocks`、申请巨型 6D GPU `kv_cache` 并切片绑给每层 `Attention.k_cache/v_cache`）→ `capture_cudagraph`（预录各档 Decode CUDA Graph）
   - **运行期（每拍 1 次）**：`prepare_prefill / prepare_decode`（拼 Ragged 张量 + 算 `slot_mapping/cu_seqlens/block_tables` 写进 `Context` 黑板）→ `run_model`（跑模型或回放 CUDA Graph → `compute_logits`）→ `sampler` → `reset_context`
6. **`Qwen3ForCausalLM` + `Attention` + `Sampler`（算子流水线，`models/` & `layers/`）**
   - 过完 L 层 Transformer（底层 `Attention` 抬头读 `Context` 调 Triton 写 KV + FlashAttention）→ `ParallelLMHead` 末位切片算 logits → `Sampler` 按温度采出新词。

---

### 四、两条完整生命线（一图打通全局调用链！）

#### 生命线 ①：引擎启动（`llm = LLM(path)` 从 0 到就绪）
```text
用户调用 LLM(path)
 └─► LLMEngine.__init__()
      ├─► 1. 建 Config (此时 num_kvcache_blocks = -1, eos = -1)，同步 Sequence.block_size = 256
      ├─► 2. 若 TP > 1，spawn 拉起 rank 1..TP-1 子进程跑 ModelRunner.__init__() → 进入 loop() 等共享内存指令
      ├─► 3. 主进程 rank 0 跑 ModelRunner.__init__():
      │        ├─► 建 Qwen3ForCausalLM 空壳 (此时每层 Attention.k_cache 还是空张量)
      │        ├─► load_model()         : 读磁盘 *.safetensors 按 packed_modules_mapping 合并切片上 GPU
      │        ├─► warmup_model()       : 假数据空跑一次最大规模 Prefill，测出峰值激活显存 peak
      │        ├─► allocate_kv_cache()  : 算剩余显存 → 【回填 config.num_kvcache_blocks】
      │        │                          → 分配 6D GPU kv_cache → 切片绑给每层 Attention.k_cache / v_cache！
      │        └─► capture_cudagraph()  : 若 enforce_eager=False，预录各档 Decode CUDA Graph
      ├─► 4. 主进程载入 Tokenizer → 【回填 config.eos】
      └─► 5. 建 Scheduler(config) → 内部建 BlockManager(num_kvcache_blocks, 256) 建好 CPU 物理块账本！
```

#### 生命线 ②：一条请求的完整 Prefill 拍 + Decode 拍接力赛

```text
用户调用 llm.generate(["今天天气真好"], sp)
 ├─► LLMEngine.add_request() → tokenizer.encode() 建 Sequence(WAITING) → 进 scheduler.waiting
 │
 ├─► 【Prefill 拍（若超长可分多拍 Chunked Prefill）】
 │    ├─► 1. scheduler.schedule()
 │    │       ├─► block_manager.can_allocate(seq) : 查 Prefix Hash 命中块数 + 校验空块余量；看这个 request 命中了几个块 hash。
 │    │       ├─► block_manager.allocate(seq)     : 分配物理块填入 seq.block_table，推进 num_cached_tokens
 │    │       └─► 返回 ([seq], is_prefill=True)
 │    ├─► 2. model_runner.call("run", [seq], True)
 │    │       ├─► prepare_prefill()   : 拼 Ragged input_ids/positions + 算 cu_seqlens/slot_mapping → set_context()
 │    │       ├─► run_model()         : Qwen3.forward() (每层 Attention: Triton 写 KV + flash_attn_varlen)
 │    │       │                         → compute_logits() (ParallelLMHead 只切最后一个 token!) → logits [1, V]
 │    │       ├─► sampler()           : Gumbel-Max 采出第 1 个新字 (如 "我")
 │    │       └─► reset_context()     : 擦黑板，返回 ["我"]
 │    └─► 3. scheduler.postprocess([seq], ["我"], True)
 │            ├─► block_manager.hash_blocks(seq)  : 给刚填满的 256-token 块打链式哈希入缓存
 │            ├─► seq.num_cached_tokens += 新算字数；清零 num_scheduled_tokens
 │            └─► seq.append_token("我")          : 把新字追加进订单，准备下一拍 Decode！
 │
 ├─► 【Decode 拍（循环直到命中 EOS 或达到 max_tokens）】
 │    ├─► 1. scheduler.schedule()  (waiting 空了，进入 Decode 分支)
 │    │       ├─► block_manager.can_append(seq)   : 查 len(seq)%256==1 时空块够不够（不够就 preempt 踢队尾！）
 │    │       ├─► block_manager.may_append(seq)   : 跨新块时新领 1 块追加进 seq.block_table
 │    │       └─► 返回 ([seq], is_prefill=False)
 │    ├─► 2. model_runner.call("run", [seq], False)
 │    │       ├─► prepare_decode()    : 只取 seq.last_token ("我") + 算末尾 1 个 slot + block_tables → set_context()
 │    │       ├─► run_model()         : 拷进静态 graph_vars → CUDA Graph 一键 replay() → compute_logits()
 │    │       └─► sampler() → 采出第 2 个新字 → reset_context()
 │    └─► 3. scheduler.postprocess(...)
 │            └─► 若命中 EOS 或满 max_tokens → 标 FINISHED → block_manager.deallocate(seq) 还块 → 移出 running!
 │
 └─► 所有队列清空 → 按 sorted(seq_id) 还原提交顺序 → tokenizer.decode() 返回给用户！
```

### 五、对照 AIInfraGuide 3.1 自我检验清单

1. 能说出 `nano-vllm` 的代码量级、定位，并用“思想同源，工程裁剪”讲清它与 vLLM 的关系。
2. 能说清 `nanovllm/` 下 `engine/`、`layers/`、`models/`、`utils/` 各自的职责与四层调用关系。
3. 能解释为什么 `BlockManager` 归在调度层（`engine/`）而不是算子层（`layers/`）。
4. 能按一条请求的生命周期复述从字符串输入到文本输出的完整 6 步数据流。
5. 能说明为什么 `nano-vllm` 把 Prefill 与 Decode 分批调度（Compute-Bound vs Memory-Bound）。

---

### 六、区分 waiting/running 队列

在 vLLM / `nano-vllm` 的调度器（Scheduler）里，这两个队列的准确含义非常干净，**核心分界线就是“手里有没有占着 GPU 的 KV Cache 物理块”**：

1. **`waiting` 队列（等待队列）**：
   - **准确含义**：**还没分配到 GPU KV 物理块、等待做 Prefill 的请求**。
   - **里面有两类请求**：
     1. 刚提交进来的**全新请求**；
     2. 之前在跑、但因为显存块不够被**抢占（Preempt）**踢出来并释放了 KV 块的请求（等有空块后重新 Prefill）。
   - **特征**：**0 显存占用**，只在 CPU 内存里排队等上车。

2. **`running` 队列（运行队列）**：
   - **准确含义**：**已经分配了 GPU KV 物理块、正在一轮轮推进 Decode（逐字生成）的活跃请求**。
   - **特征**：手里一直握着物理 KV 块，每一轮 Iteration 都会参与前向计算，直到吐出 `<EOS>` / 达到 `max_tokens`（释放物理块退出），或者显存不够被抢占退回 `waiting`。

**一条线看清流转**：
> 新请求 $\longrightarrow$ **`waiting`**（无 KV 块，等 Prefill） $\xrightarrow{\text{分到块并 Prefill}}$ **`running`**（握着 KV 块，持续 Decode） $\xrightarrow{\text{EOS / 完成}}$ 释放退出
> *(若显存告急被抢占：从 `running` 释放 KV 块，退回 `waiting` 队头)*

#### nano-vllm 中不存在 prefill 到一半的中间态；从 waiting 拿完 request 后会做完全部的 prefill 并且 kv cache 再让他进入到 running

**在 `nano-vllm`（以及没开 Chunked Prefill 的经典 vLLM）里：你说得 100% 完全正确！**

- 只要从 `waiting` 队列把一个请求挑出来，Scheduler 就会**一次性给它分完整个 Prompt 所需的全部 KV 物理块**，并在这一步把整段 Prompt 的 **Prefill 一次性算完**，同时把它移进 `running` 队列；
- 下一轮它就直接进入 Decode 了——**确实不存在“Prefill 做一半”的状态**。

*(顺手补一句以后会碰到的进阶例外：只有开启了 **Chunked Prefill（分块预填充，第 2.4 节）** 时才会打破这一点——一个超长 Prompt 会被切成多块，分好几轮才算完 Prefill，这时候它就会在 `running` 队列里处于“Prefill 做了一半、已算完前 $k$ 个 token”的中间状态，等整段 Prompt 算完再转 Decode。但在你现在看的 `nano-vllm` 里没有 Chunked Prefill，你的理解就是完全准确的！)*



## 3.2 配置、入口与一次 `generate` 的全流程（对照 AIInfraGuide 3.2 重构版）

> 读任何陌生推理引擎的黄金入口顺序：**① 用户怎么调（`example.py`）→ ② 系统有哪些硬约束（`config.py` / `sampling_params.py`）→ ③ 启动与主循环怎么跑（`llm.py` / `llm_engine.py`）**。此时下层的 `Scheduler` 与 `ModelRunner` 先当黑盒，只看接口分工。

---

### 一、从一段示例代码进入：`example.py`

`nano-vllm` 对外暴露的 API 极简，只有三样：**`LLM`**、**`SamplingParams`** 和 **`generate()`**。看真实入口代码（带逐行注释）：

```python
import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    # 一句话概括：示例主入口：加载本地模型与分词器、给提问套对话模板、调引擎批量生成并把结果打印出来。
    # 1) 指向【本地已下载好的】HuggingFace 模型权重目录（nano-vllm 不负责联网下载！）
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    # 从本地目录加载分词器（这里专门用于给原始问题套对话模板）
    tokenizer = AutoTokenizer.from_pretrained(path)

    # 2) 构造推理引擎：
    #    enforce_eager=True  → 关闭 CUDA Graph（方便调试、省启动录图时间）
    #    tensor_parallel_size=1 → 单卡运行
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    # 3) 定义采样超参：温度 0.6（越小越保守确定），每条请求最多生成 256 个新 token
    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)

    # 4) 准备两句原始提问，并手动套上 Qwen3 对话模板
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],  # 标准多轮消息格式
            tokenize=False,                         # 保持为字符串，留给引擎内部 add_request 统一 encode
            add_generation_prompt=True,             # 在末尾补 "<|im_start|>assistant\n"，引导模型开始作答
        )
        for prompt in prompts
    ]

    # 5) 批量生成：引擎内部按 Continuous Batching 并发跑完，返回 list[dict]
    #    每个元素格式为 {"text": "...", "token_ids": [...]}
    outputs = llm.generate(prompts, sampling_params)

    # 按原始输入顺序一一对应打印 Prompt 与生成结果
    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()
```

#### ⚠️ AIInfraGuide 特别提醒的 3 个调用细节（踩坑预警！）
1. **必须是本地目录路径**：`LLM(path)` 第一参数不能填 `"Qwen/Qwen3-0.6B"` 这种 HuggingFace 仓库名——`Config` 会硬断言 `os.path.isdir(model)`，权重直接由 `safetensors` 从本地读。
2. **返回值是 `dict` 列表（而非 vLLM 的 `RequestOutput`）**：每个元素是 `{"text": ..., "token_ids": ...}`，这就是 README 里说的与官方 vLLM 的「minor differences」。
3. **对话模板必须由调用方自己套**：引擎内部只调 `tokenizer.encode()`，**不会**自动套 Chat Template！Qwen3 是对话模型，如果像 README Quick Start 那样直接传裸文本 `"Hello"`，模型不知道该续写还是该回答，输出质量会明显变差。

> #### 📌 个人 Python 语法便签：`zip` 与 `列表推导式`
> - **`zip` 就是“拉拉链”**：把多个列表按相同下标两两配对遍历（等价于 C++ `for (int i = 0; i < min(a.size(), b.size()); i++)`），长度不同时按较短的自动停下，不越界：
>   ```python
>   for p, o in zip(prompts, outputs):
>       print(p, "->", o)
>   ```
> - **列表推导式就是“把 `for` 循环倒过来压成一行”**：核心模板 **`[放进新列表的值 for 变量 in 原列表]`**
>   - 基础：`[x * x for x in nums]`
>   - 带过滤：`[x * 10 for x in nums if x % 2 == 0]`
>   - 带三目：`["大" if x > 2 else "小" for x in nums]`
>   - 所以上面 `example.py` 里那一长串 `apply_chat_template(...)` 整体看成黑盒函数 `f(prompt)`，本质就是最简单的 `[f(prompt) for prompt in prompts]`！

---

### 二、`Config`：整座引擎的全局硬约束（`nanovllm/config.py`）

- **痛点**：推理引擎横跨显存分配、调度预算、多卡并行、图优化和底层算子，参数散落各处极易自相矛盾（比如块大小不合法、长度超过模型上限）。
- **破局**：用 `@dataclass(slots=True)` 把所有全局参数收拢在 `Config`，在 `__post_init__` 入口做一次性断言与裁剪！

```python
# nanovllm/config.py（全量 25 行真源码逐行注释）
import os
from dataclasses import dataclass
from transformers import AutoConfig


# slots=True 去掉 Python 实例默认的动态 __dict__ 哈希表，省内存且加速高频属性读取
@dataclass(slots=True)
class Config:
    # 一句话概括：整座引擎的「全局配置单」：集中保管模型路径、显存比例、Token 预算、KV 块大小、TP 卡数等所有硬约束。
    model: str                          # 【必填】本地模型权重目录路径
    max_num_batched_tokens: int = 16384 # 单步最大 Token 预算（主要限制 Prefill 单拍总 token 数）
    max_num_seqs: int = 512             # 单步最大并发序列数上限 B（主要限制 Decode 并发度）
    max_model_len: int = 4096           # 单条请求允许的最大总长度（Prompt + 生成）
    gpu_memory_utilization: float = 0.9 # 允许占用的 GPU 总显存比例（扣掉权重与激活峰值后全切给 KV 池）
    tensor_parallel_size: int = 1       # 张量并行 GPU 数量 TP（单机 1~8）
    enforce_eager: bool = False         # True=禁用 CUDA Graph 纯 Eager 跑；False=Decode 启用 CUDA Graph
    hf_config: AutoConfig | None = None # 稍后加载的 HuggingFace config.json（含层数 L、头数 H、维度 d 等）
    eos: int = -1                       # 【延迟回填占位符 1】EOS 结束符 ID，等主进程加载 Tokenizer 后填入
    kvcache_block_size: int = 256       # 每个物理 KV 块装多少 token（必须是 256 的整数倍）
    num_kvcache_blocks: int = -1        # 【延迟回填占位符 2】物理 KV 池总块数，等 ModelRunner warmup 测完剩余显存后填入

    def __post_init__(self):
        # 一句话概括：配置校验器：对象建好后立刻检查路径/块大小/卡数是否合法，并读取模型 config.json 校准最大长度上限。
        # 1) 校验必须是真实存在的本地目录
        assert os.path.isdir(self.model)
        # 2) 硬约束：flash-attn 分页 KV 接口要求 page_block_size 必须是 256 的倍数！
        assert self.kvcache_block_size % 256 == 0
        # 3) 单机最多 8 卡张量并行（实际还受模型 Q/KV 头数整除限制，见 3.3 §五）
        assert 1 <= self.tensor_parallel_size <= 8
        # 4) 从本地目录读取模型结构 config.json
        self.hf_config = AutoConfig.from_pretrained(self.model)
        # 5) 保护：最大长度不能超出模型位置编码（RoPE）原生支持的上限
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
```

#### 🔑 4 组必考字段解析（面试高频！）
1. **`kvcache_block_size = 256` 为什么不是 vLLM 常见的 `16`？**
   - **不是**作者拍脑袋在碎片和开销之间折中选的，而是**底层算子库硬约束**！
   - `flash-attn` 官方接口 `flash_attn_with_kvcache`（在 Decode 和前缀命中/分块 Prefill 传 `block_table` 时都会调用）文档明文规定：**`page_block_size` 必须是 `256` 的倍数**，所以 `256` 已经是合法最小值！
   - *（注意区分：官方 vLLM 自己写了 CUDA PagedAttention Kernel，所以能做到 `block_size = 16`，面试千万别混为一谈！）*
2. **`max_num_batched_tokens` 与 `max_num_seqs`（双轨 Token Budget）**：
   - 前者管“单拍最多算多少个 token”，主要卡住 **Prefill** 防止大 Prompt 把单拍算力和激活显存打爆（也是触发 Chunked Prefill 的阈值）；
   - 后者管“单拍最多塞多少条请求”，主要卡住 **Decode** 并发度（每条请求每拍只算 1 个 token，永远撞不到 16384，只撞 `512`）。
3. **`gpu_memory_utilization = 0.9` 与 `num_kvcache_blocks = -1`**：
   - 引擎绝不拍脑袋写死 KV 池大小，而是先加载权重 → 用最大规模假数据跑一次 Prefill 测出激活峰值 `peak` → 把 `(total × 0.9 - used - peak + current)` 全部整除单块字节数切成 KV 块，最后**回填**进 `config.num_kvcache_blocks`！
4. **`tensor_parallel_size <= 8`**：这是单机 8 卡硬件上限；但实际上在 `nano-vllm` 里，**模型的 KV 头数**是更严的上限（例如 Qwen3-0.6B 有 8 个 KV 头，TP 只能取 `1/2/4/8`；若某模型只有 4 个 KV 头，TP 最多只能开 4）。

---

### 三、`SamplingParams`：为什么禁止贪心采样？（`nanovllm/sampling_params.py`）

```python
# nanovllm/sampling_params.py（全量 11 行真源码逐行注释）
from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    # 一句话概括：单条请求的「采样设置单」：控制生成随机性（温度）、最多生成几个字，以及压测时要不要忽略结束符。
    temperature: float = 1.0  # 采样温度：越高分布越平（更有随机性），越低越尖锐（越确定）
    max_tokens: int = 64      # 单条请求最多新生成的 token 数（默认 64，既是停止条件也是压测控制量）
    ignore_eos: bool = False  # True=忽略 <EOS> 强行生成满 max_tokens（bench.py 性能压测专用，保证吞吐可比！）

    def __post_init__(self):
        # 一句话概括：采样参数校验器：在入口直接拦住 temperature=0 的贪心采样，防止后面 Sampler 除零报错。
        # 🔑 核心设计取舍：入口直接禁止 temperature == 0（贪心采样）！
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
```

- **📌 为什么 `nano-vllm` 不支持贪心采样（`temperature = 0`）？**
  - 看 3.3 §九的 `Sampler` 就懂了：`Sampler` 为了用 4 行 `@torch.compile` 走纯无分支向量化路径，第一行直接做 `logits.div_(temperatures)`，后面接 `softmax` 和 `probs / Exp(1)` 取 `argmax`。
  - 如果允许 `temperature = 0`，直接除零炸 `NaN/Inf`；作者为了保持代码极简，**没有单独写 `if temp == 0: argmax` 的分支**，索性在入口用 `assert` 挡掉！真想获得近似贪心的确定性输出，传一个极小正数（如 `1e-5`）即可。

---

### 四、`LLM` 与 `LLMEngine`：初始化时干了什么？（`llm.py` & `llm_engine.py`）

`nanovllm/llm.py` 只有 5 行，纯粹对外套个和官方 vLLM 同名的马甲：

```python
# nanovllm/llm.py
from nanovllm.engine.llm_engine import LLMEngine

class LLM(LLMEngine):
    # 一句话概括：对外暴露的顶层入口类名：直接继承 LLMEngine，纯粹为了把 API 命名对齐官方 vLLM。
    pass
```

所有构造逻辑全在 `LLMEngine.__init__`（`nanovllm/engine/llm_engine.py` L1–L41）：

```python
# nanovllm/engine/llm_engine.py（构造与退出部分，逐行注释）
import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:
    # 一句话概括：整座推理引擎的「总控厂长」：负责拉起多卡执行器、接收用户请求、循环驱动 step() 推理并整理返回文本。

    def __init__(self, model, **kwargs):
        # 一句话概括：引擎开机初始化：按严格顺序拉起多卡子进程与主 ModelRunner（测显存切 KV 池）、载入分词器、建好调度器并注册退出清理。
        # 1) 从用户 **kwargs 里过滤出 Config 认识的字段，构造全局配置
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        # ⚠️ 容易忽略的关键同步：Sequence 用类变量统一记录块大小，num_blocks/last_block_num_tokens 全靠它算！
        Sequence.block_size = config.kvcache_block_size

        # 2) 多卡张量并行（TP > 1）：拉起 rank = 1 .. TP-1 的独立 worker 子进程
        self.ps = []
        self.events = []
        # 🔑 必须用 "spawn" 启动全新解释器进程！绝不能用 Linux 默认的 "fork"！
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()                                         # 主进程唤醒该 worker 的信号灯
            process = ctx.Process(target=ModelRunner, args=(config, i, event)) # worker 构造完立刻进入监听死循环
            process.start()
            self.ps.append(process)
            self.events.append(event)

        # 【依赖链第 1 步】主进程自己作为 rank 0 初始化 ModelRunner：
        # 载入权重 → warmup 测峰值激活显存 → 分配 GPU KV 池 → 【回填 config.num_kvcache_blocks】→ 录 CUDA Graph！
        self.model_runner = ModelRunner(config, 0, self.events)

        # 【依赖链第 2 步】分词器只在主进程持有（编解码是纯 CPU 活，TP worker 只需要整数 token_id）
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id                        # 【回填 config.eos】

        # 【依赖链第 3 步】拿着前面填好的真实块数与 EOS，初始化调度器（内部建 BlockManager）！
        self.scheduler = Scheduler(config)
        # 注册进程退出钩子：正常结束时自动关掉共享内存和所有 TP 子进程，防止僵尸进程残留
        atexit.register(self.exit)

    def exit(self):
        # 一句话概括：引擎安全关机：广播通知所有多卡子进程停止监听、释放共享内存和显存，并等待子进程退出防止残留僵尸进程。
        self.model_runner.call("exit")   # 复用同一套共享内存 RPC，通知所有 rank 跳出监听循环并释放资源
        del self.model_runner            # 触发主进程 ModelRunner 销毁（关闭共享内存段）
        for p in self.ps:
            p.join()                     # 等待每个 TP 子进程彻底退出回收
```

#### 🔑 构造期必须吃透的 3 个工程知识点
1. **严格依赖链（顺序一步都不能换！）**：
   ```text
   ① ModelRunner(rank=0) ──► 载权重 + warmup 测显存 ──► 回填 config.num_kvcache_blocks
   ② AutoTokenizer       ──► 读取词表结束符          ──► 回填 config.eos
   ③ Scheduler(config)   ──► 拿真实块数建 BlockManager ──► 引擎就绪！
   ```
2. **为什么必须用 `mp.get_context("spawn")` 而不是 Linux 默认的 `fork`？**
   - **CUDA 运行时不支持在 `fork` 出的子进程里重新初始化！** 只要父进程碰过 CUDA（哪怕只是查询显卡信息），`fork` 拷贝出来的子进程继承了损坏的 CUDA 上下文，一用 GPU 就会直接死锁或报 `Cannot re-initialize CUDA in forked subprocess`。
   - `spawn` 启动的是一个干干净净的新 Python 解释器进程，每个 rank 各自独立初始化自己那张 GPU 卡的 CUDA 上下文和 NCCL 通信组。
3. **主从进程怎么通信？**
   - `rank > 0` 的子进程在 `ModelRunner.__init__` 末尾会进入死循环 `loop()` 睡大觉；主进程每次调 `model_runner.call("run", seqs, is_prefill)` 时，把方法名和参数 `pickle` 写进一块共享内存，再拉响每个 worker 的 `Event` 通知它们醒来同步执行（3.6 详拆）。

---

### 五、推理主循环：`generate` → `add_request` → `step` → `postprocess`

看 `LLMEngine` 剩下 50 行核心主循环真源码（`llm_engine.py` L43–L92）：

```python
    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        # 一句话概括：接单入口：把一条字符串（或 token ID 列表）编成 Sequence 订单对象，塞进调度器的 waiting 等待队列。
        # 兼容两种输入：字符串先用主进程 Tokenizer 编成 token_id 列表；已编好的 list[int] 直接透传
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)     # 包装为订单状态机（分配全局自增 seq_id，初始 WAITING）
        self.scheduler.add(seq)                     # 放入调度器的 waiting 等待队列尾

    def step(self):
        # 一句话概括：引擎单拍心跳：驱动一次完整的「调度挑人 → GPU 前向+采样 → 写回状态并释放完工块 → 收割已完成请求」。
        # 【第 1 拍：调度选人】Scheduler 决定本轮跑 Prefill 还是 Decode，挑出批次 seqs
        seqs, is_prefill = self.scheduler.schedule()
        # 🔥 【魔鬼细节：位置绝对不能挪到 postprocess 之后！】
        #    1) 用正负号巧妙编码阶段：Prefill 返回本拍实际计算的 token 总数(>0)；Decode 返回 -batch_size(<0)
        #    2) postprocess() 会把每个 seq.num_scheduled_tokens 清零！若挪到后面算，Prefill 吞吐永远是 0！
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        # 【第 2 拍：GPU 执行 + 采样】TP=1 时就是普通函数调用；TP>1 时经共享内存同步所有卡跑前向，rank 0 采样返回
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        # 【第 3 拍：状态结算】登记刚满块的 Prefix Hash、更新 num_cached_tokens、追加新字、回收已完成请求的 KV 块
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        # 【第 4 拍：收割本拍完工的请求】只把刚变成 FINISHED 的 (seq_id, 生成部分 token_ids) 捞出来
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        # 一句话概括：完工判定：检查 waiting 和 running 两个队列是不是都已经彻底清空。
        return self.scheduler.is_finished()         # waiting 和 running 双队列都空才算完工

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        # 一句话概括：面向用户的批量生成主循环：把所有请求入队，反复跑 step() 直到全部吐完，最后按原始提交顺序排序并解码成文本返回。
        # 进度条总长 = 请求条数（每完工 1 条前进 1 格）
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        # 若只传了 1 个共享的 SamplingParams，复制展开成与 prompts 等长的列表方便统一 zip
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        # 把所有请求全部入队（waiting）
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)

        # 用字典 {seq_id: completion_token_ids} 暂存完工结果（因为 Continuous Batching 完成顺序是乱的！）
        outputs = {}
        prefill_throughput = decode_throughput = 0.

        # 引擎主循环：不停驱动 step() 心跳，直到所有请求全部结束
        while not self.is_finished():
            t = perf_counter()                      # 高精度计时起点
            output, num_tokens = self.step()        # 推进 1 拍（全 Prefill 或全 Decode）
            if num_tokens > 0:                      # 正数 → 本拍是 Prefill，刷新 Prefill 吞吐
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:                                   # 负数 → 本拍是 Decode，取反刷新 Decode 吞吐
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:        # 收割本拍完工的请求
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()

        # 🔑 【关键保序】短请求往往先完成！必须按 Sequence 全局自增 seq_id 排序，才能严格还原用户提交顺序！
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        # 主进程统一 decode 成可读文本，按 {"text", "token_ids"} 格式返回
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
```

#### 3.2 一图收口（职责边界与主循环）
```text
职责划分铁律：
  • Scheduler    负责「算谁、用哪几块、算完怎么更新/结束」
  • ModelRunner  负责「怎么把订单变张量、怎么在 GPU/多卡上算完并采样」

llm.generate(prompts, sp)
  ├─► 批量 add_request() → encode 成 Sequence 全部压进 scheduler.waiting
  ├─► while not is_finished():
  │     └─► step():
  │           1. seqs, is_prefill = scheduler.schedule()
  │           2. 先算 num_tokens（正=Prefill数 / 负=-Decode数，防 postprocess 清零！）
  │           3. token_ids = model_runner.call("run", seqs, is_prefill)
  │           4. scheduler.postprocess(seqs, token_ids, is_prefill) → 收割 FINISHED
  └─► 按 sorted(seq_id) 还原提交顺序 → tokenizer.decode() 返回 list[dict]！
```

---

### 六、对照 AIInfraGuide 3.2 全部 7 条自我检验清单
1. 能用 `LLM` 和 `SamplingParams` 写出带 `apply_chat_template` 的最简推理代码，并取出 `outputs[0]["text"]`。
2. 能说出 `Config` 里 `max_num_batched_tokens`、`max_num_seqs`、`gpu_memory_utilization`、`kvcache_block_size` 各自约束什么。
3. 能解释 `kvcache_block_size` 为什么必须是 `256` 的倍数（区别于 vLLM 默认 `16`）。
4. 能解释 `nano-vllm` 为什么禁止贪心采样（`temperature > 1e-10`）。
5. 能说清 `LLMEngine` 为什么必须用 `spawn` 而不是 Linux 默认的 `fork` 启动 TP 子进程。
6. 能复述 `step()` 的 4 步执行顺序，并解释 `num_tokens` 为什么用正负号编码且**必须在 `postprocess` 之前计算**。
7. 能说明 `generate()` 为什么最后要按 `seq_id` 排序后再返回。

---

## 3.3 模型骨架与核心算子（对照 AIInfraGuide 3.3 + Transformer 架构图深度重构版）

### 〇、先立大局：为什么不用 HuggingFace 原版模型？先看懂“架构图 ↔ 代码”与 5 大工程伪装！

#### 1. 为什么所有推理引擎（vLLM / SGLang / `nano-vllm`）都要重写模型代码？
HuggingFace `transformers` 的模型是为训练与教学可读性写的，直接拿来高并发推理有 **5 大致命痛点**：
1. **不支持 Paged KV 物理池，也不支持 Ragged 零 Padding 变长批次** → 必须换成 `utils/context.py` + `layers/attention.py`（Triton 离散写 KV + FlashAttention 双路径）；
2. **碎片算子反复落地 HBM**（Q/K/V 分 3 次小 GEMM、Gate/Up 分 2 次小 GEMM、Add 与 RMSNorm 拆开跑、RoPE/SwiGLU/Sampler 全不融合）→ 必须做**权重合并 + 跨层残差融合 + `@torch.compile`**；
3. **Prefill 时 `lm_head` 对整句几千字全算 15 万维 logits，浪费 99.9% 算力显存** → 必须在 `ParallelLMHead` 里加**末位切片剪枝**；
4. **单卡塞不下大模型，需要多卡切分且通信最少** → 必须封装 **Megatron 列并行 + 行并行 `linear.py`** 与词表并行 `embed_head.py`；
5. **`torch.multinomial` 采样慢且难融合** → 必须换成 **4 行 Gumbel-Max 无分支 `sampler.py`**。

#### 2. 全景对照图：个人笔记 Transformer 架构（PDF p.33 & p.87–88）↔ `nano-vllm` 精确代码

全程统一用同一组尺寸追踪 Shape（对齐你笔记 PDF p.88）：
- 假设本轮 batch 有 2 条请求（长 7 和 3）→ **教科书**补齐成 `[B=2, S=7, H=4096]`；**`nano-vllm`** 去掉 Padding 压扁成 **`[T=10, H=4096]`**（`T` = 本轮总 token 数）。
- 隐藏维 `H=4096`，Q 头数 `n_q=32`，KV 头数 `n_kv=8`（GQA 4:1），单头维 `d=128`，FFN 中间维 `I=11008`，词表 `V=151936`。

```text
 【图 1：整台 Decoder-only LLM（对照 PDF p.33）】      【nano-vllm 对应代码】                     【Shape 变化】
 ──────────────────────────────────────────           ─────────────────────                     ─────────────
 原始文本 ──► Tokenizer (主进程 CPU)                   LLMEngine.add_request()                   list[int]
        ▼
  ① Embedding (查表把离散 ID 变连续向量)                Qwen3Model.embed_tokens                   [T] → [T, 4096]
        ▼                                             └─ VocabParallelEmbedding
  ┌────────────────────────────────────────┐
  │ ②～⑧ Decoder Block (重复 L 层, 如 28层) │ ◄─────── for layer in Qwen3Model.layers:           [T, 4096] → [T, 4096]
  │   (见下方图 2 放大拆解每一步！)          │          └─ Qwen3DecoderLayer
  └────────────────────────────────────────┘
        ▼
  ⑨ Final RMSNorm                                     Qwen3Model.norm(hidden_states, residual)  [T, 4096]
        ▼                                             (顺手吃掉最后一层 FFN 的延迟残差！)
  ⑩ 取每条请求最后位置 + LM Head                       Qwen3ForCausalLM.compute_logits()         [T, 4096]
        ▼                                             └─ ParallelLMHead (先切片再投影！)         → [B, 4096] → [B, 151936]
  ⑪ Softmax + 温度采样 → 下一个 token                  ModelRunner.sampler()                     [B, 151936] → [B]
                                                      └─ Sampler (argmax(p / Exp(1)))
```

```text
 【图 2：单个现代 Decoder Block（对照 PDF p.87–88）】   【nano-vllm 精确代码落点】                      【Shape 变化】
 ──────────────────────────────────────────           ─────────────────────────                      ──────────────
 x (上一层输出 + residual 接力棒)                                                                     [T, 4096]
 │
 ├──────────────────────────────────────────┐
 ↓                                          │
 ② RMSNorm                                  │         input_layernorm(hidden_states, residual)       [T, 4096]
 │                                          │         (⚠️ 伪装1：把上一层末尾的 + 延迟融进这里！)
 ↓                                          │
 ③ Q / K / V 投影 + GQA 拆多头              │         qkv = self.qkv_proj(hidden_states)             [T, 4096]
 │                                          │         (⚠️ 伪装2：W_Q/W_K/W_V 拼成 1 次大 GEMM！)     → q[T,32,128]
 │                                          │         q, k, v = split + view (不转置!)               → k,v[T,8,128]
 ↓                                          │
 ③.5 [Qwen3 新增] QK-Norm                   │         q = self.q_norm(q); k = self.k_norm(k)         不变
 │                                          │         (⚠️ 伪装3：老 Llama-2 没有，Qwen3 专属稳压器)
 ↓                                          │
 ④ RoPE(Q, K)                               │         q, k = self.rotary_emb(positions, q, k)        不变
 ↓                                          │
 ⑤ Causal Attention + Paged KV Cache        │         o = self.attn(q, k, v)                         [T, 32, 128]
 │                                          │         ├─ Triton store_kvcache (离散写物理池)
 │                                          │         └─ FlashAttention (varlen / with_kvcache)
 ↓                                          │
 ⑥ 拼回多头 + Output Projection (W_O)       │         output = self.o_proj(o.flatten(1, -1))         [T, 4096]
 ↓                                          │
 ⑦ + Residual  ◄────────────────────────────┘         (不单独写 +！把 residual 传给下一步融合！)
 │
 ↓ h
 ├──────────────────────────────────────────┐
 ↓                                          │
 ②' RMSNorm (第二次归一化)                  │         post_attention_layernorm(hidden_states, residual) [T, 4096]
 │                                          │         (一步完成：h = x + attn_out，再做 RMSNorm！)
 ↓                                          │
 ⑧ SwiGLU FFN                               │         Qwen3MLP.forward(x):
 │   ├─ Gate & Up 升维投影                   │         ├─ gate_up = self.gate_up_proj(x)              [T, 2×11008]
 │   │                                      │         │  (⚠️ 伪装4：W_gate 和 W_up 拼成 1 次大 GEMM！)
 │   ├─ SiLU(gate) ⊙ up 门控激活            │         ├─ x = self.act_fn(gate_up)   # SiluAndMul     [T, 11008]
 │   └─ Down 降维投影                        │         └─ x = self.down_proj(x)                       [T, 4096]
 ↓                                          │
 ⑦' + Residual ◄────────────────────────────┘         (同样推迟，返回 (mlp_out, residual) 给下一层入口融合！)
 │
 ↓ y → 进入下一层 Decoder Block
```

> **先识破这 5 处工程伪装，读下面 9 个模块就像剥洋葱一样顺畅：**
> 1. **压扁 Batch 维**：3D `[B, S, H]` → 零 Padding 2D Ragged `[T, H]`；
> 2. **QKV 融合**：3 次小 GEMM → 1 次 `qkv_proj` 大 GEMM + 零拷贝 `.split()`；
> 3. **Gate/Up 融合**：2 次小 GEMM → 1 次 `gate_up_proj` 大 GEMM + `SiluAndMul`；
> 4. **延迟残差 + RMSNorm 跨层融合**：`residual` 像接力棒一样跨子层、跨层传递，省掉单独的 `+` 访存；
> 5. **Qwen3 专属 QK-Norm**：拆头后、RoPE 前多了一步按头 `q_norm / k_norm`。

---

### 一、从 `Qwen3DecoderLayer` 说起：Pre-Norm 与延迟残差接力棒（对齐 Guide §1）

- **为什么需要残差连接（痛点）？** 信号要穿过 28～80 层非线性变换，不加残差会导致梯度连乘消失/爆炸、浅层语义被冲刷；搭一条无损旁路 $h = x + \text{SubLayer}(\text{Norm}(x))$，让子层只学增量 $\Delta$。
- **为什么 `nano-vllm` 代码里看不到 `h = x + attn_out`？**
  - 按教科书直白写：`h = x + attn_out`（3 次 HBM 读写）紧跟 `norm(h)`（2 次 HBM 读写），全是 Memory-Bound 搬运；
  - `nano-vllm` 把 **“上一子层的 `+ residual`” 推迟并塞进 “下一子层的 `RMSNorm`”**，用 1 个融合 Kernel 在寄存器里顺手算完 `(norm_h, h)`，直接省掉一轮 HBM 往返！

```python
# nanovllm/models/qwen3.py — Qwen3DecoderLayer.forward
class Qwen3DecoderLayer(nn.Module):
    # 一句话概括：单层 Qwen3 Transformer Block：按 Pre-Norm 顺序串联「Attention 跨词交流」与「MLP 单词精加工」，并把残差加法延迟融进下一次 Norm。
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 一句话概括：单层前向流水线：依次跑「融合残差+Norm → Attention → 融合残差+Norm → MLP」，把末次残差留给下一层入口再加。
        # 【站2 RMSNorm (+ 站7 上一层 FFN 的延迟残差融合)】
        if residual is None:
            # 第 0 层进来时还没有 residual：先普通 Norm，并把原始 embedding 存作初始 residual
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            # 第 1..L-1 层：hidden_states 是上一层 MLP 输出，直接与 residual 融合算「先相加再 Norm」
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        # 【站3~6 整条 Attention 子层】token 跨位置交换上下文: [T, H] -> [T, H]
        hidden_states = self.self_attn(positions, hidden_states)
        # 【站7 残差相加 + 站2' 第二次 RMSNorm 融合】一步算出 h = residual + attn_out 与 norm(h)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        # 【站8 SwiGLU FFN 子层】每个 token 独立做非线性加工: [T, H] -> [T, H]
        hidden_states = self.mlp(hidden_states)
        # 不在这里加回 residual，把 (mlp_out, residual) 传给下一层的 input_layernorm 跨层融合！
        return hidden_states, residual
```

**盯住这根残差接力棒的完整轨迹（一眼看穿！）：**
```text
进入第 0 层前： hidden = embed(input_ids),    residual = None
  ├─ 层0 input_layernorm(hidden, None)       → hidden = norm(x0),        residual = x0         (初次上高速！)
  ├─ 层0 self_attn                           → hidden = attn_out0,       residual = x0         (还没加！)
  ├─ 层0 post_attn_layernorm(attn0, x0)      → hidden = norm(x0+attn0),  residual = x0+attn0   (融合完成第1次残差！) 因为 h0=x0+attn0; 然后要把 norm(h0) 传进去 FFN
  ├─ 层0 mlp                                 → hidden = mlp_out0,        residual = h0         (还没加！)
  ▼ 传给第 1 层！
  ├─ 层1 input_layernorm(mlp0, h0)           → hidden = norm(h0+mlp0),   residual = h0+mlp0    (跨层融合完成第2次残差！)
  ...
  ▼ 走出最后一层后：
  └─ Qwen3Model.norm(last_mlp_out, last_h)   → hidden = norm(last_h + last_mlp_out)            (收尾最后1次残差 + Final Norm！)
```

下面按这一层调用的先后顺序，把里面每个核心算子逐一拆开！

---

### 二、`RMSNorm`：更省的归一化与 `Add+RMSNorm` 融合（对齐 Guide §2）

- **为什么需要（痛点）？** 连续几十层矩阵乘会让向量幅值滚雪球爆炸（冲穿 FP16 上限 `65504` 炸 `NaN`）或坍缩成 `0`。
- **做什么 & 相比 LayerNorm 省了什么？**
  - RMSNorm 去掉了传统 LayerNorm 的**减均值**和**偏置项 $\beta$**，只按均方根（Root Mean Square）把每个 token 自己的 `H` 维向量尺度拉回 `~1`，再乘可学习缩放向量 $\gamma$（`self.weight`）——**只改数值尺度，不改 Shape**，少一轮归约更快、效果相当：
  $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \gamma$$

```python
# nanovllm/layers/layernorm.py（全量 44 行真源码逐行注释）
import torch
from torch import nn


class RMSNorm(nn.Module):
    # 一句话概括：均方根归一化层：把每个 token 的向量幅值拉回标准尺度，防止深层网络数值爆炸或消失。

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        # 一句话概括：初始化 RMSNorm：保存防除零极小值 eps 和可学习的缩放权重向量 γ。
        super().__init__()
        self.eps = eps                                        # 防止除零的极小常数 ε
        self.weight = nn.Parameter(torch.ones(hidden_size))   # 可学习缩放权重 γ，形状 [hidden_size]

    @torch.compile                                            # 🔑 Memory-Bound 小算子，贴 @torch.compile 自动生成融合 Triton Kernel！
    def rms_forward(self, x: torch.Tensor) -> torch.Tensor:
        # 一句话概括：纯归一化版前向：先升到 FP32 算均方根防溢出，缩放后再转回原精度乘上权重 γ。
        orig_dtype = x.dtype                                  # 记住原始半精度类型（如 bf16/fp16）
        x = x.float()                                         # 🔑 强升 FP32 求平方均值，防止 bf16 平方和溢出/丢精度！
        var = x.pow(2).mean(dim=-1, keepdim=True)             # 沿最后一维算 mean(x^2)
        x.mul_(torch.rsqrt(var + self.eps))                   # 原地乘以 1 / sqrt(var + eps)
        x = x.to(orig_dtype).mul_(self.weight)                # 先转回原精度，再乘 γ
        return x

    @torch.compile
    def add_rms_forward(
        self, x: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 一句话概括：融合残差版前向：在一个融合核里顺手把「残差相加」和「RMSNorm」一次算完，省掉一整遍显存读写。
        orig_dtype = x.dtype
        x = x.float().add_(residual.float())                  # 在 FP32 下把上一子层输出与残差相加
        residual = x.to(orig_dtype)                           # 相加结果转回原精度，成为【新残差】往后传！
        var = x.pow(2).mean(dim=-1, keepdim=True)             # 直接复用寄存器里的 x 算方差，0 次额外 HBM 读！
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual                                    # 同时返回 (归一化结果, 新残差)

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # 一句话概括：RMSNorm 统一路由：没传残差时走纯归一化（第 0 层入口/QK-Norm），传了残差就走融合加残差版。
        if residual is None:
            return self.rms_forward(x)                        # 第 0 层入口 & QK-Norm 走这里
        else:
            return self.add_rms_forward(x, residual)          # 其余全部 Norm 走融合残差版！
```

---

### 三、`RoPE`：旋转位置编码与全局共享查表（对齐 Guide §3）

- **为什么需要（痛点）？** Self-Attention 本质是向量集合两两算点积，**天生是个无序“词袋”**——不加位置信息，“我爱吃鱼”和“鱼爱吃我”算出来的注意力一模一样。
- **它在做什么？**
  - 不往输入里加位置向量，而是把每个头 `d=128` 维配成 `64` 个二维平面向量，按当前 token 的绝对位置 `pos` 旋转角度 $\phi = pos \cdot \theta_i$（不同维度转速不同，像时针/分针/秒针组合编码位置）：
  $$\begin{aligned} y_1 &= x_1 \cos\phi - x_2 \sin\phi \\ y_2 &= x_2 \cos\phi + x_1 \sin\phi \end{aligned}$$
  - **数学奇迹**：$Q_m$ 转 $m\theta$、$K_n$ 转 $n\theta$，两者做点积时**只取决于夹角差 $(m-n)\theta$**——用绝对位置旋转白嫖出**相对位置感知**！
- **🔑 为什么 RoPE 只作用于 Q 和 K，绝不碰 V？**
  - Q 和 K 决定**“我离你多远、谁该关注谁”**（注意力分数依赖相对距离）；
  - V 是**“被加权汇总的语义内容”**，不需要被位置角度扭曲！

```python
# nanovllm/layers/rotary_embedding.py（全量 55 行真源码逐行注释）
from functools import lru_cache
import torch
from torch import nn


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # 一句话概括：执行二维复平面旋转：把向量按前后两半配对，按查到的 cos/sin 角度旋转，给 Q/K 注入位置信息。
    # 采用 GPT-NeoX / HuggingFace 风格：按【前后两半】拆成 (x1, x2)（第 i 维与第 i + d/2 维配对）
    # 数学上与相邻两两配对完全等价，但切分后内存访问更连续！同样先转 FP32 保旋转精度
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


class RotaryEmbedding(nn.Module):
    # 一句话概括：旋转位置编码（RoPE）模块：提前算好全位置 cos/sin 查表，前向按 token 位置旋转 Q 和 K，让点积自然感知相对距离。

    def __init__(self, head_size: int, rotary_dim: int, max_position_embeddings: int, base: float) -> None:
        # 一句话概括：预计算全局旋转表：启动时一次性把所有位置的 cos/sin 算出来存进 cos_sin_cache，推理时只查表不算三角函数。
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size
        # 1) 启动时一次性预计算各维度频率 θ_j = 1 / base^(2j / d)，形状 [d/2]
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        # 2) 所有合法位置编号 [0, 1, ..., max_pos - 1]
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        # 3) 外积算角度矩阵 [max_pos, d/2]
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        # 4) 算出 cos 和 sin 并拼成 [max_pos, d]，再 unsqueeze_(1) 变成 [max_pos, 1, d] 方便对头维 num_heads 广播！
        cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1).unsqueeze_(1)
        # persistent=False：纯推理缓存，不作为可训练权重写进 checkpoint
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @torch.compile                                            # 🔑 逐元素小算子，@torch.compile 融合成少量 Triton Kernel！
    def forward(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 一句话概括：RoPE 前向：根据每个 token 的绝对位置 positions 查出对应 cos/sin，只旋转 Q 和 K，不动 V。
        # 按本轮 Ragged 每个 token 的绝对位置 positions ([T]) 直接查表 -> [T, 1, d]
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)                   # 切回 cos [T,1,d/2] 和 sin [T,1,d/2]
        query = apply_rotary_emb(query, cos, sin)             # 旋转 Q: [T, n_q, d]
        key = apply_rotary_emb(key, cos, sin)                 # 旋转 K: [T, n_kv, d]（不动 V！）
        return query, key


@lru_cache(1)                                                 # 🔑 参数相同时返回同一个对象！28 层共享 1 份 cos_sin_cache 省显存！
def get_rope(head_size: int, rotary_dim: int, max_position: int, base: float):
    # 一句话概括：带缓存的 RoPE 工厂：用 @lru_cache 让全模型 28 层共用同一份 cos_sin_cache，避免每层重复存一份大表。
    return RotaryEmbedding(head_size, rotary_dim, max_position, base)
```

> **💡 细节点（对齐 Guide）**：即使模型配置里传了 `rope_scaling` 字典，`qwen3.py` 也只从中读取 `rope_theta`，**没有实现 NTK / YaRN 等长度外推逻辑**。

---

### 四、`SwiGLU`：`MergedColumnParallelLinear` + `SiluAndMul`（对齐 Guide §4）

- **为什么 Attention 之后还要接 FFN（痛点）？** Attention 本质只是 token 之间的“加权平均信息搬运”（线性组合），缺乏强非线性变换和单 token 私有思考空间（大模型约 2/3 参数与大部分事实知识都存在 FFN 里）。
- **SwiGLU 在做什么？** 每个 token 独立做「升维展开 → 门控筛选 → 降维写回」：
  $$\text{FFN}(x) = \Big(\underbrace{\text{SiLU}(x W_{\text{gate}})}_{\text{门控开关：决定放行哪些特征}} \odot \underbrace{(x W_{\text{up}})}_{\text{升维内容：展开到高维空间}}\Big) W_{\text{down}}$$
- **🔑 为什么把 `W_gate` 和 `W_up` 合并成 1 个 `gate_up_proj` 大矩阵，算完再 `chunk(2)` 切开？**
  1. **输入 `x` 只从 HBM 读 1 遍**（省掉一半输入访存，尤其在 Decode Memory-Bound 下显著提速）；
  2. **1 次大 GEMM 比 2 次小 GEMM 更容易吃满 GPU Tensor Core**，且 Kernel Launch 次数直接减半！（`qkv_proj` 三合一完全是同一个道理！）

```python
# nanovllm/layers/activation.py（全量 11 行真源码逐行注释）
import torch
from torch import nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):
    # 一句话概括：SwiGLU 融合激活层：把 gate_up_proj 合并算出的大张量对半切开，一步算完 SiLU(gate) * up。

    @torch.compile                                            # 🔑 与 RMSNorm/RoPE/Sampler 并称 4 大 @torch.compile 融合小算子！
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 一句话概括：SwiGLU 激活前向：把前半段 gate 过 SiLU 当阀门，逐元素乘以后半段 up 完成特征筛选。
        # x 来自 gate_up_proj，形状 [T, 2 * intermediate_size / tp_size]
        x, y = x.chunk(2, -1)                                 # 前一半是 gate，后一半是 up
        return F.silu(x) * y                                  # 融合成 1 个 Triton Kernel 算完 SiLU(gate) * up -> [T, I / tp_size]
```

---

### 五、并行 Linear 族与 Megatron-LM 张量并行（对齐 Guide §5）

- **痛点**：大模型单卡装不下（或需要聚合多卡显存带宽加速 Decode），把权重矩阵切到多张卡上算时，如果每个矩阵乘完都全卡同步一次，通信开销直接把多卡收益吃光！
- **破局（Megatron-LM 经典「Column 切输出 + Row 收输入」成对切分）**：

```text
以 TP = 2 为例（以 Attention 子层或 MLP 子层为例，两层成对配合，全程只通信 1 次！）：

完整输入 X [T, H]（两张卡各有一份相同完整 X）
   ├──► Rank 0: X · W_col_0  ──► 本地分片 Y_0 [T, D/2] ──► (卡内做 RoPE/Attention 或 SiluAndMul，【0 通信！】)
   │                                                          │
   │                                                          ▼
   │                                              Y_0 · W_row_0 = 部分和 Z_0 [T, H] ──┐
   │                                                                                  ├──► dist.all_reduce(Z)
   └──► Rank 1: X · W_col_1  ──► 本地分片 Y_1 [T, D/2] ──► (卡内独立计算，【0 通信！】)   │    得到完整 Z = Z_0 + Z_1！
                                                              │                       │
                                                              ▼                       │
                                                  Y_1 · W_row_1 = 部分和 Z_1 [T, H] ──┘
```

| 位置 | 使用的类 | 切分维度（PyTorch `weight` 形状 `[out, in]`） | 前向通信 |
|---|---|---|---|
| Attention `qkv_proj` | `QKVParallelLinear`（Column 子类） | `tp_dim = 0`（按头切输出维） | **无通信** |
| Attention `o_proj` | `RowParallelLinear` | `tp_dim = 1`（按输入维收回各卡的头） | **1 次 `all_reduce`** |
| FFN `gate_up_proj` | `MergedColumnParallelLinear`（Column 子类） | `tp_dim = 0`（按中间维切输出维） | **无通信** |
| FFN `down_proj` | `RowParallelLinear` | `tp_dim = 1`（按输入维收回中间维） | **1 次 `all_reduce`** |

> **📌 黄金结论**：**每个 Transformer 层恰好只有 2 次 `all_reduce`**（Attention 的 `o_proj` 1 次 + FFN 的 `down_proj` 1 次）！单卡 `tp_size == 1` 时所有 `if self.tp_size > 1` 跳过，零额外开销！

看 `nanovllm/layers/linear.py` 核心真源码（全量逐行注释）：

```python
# nanovllm/layers/linear.py（核心 4 大并行类逐行注释）
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist


def divide(numerator, denominator):
    # 一句话概括：整除辅助函数：断言分子能被分母整除（用于多卡 TP 均分权重/头数），然后返回整除商。
    assert numerator % denominator == 0                       # 必须整除，不能有余数
    return numerator // denominator


class LinearBase(nn.Module):
    # 一句话概括：并行线性层基类：统一申请权重/偏置显存、记录本卡 TP 编号，并给参数挂上自定义 weight_loader 钩子。
    def __init__(self, input_size: int, output_size: int, bias: bool = False, tp_dim: int | None = None):
        # 一句话概括：初始化线性层基类：按分片后的尺寸开辟 weight/bias 显存，并绑定各子类自己的切分加载函数。
        super().__init__()
        self.tp_dim = tp_dim                                  # 切分维度：0=按输出维(Column), 1=按输入维(Row)
        self.tp_rank = dist.get_rank()                        # 当前卡编号 (0 ~ tp_size-1)
        self.tp_size = dist.get_world_size()                  # 总卡数 TP
        # PyTorch F.linear 权重形状固定为 [output_size, input_size]
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        self.weight.weight_loader = self.weight_loader        # 🔑 给 Parameter 挂载自定义加载钩子，供 loader.py 回调！
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)


class ColumnParallelLinear(LinearBase):
    # 一句话概括：列并行线性层：按输出维（dim 0）把权重切给多张卡，每张卡算自己那部分输出列，前向零跨卡通信。
    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        # 一句话概括：初始化列并行层：把输出维度均分成 output_size / tp_size，并标记切分维度 tp_dim=0。
        tp_size = dist.get_world_size()
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # 一句话概括：列并行权重加载器：从磁盘完整权重里按 dim 0 只切出本卡负责的那一段拷贝进显存。
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)             # 本卡输出分片长度
        start_idx = self.tp_rank * shard_size                 # 起始偏移
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)  # 只切本卡那一段！
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 一句话概括：列并行前向：直接做本地矩阵乘法 F.linear，不需要任何跨卡通信。
        return F.linear(x, self.weight, self.bias)            # 零通信！输出形状 [T, out / tp_size]


class MergedColumnParallelLinear(ColumnParallelLinear):
    # 一句话概括：合并列并行层：把 gate_proj 和 up_proj 两个矩阵拼成一个大列并行矩阵，一次大 GEMM 算完两路升维。
    def __init__(self, input_size: int, output_sizes: list[int], bias: bool = False):
        # 一句话概括：初始化合并列并行层：记录每段独立输出尺寸（如 [I, I]），按总和开辟合并后的大权重。
        self.output_sizes = output_sizes                      # 如 [intermediate_size, intermediate_size]
        super().__init__(input_size, sum(output_sizes), bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        # 一句话概括：合并列并行加载器：按整数编号 shard_id（0=gate, 1=up）把磁盘分开存的权重切分并塞进大矩阵的对应偏移段。
        param_data = param.data
        # 算出本段（gate 或 up）在本卡大权重里的偏移和长度
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        # 把磁盘读出的完整单权重沿 dim 0 均分成 tp_size 份，只取本 rank 那份拷贝进去！
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


class QKVParallelLinear(ColumnParallelLinear):
    # 一句话概括：QKV 合并列并行层：把 W_Q、W_K、W_V 三个投影矩阵拼成一个大矩阵，一次大 GEMM 同时算出 Q/K/V。
    def __init__(self, hidden_size: int, head_size: int, total_num_heads: int,
                 total_num_kv_heads: int | None = None, bias: bool = False):
        # 一句话概括：初始化 QKV 并行层：把 Q 头数和 KV 头数均分到各卡（必须整除），按本卡总输出维度开辟合并大矩阵。
        tp_size = dist.get_world_size()
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        self.num_heads = divide(total_num_heads, tp_size)         # 🔑 Q 头数必须整除 tp_size！
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)   # 🔑 KV 头数也必须整除 tp_size！
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        super().__init__(hidden_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):
        # 一句话概括：QKV 合并加载器：按字符串 shard_id（'q'/'k'/'v'）算出各自在大矩阵里的偏移段，把磁盘单权重切片拷进去。
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v"]
        # 权重内部布局：[本卡所有 Q 头 | 本卡所有 K 头 | 本卡所有 V 头]
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


class RowParallelLinear(LinearBase):
    # 一句话概括：行并行线性层：按输入维（dim 1）切分权重，接在列并行后面各卡算部分和，末尾做 1 次 all_reduce 汇总成完整结果。
    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        # 一句话概括：初始化行并行层：把输入维度均分成 input_size / tp_size，并标记切分维度 tp_dim=1。
        tp_size = dist.get_world_size()
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # 一句话概括：行并行权重加载器：2D 权重按输入维（dim 1）切给本卡；1D 偏置向量不切分直接完整拷贝。
        param_data = param.data
        if param_data.ndim == 1:                              # 1D bias 维度是 [output_size]，不切分直接拷
            param_data.copy_(loaded_weight)
            return
        shard_size = param_data.size(self.tp_dim)             # 2D 权重按输入维(dim 1)切给本卡
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 一句话概括：行并行前向：先算本卡局部矩阵乘（只在 rank 0 加一次 bias 防重复），再 all_reduce 求和让每张卡拿到完整输出。
        # ⚠️ 魔鬼细节：bias 只能在 rank 0 加一次！否则 all_reduce 求和后 bias 会被重复加 tp_size 遍！
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)                                # 跨卡求和：所有卡拿到完全一致的完整输出 y！
        return y
```

> **⚠️ 面试必问：Qwen3-0.6B 在 `nano-vllm` 里可用的 TP 度是多少？限制来自哪里？**
> Qwen3-0.6B 有 **`16` 个 Q 头、`8` 个 KV 头**，且 `QKVParallelLinear` 要求 Q 头数和 KV 头数都必须被 `tp_size` 整除，因此可用 TP 度只能是 **`1, 2, 4, 8`**。在 `nano-vllm` 里 **KV 头数就是 GQA 模型 TP 度的硬上限**（官方 vLLM 在 `tp_size > num_kv_heads` 时会自动复制 KV 头，`nano-vllm` 为保持极简未实现）。

---

### 六、词表并行 `VocabParallelEmbedding` 与 `ParallelLMHead`（对齐 Guide §6）

- **为什么需要 Embedding 与 LMHead？**
  - **Embedding（入口查表）**：离散 token ID 没有语义距离，查 `[V, H]` 字典把 ID 翻译成连续向量；
  - **LMHead（出口打分）**：把最终 `H` 维上下文向量乘 `[V, H]^T`，给词表里 `151,936` 个候选词逐一打分（`logits`）。
- **痛点**：Qwen3 词表高达 ~15 万行，单张权重就几百 MB，多卡 TP 时也要切分；而且 Prefill 时若对全部 `T` 个 token 都投影 15 万维，算力与显存直接爆炸！

```python
# nanovllm/layers/embed_head.py（全量 66 行真源码逐行注释）
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.utils.context import get_context


class VocabParallelEmbedding(nn.Module):
    # 一句话概括：词表并行 Embedding 层：把 15 万行大词表按行切给多张卡，每张卡只查属于自己区间的词，最后 all_reduce 拼齐。
    def __init__(self, num_embeddings: int, embedding_dim: int):
        # 一句话概括：初始化词表并行 Embedding：算出本卡负责的词表起止编号 [vocab_start_idx, vocab_end_idx)，只开辟 1/TP 大小的表。
        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # 一句话概括：词表权重加载器：沿词表行维（dim 0）切出本卡负责的那一段词向量拷进显存。
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        # 一句话概括：词表并行查表前向：把不属于本卡的 token 置零屏蔽后查本地表，最后跨卡 all_reduce 求和得到完整词向量。
        if self.tp_size > 1:
            # 1) 标记哪些 token ID 落在本卡负责的词表区间内
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            # 2) 把全局 ID 平移为局部下标；不属于本卡的置 0（防止 F.embedding 越界报错！）
            x = mask * (x - self.vocab_start_idx)
        y = F.embedding(x, self.weight)                       # 查本卡词表分片
        if self.tp_size > 1:
            # 3) 不属于本卡的行结果清零（每个 token 只会在唯一一张卡上非零）
            y = mask.unsqueeze(1) * y
            # 4) 所有卡求和：拼出完整的嵌入向量！
            dist.all_reduce(y)
        return y


class ParallelLMHead(VocabParallelEmbedding):
    # 一句话概括：词表并行输出头（LMHead）：继承词表切分，负责把最终隐藏向量投影成词表打分 logits，并在 Prefill 时只切每条请求的末字省算力。
    def __init__(self, num_embeddings: int, embedding_dim: int, bias: bool = False):
        # 一句话概括：初始化词表并行 LMHead：复用父类的词表按行切分，并强制不带偏置 bias。
        assert not bias
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor):
        # 一句话概括：LMHead 前向：Prefill 时先按 cu_seqlens_q 精准只留每条请求最后 1 个 token，再投影词表并 gather 汇总到 rank 0。
        context = get_context()
        if context.is_prefill:
            # 🔥 【神级推理剪枝！】假设 2 条请求长度 100 和 250，cu_seqlens_q = [0, 100, 350]
            #    cu_seqlens_q[1:] - 1 = [99, 349] —— 精准只取每条请求的最后 1 个 token！
            #    1000 token 的 Prompt 只投影 1 行而不是 1000 行，算力与显存直降 1000 倍！
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        logits = F.linear(x, self.weight)                     # 每张卡算出自己负责那 1/TP 词表的 logits 列
        if self.tp_size > 1:
            # 只有 rank 0 需要完整 logits 去做 Sampler 采样 → 用 gather 收拢到 rank 0 再拼接，比 all_gather 省流量！
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            dist.gather(logits, all_logits, 0)
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None
        return logits                                         # rank 0 得 [B, V]，其他 rank 返回 None
```

> **🔑 面试必问（极其优雅的统一规律！）：为什么同是词表并行，`Embedding` 用 `all_reduce`，而 `ParallelLMHead` 用 `gather`？**
> - **`Embedding` 查表数学上等价于 `one-hot 向量 [1, V] × 权重 [V, H]`**：词表维 `V` 是这次矩阵乘的**输入维（收缩维）**！各卡只算了部分内积，必须 **`all_reduce` 求和**；
> - **`LMHead` 是 `hidden [B, H] × 权重^T [H, V]`**：词表维 `V` 是**输出维**！各卡算的是不同词的独立 logits 列，要的是**横向拼接**，且只有 `rank 0` 做采样，所以用 **`dist.gather` + `torch.cat`**！
> - **一句话记死（和第 5 节 Column/Row 100% 统一）**：**切输入维就 `all_reduce`，切输出维就 `gather/concat`！**

---

### 七、全局黑板 `Context` 与核心心脏 `Attention`（对齐 Guide §7）

#### 1. 为什么需要全局黑板 `utils/context.py`？
每拍推理的 `is_prefill / cu_seqlens / slot_mapping / block_tables` 动态变化，但只有最底层的 `Attention` 和 `ParallelLMHead` 需要它们。不想把这 8 个参数一路透传穿过 28 层 `DecoderLayer.forward`，就放进进程级全局单例 `_CONTEXT`：`ModelRunner` 跑前 `set_context(...)`，底层直接 `get_context()`，跑完 `reset_context()`！

```python
# nanovllm/utils/context.py（全量 28 行真源码逐行注释）
from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    # 一句话概括：车间公共黑板（全局上下文）：打包存放本拍动态变化的阶段标记、Ragged 边界、槽位映射和页表，避免层层传参。
    is_prefill: bool = False                  # 当前拍是 Prefill(True) 还是 Decode(False)
    cu_seqlens_q: torch.Tensor | None = None  # Prefill Ragged 批次里各请求 Query 的前缀和下标，如 [0, 10, 35]
    cu_seqlens_k: torch.Tensor | None = None  # Prefill 各请求完整 Key/Value 的前缀和下标（含历史前缀缓存）
    max_seqlen_q: int = 0                     # 本轮单条请求最大 Query 长度（FlashAttn varlen 必需）
    max_seqlen_k: int = 0                     # 本轮单条请求最大 Key 长度
    slot_mapping: torch.Tensor | None = None  # 长度=[N]，每个新 token 要写进 KV 物理池的全局槽位号（-1 代表跳过！）
    context_lens: torch.Tensor | None = None  # Decode 时长度=[B]，每条请求当前总长度（含本轮新字）
    block_tables: torch.Tensor | None = None  # 二维页表 [B, max_num_blocks]，逻辑块号 → 物理块号

_CONTEXT = Context()                          # 进程级全局单例（每个 TP 进程独立一份）

def get_context():
    # 一句话概括：读取全局黑板：供底层 Attention 和 ParallelLMHead 随时直接拿到本拍调度元数据。
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0,
                slot_mapping=None, context_lens=None, block_tables=None):
    # 一句话概括：写入全局黑板：每拍前向开始前由 ModelRunner 把本拍准备好的 GPU 元数据一次性挂上去。
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                       slot_mapping, context_lens, block_tables)

def reset_context():
    # 一句话概括：擦除全局黑板：每拍结束后清空全局上下文，释放临时 GPU 张量引用防止显存泄漏。
    global _CONTEXT
    _CONTEXT = Context()                      # 每拍结束释放引用，避免旧张量滞留显存
```

#### 2. `layers/attention.py`：10 行 Triton 写 KV + FlashAttention 两条路径

- **7.1 为什么 `store_kvcache` 非要用 Triton 写，而不用一行 PyTorch `k_cache[slot_mapping] = key`？** 🔥（AIInfraGuide 3.3 必考点！）
  - **真凶是 CUDA Graph 的静态形状要求！**
  - Decode 启用 CUDA Graph 时，为了匹配预录的固定档位（如真实有 3 条请求，补齐到档位 `4`），补出来的 Padding 废 token 的 `slot_mapping` 会被填成 **`-1`**（不能真的写进 KV 池，否则踩坏别人显存！）。
  - 如果用 PyTorch 索引赋值，就必须先用掩码筛选 `valid = slot_mapping != -1`——但筛选后的有效长度是**数据依赖的动态形状**，CUDA Graph 根本无法捕获！
  - 而 **10 行 Triton Kernel** 永远固定发射 `N` 个 Program（外部张量形状 100% 静态不变），在核内加一句 **`if slot == -1: return`**，完美兼顾零拷贝（通过 `key.stride(0)` 直读 `qkv.split` 视图）、极限合并带宽与 CUDA Graph 捕获！

- **7.2 Prefill 与 Decode 为什么走两条不同的 FlashAttention 接口？**
  - **Prefill（Compute-Bound）→ `flash_attn_varlen_func`**：一次算多条变长 Ragged 序列，靠 `cu_seqlens_q / cu_seqlens_k` 隔离各请求，`causal=True` 自动分块裁剪右上三角。
    - **🔑 什么时候 Prefill 也会带上 `block_tables`（并把 `k, v` 换成 `k_cache, v_cache`）？**
      有两种场景：**① 命中了前缀缓存（Prefix Cache）**；**② Chunked Prefill 的后续分块**（前面的块上一拍已经算完写进 Cache 了）。这两种场景下 Q 都比 K 短，判断条件统一为 **`cu_seqlens_k[-1] > cu_seqlens_q[-1]`**！
  - **Decode（Memory-Bound）→ `flash_attn_with_kvcache`**：每条请求只新增 1 个新 Query（`q.unsqueeze(1)` 补出长度维 `1`），K/V 全部按 `block_table` 和 `cache_seqlens` 去物理池里捞，底层自带 Split-KV（Flash-Decoding）吃满 SM！

```python
# nanovllm/layers/attention.py（全量 67 行真源码逐行注释）
import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,          # 新算出的 K 裸指针，逻辑形状 [N, num_kv_heads, head_dim]
    key_stride,       # 相邻两 token 的元素步长 key.stride(0)（因从 qkv.split 切出，中间隔着 q/v，未必等于 D！）
    value_ptr,        # 新算出的 V 裸指针
    value_stride,     # value.stride(0)
    k_cache_ptr,      # 物理 K 池首地址，逻辑视作 [num_blocks * block_size, D]
    v_cache_ptr,      # 物理 V 池首地址
    slot_mapping_ptr, # [N]，slot_mapping[idx] = physical_block_id * block_size + offset
    D: tl.constexpr,  # 编译期常数：单 token 全部 KV 头元素总数 = num_kv_heads * head_dim（2 的幂次）
):
    # 一句话概括：10 行 Triton 写 KV 核心：每个 GPU Program 搬运 1 个 token，把新算出的 K/V 按 slot_mapping 离散塞进 Paged 物理池（slot=-1 直接跳过保静态图）。
    idx = tl.program_id(0)                              # 1 个 Program（Block）负责搬运第 idx 个 token！
    slot = tl.load(slot_mapping_ptr + idx)              # 读目标物理槽位编号
    if slot == -1: return                               # 🔑 CUDA Graph Padding 废位直接跳过，外部形状仍静态！
    key_offsets = idx * key_stride + tl.arange(0, D)    # 用 key_stride 零拷贝直读 split 视图，省掉 .contiguous()！
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)                # 1 次合并读进片上寄存器，形状 (D,)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)          # 物理池目标槽位的连续 D 个偏移
    tl.store(k_cache_ptr + cache_offsets, key)          # 1 次合并写回物理 K 池
    tl.store(v_cache_ptr + cache_offsets, value)        # 1 次合并写回物理 V 池


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    # 一句话概括：Triton 写 KV 的 Python 包装：校验张量内存连续性、算出单 token 元素宽度 D，然后发射 N 个并行 Program 写入 KV 池。
    N, num_heads, head_dim = key.shape                  # 注意这里的 num_heads 实际是本 rank 的 KV 头数！
    D = num_heads * head_dim                            # 单个 token 在本层要存的总元素数（如 8 * 128 = 1024）
    assert key.stride(-1) == 1 and value.stride(-1) == 1            # 确保最后一维连续
    assert key.stride(1) == head_dim and value.stride(1) == head_dim# 确保头维与 head_dim 紧挨，可拍平成连续 D 长度
    assert k_cache.stride(1) == D and v_cache.stride(1) == D        # 确保物理池每个槽位宽正好是 D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):
    # 一句话概括：核心 Attention 算子模块：负责把新算出的 K/V 落盘进物理池，并按 Prefill/Decode 自动路由到对应的 FlashAttention 高速通道。

    def __init__(self, num_heads, head_dim, scale, num_kv_heads):
        # 一句话概括：初始化 Attention 层：记下本卡头数与缩放因子，先把 k_cache/v_cache 占位为空，等 ModelRunner 建好大显存池再切片绑进来。
        super().__init__()
        self.num_heads = num_heads                      # 本卡分到的 Q 头数
        self.head_dim = head_dim                        # 单头维度 d
        self.scale = scale                              # 1 / sqrt(d)
        self.num_kv_heads = num_kv_heads                # 本卡分到的 KV 头数（GQA）
        # 初始化先占空张量；ModelRunner.allocate_kv_cache() 建好 6D 显存池后把本层切片直接塞进来！
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        # 一句话概括：Attention 前向：先调 Triton 写新 K/V 进物理池，再分流——Prefill 走变长 varlen，Decode 走分页 with_kvcache。
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        # Warmup 阶段 k_cache 还是空的，跳过写入；正常推理先调用 Triton 把本轮新 K/V 落盘！
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            # 命中前缀缓存 / Chunked Prefill 后续块：历史 KV 已在物理池里 → 直接把 k, v 换成整块池子！
            if context.block_tables is not None:
                k, v = k_cache, v_cache
            # 路径 1：Prefill 变长注意力（吃 Ragged 张量 + cu_seqlens + 因果掩码）
            o = flash_attn_varlen_func(
                q, k, v,
                max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                softmax_scale=self.scale, causal=True, block_table=context.block_tables,
            )
        else:
            # 路径 2：Decode 分页注意力（q 补长度维 1 变 [B, 1, H, d]，按 block_table 去物理池捞全部历史 KV！）
            o = flash_attn_with_kvcache(
                q.unsqueeze(1), k_cache, v_cache,
                cache_seqlens=context.context_lens, block_table=context.block_tables,
                softmax_scale=self.scale, causal=True,
            )
        return o
```

---

### 八、`Qwen3` 完整组装、QK-Norm 与权重映射（对齐 Guide §8）

把上面所有积木装成完整的 `models/qwen3.py`，每行右边紧贴标注**【对应架构图第几站 + 原理 + Shape】**：

```python
# nanovllm/models/qwen3.py（核心前向组装，带架构站号与原理双栏注释）

class Qwen3Attention(nn.Module):
    # 一句话概括：完整 Qwen3 注意力子层：把 QKV 融合投影、GQA 拆头、Qwen3 专属 QK-Norm、RoPE、Attention 与 o_proj 串成一条流水线。
    # (__init__ 核心逻辑：算本卡 num_heads / num_kv_heads，建 qkv_proj / o_proj / get_rope / Attention；
    #  若 not self.qkv_bias 则建 q_norm = RMSNorm(head_dim), k_norm = RMSNorm(head_dim))

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        # 一句话概括：Qwen3Attention 前向：算合并 QKV → 拆多头 → 做 QK-Norm 稳模长 → 注入 RoPE → 写 KV 算注意力 → 拼回多头过 o_proj。
        # 【站3 QKV 3合1融合投影】1 次列并行大 GEMM 造出 Q(查什么)/K(标签)/V(内容): [T, H] -> [T, q_size + 2*kv_size]
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)   # 零拷贝切出视图
        # 【站3 GQA 拆多头】reshape 成 [T, 头数, head_dim]（不转置，直接满足 FlashAttn varlen 输入布局！）
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        # 【站3.5 Qwen3 专属 QK-Norm】在最后一维 head_dim 上逐头做 RMSNorm，按住模长防点积过大把 Softmax 推饱和！
        if not self.qkv_bias:                                  # Qwen3 配置 attention_bias=False → 走 QK-Norm；Qwen2 为 True 跳过
            q = self.q_norm(q)
            k = self.k_norm(k)
        # 【站4 RoPE 旋转位置编码】只转 Q/K 注入相对距离，不动 V
        q, k = self.rotary_emb(positions, q, k)
        # 【站5 写 Paged KV + FlashAttention】Triton 落盘新 KV + 因果掩码算注意力: -> [T, n_q, d]
        o = self.attn(q, k, v)
        # 【站6 拼回多头 + W_O 输出投影】跨头融合回统一语义空间（RowParallel，TP>1 时触发第 1 次 all_reduce）: -> [T, H]
        output = self.o_proj(o.flatten(1, -1))
        return output


class Qwen3MLP(nn.Module):
    # 一句话概括：完整 Qwen3 前馈网络（SwiGLU MLP）：给每个 token 独立做「合并升维 → 门控激活 → 降维写回」非线性加工。
    def forward(self, x):
        # 一句话概括：Qwen3MLP 前向：一次大 GEMM 算完 gate 和 up，过 SiluAndMul 门控筛选，再经 down_proj 压回 hidden_size。
        # 【站8 Gate & Up 2合1升维】1 次列并行大 GEMM: [T, H] -> [T, 2*I/tp]
        gate_up = self.gate_up_proj(x)
        # 【站8 SwiGLU 门控激活】SiLU(gate) * up (@torch.compile 融合): -> [T, I/tp]
        x = self.act_fn(gate_up)
        # 【站8 Down 降维写回】RowParallel（TP>1 时触发本层第 2 次 all_reduce）: -> [T, H]
        x = self.down_proj(x)
        return x


class Qwen3Model(nn.Module):
    # 一句话概括：Qwen3 主干网络（不含 LMHead）：串联词嵌入、L 层 Decoder Block 和最终 RMSNorm，把 token ID 变成富含上下文的隐藏向量。
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # 一句话概括：Qwen3Model 前向：先查 Embedding，再用残差接力棒依次穿过所有 DecoderLayer，最后在末尾 Norm 收尾残差。
        # 【站1 Embedding】离散 token ID 查表变语义向量: [T] -> [T, H]
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        # 【站2~8 堆叠 L 层 Decoder Block】残差一路跨层延迟融合传递: [T, H] -> [T, H]
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        # 【站9 Final RMSNorm + 末层残差收尾】把最后一层 MLP 输出加回残差主干再做最终 Norm: [T, H]
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3ForCausalLM(nn.Module):
    # 一句话概括：Qwen3 完整因果语言模型外壳：在主干 Qwen3Model 上接出 ParallelLMHead，并声明磁盘权重到合并大矩阵的映射关系。
    # 【权重合并翻译表】磁盘 safetensors 里是分开存的 5 个权重；loader.py 遍历时按子串查此表，
    # 自动替换参数名并带上对应的 shard_id（QKV 用字符串，Merged 用整数），回调各类的 weight_loader 拼进大矩阵！
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, config: Qwen3Config):
        # 一句话概括：初始化 Qwen3ForCausalLM：组装主干与 LMHead，若开启 tie_word_embeddings 则让两者直接共享同一份词表显存。
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        # 🔑 权重共享（tie_word_embeddings）：Qwen3-0.6B 等小模型 Embedding 和 LMHead 共用同一块显存！
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # 一句话概括：模型主干前向：只跑到最终 hidden_states 就停下，方便 CUDA Graph 干净捕获、把 LMHead 留在图外。
        # 🔑 只算到 hidden_states 为止！让 CUDA Graph 只捕获到这里，把 LMHead 与采样留在图外！
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # 一句话概括：单独计算词表打分 logits：调用 ParallelLMHead（Prefill 自动末位剪枝），把隐藏状态投影成词表分数。
        # 【站10 末位切片 + 词表投影】单独拆出供 ModelRunner 在图外调用 -> rank 0 得 [B, V]
        return self.lm_head(hidden_states)
```

> #### 📌 个人 PyTorch 语法便签：`view(-1)` 啥意思？
> ```python
> q = q.view(-1, self.num_heads, self.head_dim)
> ```
> **`-1` 的意思是：“这一维大小懒得手算，请 PyTorch 按总元素数自动帮我推算！”**
> - 例：`q` 进来是 `[10, 4096]`，`num_heads=32, head_dim=128`，自动算出 $(10 \times 4096)/(32 \times 128) = 10$ → 变成 `[10, 32, 128]`；
> - 规则：① **只能写一个 `-1`**；② **零拷贝**（不搬显存数据，只改 `shape/stride` 元数据）。

#### 🔑 组装层 4 个必记工程细节（对齐 Guide §8）
1. **QK-Norm 怎么触发？** `Qwen3DecoderLayer` 读取 `getattr(config, 'attention_bias', True)` 传给 `qkv_bias`：Qwen3 配置为 `False` → 走 `q_norm / k_norm`；带 QKV bias 的 Qwen2 为 `True` → 不做 QK-Norm。且因为 `RMSNorm` 作用在张量最后一维，先 `view(-1, num_heads, head_dim)` 再送进 `RMSNorm(head_dim)` 天然就是逐头归一化！
2. **`packed_modules_mapping` 怎么和 `utils/loader.py` 配合？** `loader.py` 遍历 `*.safetensors` 的每个权重名，命中表里子串（如 `"q_proj"`）就把名字替换成 `"qkv_proj"`，取出对应参数挂载的自定义 `weight_loader(param, tensor, shard_id)` 把它精准切进本卡分片偏移处。
3. **`tie_word_embeddings` 共享存储**：把 `lm_head.weight.data` 直接指向 `embed_tokens.weight.data`，加载完 embedding 权重后 `lm_head` 自动就绪，直接省下一整张 15 万词表的大权重显存！
4. **为什么 `forward()` 和 `compute_logits()` 要拆成两个方法？** 因为 Decode 的 **CUDA Graph 只捕获到 `hidden_states` 为止**，`ParallelLMHead`（包含 Prefill 动态末位切片与 `gather`）和 `Sampler` 都在 Graph 之外调用，结构极干净！

---

### 九、`Sampler`：4 行代码与 Gumbel-Max 严格数学证明（对齐 Guide §9）

- **痛点**：`logits` 只是任意实数，需要按每条请求自己的温度 `temperature` 抽样出下一个词；标准 `torch.multinomial` 需要做前缀和 + 二分查找，慢且难以被编译器融合。
- **破局（4 行纯逐元素 + `argmax`，`@torch.compile` 一步融完！）**：

```python
# nanovllm/layers/sampler.py（全量 13 行真源码逐行注释）
import torch
from torch import nn


class Sampler(nn.Module):
    # 一句话概括：GPU 向量化温度采样器：用 4 行 Gumbel-Max 无分支技巧，按每条请求各自的温度从 logits 里抽样出下一个 token。

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        # 一句话概括：采样前向：logits 除以温度过 Softmax 变概率，再算 probs / Exp(1) 取 argmax，高速等价实现按概率分布抽样。
        # 1) 升 FP32，每行除以各自请求的温度（unsqueeze(1) 广播到词表维 V）
        #    ⚠️ 温度为 0 会直接除零 → 这正是 3.2 里 SamplingParams 断言 temperature > 1e-10 的原因！
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        # 2) 转成合法概率分布 p = [p_1, p_2, ..., p_V]
        probs = torch.softmax(logits, dim=-1)
        # 3) 生成独立标准指数随机数 E_i ~ Exp(1)（clamp_min 防除 0），取 argmax(p_i / E_i)！
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return sample_tokens                                  # 返回 [B]，仅在 rank 0 执行！
```

#### 🔥 面试手推：3 行证明 $\arg\max_i \frac{p_i}{E_i} \sim \text{Categorical}(p)$
设 $E_1, \dots, E_V \stackrel{\text{i.i.d.}}{\sim} \text{Exp}(1)$（密度 $f(t)=e^{-t}$），令 $T_i = \frac{E_i}{p_i}$：
1. 取倒数等价转换：$\arg\max_i \frac{p_i}{E_i} = \arg\min_i \frac{E_i}{p_i} = \arg\min_i T_i$；
2. 尺度变换性质：因为 $P(T_i > t) = P(E_i > p_i t) = e^{-p_i t}$，所以 $T_i \sim \text{Exp}(p_i)$（速率为 $p_i$ 的独立泊松等待时间）；
3. 独立指数分布竞争到达定理：一组速率为 $p_1, \dots, p_V$ 的独立指数随机变量中，第 $i$ 个最先到达（最小）的概率严格等于：
   $$P\big(T_i = \min_j T_j\big) = \frac{p_i}{\sum_{j=1}^{V} p_j} = \frac{p_i}{1} = p_i \quad \square$$
- **工程补充**：采样**只在 `rank 0` 执行**（其他 rank 的 `compute_logits` 和 `run` 均返回 `None`）；`nano-vllm` 为保持极简未实现 top-k / top-p / 重复惩罚。

---

### 十、3.3 一张表收口 + 对照 AIInfraGuide 3.3 全部 9 条自我检验清单

| 模块文件 | 解决的痛点 | 核心代码机制 |
|---|---|---|
| `models/qwen3.py` | 碎片 GEMM + 残差反复落地 HBM + Qwen3 训练稳压 | `qkv_proj`/`gate_up_proj` 权重融合 + 跨层延迟 `residual` 接力棒 + QK-Norm + `packed_modules_mapping` + `tie_word_embeddings` |
| `layernorm / rope / activation / sampler` | Memory-Bound 小算子多遍读写 + `multinomial` 慢 | 全部贴 **`@torch.compile`** 自动生成融合 Triton + `get_rope` `@lru_cache(1)` 共享查表 + `argmax(p/E)` 采样 |
| `layers/linear.py` | 多卡切分通信开销大 | Megatron **Column 切输出 + Row 收输入**，每层仅 **2 次 `all_reduce`**；TP 受限于整除 Q/KV 头数 |
| `layers/embed_head.py` | 大词表显存重 + Prefill 投影全部 token 算力爆炸 | `Embedding` 切输入维用 `all_reduce`；`LMHead` 切输出维用 `gather` + **`cu_seqlens_q[1:]-1` 末位剪枝** |
| `utils/context.py` + `layers/attention.py` | 动态元数据透传 + CUDA Graph 写 KV 静态形状 + 双阶段形态差异 | 全局单例 `Context` + **10 行 Triton `store_kvcache`（`slot==-1` 跳过保静态图）** + `flash_attn_varlen` / `flash_attn_with_kvcache` |

#### 🎯 对照 AIInfraGuide 3.3 全部 9 条自我检验清单
1. 能画出 `Qwen3DecoderLayer` 的数据流，并解释残差为什么能延迟放进下一处 `RMSNorm` 融合。
2. 能说清 `RMSNorm` 相比 `LayerNorm` 省了什么、为什么方差要在 FP32 算，以及 `RoPE` 为什么只作用于 Q/K 不碰 V。
3. 能解释 `SwiGLU` 为什么把 `gate` 和 `up` 合并成一个 `MergedColumnParallelLinear` 再切。
4. 能区分 `ColumnParallelLinear` 与 `RowParallelLinear` 的切分维度与通信方式，并说明每层为何恰好 2 次 `all_reduce`（以及 `bias` 为何只在 `rank 0` 加）。
5. 能说出 Qwen3-0.6B 在 `nano-vllm` 里可用的 TP 度（`1/2/4/8`），并解释硬上限来自 KV 头数整除约束。
6. 能用统一规律解释词表并行里 `Embedding` 用 `all_reduce`、`ParallelLMHead` 用 `gather` 的原因，以及 Prefill 末位切片怎么省算力。
7. 能说出 `Attention` 在 Prefill 与 Decode 分别调哪个 FlashAttention 接口，以及 Prefill 在哪两种情况下会带上 `block_table`（统一判据 `cu_seqlens_k[-1] > cu_seqlens_q[-1]`）。
8. 能解释 `store_kvcache` 为什么必须用 Triton 写（CUDA Graph 的 `slot == -1` 静态形状要求 + `key.stride(0)` 零拷贝），而不用 PyTorch 索引赋值。
9. 能 3 行证明 `argmax(p_i / E_i)`（$E_i \sim \text{Exp}(1)$）严格等价于按概率 $p$ 抽样。

---

## 3.4 KV Cache 与 `BlockManager`（对照 AIInfraGuide 3.4 深度升级版）

### 〇、先搭桥：CPU 账本（本节）↔ GPU 显存池（3.3 & 3.6）是怎么对接的？

读 `block_manager.py` 前，先记住一条铁律：**整个 `block_manager.py` 一行 PyTorch / CUDA 代码都不写，一丁点 GPU Tensor 都不碰！** 整套 Paged KV Cache 分成上下两层：

```text
【上层：CPU 账房（本节 3.4 主角）】  sequence.py + block_manager.py
  • 只管整数编号 block_id ∈ [0, num_blocks - 1]
  • 记录：谁用了哪几块 (seq.block_table)、每块被几个人共享 (ref_count)、块内容指纹 (hash)
         │
         │  每拍由 ModelRunner 翻译成 GPU 槽位下标：
         │  slot = seq.block_table[pos // 256] * 256 + (pos % 256)
         ▼
【下层：GPU 物理池（model_runner.py + 3.3 attention.py）】
  • 启动时 allocate_kv_cache() 一次性划出 1 块巨型 6D 连续显存：
    self.kv_cache = torch.empty(2, num_layers, num_blocks, 256, num_kv_heads, head_dim)
                                │      │            │       │
                              K/V    第几层      物理块号  块内槽位(0~255)
  • 切片挂给每层 Attention.k_cache / v_cache；前向时 10 行 Triton store_kvcache 按 slot 离散写入！
```

> **直接挂钩第 1 章手算的显存公式！**
> `model_runner.py` 第 112 行算单块物理显存大小的真实代码就是：
> `block_bytes = 2 * num_hidden_layers * block_size * num_kv_heads * head_dim * dtype.itemsize`
> 比如 Llama-3-8B（FP16）：`0.125 MB/token × 256 = 32 MB/块`；启动时测完剩余可用显存，整除 `block_bytes` 就得到总块数 `num_kvcache_blocks`！

---

### 一、为什么 KV 要分块？为什么 `nano-vllm` 偏偏选 `block_size = 256`？

- **痛点（接第 2 章）**：传统做法按 `max_model_len` 给每条请求预留一大段连续显存，但请求实际长度参差不齐且生成前不可知 → 造成 **60%～80% 内部碎片 + 外部碎片**。
- **破局**：照搬操作系统的**虚拟内存分页（Paging）**——显存切成固定大小的物理块（Physical Block），逻辑上连续的序列通过一张页表（`block_table`）映射到显存里东一块、西一块的物理块。
- **⚠️ 关键细节：为什么 vLLM 常用 `block_size = 16`，而 `nano-vllm` 设成 `256`？**
  - **硬约束**：`nano-vllm` 直接调用官方 `flash-attn` 库的分页 KV 算子（`flash_attn_with_kvcache`），它底层 CUDA Kernel 硬性要求 `page_block_size` **必须是 `256` 的倍数**，`256` 已经是能选的最小值！
  - **工程权衡（面试必考）**：
    - **大块（256）的好处**：页表 `block_table` 缩短 16×、前缀哈希计算次数少 16×、块内 256 个 token 物理绝对连续（GPU 访存带宽极佳）；
    - **大块（256）的代价**：① **末块内部碎片变大**（每条请求末块平均浪费 `128` 个 token 槽位）；② **前缀缓存匹配粒度变粗**（只能按 256 的整数倍复用，后面第 5 节会亲手算！）。

---

### 二、`Block`：最小物理块元数据与“三态生命周期”

#### 1. 痛点与破局
GPU 里一块物理显存只是冷冰冰的字节数组，调度器需要一张“登记卡片”记录 3 件事：**有几条请求正在共享它？它里面的内容指纹（哈希）是多少？原始 token 是什么（防止哈希撞车）？** 这张卡片就是 `Block`。

#### 2. 全量真源码逐行注释（`block_manager.py` L8–L24）

```python
class Block:
    # 一句话概括：单个物理 KV 块的 CPU 登记卡片：只存块号、引用计数、链式哈希和原始 token 列表，不存真实显存。

    def __init__(self, block_id):
        # 一句话概括：初始化物理块卡片：绑定永久物理块号 block_id，初始设为无人引用（ref_count=0）、未满未登记（hash=-1）。
        self.block_id = block_id   # 物理块编号（0 ~ num_blocks-1），永久固定，对应 GPU 池的第 block_id 块
        self.ref_count = 0         # 引用计数：当前有几条活跃请求指向这块；只有降到 0 才能放回空闲队列
        self.hash = -1             # 块内容链式哈希；-1 表示“未填满/未登记”，绝不允许被其他请求复用
        self.token_ids = []        # 存下块内 256 个原始 token_id，哈希命中后再逐个比对，彻底杜绝哈希碰撞误复用

    def update(self, hash: int, token_ids: list[int]):
        # 一句话概括：登记满块指纹：当这块刚好写满 256 个 token 后，把算好的链式哈希和原始 token 记到卡片上，开放前缀共享。
        # 当本块恰好填满 256 个 token、且 KV 已算完写入 GPU 后，由 hash_blocks() 调用登记指纹
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        # 一句话概括：把物理块擦成白板：这块被新请求征用准备覆写新数据时，重置为 ref_count=1 并清空旧哈希与旧 token。
        # 当一块空闲物理块被真正征用、准备覆盖写入新数据时，由 _allocate_block() 调用重置
        self.ref_count = 1         # 刚分给 1 条请求，引用计数置 1
        self.hash = -1             # 清空旧指纹（新数据还没填满，不能共享）
        self.token_ids = []        # 清空旧 token 列表
```

#### 3. 🔥 核心图解：`Block` 的「三态生命周期」+ 为什么不需要 Copy-on-Write？

把整个 `block_manager.py` 读穿的关键，就是看懂一块 `Block` 一生只有 **3 种状态**：

```text
  ┌──────────────────────────┐                      ┌───────────────────────────────────────┐
  │ 状态 A：纯空闲态 (白板)   │  _allocate_block()   │ 状态 B：活跃使用态 (在 used_block_ids) │
  │  在 free_block_ids 里     │ ──────────────────► │  ref_count >= 1                       │
  │  ref_count = 0           │  popleft() + reset() │  • 未满时：hash = -1 (独占，不可共享)  │
  │  hash = -1               │                      │  • 填满后：hash_blocks() 登记 hash!= -1│
  └──────────────────────────┘                      │    (只读满块！可被热命中 ref_count += 1)│
               ▲                                    └──────────────┬───────────────▲────────┘
               │ 排到队头被新请求抢走覆盖                           │               │
               │ _allocate_block():                                │ deallocate()  │ allocate()
               │ 删旧 hash 映射 → reset()                          │ ref_count==0  │ 幽灵复活！
               │                                                   ▼               │ remove()+ref=1
  ┌────────────┴───────────────────────────────────────────────────┴───────────────┴────────┐
  │ 状态 C：幽灵热缓存态 (在 free_block_ids 队尾，GPU 里的真实 KV 数据其实还热乎着没被覆盖！)   │
  │   ref_count = 0，但 hash != -1 且 token_ids 完整保留，hash_to_block_id 依然指向它！      │
  └─────────────────────────────────────────────────────────────────────────────────────────┘
```

- **🎯 面试必问：第 2 章讲 PagedAttention 时提到 Copy-on-Write（写时复制），为什么 `nano-vllm` 完全没写 CoW？**
  - 需要 CoW 的前提是：**“多个请求共享了同一个还会被修改（追加写）的块”**（例如 Beam Search 在一个未满的块上分叉出多条路径）。
  - `nano-vllm` 没有 Beam Search，而且立了死规矩：**只有填满 256 个 token 的“满块”才会算 `hash` 被共享！** 满块的内容从此变成**永久只读**；任何请求要写新 token，一定写在自己**独占的未满末块**里，或者跨界新开一块**独占块**。**共享块永远只读、可写块永远独占 → 天然 0 冲突，根本不需要 CoW！**

---

### 三、`Sequence`：一条请求的完整状态机与跨进程瘦身

#### 1. 痛点与破局
引擎同时并发几百条请求，每条请求走到哪一步了（在排队 / 在 Prefill 第几个 Chunk / 在 Decode / 已结束）、占了哪几块物理显存、各自采样温度是多少，全打包在 `Sequence` 对象里。

#### 2. 全量真源码逐行注释（`sequence.py` L1–L83）

```python
from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    # 一句话概括：单条请求的生命周期状态枚举：标记订单当前是在排队（WAITING）、解码中（RUNNING）还是已完工（FINISHED）。
    WAITING = auto()   # 刚进来在等待队列里，或显存不够被抢占(preempt)踢回等待队列
    RUNNING = auto()   # 已拿到 KV 块并正在运行（Prefill 完进入 Decode）
    FINISHED = auto()  # 已收尾（命中 EOS 或达到 max_tokens）


class Sequence:
    # 一句话概括：单条用户请求的「订单档案袋」：全程追踪一条请求的状态、所有 token、缓存/调度进度、页表 block_table 和采样参数。
    block_size = 256     # 类变量：全局统一的块大小（256 token/块）
    counter = count()    # 类变量：全局自增 ID 生成器（0, 1, 2, ...），确保返回结果能按输入顺序排回

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        # 一句话概括：创建一条新请求订单：分配全局唯一递增 seq_id、拷贝 prompt、初始化进度指针和空页表，状态置为 WAITING。
        self.seq_id = next(Sequence.counter)         # 唯一请求编号
        self.status = SequenceStatus.WAITING         # 初始状态：排队等待
        self.token_ids = copy(token_ids)             # 浅拷贝一份完整序列(prompt + 生成)，防止修改调用方原列表
        self.last_token = token_ids[-1]              # 末尾 token 单独缓存一份：Decode 阶段模型唯一需要的输入！
        self.num_tokens = len(self.token_ids)        # 当前总 token 数（prompt + 已生成）
        self.num_prompt_tokens = len(token_ids)      # 原始 prompt 长度（固定不变，用于区分输入和输出）
        self.num_cached_tokens = 0                   # 【关键进度指针1】KV 已算好并落盘进物理池的 token 数
        self.num_scheduled_tokens = 0                # 【关键进度指针2】本轮调度决定送进 GPU 计算的 token 数
        self.is_prefill = True                       # 是否处于 Prefill 阶段（注意是可变属性，被抢占时会重置回 True！）
        self.block_table = []                        # 【OS 页表】block_table[i] = 第 i 个逻辑块对应的物理 block_id
        # 采样参数直接摊平存成标量属性，避免多一次对象嵌套寻址
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        # 一句话概括：让 len(seq) 直接返回这条请求当前的 token 总长度（prompt + 已生成）。
        return self.num_tokens                       # 支持直接写 len(seq)

    def __getitem__(self, key):
        # 一句话概括：让 seq[start:end] 可以直接像列表一样切片读取这条请求的 token_ids。
        return self.token_ids[key]                   # 支持直接切片 seq[start:end]（prepare_prefill 里直接用！）

    @property
    def is_finished(self):
        # 一句话概括：快捷属性：判断这条请求是不是已经进入 FINISHED 完工状态。
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        # 一句话概括：快捷属性：计算这条请求到目前为止新生成了多少个 token（用于判 max_tokens）。
        return self.num_tokens - self.num_prompt_tokens  # 已生成的新 token 数（用于判断是否达到 max_tokens）

    @property
    def prompt_token_ids(self):
        # 一句话概括：快捷属性：切出这条请求最原始的输入 prompt token 列表。
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        # 一句话概括：快捷属性：切出这条请求所有新生成的回答 token 列表（最终解码返回给用户的部分）。
        return self.token_ids[self.num_prompt_tokens:]   # 最终只把生成部分 decode 返回给用户

    @property
    def num_blocks(self):
        # 一句话概括：快捷属性：向上取整算出这条请求当前一共需要占多少个物理 KV 块。
        # 向上取整：整条序列一共需要占几个物理块，等价于 ceil(num_tokens / block_size)
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        # 一句话概括：快捷属性：算出最后一个逻辑块里当前实际装了几个 token（1～256）。
        # 最后一个逻辑块里实际装了多少个 token（范围 1 ~ 256）
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        # 一句话概括：逻辑块切片器：取出第 i 个逻辑块里的那段 token_ids（最多 256 个），拿去算前缀哈希和二次比对。
        # 取出第 i 个逻辑块对应的 token_id 切片（满块长 256，末块长 1~256），供哈希与二次校验用
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        # 一句话概括：追加新生成词：把本拍刚采出的 1 个新 token 塞进序列末尾，并同步刷新 last_token 和总长度。
        # 每步采样出新词后，在 scheduler.postprocess() 中追加到序列末尾
        self.token_ids.append(token_id)
        self.last_token = token_id                   # 同步刷新末尾 token
        self.num_tokens += 1

    # ==================== 【跨进程 IPC 极致瘦身魔法】 ====================
    def __getstate__(self):
        # 一句话概括：跨进程序列化瘦身器（多卡 TP 专用）：Prefill 发整段 token_ids，Decode 只发最后 1 个整数 last_token，砍掉巨量 IPC 传输开销。
        # Python pickle 序列化钩子（TP > 1 时，rank 0 通过共享内存广播 seqs 给 rank 1..N 自动触发）：
        # • Prefill 时 worker 需要按切片读整段 token_ids；
        # • Decode 时 worker 只需要 1 个整数 last_token，绝不白白序列化几千个历史 token_ids！
        last_state = self.last_token if not self.is_prefill else self.token_ids
        # 采样参数只在 rank 0 用，不打包；只发 GPU 前向计算必需的 6 个字段！
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens,
                self.num_scheduled_tokens, self.block_table, last_state)

    def __setstate__(self, state):
        # 一句话概括：跨进程反序列化还原器：Worker 收到列表就恢复成 Prefill 序列，收到单个整数就只保留 last_token、token_ids 直接留空省内存。
        # Worker 进程反序列化还原钩子
        (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens,
         self.num_scheduled_tokens, self.block_table, last_state) = state
        if isinstance(last_state, list):             # 收到 list → Prefill 模式
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:                                        # 收到 int → Decode 模式，token_ids 直接留空省内存！
            self.token_ids = []
            self.last_token = last_state
```

#### 3. 3 个必须盯住的设计细节
1. **双进度指针数轴（同时支撑 Prefix Cache 和 Chunked Prefill）**：
   ```text
   |<====== 已算完/已命中缓存的 KV ======>|<=== 本轮要进 GPU 算的 ===>|<=== 留给下一拍 Chunk ===>|
   0                           num_cached_tokens           +num_scheduled_tokens           num_tokens
   ```
   - 命中前缀缓存时：`allocate()` 直接把 `num_cached_tokens = num_cached_blocks * 256` 往前跳一大步；
   - 长 Prompt 走 Chunked Prefill 时：一拍算不完，本轮只算 `num_scheduled_tokens` 个，`postprocess` 累加进 `num_cached_tokens`，直到 `num_cached_tokens == num_tokens` 才算 Prefill 毕业、切进 `RUNNING` 队列！
2. **为什么 `is_prefill` 不是 `@property`，而是一个手动维护的变量？**
   - 第一次进 Decode 时由 `Scheduler` 设为 `False`；
   - 一旦并发太高把显存挤爆，`Scheduler.preempt(seq)` 抢占踢掉它、回收它的全部 KV 块，并把 **`seq.is_prefill = True`**，下次重新排班时它必须带着已经生成的历史词一起重走 Prefill！（如果做成判断 `num_completion_tokens == 0` 的 property，被抢占过的序列就永远回不去 Prefill 了！）
3. **为什么 `prepare_decode()` 必须读 `seq.last_token` 而不能写 `seq.token_ids[-1]`？**
   - 看上面 `__setstate__`！多卡 TP 时，Decode 阶段 Worker 进程收到的 `seq.token_ids` 是空列表 `[]`，写 `seq.token_ids[-1]` 会直接 `IndexError` 崩溃——这是 `__getstate__` 为了砍掉跨进程传输大数组开销留下的硬约定！

---

### 四、`BlockManager` 上篇：数据结构、分配、追加与回收

#### 1. 痛点与破局
`BlockManager` 只维护 **4 个纯 Python 数据结构**，就能以极简 120 行同时实现 **PagedAttention 分页 + 引用计数共享 + 近似 LRU 淘汰 + 前缀缓存**：

| 成员变量 | 类型 | 角色 |
|---|---|---|
| `self.blocks` | `list[Block]` | 全部物理块的元数据数组（下标即 `block_id`） |
| `self.hash_to_block_id` | `dict[int, int]` | 前缀缓存索引表：`链式哈希 h → 物理块号 block_id` |
| `self.free_block_ids` | `deque[int]` | 空闲块双向队列（**队头取走覆盖，队尾放入刚释放的块** → 天然近似 LRU！） |
| `self.used_block_ids` | `set[int]` | 正在被至少 1 条活跃请求引用的物理块号集合（`O(1)` 判别“活跃 vs 幽灵”） |

#### 2. 基础分配 / 追加 / 回收真源码逐行注释（`block_manager.py` L26–L57, L94–L109）

```python
class BlockManager:
    # 一句话概括：CPU 侧 KV 显存仓库账房：纯靠整数编号管理全部物理块的分配、懒追加、引用计数回收和链式哈希前缀缓存。

    def __init__(self, num_blocks: int, block_size: int):
        # 一句话概括：初始化 KV 账房：建好全部 Block 卡片、全局前缀哈希索引表、空闲块队列（近似 LRU）和活跃块集合。
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]   # 初始化全部物理块卡片
        self.hash_to_block_id: dict[int, int] = dict()                     # 哈希 -> block_id 缓存表
        self.free_block_ids: deque[int] = deque(range(num_blocks))         # 初始所有块都在空闲队列中
        self.used_block_ids: set[int] = set()                              # 初始无活跃块

    def _allocate_block(self) -> int:
        # 一句话概括：底层领 1 块新物理块：从空闲队头弹出最老的块，若它身上挂着旧幽灵哈希就安全注销，再擦白板登记为活跃块。
        # 1. 从空闲队列【队头】弹出最久没人用的块（近似 LRU 淘汰！）
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        # 2. 【魔鬼细节！】如果这块曾是个“幽灵缓存块”（有旧哈希），即将覆盖它之前要注销哈希表登记；
        #    但必须先校验 hash_to_block_id[block.hash] == block_id，防止误删别人后来覆盖写入的同名块！
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        # 3. 擦成白板（ref_count=1, hash=-1, token_ids=[]），正式转入活跃集合
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        # 一句话概括：底层还 1 块物理块：把引用计数归零的块移出活跃集合、放回空闲队尾，刻意保留哈希让它变成可复活的幽灵热缓存。
        # 仅在 ref_count 降到 0 时被调用：
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)      # 移出活跃集合
        self.free_block_ids.append(block_id)      # 放回空闲队列【队尾】！
        # ⚠️ 刻意【不清空】block.hash、block.token_ids 和 hash_to_block_id！
        #    让它进入“幽灵热缓存态”，在排到队头被真正覆盖前，新请求随时能原地复活它！

    def deallocate(self, seq: Sequence):
        # 一句话概括：回收整条请求占用的所有块：从尾块往头块倒序减引用计数，归零的放回空闲队尾（让公共前缀块活得最久），并清空页表。
        # 请求完成(FINISHED)或被抢占(preempt)时调用，回收整条请求占用的所有块
        for block_id in reversed(seq.block_table):  # 🔥 刻意【倒序】从尾块往头块释放！
            block = self.blocks[block_id]
            block.ref_count -= 1                    # 先减引用计数（别的请求还在共享的话绝不回收！）
            if block.ref_count == 0:                # 彻底没人引用了，才放入空闲队尾
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0                   # 清零已缓存进度（若是被抢占，下次得重新算/重新匹配）
        seq.block_table.clear()                     # 清空页表

    def can_append(self, seq: Sequence) -> bool:
        # 一句话概括：Decode 跨块预检：判断本轮新 token 是不是恰好落在新块第 1 格（len % 256 == 1），若是则检查空闲队列里还有没有空块。
        # Decode 阶段调度前检查：本轮是否需要新开 1 个物理块？
        # 技巧：Python 中 bool 可直接当 0/1 比较 → 跨新块首格需要 >=1 个空块，否则 >=0 恒为 True！
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)
		# 当 RHS 为 1 时，就是 blocksize=256，但是现在 seq 的 token 数量 257，那么需要多一个块；其他情况都直接加到旧块即可。那么 LHS 是剩余的可分配的块的数量。
    def may_append(self, seq: Sequence):
        # 一句话概括：Decode 懒续块：仅当本轮新 token 真正跨进新块第 1 格时，才从空闲池新领 1 块追加到 seq.block_table 末尾。
        # 通过 can_append() 检查后真正执行追加：仅当新 token 恰好落在新块第 1 格时，才懒分配 1 块！
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())
```

#### 3. 这段代码藏着 3 个极其精巧的工程巧思

1. **为什么 `can_append / may_append` 判断的是 `len(seq) % block_size == 1` 而不是 `== 0`？**
   - 拿 `block_size = 4` 走一遍 Decode 时间线：
     - 第 3 拍结束 `append_token()` 后 `len(seq) == 4`：块 `#0` 存了下标 0,1,2，**下标 3 还空着** → `4 % 4 == 0` → 不开新块（若第 4 字吐出 EOS 结束，0 块浪费！）；
     - 第 4 拍结束 `append_token()` 后 `len(seq) == 5`：块 `#0` 已满（4/4），第 5 字必须落进新块第 1 格 → `5 % 4 == 1`（`True == 1`）→ `can_append` 查 `>= 1`，`may_append` 懒分配新块 `#1`！
   
2. **为什么 `deallocate` 专门写 `reversed(seq.block_table)`（倒序释放）？**
   - 配合 `free_block_ids` 的 FIFO（队尾入、队头出）：假设请求占了 `[块0(System Prompt), 块1(提问), 块2(私有回答)]`，倒序释放后队头先淘汰最没复用价值的**尾部私有块**，最具共享价值的**开头公共前缀块**排在队尾活得最久！
   
3. **为什么 `_allocate_block` 删除哈希前要校验 `and self.hash_to_block_id.get(block.hash) == block_id`？**
   - 请求 A 和 B 同拍带着相同前缀一起 Prefill（各自领 `#2` 和 `#5`），`postprocess` 里后登记的 B 会把 `hash_to_block_id[h]` 覆盖成 `5`；以后 `#2` 被释放又被覆盖时，加 `== block_id` 校验就能防止误删还活着的 `#5` 的缓存索引！
   
4. 会不会出现；请求 A 的块是 2，B 的块是 5，但是 B 的 2 被释放又被覆盖后，hash_to_block_id[h] 没了；这样会出错吗？不会！**因为哈希只是能命中就加快；不能命中大不了重算**

   你的边界敏感度太强了！但仔细推一下你会发现：**不会爆炸，一点正确性风险都没有，顶多只是“少命中一次缓存（Cache Miss）”！**

   咱们顺着你举的场景一步步看发生了什么：

   1. **前置状态**：请求 A 拿着 `#2`（`hash = h`），请求 B 拿着 `#5`（`hash = h`），此时缓存表里 `hash_to_block_id[h] = 5`。
   2. **现在 `#5` 被释放并被新请求复用（调 `_allocate_block(5)`）**：
      - 校验 `hash_to_block_id.get(h) == 5` $\rightarrow$ **成立！**
      - 于是把 `hash_to_block_id[h]` **删掉**（因为 `#5` 马上要被覆写新数据了，必须删掉映射，否则新请求查 `h` 会读到 `#5` 里的脏数据！）。
   3. **此时 `#2` 会炸吗？完全不会！**
      - **对正在跑的请求 A**：A 读 `#2` 走的是自己的 `block_table`（直接指着 `#2`），根本不看 `hash_to_block_id`，100% 正常；
      - **对显存回收**：等 A 结束后，`#2` 照常放回 `free_block_ids` 被后续请求复用，0 内存泄漏；
      - **唯一的“损失”**：此时 `#2` 里其实还留着 `h` 对应的合法 KV，但 `hash_to_block_id` 里已经没有 `h` 了——如果马上来一个新请求 C 也带前缀 `h`，它查表会 **Cache Miss**（重算一遍 Prefill），**仅此而已，绝对不会算错！**

   **核心工程原则（记住这一句就全通了）**：
   > `hash_to_block_id` 只是一个**加速缓存（Best-Effort Cache）**——系统铁律是：**宁可少命中一次（False Negative，只慢一点），绝对不能命中一个已被覆写的脏块（False Positive，直接算错！）**。
   > 用一对一 dict + `== block_id` 校验，比维护 `hash -> list[block_id]`（一对多集合）简单得多，而且 100% 守住了“绝不读脏块”的底线！

---

#### 4. len(seq) 与已经缓存的 token 数量

**你推得 100% 完全精准！** 一点没错，就是因为 **上一步结束时已经先把新采样出来的 token 塞进 `seq` 了**！

顺着时间线看一遍 `block_size = 256` 的边界，彻底闭环：

1. **上一步结束（`postprocess`）**：
   - 第 `256` 个 token 刚在 GPU 里算完 KV（填满**块 0** 的最后 1 格 `slot 255`），并采样出了一个新字（第 `257` 个 token）；
   - `postprocess` 立刻执行 `seq.append_token(新字)` $\implies$ 此时 **`len(seq)` 已经变成 `257`** 了！（前 256 个已有 KV，末尾第 257 个刚出生、**还没算 KV**）。
2. **本轮 Decode 调度开始（`can_append`）**：
   - 本轮要把末尾这第 `257` 个 token 送进 GPU 算它的 KV（并预测第 `258` 个字）；
   - `can_append` 检查 `len(seq) % 256 == 1` $\implies$ **`257 % 256 == 1`** $\implies$ 刚好冒头需要新开**块 1** 的 `slot 0` 来存这第 257 个 token 的 KV！

所以你说得一点不差：**`len(seq) == 257` 时，就是前 256 个 token 已经填满块 0，现在要给刚追加进来的第 257 个 token 开新块！**

---

### 五、`BlockManager` 下篇：前缀缓存（链式哈希登记 + 匹配全推演）

#### 1. 痛点与破局：为什么必须用“链式哈希（Merkle Chain）”？
Causal Attention 里，第 1 块的每个 K/V 向量都吸收了第 0 块的上下文！哪怕两条请求第 1 块文字一字不差，只要前面第 0 块不同，KV 数值就完全不同、绝对不能复用。把前一块哈希拌入当前块：$\text{hash}_i = \text{xxh64}(\text{hash}_{i-1} \,\|\, \text{tokens}_i)$，确保指纹唯一绑定**从第 0 个字到本块末尾的整段完整前缀**。

#### 2. 前缀缓存全量真源码逐行注释（`block_manager.py` L35–L42, L58–L93, L110–L120）

```python
    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        # 一句话概括：计算块级链式哈希（Merkle Chain）：把前一块哈希和本块 256 个 token 拌在一起跑极速 xxh64，唯一指纹绑定整段完整前缀。
        # 选 xxhash.xxh64 而不是 SHA256：不需要密码学防篡改，只要内存带宽级极速（几十 GB/s）！
        h = xxhash.xxh64()
        if prefix != -1:
            # 把前一块的 64 位整数哈希转成 8 字节小端序，先喂进哈希器（链式绑定上文！）
            h.update(prefix.to_bytes(8, "little"))
        # 再把本块 256 个 token_id 转成字节流喂进去，算出 64 位整数指纹
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def hash_blocks(self, seq: Sequence):
        # 一句话概括：给本轮刚刚填满（凑齐 256 个 token）的 KV 物理块算上「链式哈希」，并登记到全局 Prefix Cache 表 hash_to_block_id 里，好让以后带着相同前缀的新请求直接命中白嫖、跳过 Prefill！
        # 计算 [start, end)：本轮刚把哪些逻辑块从“未满”变成了“刚填满 256 格”？
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end:
            return                                  # 本轮没有新填满任何整块（如 Chunk 停在块中间 / Decode 未满块），直接溜
        # 接上链条的前一环：直接读前一块卡片上存好的 hash，O(1) 不用从头重算！
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)     # 滚雪球算出第 i 块链式哈希
            block.update(h, token_ids)              # 写入该物理块卡片
            self.hash_to_block_id[h] = block.block_id  # 登记到全局哈希表（已有同哈希则直接覆盖为最新块）

    def can_allocate(self, seq: Sequence) -> int:
        # 一句话概括：Prefill 试探预检（只看不改）：顺着哈希链查能连续白嫖几个旧缓存块（末块不查），再核算剩余空闲块够不够装下这条请求（不够返回 -1，够则返回命中块数）。
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks             # 最坏情况：全都不热命中，每块都要从 free_block_ids 里占 1 个名额
        for i in range(seq.num_blocks - 1):         # 🔑 铁律1：最后一块【永远不查】，强留给 Prefill 重算以产出 logits！
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            # 哈希没命中，或者二次精确校验 token_ids 不一致（防 xxhash 碰撞）→ 立刻 break！
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break                               # 🔑 铁律2：前缀必须连续命中，中间一断后面全作废！
            num_cached_blocks += 1
            # 🔑 铁律3（最容易踩坑！）：只有命中“别人正在用的活跃块”，才不用动用 free_block_ids！
            #    如果命中的是“躺着 free_block_ids 里的幽灵块”，一会儿得把它从空闲队列摘回来，
            #    依然会让空闲队列少 1 个名额，所以 num_new_blocks 绝不能减 1！
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        if len(self.free_block_ids) < num_new_blocks:
            return -1                               # 空闲块不够，本轮排不下这条请求，退回等待队列
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        # 一句话概括：Prefill 正式分块落账：把命中的缓存块挂进页表（在用块引用+1、幽灵块从空闲队列原地复活），没命中的领新块，并推进已缓存 token 进度。
        assert not seq.block_table
        h = -1
        # 前半段：挂载命中的 num_cached_blocks 个缓存块
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:     # 情况 1：热命中（别人在用）→ 零拷贝共享，引用计数 +1
                block.ref_count += 1
            else:                                   # 情况 2：幽灵复活（在空闲队列里）→ 原地捞回活跃态！
                block.ref_count = 1
                self.free_block_ids.remove(block_id)  # 注意：deque.remove 是 O(N_free) 扫描
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        # 后半段：没命中的块（含强留的最后一块），从空闲队列队头领新块
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        # 推进进度指针：前 num_cached_blocks * 256 个 token 的 KV 已经白嫖到手，Prefill 直接跳过不算！
        seq.num_cached_tokens = num_cached_blocks * self.block_size
```

#### 3. 手把手数值推演：看懂“热命中 vs 幽灵复活 vs 末块重算”（`block_size = 4`）

假设系统里 `block_size = 4`，当前内存池状态：
- **`used_block_ids`（活跃块）**：`{ #1 }`（其他请求正在用，`#1` 存着 `[A,B,C,D]`，`ref_count=1`）
- **`free_block_ids`（空闲队列，左头右尾）**：`deque([ #6, #3 ])`（`#6` 白板空闲；`#3` 是刚释放的**幽灵热缓存块**，保留接在 `#1` 后的 `[E,F,G,H]` 与哈希 `h1`）。

新来一条 **12 token** 请求：`[A,B,C,D | E,F,G,H | I,J,K,L]`（共 `num_blocks = 3` 块：`L0, L1, L2`）：
1. **`can_allocate(seq)`**（初始 `num_new_blocks = 3`，循环 `i in range(2)` 只查 `L0, L1`）：
   - `i=0` (`L0`)：热命中 `#1`（在 `used_block_ids`）→ `num_cached_blocks = 1`，**`num_new_blocks` 降为 `2`**；
   - `i=1` (`L1`)：幽灵复活命中 `#3`（在 `free_block_ids`）→ `num_cached_blocks = 2`，**`num_new_blocks` 保持 `2` 不减**（因为捞走 `#3` 仍耗 1 个空闲名额！）；
   - `i=2` (`L2`)：**永不查表**！
   - 判定：`len(free_block_ids) = 2 >= 2` → 放行，返回 `2`！
2. **`allocate(seq, 2)`**：`#1.ref_count: 1→2`；`#3` 从 `free` 摘进 `used` 且 `ref_count=1`；`#6` 从队头弹出 `reset()` → 最终 `block_table = [1, 3, 6]`、`num_cached_tokens = 8`，Prefill 只算最后 4 个字，白省 66.7% 算力且成功产出末字 logits！
   - *（顺带懂抢占复用：被 `preempt` 踢掉的序列，释放后的满块以幽灵态留在 `free` 队尾，只要没被覆盖，重新 Prefill 时就能原地复活省掉重算！）*

#### 4. 经典手算题 & 生产级面试追问
1. **手算截断粒度（`block_size = 256`）**：
   - 如果一条 prompt 共享 **600 token** 公共前缀 → `600 // 256 = 2` 块 → 实际复用 **`512` token**，剩余 88 重算；
   - 如果另一条 **512 token** Prompt 与缓存 **100% 相同** → 因最后一块永远不查，只能复用 **`256` token**，第 2 块强制重算（生产级 vLLM 会只回退 1 个 token 重算拿 logits，而不是整整回退 1 块 256 token）。
2. **算法复杂度隐患（面试加分绝杀！）**：
   - `allocate()` 里的 `self.free_block_ids.remove(block_id)` 对 `deque` 是 **$O(N_{\text{free}})$ 线性扫描**；`nano-vllm` 几百～几千块时几微秒够用，但在生产级 H100 + `block_size=16`（数万～数十万块）会拖慢 CPU 调度。
   - **生产级 vLLM 破局**：用经典 **LRU Cache（双向链表 + `dict[block_id → Node]`）**，把插队尾、弹队头、任意幽灵块原地摘除全部做到严格 **$O(1)$**！

---

### 六、对照 AIInfraGuide 3.4 全部 8 条自我检验清单
1. 能解释 KV 分块相比“按最大长度预留连续显存”解决了什么碎片，以及为什么 `nano-vllm` 块大小是 `256` 而不是 `16`。
2. 能说出 `Block` 的 `ref_count / hash / token_ids` 各自的作用，以及 `nano-vllm` 为什么不需要写时复制（CoW）。
3. 能解释 `Sequence.block_table` 为什么相当于页表、`is_prefill` 为何不是 property，以及 `__getstate__` 在 Decode 阶段省掉了什么。
4. 能看懂 `can_append` 里 `len(seq) % block_size == 1` 为什么能判断“是否需要新块”（懒分配）。
5. 能说清 `deallocate` 为什么要先减引用计数、`reversed` 倒序释放，以及释放后的块为什么还能被命中（幽灵热缓存）。
6. 能解释前缀缓存为什么要把前一块哈希链进来、`hash_blocks` 在何时登记哪些块，以及 `_allocate_block` 删表前为何要校验 `== block_id`。
7. 能说明 `can_allocate` 为什么不查最后一块，以及热命中（`used`）和幽灵复活命中（`free`）对 `num_new_blocks` 的不同影响。
8. 能算出 `block_size = 256` 时，600 token 公共前缀与 512 token 全相同 Prompt 分别能复用多少 token。


---

## 3.5 `Scheduler` 与连续批处理（对照 AIInfraGuide 3.5 + 路飞标准精讲）

> **路飞老师验收锚点**：本节只有 **92 行**纯 Python 代码（`nanovllm/engine/scheduler.py`），一丁点矩阵运算都不碰，核心只盯两件事——**① 它在四层框架里的角色；② 4 大核心数据结构与算法**（双端队列状态机、双轨 Token Budget + 队头 Chunked Prefill、LIFO 抢占重算、`postprocess` 结算与丢弃机制）。

---

### 一、框架角色：调度器要回答的 3 个问题（以及为何“Prefill 优先、两阶段不混批”）

每拍 `LLMEngine.step()` 启动前，厂长都要问排班主任 `Scheduler` 三个问题：
1. **这一拍算谁？**（从 `waiting` / `running` 里挑出 `seqs`）
2. **这一拍是 Prefill 还是 Decode？**（返回 `is_prefill: bool`）
3. **KV 物理块放不下怎么办？**（Prefill 时截断等待；Decode 时触发抢占 `preempt` 腾块！）

- **餐厅领位员直觉**：门口排队的客人是 `waiting`，已经落座点菜吃着的是 `running`。领位员每拍**优先看门口还能不能安排新桌（Prefill 优先）**，安排不了才去给在座客人上菜（Decode）；桌子不够坐时，请**最后落座的那桌先起身回门口队头重排（LIFO 抢占）**。
- **核心架构决策：一拍要么全 Prefill，要么全 Decode（不混批，同 vLLM V0）**
  - **为什么分开？** Prefill 是多条变长整段 Prompt（Compute-Bound，走 `flash_attn_varlen_func`），Decode 是每条 1 个 token（Memory-Bound，走 `flash_attn_with_kvcache` + **CUDA Graph 静态回放**）。分开调度让执行层 `ModelRunner` 每拍只需准备一套输入、走一条干净路径。
  - **付出的代价（痛点暴露 → 引出 vLLM V1！）**：只要 `waiting` 队头能排上，正在 `running` 里吐字的请求这一拍就被晾着不 Decode；尤其遇到超长 Prompt 分多拍 Chunked Prefill 时，正在生成的请求会连续停顿好几拍，**ITL / TPOT 直接飙出延迟尖刺**！
  - **对照生产级 vLLM V1**：彻底取消了 Prefill / Decode 的阶段区分，每拍只输出一个 `{request_id: num_tokens}` 预算表，让长 Prompt 的一个 Chunk 和正在 Decode 的 1-token 请求**在同一拍混批计算**（既拉高 Linear 算术强度，又稳住 Decode 延迟）。

---

### 二、核心数据结构与双队列状态流转图

`Scheduler` 只用 **2 个 `collections.deque` 双端队列 + 1 个 `BlockManager` + 2 个预算上限** 撑起全部连续批处理调度：

```text
新请求 add(seq)
   │
   ▼  append() 进队尾
┌──────────────────────────────────────────────────────────┐
│  self.waiting (deque)                                    │
│  装：新请求 / Chunked 未算完的队头 / 被抢占打回的请求       │
└───────────────┬─────────────────────────────▲────────────┘
                │                             │
  Prefill 完最后一段                          │ preempt() 抢占：
  waiting.popleft()                           │ deallocate() 还块
  running.append(seq)                         │ is_prefill = True
                │                             │ waiting.appendleft(seq) 插回队头！
                ▼                             │
┌─────────────────────────────────────────────┴────────────┐
│  self.running (deque)                                    │
│  装：Prefill 已毕业、正在逐 token Decode 的请求            │
│  • 正常：从队头 popleft 调度 → extendleft(reversed) 保序放回│
│  • 缺块：running.pop() 牺牲【队尾】腾物理块！              │
└──────────────────────────────┬───────────────────────────┘
                               │ postprocess() 命中 EOS 或达到 max_tokens
                               │ deallocate() 还块 + running.remove(seq)
                               ▼
                         FINISHED（出局收割）
```

---

### 三、算法 1：Prefill 调度（双轨 Token Budget + 队头专属 Chunked Prefill）

先看 `scheduler.py` 前 56 行全量逐行注释真源码：

```python
# nanovllm/engine/scheduler.py（L1–L56：初始化 + Prefill 调度分支）
from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:
    # 一句话概括：连续批处理排班主任：掌管 waiting/running 双队列，每拍决定跑 Prefill 还是 Decode、切不切 Chunk、显存爆了抢占踢谁。

    def __init__(self, config: Config):
        # 一句话概括：初始化调度器：记下双轨 Token 预算与 EOS，建好下属 BlockManager 账房以及 waiting / running 两个双端队列。
        self.max_num_seqs = config.max_num_seqs                      # 预算1：单拍最多并发条数 B（主控 Decode）
        self.max_num_batched_tokens = config.max_num_batched_tokens  # 预算2：单拍最多处理 token 总数（主控 Prefill）
        self.eos = config.eos                                        # 词表结束符 ID
        self.block_size = config.kvcache_block_size                  # 块大小 256
        # 持有 CPU 侧 KV 账房（块数由 ModelRunner 测完显存回填进 config）
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()                      # 等待/未 Prefill 完队列
        self.running: deque[Sequence] = deque()                      # 正在 Decode 队列

    def is_finished(self):
        # 一句话概括：完工判定：只有 waiting 和 running 两个队列都空了，才算全部用户请求处理完毕。
        return not self.waiting and not self.running                 # 双队列全空即完工

    def add(self, seq: Sequence):
        # 一句话概括：新订单入队：把刚创建的 Sequence 按先来先服务顺序追加到 waiting 队尾。
        self.waiting.append(seq)                                     # 新请求入 waiting 队尾（FCFS）

    def schedule(self) -> tuple[list[Sequence], bool]:
        # 一句话概括：每拍核心排班算法：优先拉 waiting 做 Prefill（超预算仅队头切 Chunk）；若无 Prefill 可做则拉 running 做 Decode，缺块就循环抢占队尾腾空间。
        scheduled_seqs = []                                          # 本拍选中的请求列表
        num_batched_tokens = 0                                       # 本拍已消耗的 token 预算计数

        # ==================== 【分支 1：Prefill 优先调度】 ====================
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]                                    # 只盯队头（严格先来先服务！）
            remaining = self.max_num_batched_tokens - num_batched_tokens
            # 【出口 1】Token 预算耗尽（常见于队头刚被 Chunk 截断把 remaining 吃光）→ 立刻结束本拍组装
            if remaining == 0:
                break
            if not seq.block_table:                                  # 情况 A：新请求（或被抢占回炉），首次分配块
                num_cached_blocks = self.block_manager.can_allocate(seq)
                # 【出口 2】队头物理块不够 → 直接 break，绝不让后面短请求插队（严格 FCFS，代价是队头阻塞！）
                if num_cached_blocks == -1:
                    break
                # 本请求真正需要计算的 token 数 = 总长度 - 命中前缀缓存的 token 数
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:                                                    # 情况 B：Chunked Prefill 续算！块早已分好
                num_tokens = seq.num_tokens - seq.num_cached_tokens  # 只算剩下还没写进 KV 的后缀部分

            # 【出口 3：队头专属 Chunked Prefill 守卫！】
            # 如果 batch 里已经装了别人（scheduled_seqs 非空），剩下预算又不够整条塞进 → 宁可收手留给下一拍，绝不切碎第二条！
            # 只有当 batch 还是空的（本条正是 waiting[0] 队头且单条就超过预算），才放行往下走进行截断！
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break

            if not seq.block_table:                                  # 首次上车：正式把整条序列所需物理块一次性分好！
                self.block_manager.allocate(seq, num_cached_blocks)

            # 计算本拍真正交给 GPU 算的 token 数：预算够就全算，超预算就截断成 remaining（Chunked Prefill！）
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens

            # 🔑 只有“加上本拍后整条 Prompt 彻底算完”，才算 Prefill 毕业：移出 waiting、正式转入 running！
            #    如果只是 Chunked Prefill 的中间一段，它留在 waiting[0] 队头不动，下拍继续接着算！
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        # 只要 Prefill 分支选出了哪怕 1 条请求，本拍就全跑 Prefill（Prefill 优先、不与 Decode 混批！）
        if scheduled_seqs:
            return scheduled_seqs, True
```

#### 🔍 拆透 Prefill 算法的 4 个关键设计细节
1. **3 个 `break` 出口各有精准含义**：
   - `can_allocate(seq) == -1 → break`：严格 FCFS，哪怕后面排着一条只要 1 块的短请求也不插队（好处：避免长请求饿死；代价：**队头阻塞 Head-of-Line Blocking**）；
   - `remaining < num_tokens and scheduled_seqs → break`：只允许**本拍第 1 条序列**触发 Chunked Prefill，后面拼车的序列必须“要么整条塞进，要么等下一拍”；
   - `remaining == 0 → break`：一旦队头被截断吃满预算，下轮循环立刻退出 → **被切块的超长请求永远是本拍唯一一条**。
2. **Chunked Prefill 跨拍续算怎么衔接？**
   - 假设 `max_num_batched_tokens = 1024`，队头 Prompt 长 `2500`（未命中缓存）：
     - **第 1 拍**：`block_table` 为空 → `allocate()` 一次性分齐 `ceil(2500/256) = 10` 个物理块 → `num_scheduled_tokens = 1024` → `0 + 1024 < 2500`，**不 popleft，留在 `waiting[0]`** → `postprocess` 把 `num_cached_tokens` 推到 `1024`（同时给前 4 块打上 Prefix Hash！）；
     - **第 2 拍**：`waiting[0]` 还是它，`block_table` 非空 → 走 `else` 得 `num_tokens = 2500 - 1024 = 1476` → 截断算 `1024` → `postprocess` 推到 `2048`；
     - **第 3 拍**：`num_tokens = 452 <= 1024` → 全部算完，`2048 + 452 == 2500` → 移出 `waiting` 进入 `running`，并顺便还能拉后面的短请求一起拼车！
3. **为什么第 1 拍就一次性 `allocate` 整条 Prompt 的全部块（而不是按 Chunk 逐拍领块）？**
   - 保证一旦开始 Chunked Prefill，**中途绝不会因为块不够而半路被抢占**，大幅简化状态机；代价是前几拍还没算到的后半段物理块会被提前占坑。

---

### 四、算法 2：Decode 调度、LIFO 抢占（Preemption）与 `while ... else`

只有当 Prefill 分支一条都选不出来（`waiting` 为空，或 `waiting[0]` 物理块不够）时，才跌入 Decode 分支。看 `scheduler.py` L57–L80 真源码：

```python
        # ==================== 【分支 2：Decode 调度与抢占】 ====================
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()                             # 从队头依次取出老请求（保护先来者）
            # 风险：本拍要算的新 token 刚好跨进新块（len(seq) % 256 == 1），但空闲块池空了！
            while not self.block_manager.can_append(seq):
                if self.running:                                     # 队列里还有别人 → 牺牲【队尾】（最晚进来者）！
                    self.preempt(self.running.pop())
                else:                                                # 全场只剩自己了还是凑不够 1 块 → 只能牺牲自己！
                    self.preempt(seq)
                    break                                            # ⚠️ 触发 break：下面的 else 分支绝不会执行！
            else:
                # 🔑 Python while...else 语义：仅当 while 条件正常变 False（can_append 成功）时才执行！
                seq.num_scheduled_tokens = 1                         # Decode 每条请求每拍恒算 1 个 token
                seq.is_prefill = False                               # 正式切为 Decode 模式（触发 Sequence.__getstate__ 瘦身！）
                self.block_manager.may_append(seq)                   # 若 len(seq) % 256 == 1，懒分配 1 个新块挂进 block_table
                scheduled_seqs.append(seq)

        # 保护断言：至少要有 1 条序列可跑（若单条序列把整卡显存撑爆、自己也被 preempt 了，这里会直接报错暴露配置问题）
        assert scheduled_seqs
        # 🔑 【保序魔法！】deque.extendleft([A, B, C]) 会反着塞成 [C, B, A]；
        #    先 reversed 再 extendleft，就能把本拍选中的 [A, B, C] 按原顺序放回 running 队头，
        #    因 max_num_seqs 没轮到的其余请求继续排在它们后面！
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        # 一句话概括：显存救场抢占（重计算策略）：把被牺牲的请求打回 waiting 队头、重置为重新 Prefill，并释放其全部 KV 块（保留幽灵哈希减少重算）。
        # 抢占（重计算 Recomputation 策略）：踢回 waiting 队头、彻底释放其 GPU 物理块
        seq.status = SequenceStatus.WAITING                          # 状态打回 WAITING
        seq.is_prefill = True                                        # 下次必须把 prompt + 已生成词作为整段重新 Prefill！
        self.block_manager.deallocate(seq)                           # 释放其全部块（倒序入 free 队尾且【保留哈希】！num_cached_tokens 清零）
        self.waiting.appendleft(seq)                                 # 插到 waiting 【队头】，显存一空出来立刻优先复活！
```

#### 🔑 拆透抢占算法的 4 个必考细节
1. **为什么牺牲 `running.pop()`（队尾）而不是队头？**
   - 队尾是**最晚完成 Prefill** 的请求：优先保护队头已经生成大半的老请求早日完工释放全部显存（接近 FCFS，防止老请求无限卡死）；
   - *（注意严谨表述：队尾通常**已生成的 token 最少**，但它占用的总 KV 块数还取决于 Prompt 长度，**不一定**是占显存最少的！）*
2. **为什么选「重计算（Recomputation）」而不选「换出到 CPU（Swap）」？**
   - **工程极简 + 绕开慢速 PCIe 带宽瓶颈**（尤其 PCIe Gen4 仅 ~25 GB/s，把几百 MB KV 来回拷 CPU 往往比 GPU 直接算一遍 Prefill 还慢！）；
   - **联动 3.4 的幽灵热缓存红利**：`deallocate()` 放回 `free_block_ids` 队尾时**刻意保留了 `hash` 和 `token_ids`**！如果显存很快腾出、这些旧满块还没排到队头被覆盖，它重新 Prefill 时就能在 `can_allocate()` 里直接**原地复活命中 Prefix Cache**，实际重算量大幅缩水！
3. **盯紧 `while ... else` 的精妙控制流**：
   - 内层 `while` 可能连续 `pop()` 踢掉好几条队尾请求（比如被踢的第 1 条全都是共享前缀块，`ref_count` 没降到 0，没释放出任何空闲块 → 继续踢下一条！），直到 `can_append(seq)` 变真，才进 `else` 排班；
   - 如果连自己都被踢掉，走 `break` 跳过 `else`，绝不会把一个已被打回 `waiting` 的空壳请求塞进本拍 GPU！
4. **为什么 `extendleft(reversed(scheduled_seqs))` 要先反转？**
   - Python 的 `deque.extendleft(iterable)` 是逐个元素 `appendleft`，不反转会把 `[S0, S1, S2]` 变成 `[S2, S1, S0]`，彻底打乱老请求的先来后到顺序！

---

### 五、算法 3：`postprocess` 写回、哈希登记与结束判定

GPU 跑完前向并由 `rank 0` 采出新 `token_ids` 后，`LLMEngine.step()` 立刻回调 `scheduler.postprocess()`（`scheduler.py` L81–L92）：

```python
# nanovllm/engine/scheduler.py（L81–L92：全量逐行注释）
    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        # 一句话概括：每拍算完结算：先登记新满块的前缀哈希并更新进度，丢弃 Chunked Prefill 中间段的假采样，正式追加新字并回收已完工请求。
        for seq, token_id in zip(seqs, token_ids):
            # 1) 【顺序绝不能换！】先登记本拍刚刚填满的整块 Prefix Hash（依赖更新前的 num_cached_tokens 和未清零的 num_scheduled_tokens！）
            self.block_manager.hash_blocks(seq)
            # 2) 推进已缓存进度指针，并清零本拍调度数（这正是 3.2 step() 必须在 postprocess 前算 num_tokens 的原因！）
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            # 3) 🔑 【Chunked Prefill 中间段丢弃！】
            #    模型对中间 Chunk 的最后一个位置也照常算了 logits 并采出了一个 token_id，
            #    但它根本不是整段 Prompt 的末尾、毫无意义 → 直接 continue 丢弃！
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            # 4) 走到这里说明要么是 Decode 拍，要么是 Prefill 最后一段 → 正式追加这个真正的新生成词！
            seq.append_token(token_id)
            # 5) 双结束条件判定：命中 <EOS>（且未开 ignore_eos） OR 生成数达到 max_tokens
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED                 # 标记毕业，供 step() 收割返回
                self.block_manager.deallocate(seq)                   # 立刻归还全部物理 KV 块（下一拍就能给新人用！）
                self.running.remove(seq)                             # 从 running 队列移除（max_tokens=1 时 Prefill 刚入 running，不会报错！）
```

#### 3.5 全景调度闭环图（一图串联 `schedule` ↔ `postprocess`）
```text
step()
  ├─► 1. scheduler.schedule()
  │      ├─ waiting 非空且队头能放？ ──(是)──► Prefill 分支（吃 max_num_batched_tokens，仅队头可 Chunk）
  │      │                                      └─ 算完末段才移入 running → 返回 (seqs, True)
  │      └─ 否则 ────────────────────────────► Decode 分支（吃 max_num_seqs，逐个查 can_append）
  │                                             ├─ 缺块？→ preempt(running.pop()) 踢队尾回 waiting 队头！
  │                                             └─ 够块 → may_append + is_prefill=False → 返回 (seqs, False)
  ├─► 2. model_runner.call("run", seqs, is_prefill) → 返回 token_ids
  └─► 3. scheduler.postprocess(seqs, token_ids, is_prefill)
         ├─ hash_blocks(seq) 登记新满块 → 推进 num_cached_tokens → 清零 num_scheduled_tokens
         ├─ 若是 Chunked Prefill 中间段 → continue 丢弃假采样结果！
         └─ 否则 append_token(token_id) → 命中 EOS 或满 max_tokens → FINISHED + deallocate + 移出 running！
```

---

### 六、对照 AIInfraGuide 3.5 全部 8 条自我检验清单
1. 能说清 `nano-vllm` 为什么把 Prefill 和 Decode 分开调度，以及 **Prefill 优先**会让正在 Decode 的请求付出什么代价（延迟毛刺 / ITL 拉长）。
2. 能解释 `max_num_batched_tokens` 与 `max_num_seqs` 分别主要约束哪个阶段。
3. 能说明 Chunked Prefill 为什么只对本拍第 1 条序列生效（`remaining < num_tokens and scheduled_seqs`），以及被截断的序列留在 `waiting[0]` 下一拍如何续算。
4. 能解释 `can_allocate` 返回 `-1` 时为什么直接 `break`，以及这带来的队头阻塞（FCFS vs 吞吐权衡）。
5. 能复述 Decode 阶段空闲块不足时的 LIFO 抢占流程，包括“牺牲自己”时 `while ... else` 的控制流走向，以及为什么用 `extendleft(reversed(...))` 保序。
6. 能解释 `nano-vllm` 为什么选“重计算”而非“Swap 换出”，以及 3.4 的幽灵前缀缓存如何大幅减少实际重算量。
7. 能说出 `postprocess` 里 `continue` 丢弃的是哪一步的采样结果、为什么 `hash_blocks` 必须在更新 `num_cached_tokens` 之前调用，以及判定结束的两个条件（含 `max_tokens = 1` 边界）。
8. 能对比 `nano-vllm`（同 vLLM V0 分批）与 **vLLM V1**（取消阶段区分、`{request_id: num_tokens}` 统一预算混批）在调度器设计上的核心差异。


---

## 3.6 `ModelRunner`、CUDA Graph、多卡 TP 与性能基准（对照 AIInfraGuide 3.6 + 路飞标准精讲）

> **全章收束**：3.3 讲了算子怎么算、3.4 讲了 KV 怎么分块记账、3.5 讲了调度器怎么挑人。本节主角 **`ModelRunner`**（`nanovllm/engine/model_runner.py`，257 行）是整座引擎第 4 层（GPU 数据面）的总管——把 CPU 订单翻译成 GPU 张量、管显存切 KV 池、录播 CUDA Graph、驱动多卡 TP 协同！

---

### 一、框架定位：`ModelRunner` 启动 6 步 & 运行 `run()` 5 步

先看 `ModelRunner` 掌控的两条主线（记住哪些活只在 **`rank == 0`** 干！）：

```text
【启动期 __init__（6 步固定顺序）】
  1. NCCL 建进程组 + 绑 GPU + 设默认 dtype(bf16)/device(cuda)
  2. 实例化 Qwen3ForCausalLM 并 load_model() 载入合并切片权重
  3. warmup_model()      ──► 跑一次满预算假 Prefill，测出最坏激活峰值 peak
  4. allocate_kv_cache() ──► 按剩余显存切 6D 物理 KV 池，回填 config.num_kvcache_blocks 并绑给每层 Attention
  5. capture_cudagraph() ──► enforce_eager=False 时，按 36 个档位从大到小预录 Decode CUDA Graph
  6. 若 TP > 1：建 1 MiB 共享内存 "nanovllm" + barrier，rank > 0 进入 loop() 死循环等指令！

【运行期 run(seqs, is_prefill)（每拍 5 步流水线）】
  ① prepare_prefill / prepare_decode ──► 把 Sequence 翻译成 GPU 张量，并 set_context() 挂黑板
  ② prepare_sample()   [仅 rank 0!]  ──► 把每条请求的 temperature 打包上 GPU
  ③ run_model()                      ──► Prefill/Eager 直接前向；Decode 走 CUDA Graph replay() → compute_logits()
  ④ self.sampler()     [仅 rank 0!]  ──► 从 [B, V] logits 采出新 token_ids（其余 rank 返回 None）
  ⑤ reset_context()                  ──► 擦黑板清引用，返回 token_ids 给 LLMEngine！
```

看 `ModelRunner.__init__`、`run` 和 `exit` 的真源码（`model_runner.py` L15–L60, L214–L220）：

```python
# nanovllm/engine/model_runner.py（初始化、运行主入口与清理）
class ModelRunner:
    # 一句话概括：GPU 执行车间主任，负责加载模型、测显存切出物理 KV 池、把 CPU 订单转成 GPU 张量、驱动 CUDA Graph 回放以及多卡 TP 进程协同。

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        # 一句话概括：启动期六步走——建 NCCL 组、载权重、warmup 测激活峰值、切 6D KV 物理池、录 Decode CUDA Graph，多卡时拉起共享内存 RPC。
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event                                  # rank 0 拿到 list[Event]；worker 拿到自己的单个 Event

        # 1) 初始化 NCCL 分布式进程组（注意：单卡 TP=1 也会在 2333 端口建组，同机不能同时起两个实例！）
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)                         # 把本进程绑定到第 rank 张物理 GPU
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)            # 切为模型权重精度（如 bf16），确保模型权重和 KV Cache 精度一致
        torch.set_default_device("cuda")                    # 临时把默认设备设成 GPU，下面建模型/KV 池/图缓冲直接落在显存上
        # 2) 构造模型空壳并加载 safetensors 权重 + 建采样器
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        # 3) 跑满预算假 Prefill 测峰值激活显存 → 4) 把剩余显存全切成 KV 池 → 5) 录 Decode CUDA Graph
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        # 恢复默认 CPU / FP32，避免影响外部普通张量创建
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        # 6) 多卡 TP 协同：rank 0 创建 1 MiB 共享内存，barrier 同步后 worker 打开它并进入监听死循环 loop()
        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()                                 # worker 永久停在这里等指令，直到收到 "exit"！

    def exit(self):
        # 一句话概括：优雅释放多卡共享内存、销毁预录的 CUDA Graph 显存池并关闭 NCCL 进程组。
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()                           # 仅由创建者 rank 0 销毁操作系统级共享内存段
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        # 一句话概括：单拍 GPU 推理总入口——按顺序串联「张量化挂黑板 → 准备温度 → 跑模型/回放图 → rank 0 采样 → 擦黑板」。
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None   # 只有 rank 0 做采样！
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()                                     # 擦除全局黑板，释放本拍临时 GPU 张量引用
        return token_ids
```

---

### 二、把 `Sequence` 翻译成 GPU 张量：`prepare_prefill` / `prepare_decode`

- **痛点**：调度器交给 `ModelRunner` 的是一堆纯 CPU 的 `Sequence` 列表，而底层 FlashAttention 和 Triton 需要的是扁平 Ragged GPU 张量、`cu_seqlens`、`slot_mapping` 和对齐后的 2D `block_tables`。
- **破局**：按 Prefill / Decode 分别拼装，并用 **`pin_memory=True` + `.cuda(non_blocking=True)`** 走锁页内存异步 DMA 拷贝进显存，最后写进全局 `Context` 黑板！

```python
# nanovllm/engine/model_runner.py（L123–L194：三个张量准备函数全量逐行注释）
    def prepare_block_tables(self, seqs: list[Sequence]):
        # 一句话概括：把批内长短不一的页表 seq.block_table 右侧补 -1 对齐成规则二维矩阵，异步拷上 GPU。
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        # 一句话概括：把多条变长 Prefill 序列压扁成零 Padding Ragged 张量，算出 cu_seqlens 和物理 slot_mapping 并挂上全局 Context（有历史 KV 时顺带挂 block_tables）。
        input_ids, positions, slot_mapping = [], [], []
        cu_seqlens_q, cu_seqlens_k = [0], [0]               # 变长前缀和下标，必须从 0 起步
        max_seqlen_q = max_seqlen_k = 0
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens                   # 前面已有多少个 token 的 KV 躺在 Cache 里
            seqlen_q = seq.num_scheduled_tokens             # 本拍要算的 Query 长度（仅新后缀或当前 Chunk）
            end = start + seqlen_q
            seqlen_k = end                                  # Attention 的 Key 必须覆盖从 0 到 end 的整段历史！
            input_ids.extend(seq[start:end])                # 只喂本拍要算的 token
            positions.extend(range(start, end))             # 绝对位置紧接着 start 往后排（保证 RoPE 旋转角度正确！）
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:                         # warmup 假序列没有物理块，直接跳过 slot_mapping 计算
                continue
            # 按逻辑块成段算出 [start, end) 每个新 token 对应的物理槽位号：slot = physical_block_id * block_size + offset
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:                        # 首块可能从块中间 start % block_size 开始（如 Chunk 接续）
                    slot_start += start % self.block_size
                if i != end_block - 1:                      # 中间完整块一路填满到 block_size
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:                                       # 末块只填到 end 对应的块内偏移处
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        # 🔑 统一判据：只要整批里存在 K 比 Q 长（命中 Prefix Cache 或 Chunked Prefill 后续块），就必须传 block_tables 让 Attention 去池里捞历史 KV！
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:
            block_tables = self.prepare_block_tables(seqs)
        # 全部走锁页内存(pin_memory) + 异步 DMA(non_blocking) 拷贝上 GPU
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        # 一句话概括：为 Decode 阶段每条请求只提取末尾 1 个新 token，算出末尾写入槽位 slot、总上下文长度 context_lens 和二维页表并挂上黑板。
        input_ids, positions, slot_mapping, context_lens = [], [], [], []
        for seq in seqs:
            input_ids.append(seq.last_token)                # 🔑 必须读 last_token 而非 token_ids[-1]（多卡 TP worker 里 token_ids 是空的！）
            positions.append(len(seq) - 1)                  # 新 token 的绝对位置下标
            context_lens.append(len(seq))                   # 🔑 包含新 token 在内的总长度（因 Attention 先写 Cache 再算注意力！）
            # 新 token 必定落在最后一页 block_table[-1] 的第 (last_block_num_tokens - 1) 格（may_append 已提前开好新块）
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        # 一句话概括：仅在 rank 0 收集本批所有请求的采样温度并拷上 GPU，供 Sampler 做向量化温度缩放。
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures
```

#### 🧮 手算演练 + 区分两个 `-1`（面试高频！）
1. **Prefill 手算小例子（`block_size = 4`）**：
   - 假设某条 10 token 序列命中了 1 块前缀缓存（`num_cached_tokens = 4`），本拍算剩下 6 个字（`num_scheduled_tokens = 6`），页表 `block_table = [5, 2, 9]`：
     - `start = 4, end = 10` → `positions = [4, 5, 6, 7, 8, 9]`；
     - `cu_seqlens_q = [0, 6]`，`cu_seqlens_k = [0, 10]` → `10 > 6` → **必须带 `block_tables`**！
     - `start_block = 1, end_block = 3` → 逻辑块 1（物理块 `#2`）占槽 `[8, 9, 10, 11]`，逻辑块 2（物理块 `#9`）占槽 `[36, 37]` → **`slot_mapping = [8, 9, 10, 11, 36, 37]`**！
2. **Decode 的 `context_lens` 为什么包含本轮新 token？**
   - 因为 `Attention.forward` 的执行顺序是 **先调 `store_kvcache` 把新 token 写进 Cache，再调 `flash_attn_with_kvcache` 算注意力**——算注意力时新 token 已经在 Cache 里了，必须算进 `cache_seqlens` 才能自己关注自己！
3. **⚠️ 千万别混清两个 `-1`**：
   - `block_tables` 右侧补的 `-1`：只是把长短不一的页表对齐成 2D 矩阵，Kernel 只按 `context_lens` 读前面有效块，**绝不会访问这些 `-1`**；
   - `slot_mapping` 里的 `-1`：来自下一节 **CUDA Graph 补齐的 Padding 废位**，靠 Triton `store_kvcache_kernel` 里的 `if slot == -1: return` 跳过不写 Cache！
4. **全局 `Context` 的设计权衡（对齐 Guide §3）**：
   - 好处：用全局变量换取极简签名（`Qwen3.forward` 只有 `input_ids, positions` 两个参数，告别 28 层参数透传）；
   - 代价与前提：算子隐式依赖全局状态（前向必先 `set_context`，完事必 `reset_context`）；**成立前提是 `nano-vllm` 推理主循环单线程串行执行、每个 rank 独占一个进程**，无并发竞争！

---

### 三、KV Cache 显存怎么动态切出来：`warmup_model` + `allocate_kv_cache`

- **痛点**：模型权重大小固定，但前向计算时的临时激活显存、PyTorch 缓存池和 CUDA 上下文开销随 `max_num_batched_tokens` 变化，没法静态手算留多少给 KV 池——留多了 OOM 崩溃，留少了浪费宝贵并发显存！
- **破局**：**先用最坏规模的假 Prefill 实测峰值激活显存，再把剩余额度 100% 切成物理 KV 块！**

```python
# nanovllm/engine/model_runner.py（L91–L122：测激活峰值 + 切分 6D KV 物理池）
    def warmup_model(self):
        # 一句话概括：构造一组吃满单拍最大预算的假 Prefill 请求空跑一遍，专门为了测出正式推理最坏情况下的中间激活显存峰值 peak。
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()                # 峰值显存统计仪表盘归零
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)# 默认 4096
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)  # 默认 16384 // 4096 = 4 条
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]  # block_table 为空，此时 k_cache 也为空，不写 Cache！
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)                                # 跑一次满预算 Prefill，把最坏峰值刻进 PyTorch 统计里
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        # 一句话概括：按显存安全余量倒推出总物理块数 num_kvcache_blocks，一次性开辟 6D 巨型 GPU KV 池并逐层切片绑定给每个 Attention。
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()             # CUDA 驱动视角：整张卡总显存与空闲显存
        used = total - free                                 # 整卡已占（权重 + CUDA 上下文 + PyTorch 缓存池 + 其他进程）
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]        # warmup 期间最高分配峰值
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]  # warmup 释放后当前常驻分配
        num_kv_heads = hf_config.num_key_value_heads // self.world_size     # 本 TP 卡负责的 KV 头数
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        # 单物理块（横跨所有层、含 K 和 V）字节数：2 * L * block_size * (H_kv / tp) * head_dim * itemsize
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        # 🔑 扣除 (peak - current) 为未来最坏激活提前预留安全气囊！把剩下的全部切块并【回填 config.num_kvcache_blocks】
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        # 一次性申请巨型连续 6D 张量：(2[K/V], 层数 L, 总块数, 块大小 256, 本卡 KV 头数, head_dim)
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():                 # 按层序把大池子切片零拷贝绑定到每层 Attention 的 k_cache/v_cache！
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1
```

#### 🧮 显存账本公式与 Qwen3-0.6B 实算
$$\text{num\_blocks} = \left\lfloor \frac{\text{total} \times \text{util} - \text{used} - (\text{peak} - \text{current})}{\text{block\_bytes}} \right\rfloor, \qquad \text{block\_bytes} = 2 \times L \times \text{block\_size} \times \frac{H_{kv}}{\text{tp}} \times d_{\text{head}} \times \text{itemsize}$$
- **Qwen3-0.6B 实算**（`L=28, H_kv=8, head_dim=128, bf16=2B, block_size=256, TP=1`）：
  - `block_bytes = 2 × 28 × 256 × 8 × 128 × 2 = 29,360,128 B = 28 MiB / 块`（折合 **`112 KiB / token`**）；
  - 每 **`1 GiB`** 剩余显存可切出 **`36` 块**，装下约 **`9,200` 个 token**！
- *(注：KV Cache 精度继承自 `hf_config.dtype`，`nano-vllm` 未做 FP8/INT8 KV Cache 量化。)*

---

### 四、CUDA Graph：只为 Decode 加速的 5 大工程细节（`capture_cudagraph` + `run_model`）

- **痛点（接第 2.5 节）**：Decode 每步每条请求只算 1 个 token，单个 Kernel 跑得极快（几微秒），CPU 逐个发射几百个小 Kernel 的 Launch Overhead 反客为主，GPU 在两个 Kernel 之间反复停机等 CPU 喂活！
- **破局**：启动时用 `torch.cuda.graph` 把整串 GPU Kernel 发射流录制成一张静态图；运行时只把新数据拷进固定显存地址，**1 次 `graph.replay()` 零气泡重放全部 28 层**！

```python
# nanovllm/engine/model_runner.py（L195–L213, L222–L257：录图 + 运行回放全量逐行注释）
    @torch.inference_mode()
    def capture_cudagraph(self):
        # 一句话概括：启动时开辟一组静态显存缓冲区，按 36 个 Batch Size 档位从大到小预录 Decode CUDA Graph 并共享同一激活内存池。
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)         # CUDA Graph 最多覆盖到 batch=512
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        # 开辟全部 36 张图共用的【固定显存地址】静态输入/输出缓冲区（CUDA Graph 录的是死地址！）
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        # 🔑 默认 36 个档位：[1, 2, 4, 8, 16, 32, 48, ..., 512]
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        # 🔑 必须【从大到小】捕获：先录最大图 bs=512 开出最大中间内存池，后面 35 张小图全复用这 1 个 graph_pool，省 35 份显存！
        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            # 🔑 捕获前先正常跑 1 遍 warmup：把 @torch.compile 重编译和 Triton 首次 JIT 全部提前做完（录图期间严禁 JIT！）
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                # 只捕获到 hidden_states 为止！LMHead 和 Sampler 留在图外
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])# capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()              # 拿到最大图申请的私有内存池句柄，传给后续小图复用
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids, positions=positions, slot_mapping=slot_mapping,
            context_lens=context_lens, block_tables=block_tables, outputs=outputs,
        )

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        # 一句话概括：执行模型前向并算 logits——Prefill/调试/超 512 走普通 Eager；Decode 向上取最近档位拷入静态缓冲、一键 replay() 回放！
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            # 向上取档：例如实际 bs=37 → 找到最小满足 x >= 37 的档位 48！（后 11 个位置为补齐废位）
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            # 🔑 补齐位双重安全锁（彻底防写坏/读坏 KV Cache！）：
            graph_vars["slot_mapping"].fill_(-1)            # 锁1：补齐位 slot=-1 → Triton 写 KV 核直接 return 不写 Cache！
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()              # 锁2：补齐位长度=0 → FlashAttn 不读任何历史 KV！
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()                                  # 1 次 CPU 调用齐发 28 层全部 Kernel！
            # 只切前 bs 行真输出送给 LMHead（补齐位用残留旧值算出的垃圾输出直接丢弃！）
            return self.model.compute_logits(graph_vars["outputs"][:bs])
```

#### 🔍 必须吃透的 5 个 CUDA Graph 考点（含 1 个源码真实 Bug！）
1. **为什么只捕获 Decode、不捕获 Prefill？** Prefill 每拍总 token 数任意变（且单拍 Compute-Bound 耗时几十毫秒，CPU Launch 开销占比可忽略）；Decode 每条固定 1 token，只有 batch size 在变，几十档就能全覆盖。
2. **为什么从大到小捕获？** 共享最大图的 `graph.pool()` 内存池，36 张图只占 1 份激活显存。
3. **为什么捕获前先跑一遍 `self.model(...)`？** 把 `@torch.compile` 针对该新形状的编译与 Triton JIT 提前消化掉，防止捕获报错。
4. **向上取档补齐位怎么保安全（如 `bs=37` 跑 `48` 号图）？**
   ```text
   索引:  [ 0 .. 36 (37条真实请求)          | 37 .. 47 (11个补齐废位)           ]
   slot:  [ 真实物理槽号                     | 全部 fill_(-1) → Triton 跳过不写！]
   lens:  [ 真实 context_lens                | 全部 zero_()   → FA 不读历史 KV！ ]
   out:   [ 有效 hidden_states → 切 [:37]    | 垃圾结果直接丢弃！                ]
   ```
5. **⚠️ 隐藏源码 Bug（AIInfraGuide 必考题！）**：什么时候 `run_model` 会抛出 **`StopIteration`**？
   - 当 `max_num_seqs` 设在 `(8, 512)` 之间且**不是 16 的倍数**（比如 `max_num_seqs = 100`）：`range(16, 101, 16)` 最大档位只生成到 **`96`**！当运行中 Decode 并发 `bs` 落在 **`97 ~ 100`** 时，既没走 `> 512` 的 Eager 分支，`next(x for x in self.graph_bs if x >= bs)` 又找不到任何 `>= bs` 的档位 → 直接抛 **`StopIteration` 崩溃**！（使用默认 `512` 不会踩到）。

---

### 五、多卡张量并行（TP）的进程协同：共享内存 RPC + NCCL

`rank 0` 住在主进程管调度和采样，`rank 1..N-1` 是 `spawn` 出来的子进程。两条线各司其职：
- **控制面（发指令）**：`rank 0` 把 `[method_name, *args]` `pickle` 写进 `1 MiB` 共享内存 `"nanovllm"`（`前 4 字节小端序长度 + 数据正文`），拉响 `Event` 叫醒所有 worker 跑同一个方法！
- **数据面（汇张量）**：各卡 GPU 张量通过 NCCL 在 `o_proj / down_proj / Embedding` 做 `all_reduce`，在 `ParallelLMHead` 做 `gather` 汇总给 `rank 0`！

```python
# nanovllm/engine/model_runner.py（L61–L90：30 行极简多卡 RPC 全量逐行注释）
    def loop(self):
        # 一句话概括：TP worker 子进程（rank > 0）的主循环——持续阻塞等待 rank 0 从共享内存发来的指令并同步执行，收到 "exit" 退出。
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        # 一句话概括：worker 从共享内存读取指令——等 Event 信号亮起，先读前 4 字节长度再反序列化出方法名和参数，最后复位 Event。
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()                                   # 阻塞睡觉等主进程拉响信号灯
        n = int.from_bytes(self.shm.buf[0:4], "little")     # 前 4 字节存序列化后的字节长度
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()                                  # 复位信号灯，准备等下一拍
        return method_name, args

    def write_shm(self, method_name, *args):
        # 一句话概括：rank 0 向所有 worker 广播指令——把方法名和参数 pickle 写进 1 MiB 共享内存，再拉响所有 worker 的 Event 唤醒开工。
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])           # Decode 时借 Sequence.__getstate__ 极度瘦身，几百条请求也极小！
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:                            # 逐个拉响 rank 1..N-1 的信号灯
            event.set()

    def call(self, method_name, *args):
        # 一句话概括：全引擎唯一的多卡同步调用入口——单卡时直接原地调用；多卡时 rank 0 先写共享内存广播，再自己执行同一方法。
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)
```

> **⚠️ 两个写死限制**：NCCL 地址 `tcp://localhost:2333` 和共享内存名 `"nanovllm"` 全部硬编码，**单机同时起两个 `nano-vllm` 实例会直接端口/共享内存冲突**！

---

### 六、官方性能基准 `bench.py` 与 vLLM 对比（理性看清边界！）

看根目录 `bench.py` 的真实测法（RTX 4070 Laptop 8GB / `Qwen3-0.6B` / `256` 条请求）：
- `seed(0)` 固定随机种子；每条 Prompt 随机长度 `100~1024`、每条 `max_tokens` 随机 `100~1024`，设 **`ignore_eos=True`** + `temperature=0.6`（保证两引擎吐出的总 token 数严格相等：`133,966` tokens）；
- `LLM(path, enforce_eager=False, max_model_len=4096)`（开 CUDA Graph），正式计时前先用 1 条短请求预热。

| 引擎 | 输出总 token | 总耗时 | 端到端输出吞吐 |
|---|---:|---:|---:|
| **vLLM**（未注明版本号） | 133,966 | 98.37 s | 1,361.84 tok/s |
| **`nano-vllm`** | 133,966 | **93.41 s** | **1,434.13 tok/s（+5%）** |

#### 🎯 面试防踩坑：这组数据「能说明」和「不能说明」什么？
1. **测法细节**：`throughput = sum(max_tokens) / total_time`——分子只算输出 token，分母却包含了所有 Prefill 时间，所以这是**端到端输出吞吐**，不是纯 Decode 吞吐；且 README 没注明对比用的 vLLM 版本。
2. **正确结论**：它证明 `nano-vllm` 仅用 ~1200 行就把 PagedAttention / Prefix Cache / Continuous Batching / CUDA Graph 这些核心主干完整跑出了与 vLLM 同量级的吞吐（单卡、0.6B 小模型、离线批量下因调度和框架胶水更轻反而快约 5%）；
3. **绝不能过度吹嘘**：它**不能**说明 `nano-vllm` 在大模型、长上下文、在线低延迟服务（vLLM V1 混批稳 ITL）、量化（FP8/INT4）或多机多卡下比 vLLM 强——那些场景本就不是 `nano-vllm` 的定位！

---

### 七、全章收官总图：一次 `step()` 串联 3.1～3.6 全部 6 节！

```text
LLMEngine.step()  [3.2]
  ├─► 1. Scheduler.schedule()  [3.5]
  │        ├─► BlockManager.can_allocate / allocate / can_append / may_append / preempt  [3.4]
  │        └─► 返回本拍 (seqs, is_prefill)
  ├─► 2. 提前统计 num_tokens（正=Prefill / 负=-Decode，防 postprocess 清零！）  [3.2]
  ├─► 3. ModelRunner.call("run", seqs, is_prefill)  [3.6]
  │        ├─► 多卡 TP：write_shm + Event 唤醒 worker.loop() 同步跑同一步  [3.6]
  │        ├─► prepare_prefill / prepare_decode → set_context() 挂全局黑板  [3.6]
  │        ├─► run_model()：Prefill Eager / Decode CUDA Graph replay()  [3.6]
  │        │     └─► Qwen3ForCausalLM（RMSNorm/RoPE/SwiGLU/TP Linear/Attention[Triton写KV+FA]/LMHead末位切片） [3.3]
  │        └─► rank 0 跑 Sampler（argmax(p/E)）→ reset_context() 返回 token_ids  [3.3 & 3.6]
  └─► 4. Scheduler.postprocess()  [3.5]
           ├─► BlockManager.hash_blocks() 登记新满块前缀哈希  [3.4]
           ├─► 推进 num_cached_tokens / 丢弃 Chunk 中间段假采样 / 追加新 token  [3.5]
           └─► 命中 EOS 或满 max_tokens → FINISHED + deallocate 倒序还块（留幽灵缓存）！ [3.4 & 3.5]
```

---

### 八、对照 AIInfraGuide 3.6 全部 9 条自我检验清单
1. 能说出 `ModelRunner.run()` 的 5 个步骤，以及哪两步只在 `rank == 0` 执行（`prepare_sample` + `sampler`）。
2. 能给定 `block_table`、`num_cached_tokens` 和本轮 token 数，手算 Prefill 的 `slot_mapping`、`cu_seqlens_q`、`cu_seqlens_k`，并判断何时带 `block_tables`。
3. 能解释 Decode 的 `context_lens` 为什么包含本轮新 token，以及 `block_tables` 补齐的 `-1` 和 `slot_mapping` 的 `-1` 有何本质区别。
4. 能说明全局 `Context` 的设计权衡（签名整洁 vs 隐式状态依赖），以及它成立的前提（单线程串行、每 rank 独立进程）。
5. 能说清 `warmup_model()` 为什么必须在 `allocate_kv_cache()` 之前跑，并用公式手算出 Qwen3-0.6B 每块 KV 的字节数（`28 MiB`）。
6. 能解释 CUDA Graph 为什么只捕获 Decode、为什么必须从大到小捕获、捕获前为何先 warmup 一遍，以及补齐位为什么绝不会写坏/读坏 KV Cache。
7. 能举例说明 `max_num_seqs` 取什么值（如 `100`）时 `run_model` 会抛出 `StopIteration` 及原因。
8. 能描述张量并行里 `rank 0` 如何通过 `1 MiB` 共享内存 + `Event` 让 worker 跑同一步，以及 NCCL 负责什么、写死端口/共享内存名的限制。
9. 能指出 README 基准 `bench.py` 的测法细节（端到端输出吞吐分母含 Prefill、vLLM 版本未注明）以及它能说明和不能说明的结论。

### 九、看完就毕业

你的直觉太准了——**别硬啃那堆下标循环，因为 `prepare_prefill` 中间那几十行本来就是“下标边界胶水代码（脏活累活）”**！

路飞老师说得很对：第一次学只要把**框架和核心算法**看透，这种 `if i == start_block` / `if i != end_block - 1` 的索引拼接代码**压根不需要背也不需要细看**（它唯一的原因只是作者不想逐 token 跑 Python `for` 循环，想按整块 `range` 拼 `slot_mapping` 快一点而已）。

---

#### 把那乱糟糟的 40 行 `prepare_prefill` 扒光，其实就只干 **3 件事**！

拿一个极小例子（`block_size = 4`）一眼看穿：
- **请求 A**（6 个字，没命中缓存，页表 `[#2, #5]`）：本拍全算 `[a0..a5]`
- **请求 B**（6 个字，前 4 个字命中前缀缓存 `#7`，页表 `[#7, #9]`）：本拍只算最后 2 个字 `[b4, b5]`

`prepare_prefill` 40 行代码全部扒光，就产出下面这 **3 样东西**挂到全局黑板 `Context` 上：

```text
① 把要算的字压扁成 1 条长条（喂给模型 & RoPE）：
   input_ids = [a0, a1, a2, a3, a4, a5,  b4, b5]   (总长 8，零 Padding)
   positions = [ 0,  1,  2,  3,  4,  5,   4,  5]   (B 从第 4 位开始，保证 RoPE 角度对)

② 给 FlashAttention 两把“边界尺子”（隔开 A 和 B）：
   cu_seqlens_q = [0, 6, 8]     (Q 前缀和：A 算 6 字，B 算 2 字)
   cu_seqlens_k = [0, 6, 12]    (K 前缀和：A 看 6 字，B 要看含缓存在内的完整 6 字！)
   👉 一眼发现 K总长(12) > Q总长(8) → 说明有人要读旧缓存 → 顺手把页表 block_tables=[[2,5],[7,9]] 传下去！

③ 给 10 行 Triton 算子一张“显存门牌号列表”（每个新字写进哪一格）：
   A 的 6 字落进 #2(槽 8..11) + #5(槽 20..21)
   B 的 2 字落进 #9(槽 36..37)
   slot_mapping = [8, 9, 10, 11, 20, 21,  36, 37]
```

**完了！那 40 行乱七八糟的代码，本质就干了这三件事，其余全是边界拼装细节！**

---

#### 整节 3.6 你只需要脑子里留住这 4 句话，第 3 章就直接毕业！

1. **`prepare_prefill / prepare_decode`**：把 CPU 的 `Sequence` 翻译成上面那 3 样 GPU 张量挂黑板（Decode 只需注意：`context_lens` 包含本轮新字；`block_tables` 补 `-1` 只是对齐矩阵，`slot_mapping` 的 `-1` 才是 CUDA Graph 补齐废位）。
2. **`warmup_model + allocate_kv_cache`**：先拿最大假 Prefill 测出最坏激活峰值 `peak`，再把剩余显存全切成 6D 物理 KV 池 `(2, L, num_blocks, 256, H_kv/tp, d)` 切片绑给每层 `Attention`。
3. **`capture_cudagraph + run_model`**：只给 Decode 预录 36 个档位（从大到小录图共享同一激活内存池）；运行时向上凑整档位，补齐位靠 **`slot_mapping = -1`（不写 Cache）+ `context_lens = 0`（不读 Cache）** 保平安。
4. **`write_shm / read_shm`**：多卡 TP 时 `rank 0` 把函数名和参数塞进 1 MiB 共享内存，敲 `Event` 叫醒其他卡同步跑同一步，张量汇合走 NCCL。

---

看穿这 4 句话，**第 3 章 `nano-vllm` 彻底毕业封箱！** 没必要在胶水细节上内耗时间，咱们按计划直接杀进 **第 4 章：模型量化（W4A16 / W8A8 / SmoothQuant / AWQ / GPTQ）**，快速拿齐第 4～7 章地图后就直奔 Tensor Core 与实战项目，怎么样？

我把你的 [推理技术.md](</C:/Users/FxorG/Desktop/ai infra guide/推理优化/推理技术.md>) 读了一遍，也重新对照了 liteVLM 的源码、实验报告和 Qwen3-VL 官方技术报告。

我觉得可以直接把下面的内容当作你《推理技术》的续篇。沿用你之前的学习方式：**先遇到具体问题，再推导解决方案，最后落到 liteVLM 的工程实现上。**

你已经学过的 PagedAttention、Continuous Batching、Prefix Cache、Flash-Decoding，我不会重新从头讲，而是直接建立在这些知识之上。

# 第 3 章：多模态大模型推理与缓存优化

## 3.1 从 LLM 到 VLM：图片怎么进入 Transformer？

你之前学习的 LLM，输入是文本。

假设输入：

```text
What is your name?
```

经过 Tokenizer 和 Embedding 层：

```text
文本
 ↓ Tokenizer
token IDs：[3923, 374, 697, 829, 30]
 ↓ Embedding
[5, 2560]
 ↓ Transformer
Logits
```

每个 token ID 通过查表，得到一个长度为 2560 的向量。

Transformer 实际处理的是这些向量。

那么，如果我现在输入的是：

```text
[一张图片]
What is in the image?
```

图片没有对应的 token ID，怎么办？

其实我们只需要解决一个问题：

**能不能把图片也转换为一系列长度为 2560 的向量？**

如果可以，就能把图片和文本放进同一个 Transformer。

这就是 VLM（Vision-Language Model，视觉语言模型）的基本思路。

---

## 3.2 Vision Transformer：如何把图片变成向量？

### 一、Patch Embedding：把图片切成小块

假设现在有一张 RGB 图片：

```text
Height = 896
Width  = 896
Channel = 3
```

在 PyTorch 中，可以表示为：

```python
image.shape = [3, 896, 896]
```

文本可以按 token 切分，图片也可以按区域切分。

我们把图片切成一个个 `16 × 16` 的小块。

每个小块叫作 **Patch（图像块）**。

先用一张更小的图片理解：

```text
64 × 64 图片，Patch Size = 16

┌────┬────┬────┬────┐
│ P0 │ P1 │ P2 │ P3 │
├────┼────┼────┼────┤
│ P4 │ P5 │ P6 │ P7 │
├────┼────┼────┼────┤
│ P8 │ P9 │P10 │P11 │
├────┼────┼────┼────┤
│P12 │P13 │P14 │P15 │
└────┴────┴────┴────┘
```

一行可以切出：

$$
64/16=4
$$

一共可以切出：

$$
4\times4=16
$$

回到原来的 896×896 图片：

$$
N_{\mathrm{patch}}
=\frac{896}{16}\times\frac{896}{16}
=56\times56
=3136
$$

现在我们有了 3136 个 Patch。

### 二、每个 Patch 怎样变成一个向量？

先用最基础的二维 ViT 理解。

一个 Patch 包含：

$$
16\times16\times3=768
$$

个数。

将它展开，就得到一个长度为 768 的向量。

假设我们希望把它转换为长度为 1024 的向量。

这不就是你之前学过的 Linear 吗？

$$
z=xW^T+b
$$

其中：

```text
x       [768]
W       [1024, 768]
b       [1024]
z       [1024]
```

对所有 Patch 使用同一组参数：

```text
[3136, 768]
      ↓ Linear
[3136, 1024]
```

现在每个 Patch 都拥有了自己的向量表示。

这个过程就叫 **Patch Embedding**。

Qwen3-VL 的实际实现还要兼容视频，因此使用带时间维度的 Conv3D 完成投影。对于静态图片，预处理会补齐时间维度。核心思想仍然是将局部像素投影为向量。

对应源码：[Qwen3_VisionPatchEmbed](</C:/Users/FxorG/Desktop/ai infra guide/liteVLM/liteVLM/liteVLM/vllm/model_executor/models/qwen3_vl.py:381>)。

### 三、为什么还需要经过 Transformer？

假设图片中有一辆汽车。

其中一个 Patch 只有一小段黑色圆弧。

单独观察这个 Patch，我们很难判断它是什么。

但是结合周围的 Patch，就可能判断出它是汽车轮胎的一部分。

于是，我们让每个 Patch 和其他 Patch 做 Attention。

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$

$$
O=\operatorname{Softmax}
\left(\frac{QK^T}{\sqrt d}\right)V
$$

这个公式你已经非常熟悉了。

但是这里有一个重要区别。

**ViT 通常使用双向 Attention，而自回归 LLM 使用 Causal Attention。**

```text
LLM Causal Attention        ViT 双向 Attention

    0 1 2 3                   0 1 2 3
0   ■                         ■ ■ ■ ■
1   ■ ■                       ■ ■ ■ ■
2   ■ ■ ■                     ■ ■ ■ ■
3   ■ ■ ■ ■                   ■ ■ ■ ■
```

图片不存在必须从左到右生成的要求。

左上角的 Patch 可以直接关注右下角的 Patch。

经过多层 Transformer 后，每个向量已经融合了其他位置的信息。

这就是 **Vision Transformer（ViT，视觉 Transformer）**。

记住这个双向依赖关系。它直接决定了 liteVLM 阶段一为什么要设计新的缓存。

---

## 3.3 Patch Merger：为什么 3136 个 Patch 最后变成 784 个 token？

现在我们已经得到：

```text
ViT output：[3136, 1024]
```

假设直接把这 3136 个向量交给语言模型。

意味着：

- LLM 要额外 Prefill 3136 个位置。
- 每层都要保存对应的 KV Cache。
- 后续 Decode 都需要关注这些历史位置。

仅仅一张图片，就消耗了三千多个 token 的上下文。

能不能减少一些？

### 一、合并相邻 Patch

Qwen3-VL 将空间上相邻的 `2 × 2` 个 Patch 合并。

```text
P0  P1  P2  P3
P4  P5  P6  P7
P8  P9  P10 P11
P12 P13 P14 P15

       ↓ 2×2 Merge

       M0 M1
       M2 M3
```

例如第一个合并结果：

```text
P0：[1024]
P1：[1024]
P4：[1024]
P5：[1024]

拼接
 ↓
[4096]

经过 MLP
 ↓
[2560]
```

这里同时解决了两个问题：

1. 将四个视觉位置压缩为一个。
2. 将视觉特征转换到语言模型的隐藏维度。

因此：

$$
N_{\mathrm{visual}}
=\frac{56}{2}\times\frac{56}{2}
=784
$$

最终得到：

```text
[3136, 1024]
      ↓ Patch Merger
[784, 2560]
```

现在这些视觉向量终于可以和文本向量组合起来了。

### 二、`image_grid_thw` 是什么意思？

你接下来会在源码中频繁看到：

```python
image_grid_thw = [[1, 56, 56]]
```

THW 分别表示：

| 字段 | 含义 | 本例 |
|---|---|---:|
| T | Temporal，时间方向的网格数量 | 1 |
| H | Height，高度方向的 Patch 数 | 56 |
| W | Width，宽度方向的 Patch 数 | 56 |

因此，视觉 token 数的计算公式是：

$$
N_{\mathrm{visual}}=
\frac{T\times H\times W}
{\mathrm{merge\_size}^2}
$$

代入：

$$
\frac{1\times56\times56}{2^2}=784
$$

这正是 liteVLM [阶段零的实际测量记录](</C:/Users/FxorG/Desktop/ai infra guide/liteVLM/liteVLM/reports/stage0/mm_tokens.json:7>)。

模型参数则可以对照 [Qwen3-VL-4B 官方配置](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/main/config.json)。

---

## 3.4 图片和文本究竟怎样拼在一起？

### 一、为什么需要 Placeholder？

假设用户发送：

```text
[图片]
Is there a person in the image?
```

语言模型需要知道：

- 图片放在哪里？
- 图片占用多少个位置？
- 文本从哪里开始？

但是在真正运行 ViT 之前，我们还没有得到视觉向量。

怎么办？

**先把位置预留出来。**

这些预留位置就叫 Placeholder（占位符）。

Qwen3-VL 使用几个特殊 token：

| 特殊 token | ID | 作用 |
|---|---:|---|
| `<\|vision_start\|>` | 151652 | 视觉内容开始 |
| `<\|image_pad\|>` | 151655 | 图片占位符 |
| `<\|vision_end\|>` | 151653 | 视觉内容结束 |

经过 Processor（多模态预处理器）之后，得到：

```text
<|im_start|>
user
\n
<|vision_start|>
<|image_pad|>
<|image_pad|>
...
<|image_pad|>      共 784 个
<|vision_end|>
Is there a person in the image?
...
```

注意：这 784 个位置的 token ID 都是 `151655`。

它们本身没有表示图片的具体内容。

### 二、真正的视觉信息在哪里？

现在分别走两条路径：

```text
文字 + 图片占位符                   图片像素
        │                            │
        ▼                            ▼
    Token IDs                       ViT
        │                            │
        ▼                            ▼
 Text Embedding                 Patch Merger
   [812,2560]                    [784,2560]
        │                            │
        └───────────┬────────────────┘
                    ▼
           替换图片占位符对应的向量
                    │
                    ▼
               [812,2560]
                    │
                    ▼
              LLM Transformer
```

用示意代码表达：

```python
embeddings = embedding_layer(input_ids)

# 找到所有图片占位符
mask = input_ids == 151655

# 将这些位置替换为真实的视觉特征
embeddings[mask] = image_embeddings
```

此时，Transformer 接收到的仍然是一个二维张量。

其中一部分行来自文本，另一部分行来自图片。

后续的 QKV 投影、Attention、FFN、KV Cache，就可以接回你之前学过的知识了。

---

## 3.5 Qwen3-VL 的两个特殊设计

### 一、M-RoPE：图片的位置信息怎么表示？

普通文本只有一个序列维度：

```text
我    喜欢    学习    CUDA
0      1       2       3
```

但是图片具有二维空间结构。

```text
A B C
D E F
G H I
```

假设我们直接展开：

```text
A B C D E F G H I
0 1 2 3 4 5 6 7 8
```

你会发现：

- C 和 D 的序列距离只有 1，但它们位于不同行的两端。
- A 和 D 的序列距离是 3，但它们实际上上下相邻。

仅使用一维位置，无法直接表达这种空间关系。

于是我们给每个视觉 token 分配三个位置坐标：

```text
         Temporal  Height  Width
A           0        0       0
B           0        0       1
C           0        0       2
D           0        1       0
E           0        1       1
```

静态图片的时间坐标相同，高度和宽度坐标分别变化。

文本则可以让三个位置坐标同步递增。

这就是 **M-RoPE（Multimodal Rotary Position Embedding，多模态旋转位置编码）** 的基本思想。

Qwen3-VL 进一步采用 Interleaved M-RoPE，将不同方向的位置频率交错分配。

对应源码：[多模态位置计算](</C:/Users/FxorG/Desktop/ai infra guide/liteVLM/liteVLM/liteVLM/vllm/model_executor/models/qwen3_vl.py:2904>)。

### 二、DeepStack：为什么一个视觉 token 实际占用 20 KiB？

刚才我们计算过，ViT 最终输出：

```text
[784, 2560]
```

但是只使用最后一层视觉特征，会不会丢失部分中间层信息？

浅层视觉特征可能保留更多局部纹理、边缘等信息，而深层特征能够表达更加抽象的语义。

Qwen3-VL 因此额外提取几个中间层的视觉特征。

以项目所用 4B 模型为例：

```text
ViT Block 5  ── Merger ── [784,2560]
ViT Block 11 ── Merger ── [784,2560]
ViT Block 17 ── Merger ── [784,2560]
ViT 最终输出 ── Merger ── [784,2560]
```

最终输出用于替换图片占位符，另外三组特征注入语言模型的前几层。

这种机制叫 **DeepStack**。[官方技术报告](https://arxiv.org/abs/2511.21631)

在项目的 vLLM 实现中，这四组特征被拼接保存：

```text
[784, 4 × 2560]
=
[784, 10240]
```

假设使用 BF16，每个元素占 2 Bytes。

那么每一行视觉特征占用：

$$
10240\times2=20480\text{ Bytes}
$$

$$
=20\text{ KiB}
$$

一张完整图片占用：

$$
784\times20\text{ KiB}
=15.3125\text{ MiB}
$$

**请记住这个数字。后面所有 Encoder Cache 的显存预算，都建立在它之上。**

对应源码：[ViT 输出与 DeepStack 拼接](</C:/Users/FxorG/Desktop/ai infra guide/liteVLM/liteVLM/liteVLM/vllm/model_executor/models/qwen3_vl.py:898>)。

---

# 第 4 章：多模态推理中的三种缓存

## 4.1 Encoder Cache 和 KV Cache 有什么区别？

这是整个 liteVLM 项目最重要的前置知识。

假设用户连续两次发送同一张图片。

第一次：

```text
图片 → ViT → 视觉特征 → LLM Prefill → KV Cache
```

第二次，哪些工作可以避免？

实际上有三个不同的位置可以缓存。

```text
JPEG 图片
    │
    ▼
图片解码、Resize、Normalize
    │
    ├── ① Processor Cache
    ▼
Vision Transformer
    │
    ├── ② Encoder Cache
    ▼
LLM Prefill
    │
    ├── ③ KV Cache
    ▼
Decode
```

### ① Processor Cache

第一次收到图片时，CPU 可能需要：

- 解码 JPEG。
- 调整图片尺寸。
- 归一化像素。
- 将图片整理为模型需要的输入。

相同图片再次出现时，可以复用预处理结果。

具体能够跳过哪些步骤，取决于缓存查找发生的位置。

这也是项目阶段四为什么要优化 JPEG 解码路径。

### ② Encoder Cache

第一次运行 ViT：

```text
image → ViT → [784,10240]
```

将这份结果保存在 GPU 显存中。

第二次来了相同图片，直接取出之前的视觉特征。

于是可以跳过 ViT。

这就是 Encoder Cache（视觉编码器输出缓存）。

### ③ KV Cache

视觉特征进入语言模型以后，每一层都需要计算：

$$
K^{(l)}=X^{(l)}W_K^{(l)}
$$

$$
V^{(l)}=X^{(l)}W_V^{(l)}
$$

把这些 K、V 保存下来，就是你之前学习的 KV Cache。

如果下一次请求的前缀相同，还可以通过 Prefix Cache 复用历史 KV，跳过对应的 LLM Prefill。

三者的区别：

| 缓存 | 保存什么 | 命中后省掉什么 |
|---|---|---|
| Processor Cache | 预处理结果 | 对应的 CPU 处理 |
| Encoder Cache | 视觉特征 | ViT 前向 |
| KV Cache | LLM 每层的 K、V | 对应前缀的 LLM 前向 |

现在你应该可以回答：

**Encoder Cache 命中，是否意味着 KV Cache 一定命中？**

不一定。

假设两次请求是：

```text
A：请仔细观察 [图片] 里面有什么？
B：请快速判断 [图片] 里面有什么？
```

两张图片完全相同，所以视觉特征可以复用。

但是图片之前的文字已经不同。

由于 LLM 的 Attention 具有上下文依赖，图片所在位置的深层 K、V 也可能不同。

因此 Encoder Cache 可以命中，而对应的 KV Prefix Cache 无法继续命中。

---

## 4.2 多模态 Prefix Cache：你之前学过的哈希公式还够用吗？

回忆你在《推理技术》2.3 节学过的公式：

$$
h_i=\operatorname{Hash}(h_{i-1},tokens_i)
$$

我们现在有两个用户：

```text
用户 A：发送一张汽车图片
用户 B：发送一张建筑图片
```

两张图片尺寸完全相同，问题也完全相同。

经过 Processor 后：

```text
A：[151652, 151655, 151655, ..., 151653]
B：[151652, 151655, 151655, ..., 151653]
```

你发现问题了吗？

**两张图片明明完全不同，但是占位符的 token ID 完全相同。**

如果只计算 token ID 的哈希，就可能错误地复用另一张图片的 KV。

因此，多模态缓存需要把图片身份也纳入哈希。

$$
h_i=\operatorname{Hash}
(h_{i-1},tokens_i,extra_i)
$$

其中 `extra_i` 包含相关的多模态信息。

比如在你的项目源码中：

```python
extra_keys.append(
    ("mm", mm_feature.identifier, offset - start_token_idx)
)
```

这里包含：

- 图片标识符。
- 图片起始位置相对当前 block 的偏移。

这样即使占位符完全相同，只要对应的图片不同，缓存键也能够将它们区分开。

对应源码：[kv_cache_utils.py](</C:/Users/FxorG/Desktop/ai infra guide/liteVLM/liteVLM/liteVLM/vllm/v1/core/kv_cache_utils.py:570>)。

这也正是 [vLLM 官方多模态 Prefix Cache 设计](https://docs.vllm.ai/en/stable/design/prefix_caching/) 所讨论的问题。

---

## 4.3 liteVLM 的核心问题：为什么命中了 768 个 token，仍然需要运行整张 ViT？

现在，我们终于可以进入项目的核心创新点了。

### 一、先看一条真实请求

项目阶段零记录的一条请求：

```text
Prompt Length = 812
Visual Tokens = 784
Visual Start  = 4
Block Size    = 64
```

将整条 Prompt 画出来：

```text
位置  [0,4)       [4,788)                  [788,812)
      ┌────────┬────────────────────────┬────────────┐
      │特殊字符│      784 个视觉位置     │ 问题等文本 │
      └────────┴────────────────────────┴────────────┘
```

现在第二个请求发送相同图片，但是问题不同。

两个请求的最长公共前缀为：

```text
LCP = 792
```

LCP（Longest Common Prefix）就是最长公共前缀。

### 二、Prefix Cache 最多能够命中多少？

Block Size 为 64。

Prefix Cache 只能复用完整的 block。

因此：

$$
N_{\mathrm{blocks}}=
\left\lfloor\frac{792}{64}\right\rfloor
=12
$$

假设这些 block 仍然驻留在显存中：

$$
N_{\mathrm{hit}}=12\times64=768
$$

```text
0        4                      768    788     812
│        │                       │      │       │
├────────┴───────────────────────┼──────┼───────┤
│        KV 已经命中              │ 图片 │  文本  │
│           768                  │  20  │  24   │
└────────────────────────────────┴──────┴───────┘
```

LLM 还需要处理：

$$
812-768=44
$$

其中，20 个位置需要视觉 embedding。

### 三、直接使用之前的 KV，能否得到这 20 个 embedding？

不能。

已经命中的 KV 对应的是：

```text
[0,768)
```

而现在需要的是：

```text
[768,788)
```

这些位置的 KV 本来就没有命中。

我们需要先得到这 20 行视觉特征，才能继续 LLM Prefill。

于是调度器开始查 Encoder Cache。

**情况 A：Encoder Cache 命中。**

```text
完整视觉特征：[784,10240]
                 ↓ 取最后20行
需要的特征：  [20,10240]
```

不用运行 ViT。

**情况 B：Encoder Cache 已经被淘汰。**

现在我们只需要最后 20 行，能不能只把图片最后一小块交给 ViT？

回忆刚才的双向 Attention。

最后 20 行所对应的视觉信息，已经融合了图片其他位置的信息。

单独裁剪最后一块重新计算，无法得到原来的结果。

而当前上游实现没有保存这些中间信息。

所以，它需要重新运行整张图片的 ViT。

```text
重新计算整张图片
       ↓
得到 784 行视觉特征
       ↓
仅使用其中 20 行
```

这就是 liteVLM 要优化的浪费。

---

## 4.4 Vision Tail Cache：为什么只保存最后 64 行就够了？

我们已经知道：

```text
视觉区间结束：788
KV 命中位置：768
缺少视觉行数：20
```

为什么不在第一次计算时，额外保留最后 64 行视觉特征呢？

```text
完整视觉特征

0                         720        784
│                          │          │
├──────────────────────────┼──────────┤
│                          │ Tail 64  │
└──────────────────────────┴──────────┘
```

第二次请求需要最后 20 行时：

```text
Tail Cache：[64,10240]
                ↓
取最后20行：[20,10240]
```

直接交给 LLM。

不再运行 ViT。

### 一、为什么选择 64？

因为 KV Block Size 为 64。

如果两个请求的公共前缀已经覆盖完整图片，且相应的完整 KV block 都能命中，那么因为向下取整而丢失的部分最多只有 63 个位置。

因此保存最后一个 block 长度的视觉特征，就能够覆盖这种对齐造成的缺口。

但是如果 KV 本身遭到大量淘汰呢？

假设只命中 704 个位置：

$$
788-704=84
$$

此时尾部只有 64 行，无法满足需求。

仍然需要完整 Encoder Cache 或重新运行 ViT。

### 二、算一下显存收益

前面已经推导过：

$$
\text{每行视觉特征}=20\text{ KiB}
$$

完整缓存：

$$
784\times20=15680\text{ KiB}
$$

$$
=15.3125\text{ MiB}
$$

尾部缓存：

$$
64\times20=1280\text{ KiB}
$$

$$
=1.25\text{ MiB}
$$

占完整缓存的比例：

$$
\frac{64}{784}\approx8.16\%
$$

**只需要完整视觉缓存约 8.16% 的空间，就能解决这一类尾部缺失问题。**

这就是 Vision Tail Cache 的设计价值。

---

## 4.5 vLLM V1 调度器应该怎样理解这件事？

你之前学习的调度器，主要负责：

```text
选择请求
→ 分配 Token Budget
→ 分配 KV Block
→ 交给 GPU 执行
```

现在加入多模态，还需要决定：

**本轮是否需要执行视觉编码器？**

继续使用前面的请求。

```text
num_computed_tokens = 768
num_new_tokens      = 44
```

本轮要计算的区间：

$$
[768,812)
$$

图片所在的区间：

$$
[4,788)
$$

两个区间取交集：

$$
[768,812)\cap[4,788)=[768,788)
$$

因此，本轮确实需要 20 行视觉特征。

接下来：

```text
本轮是否需要视觉特征？
    │
    ├── 否 → 直接进行 LLM 计算
    │
    └── 是
         ↓
     完整 Encoder Cache 命中？
         ├── 是 → 读取完整缓存中的对应行
         └── 否
              ↓
          Tail Cache 能覆盖？
              ├── 是 → 读取尾部缓存
              └── 否 → 预算允许时调度 ViT
```

这个过程就发生在：

[Scheduler._try_schedule_encoder_inputs()](</C:/Users/FxorG/Desktop/ai infra guide/liteVLM/liteVLM/liteVLM/vllm/v1/core/sched/scheduler.py:2150>)

### 为什么还需要区分 Scheduler 和 Worker？

假设调度器告诉 Worker：

```text
请求 B 不需要运行 ViT。
```

那么 Worker 如何知道该从哪里取出这 20 行数据？

所以需要两部分配合：

| 模块 | 职责 |
|---|---|
| Scheduler | 判断能否复用、管理缓存槽位、引用与淘汰 |
| GPU Worker | 保存真正的 Tensor，并取出需要的视觉特征 |

这与你之前写 Mini Redis 时遇到的资源管理问题非常相似。

调度器管理资源的使用状态，Worker 持有实际的数据。

### 一个非常值得你思考的问题

如果请求 B 已经命中 Tail Cache，但是 GPU 还没来得及读取。

此时请求 C 到来，需要淘汰一个缓存槽位。

能不能直接淘汰 B 正在使用的槽位？

显然不能。

因此需要：

- 引用计数：正在使用的缓存不能淘汰。
- LRU：从没有引用的缓存中选择淘汰对象。
- 生命周期管理：使用完成后及时释放引用。

而且释放引用不一定需要等到整个请求结束。

当本轮已经消费完这 20 行视觉特征后，即使请求还在继续 Decode，也可以释放对视觉尾部缓存的引用。

对应项目的两个测试：

- [尾部缓存命中，不重新执行 ViT](</C:/Users/FxorG/Desktop/ai infra guide/liteVLM/liteVLM/tests/test_vision_tail_cache.py:275>)
- [尾部缓存也被淘汰，重新执行 ViT](</C:/Users/FxorG/Desktop/ai infra guide/liteVLM/liteVLM/tests/test_vision_tail_cache.py:314>)

---

# 第 5 章：从算子优化走向推理系统优化

## 5.1 如何证明刚才的优化真的有用？

假设你已经实现了 Vision Tail Cache。

你发现：

```text
优化前：KV Cache 命中率 70%
优化后：KV Cache 命中率 70%
```

难道优化没有效果？

并不是。

因为你根本没有修改 KV Cache 的复用方式。

你优化的是：

> KV 命中停在视觉区间内部时，是否需要重新运行 ViT。

因此，你首先应该观察的是 ViT 的执行次数。

然后再观察用户实际能够感受到的 TTFT。

### 项目中的真实实验

作者固定负载：

```text
请求数量：600
图片数量：50
请求到达率：4 req/s
KV Cache：4 GiB
```

对比两组：

- V：开启上游 Prefix Cache。
- B：在 V 的基础上增加 Vision Tail Cache。

[阶段一实验报告](</C:/Users/FxorG/Desktop/ai infra guide/liteVLM/liteVLM/docs/阶段1.md:29>)中的结果：

| 指标 | V | B |
|---|---:|---:|
| ViT 执行次数 | 378 | 231 |
| TTFT P50 | 38.90 ms | 26.33 ms |
| TTFT 均值 | 39.46 ms | 35.20 ms |
| TTFT P99 | 78.92 ms | 80.82 ms |

ViT 执行次数下降：

$$
\frac{378-231}{378}=38.9\%
$$

TTFT P50 下降：

$$
\frac{38.90-26.33}{38.90}=32.3\%
$$

但是你注意看最后一行。

**P50 明显降低，P99 却反而增大了。**

这就是系统优化比单个算子优化更加复杂的地方。

---

## 5.2 P50、P95、P99 究竟在衡量什么？

假设我们收集了 100 个请求的 TTFT。

把它们从小到大排列。

```text
第 1 个请求     10 ms
第 2 个请求     11 ms
...
第 50 个请求    25 ms
...
第 95 个请求    60 ms
...
第 99 个请求    90 ms
第 100 个请求  200 ms
```

直观上：

- P50：约一半请求不超过 25 ms。
- P95：约 95% 的请求不超过 60 ms。
- P99：约 99% 的请求不超过 90 ms。

P99 反映的是较慢的那部分请求。

这部分延迟叫作 **Tail Latency（尾延迟）**。

假设某个缓存优化让大量热请求变快，却让少数冷请求因为额外的检查、内存分配或者资源竞争而变慢。

就可能出现：

```text
P50 ↓
P99 ↑
```

所以我们不能仅凭 P50 判断整个系统是否变好。

liteVLM 后续专门进行了独立重复实验，复核阶段一的尾延迟变化。这一点非常值得你学习。

---

## 5.3 为什么固定并发数和固定请求到达率不是一回事？

这是你开始做 Serving Benchmark 之前必须理解的区别。

### Closed-loop：固定并发数

假设固定 4 个客户端。

```text
客户端A：发送 → 等待返回 → 再发送
客户端B：发送 → 等待返回 → 再发送
客户端C：发送 → 等待返回 → 再发送
客户端D：发送 → 等待返回 → 再发送
```

如果平均每个请求耗时 1 秒：

$$
Throughput\approx4\text{ req/s}
$$

优化后，每个请求耗时 0.5 秒：

$$
Throughput\approx8\text{ req/s}
$$

并发数相同，但是系统接收到的请求速率已经改变了。

### Open-loop：固定到达率

现在我们规定每隔 250 ms 发送一个请求。

```text
0 ms       请求 A
250 ms     请求 B
500 ms     请求 C
750 ms     请求 D
1000 ms    请求 E
```

不管前面的请求有没有完成，都继续发送。

这时请求到达率固定为：

$$
\lambda=4\text{ req/s}
$$

如果 GPU 处理不过来，请求就会排队。

此时测得的 TTFT 包含了排队造成的延迟。

liteVLM 使用的压测客户端就包含这种 Open-loop 负载设计。

对应源码：[bench/mm_client.py](</C:/Users/FxorG/Desktop/ai infra guide/liteVLM/liteVLM/bench/mm_client.py>)。

---

## 5.4 Nsight Compute 和 Nsight Systems 有什么区别？

你之前已经使用过 NCU。

假设某个 Attention kernel 耗时 100 μs。

你希望知道：

- DRAM 带宽是否跑满？
- SM 利用率怎么样？
- 是否存在 Bank Conflict？
- 寄存器是否限制了 Occupancy？

使用 **Nsight Compute（NCU）**。

但是现在假设整个 Decode Step 耗时 10 ms。

所有 GPU Kernel 的执行时间加起来却只有 3 ms。

剩下的时间去哪里了？

```text
CPU： Launch A    Launch B      Launch C
          ↓           ↓             ↓
GPU： [Kernel A] ... [Kernel B] ... [Kernel C]
                 ↑              ↑
              GPU 空闲        GPU 空闲
```

你现在需要观察：

- CPU 什么时候发射 Kernel？
- GPU 什么时候真正开始执行？
- 两个 Kernel 之间为什么出现空隙？
- 有没有同步等待？
- 数据传输和计算是否发生重叠？

这个时候应该使用 **Nsight Systems（NSYS）**。

| 工具 | 核心问题 |
|---|---|
| NCU | 这个 Kernel 为什么慢？ |
| NSYS | 整个系统的时间花在哪里？ |

这也是 liteVLM 阶段三至阶段五的主要分析工具区别。

---

# 第 6 章：后续阶段需要补充的知识

下面这些知识，你做到对应阶段时再深入即可。

## 6.1 阶段二：FP8 KV Cache 与显存布局

你已经学过 FP8 量化。

现在需要进一步理解：**即使两个 Tensor 保存了完全相同的数据，显存排列方式也可能造成性能差异。**

假设一个 KV Head：

```text
head_dim = 128
K、V 使用 FP8
Scale 使用 FP32
```

传统布局：

```text
| K 128B | Scale 4B | V 128B | Scale 4B |
```

每组占用 264 Bytes。

问题是 V 的起始地址偏移为：

$$
128+4=132
$$

132 不是 16 的整数倍。

可能影响宽向量访存。

于是项目将它重新组织为：

```text
| 所有 K | 所有 K_scale | 所有 V | 所有 V_scale |
```

这种布局叫 **SoA（Structure of Arrays）**。

总字节数没有变化，但是数据对齐和访问方式发生了变化。

对应源码：[prism/fp8_kv/layout.py](</C:/Users/FxorG/Desktop/ai infra guide/liteVLM/liteVLM/prism/fp8_kv/layout.py>)。

后续再结合你已经学习的 Split-KV、Online Softmax 和 Triton，完成量化 Attention 的理解。

## 6.2 阶段三：CUDA Graph 与实际推理负载

你已经理解 Capture 和 Replay。

接下来需要研究的是：

```text
实际 Batch Size = 5
可用 Graph 档位 = 1、2、4、8、16

选择 Batch Size = 8 的 Graph
```

虽然减少了 CPU Launch 开销，但是额外计算了填充部分。

那么：

$$
\text{节省的 Launch 时间}
>
\text{额外 Padding 时间}
$$

是否成立？

这需要通过实验判断。

项目阶段三甚至发现，将 784 个视觉 token 填充到 896 个位置后，单图 ViT 反而变慢了。

这就是为什么不能把开启 CUDA Graph 直接等同于性能提升。

## 6.3 阶段四：显存预算如何分配？

假设现在你有额外的 1 GiB 显存。

你可以：

- 扩大 Encoder Cache，减少 ViT 重算。
- 扩大 KV Cache，提高前缀复用能力。

选择哪个？

前面算过，一张图片的完整视觉特征约为 15.31 MiB。

因此 1 GiB 可以额外缓存：

$$
\left\lfloor\frac{1024}{15.3125}\right\rfloor
=66
$$

张完整图片。

如果同一批图片被不断重复提问，扩大 Encoder Cache 可能非常有价值。

但如果几乎所有图片都只出现一次呢？

缓存再多视觉特征，也很难获得复用收益。

因此，缓存容量的选择必须结合真实负载中的复用距离、命中率和重算成本。

## 6.4 阶段五：CPU Offload 与异步传输

如果 GPU 显存放不下所有 KV Cache，能不能把暂时不用的 KV 放到 CPU 内存？

```text
GPU 显存
    │
    │ D2H：Device to Host
    ▼
CPU 内存
    │
    │ H2D：Host to Device
    ▼
GPU 显存
```

这就是 CPU Offload。

但它真的一定更快吗？

假设：

```text
重新计算这段 KV：5 ms
从 CPU 搬回这段 KV：8 ms
```

如果传输无法被其他计算隐藏，还不如重新计算。

因此，真正需要比较的是：

$$
T_{\mathrm{transfer, exposed}}
<
T_{\mathrm{recompute}}
$$

后面你还需要学习：

- PCIe 带宽与传输开销。
- Pinned Memory。
- CUDA Stream 和 Event。
- 异步传输与计算重叠。
- 令牌桶限流。
- 尾延迟定位。

作者在阶段五尝试了图像前缀 KV Offload，最终没有将其默认开启。原因之一就是减少了部分传输量，却没有稳定改善实际请求延迟。

对应：[阶段五实验报告](</C:/Users/FxorG/Desktop/ai infra guide/liteVLM/liteVLM/docs/阶段5.md>)。

---

# 最后：你现在应该学到什么程度？

我认为你现阶段最重要的是能够独立回答下面六个问题：

1. 896×896 的图片为什么会产生 784 个视觉 token？
2. 为什么 Qwen3-VL-4B 每行视觉缓存占用 20 KiB？
3. 为什么不同图片的 token ID 可以完全相同，却不能复用 KV Cache？
4. 为什么 KV 命中 768 个位置，仍然可能需要重新运行整张 ViT？
5. 为什么缓存最后 64 行视觉特征就能够解决这一类问题？
6. 为什么优化后 KV 命中率不变，TTFT 却能够显著降低？

**这六个问题能讲清楚，就可以正式进入 liteVLM 阶段零和阶段一。**

至于后面的 FP8 布局、CUDA Graph 调度、CPU Offload，做到对应阶段再深入。你已经具备相当一部分基础，不需要重新开启一轮漫长的前置课程。

本次按照你的要求，全程只读，没有修改你的任何文件。
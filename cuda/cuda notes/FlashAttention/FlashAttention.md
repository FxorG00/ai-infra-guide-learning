
# 6.1 FlashAttention V1 系统详解（补全版）

## 零、补课：片外 DRAM，片上 SRAM

一句话直接和你学过的 CUDA 概念对上号：

- **HBM / GDDR6（片外 DRAM）** = **Global Memory（显存）**：做在 GPU 芯片**外面**，容量大（8 GB / 80 GB）但远、慢。你 4060 用的是 GDDR6，A100/H100 用的是 HBM，底层都属于 DRAM。
- **片上 SRAM（On-chip SRAM）** = 直接焊在 GPU 计算芯片**内部**的超高速小内存。
  - **物理上**：SM 里的 **Register（寄存器）**、**Shared Memory**、**L1 Cache** 和 **L2 Cache** 底层全都是 SRAM（用晶体管电路存数据，不用像 DRAM 那样刷新电容，所以延迟极低、带宽极高，但贵且容量很小，每个 SM 只有 ~100 KB 级别）。
  - **写 CUDA 代码时**：FlashAttention 论文里说“把 $Q_i, K_j, V_j$ 从 HBM 加载到**片上 SRAM**”，翻译成你最熟的 CUDA 语言，**指的就是搬进 `__shared__`（Shared Memory）里**（以及算完留在 **Register** 里的累加器）！

> **为什么论文爱说“HBM / SRAM”而不直接说“Global Memory / Shared Memory”？**
> 因为这是更底层的硬件通用术语（不止 NVIDIA GPU，TPU / NPU 也是这套“片外大显存 + 片上小 SRAM”的双层结构），FlashAttention 的核心思想在所有 AI 芯片上都通用。

## 一、标准 Attention 的性能瓶颈（对应网站 1.1 ～ 1.3）

### 1.1 先定清楚所有符号
先看单个 Attention Head（多头 `Batch × Heads` 只是完全独立的并行维度，放大同样的倍数）：
- **$N$**：序列长度（seq_len，例如 `4096` 或 `16384`）
- **$d$**：每个头的特征维度（head_dim，大模型里通常很小，固定 **`64`** 或 **`128`**，远远小于 $N$）
- **$b$**：单个元素占的字节数（**FP32 为 `4` 字节**，**FP16 / BF16 为 `2` 字节**）
- **输入**：$Q, K, V \in \mathbb{R}^{N \times d}$；**输出**：$O \in \mathbb{R}^{N \times d}$

### 1.2 逐步骤拆解：每一步的 Shape、计算量（FLOPs）与 HBM 读写量（Bytes）

标准 Attention 分 3 步（如果再算上训练里的 Causal Mask、Dropout，读写还会更多）：

| 步骤       | 数学公式                             | 输入 → 输出 Shape                                          | 计算量 (FLOPs)                             | HBM 访存操作                                                 | HBM 访存量 (Bytes)         |
| ---------- | ------------------------------------ | ---------------------------------------------------------- | ------------------------------------------ | ------------------------------------------------------------ | -------------------------- |
| **Step 1** | $S = \frac{Q K^T}{\sqrt{d}}$         | $(N \times d) \times (d \times N) \to \mathbf{N \times N}$ | $2 N^2 d + N^2 \approx \mathbf{2 N^2 d}$   | 读 $Q (Nd)$、读 $K (Nd)$、**写 $S (N^2)$**                   | $(2Nd + N^2) \cdot b$      |
| **Step 2** | $P = \text{Softmax}_{\text{row}}(S)$ | $(N \times N) \to \mathbf{N \times N}$                     | 每元素约 5 次运算 $\approx \mathbf{5 N^2}$ | **读 $S (N^2)$**、**写 $P (N^2)$**（注：未融合 3-pass 时甚至读 $3N^2$） | 至少 $2 N^2 \cdot b$       |
| **Step 3** | $O = P V$                            | $(N \times N) \times (N \times d) \to \mathbf{N \times d}$ | $\mathbf{2 N^2 d}$                         | **读 $P (N^2)$**、读 $V (Nd)$、写 $O (Nd)$                   | $(N^2 + 2Nd) \cdot b$      |
| **合计**   | 整个标准 Attention                   | 输入输出仅 $N \times d$，中间膨胀到 $N \times N$           | **$\approx 4 N^2 d$**                      | $Q,K,V,O$ 共 $4Nd$；**中间 $S,P$ 至少 $4N^2$**               | **$(4Nd + 4N^2) \cdot b$** |

> ⚠️ 真实工程里如果 Step 2 再拆出 `Scale`、`Causal Mask`、`Dropout` 几个独立 Kernel，每次落地都要多读写一遍 $N \times N$ 矩阵，中间访存会飙到 **$8 N^2 \cdot b \sim 10 N^2 \cdot b$**！

---

### 1.3 算术强度（Arithmetic Intensity）定量证明：为什么标准 Attention 是 Memory-Bound？

先复习算术强度和 Roofline 判据：
$$\text{算术强度 (AI)} = \frac{\text{总计算量 (FLOPs)}}{\text{总 HBM 访存量 (Bytes)}}, \qquad \text{硬件拐点 (Ridge Point)} = \frac{\text{峰值算力}}{\text{峰值显存带宽}}$$
- **AI < 硬件拐点** → AI 小，分母大，也就是总 HBM 访存量大；也就是我需要搬的数据很多，瓶颈都在搬数据上了。搬数据太慢，计算单元在干等 → **Memory-Bound**
- **AI > 硬件拐点** → AI 大，分子大，说明我需要做特别多的计算。搬数据够快，计算单元跑满 → **Compute-Bound**

先算出两张典型 GPU 的**硬件拐点**：
- **你的 RTX 4060 Laptop（FP32）**：$\frac{11{,}610\text{ GFLOPS}}{256\text{ GB/s}} \approx \mathbf{45.4\text{ FLOP/Byte}}$
- **数据中心 A100（FP16 Tensor Core）**：$\frac{312{,}000\text{ GFLOPS}}{2039\text{ GB/s}} \approx \mathbf{153\text{ FLOP/Byte}}$

现在把上面 1.2 算出来的总 FLOPs 和总 Bytes 代进去（长序列下 $N \gg d$，所以 $4N^2$ 远大于 $4Nd$）：

$$\text{AI}_{\text{标准 Attention}} = \frac{4 N^2 d}{(4 N^2 + 4 Nd) \cdot b} \approx \frac{4 N^2 d}{4 N^2 \cdot b} = \mathbf{\frac{d}{b}}$$

代入典型头维度 $d = 64$，结果一目了然：
1. **在你的 4060 FP32（$b = 4$）下**：
   $$\text{AI}_{\text{标准}} \approx \frac{64}{4} = \mathbf{16\text{ FLOP/Byte}} \ll 45.4\text{（硬件拐点）}$$
   哪怕不算 Mask/Dropout、哪怕把 Softmax 当成完美 1 读 1 写，**整体算术强度也只有硬件拐点的 1/3**！
2. **在 A100 FP16 Tensor Core（$b = 2$）下更惨**：
   $$\text{AI}_{\text{标准}} \approx \frac{64}{2} = \mathbf{32\text{ FLOP/Byte}} \ll 153\text{（硬件拐点）}$$
   算力利用率理论上限被死死卡在 $32/153 \approx 21\%$！
3. **拆开看更痛心**：Step 1 和 Step 3 的矩阵乘其实本身挺快的，真正拖垮全局的是 **Step 2（Softmax / Mask / Dropout）**——它单独看算术强度只有 $\frac{5N^2}{2N^2 \cdot b} \approx \mathbf{0.6 \sim 1.25\text{ FLOP/Byte}}$，几乎 100% 在空等显存！

#### 反过来看看“如果把中间矩阵 $S, P$ 消灭掉、绝不落回 HBM”会怎样？
如果只从 HBM 读 $Q, K, V$ + 写 $O$，访存量降为 $4Nd \cdot b$，理想算术强度变成：
$$\text{AI}_{\text{理想}} = \frac{4 N^2 d}{4 Nd \cdot b} = \mathbf{\frac{N}{b}}$$
当 $N = 4096, b = 4$ 时，$\text{AI}_{\text{理想}} = \mathbf{1024\text{ FLOP/Byte}} \gg 45.4$！**序列越长，算术强度越高，直接从 Memory-Bound 彻底翻身成 Compute-Bound！**

---

## 二、Tiling 分块计算策略：用严格的分块矩阵看懂每一步的 Shape

### 2.1 分块策略：切哪一维？不切哪一维？为什么？

所有矩阵 $Q, K, V, O$ 的形状都是 $N \times d$。FlashAttention 的切分规则非常明确：
- **只切序列长度维 $N$**（因为 $N$ 很大，几千到几万）；
- **绝不切特征维 $d$**（因为 $d$ 很小，只有 64 或 128；保留完整的 $d$，才能在片上一次性算出完整点积 $Q_i K_j^T$，不需要像大 GEMM 那样沿内维 $K$ 分块再累加！）。

引入两个分块超参数：
- **$B_r$（Row Block Size）**：把 $Q$ 和 $O$ 沿行方向切块，每块高 $B_r$，共切成 $T_r = \lceil N / B_r \rceil$ 块；
- **$B_c$（Column Block Size）**：把 $K$ 和 $V$ 沿行方向切块，每块高 $B_c$，共切成 $T_c = \lceil N / B_c \rceil$ 块。

切完之后，4 个大矩阵变成下面这 4 列“横条块”：

```text
Q (N × d)          K (N × d)          V (N × d)          O (N × d)
┌──────────┐       ┌──────────┐       ┌──────────┐       ┌──────────┐
│ Q_1 (Br×d)│      │ K_1 (Bc×d)│      │ V_1 (Bc×d)│      │ O_1 (Br×d)│
├──────────┤       ├──────────┤       ├──────────┤       ├──────────┤
│ Q_2 (Br×d)│      │ K_2 (Bc×d)│      │ V_2 (Bc×d)│      │ O_2 (Br×d)│
├──────────┤       ├──────────┤       ├──────────┤       ├──────────┤
│    ...   │       │    ...   │       │    ...   │       │    ...   │
├──────────┤       ├──────────┤       ├──────────┤       ├──────────┤
│Q_Tr (Br×d)│      │K_Tc (Bc×d)│      │V_Tc (Bc×d)│      │O_Tr (Br×d)│
└──────────┘       └──────────┘       └──────────┘       └──────────┘
```
同时，每行对应的 Softmax 统计量向量 $m \in \mathbb{R}^{N \times 1}$ 和 $l \in \mathbb{R}^{N \times 1}$，也跟着 $Q$ 按 $B_r$ 切成 $T_r$ 段：每段 $m_i \in \mathbb{R}^{B_r \times 1}$、$l_i \in \mathbb{R}^{B_r \times 1}$。

---

### 2.2 用分块矩阵乘法展开整个 Attention（每一步的精确 Shape！）

把上面切好的块直接代进矩阵乘法，整个计算过程瞬间变成一张清晰的分块网格：

#### 第 1 步：$S = \frac{Q K^T}{\sqrt{d}}$ 的分块展开

注意 $K$ 切成 $T_c$ 个横条后，它的转置 $K^T$（形状 $d \times N$）就变成了 $T_c$ 个**竖条** $\big[ K_1^T,\; K_2^T,\; \cdots,\; K_{T_c}^T \big]$，每个竖条 $K_j^T$ 的形状是 **$d \times B_c$**！

$$S = \frac{1}{\sqrt{d}} \begin{bmatrix} Q_1 \\ Q_2 \\ \vdots \\ Q_{T_r} \end{bmatrix} \begin{bmatrix} K_1^T & K_2^T & \cdots & K_{T_c}^T \end{bmatrix} = \begin{bmatrix} S_{1,1} & S_{1,2} & \cdots & S_{1,T_c} \\ S_{2,1} & S_{2,2} & \cdots & S_{2,T_c} \\ \vdots & \vdots & \ddots & \vdots \\ S_{T_r,1} & S_{T_r,2} & \cdots & S_{T_r,T_c} \end{bmatrix}$$

- 网格里任意一小块 $S_{i,j} = \frac{Q_i K_j^T}{\sqrt{d}}$ 的形状是：
  $$(B_r \times d) \times (d \times B_c) = \mathbf{B_r \times B_c}$$
- 整张网格拼起来正好是 $(T_r \cdot B_r) \times (T_c \cdot B_c) = \mathbf{N \times N}$。

#### 第 2 步：$P = \text{Softmax}_{\text{row}}(S)$ 的分块视图
因为 Softmax 是**按行独立**做的，我们盯住 $S$ 的**第 $i$ 个大横条**（包含 $B_r$ 行、长度 $N$）：
$$\text{第 } i \text{ 个大横条} = \Big[\; \underbrace{S_{i,1}}_{B_r \times B_c},\;\; \underbrace{S_{i,2}}_{B_r \times B_c},\;\; \cdots,\;\; \underbrace{S_{i,T_c}}_{B_r \times B_c} \;\Big] \quad (\text{总形状 } B_r \times N)$$
- 大横条 $i$ 算出的归一化权重同样切成 $T_c$ 块 $\big[ P_{i,1},\; P_{i,2},\; \cdots,\; P_{i,T_c} \big]$，每块 $P_{i,j}$ 的形状依然是 **$B_r \times B_c$**。
- **关键点**：第 $i$ 块大横条只依赖它自己这 $T_c$ 个小块，**和其他大横条 $i'$ 毫无关系**！

#### 第 3 步：$O = P V$ 的分块展开（最核心的一步！）
把分块后的 $P$ 和 $V$ 相乘：
$$O = \begin{bmatrix} P_{1,1} & P_{1,2} & \cdots & P_{1,T_c} \\ \vdots & \vdots & \ddots & \vdots \\ P_{T_r,1} & P_{T_r,2} & \cdots & P_{T_r,T_c} \end{bmatrix} \begin{bmatrix} V_1 \\ V_2 \\ \vdots \\ V_{T_c} \end{bmatrix} = \begin{bmatrix} O_1 \\ \vdots \\ O_{T_r} \end{bmatrix}$$

把其中**第 $i$ 块输出 $O_i$** 单独抽出来写：
$$\underbrace{O_i}_{B_r \times d} = \sum_{j=1}^{T_c} \underbrace{P_{i,j}}_{B_r \times B_c} \underbrace{V_j}_{B_c \times d}$$

**盯住这个式子！这就是分块矩阵告诉我们的本质**：
1. 每一小块乘积 $P_{i,j} V_j$ 的形状都是 $(B_r \times B_c) \times (B_c \times d) = \mathbf{B_r \times d}$，正好和最终输出块 $O_i$ 的形状完全一致；
2. 整块输出 $O_i$ 就是**沿着 $j = 1, 2, \dots, T_c$ 把这 $T_c$ 个 $(B_r \times d)$ 的小结果累加起来**！
3. 唯一的问题是：$P_{i,j} = \frac{\exp(S_{i,j} - m_i)}{l_i}$ 里的全局最大值 $m_i$ 和全局分母 $l_i$，要扫完所有 $j = 1 \dots T_c$ 才知道——所以必须结合 **Online Softmax**，每来一个第 $j$ 块，就边累加、边修正前面已经累加进去的旧结果！

---

### 2.3 片上单步计算里，每一个中间张量的 Shape 与公式对照

现在看内层循环里处理 $(i, j)$ 这一对小块时，片上 SRAM 里每一步到底在算什么、Shape 是什么：

| 步骤               | 公式                                                         | 精确 Shape                                        | 说明                                                         |
| ------------------ | ------------------------------------------------------------ | ------------------------------------------------- | ------------------------------------------------------------ |
| 加载               | 从 HBM 读 $Q_i, K_j, V_j$                                    | $Q_i: (B_r, d),\; K_j: (B_c, d),\; V_j: (B_c, d)$ | 全部装进片上 SRAM                                            |
| ① 算局部得分       | $S_{i,j} = Q_i K_j^T / \sqrt{d}$                             | **$(B_r, B_c)$**                                  | 留在片上，绝不写 HBM                                         |
| ② 局部行最大值     | $m_{i,j} = \text{rowmax}(S_{i,j})$                           | **$(B_r, 1)$**                                    | $B_r$ 行各取自己这一行在 $B_c$ 列里的最大值                  |
| ③ 局部未归一化权重 | $\tilde{P}_{i,j} = \exp(S_{i,j} - m_{i,j})$                  | **$(B_r, B_c)$**                                  | 每行减去自己对应的标量 $m_{i,j}$                             |
| ④ 局部行指数和     | $l_{i,j} = \text{rowsum}(\tilde{P}_{i,j})$                   | **$(B_r, 1)$**                                    | $B_r$ 行各沿 $B_c$ 列求和                                    |
| ⑤ 合并新基准线     | $m_i^{\text{new}} = \max(m_i, m_{i,j})$                      | **$(B_r, 1)$**                                    | 逐行取最大                                                   |
| ⑥ 合并新分母       | $l_i^{\text{new}} = e^{m_i - m_i^{\text{new}}} l_i + e^{m_{i,j} - m_i^{\text{new}}} l_{i,j}$ | **$(B_r, 1)$**                                    | Online Softmax 换基准线公式                                  |
| ⑦ 更新输出块       | $O_i \leftarrow \frac{e^{m_i - m_i^{\text{new}}} l_i \cdot O_i + e^{m_{i,j} - m_i^{\text{new}}} \cdot (\tilde{P}_{i,j} V_j)}{l_i^{\text{new}}}$ | **$(B_r, d)$**                                    | $\tilde{P}_{i,j} V_j$ 是 $(B_r, B_c)\times(B_c, d) = (B_r, d)$；每行乘/除各自对应的 $(B_r, 1)$ 缩放系数 |

> **论文里为什么会出现 $\text{diag}(l_i^{\text{new}})^{-1}$ 这种吓人的符号？**
> 别被唬住！它只是把“**第 $r$ 行（长度 $d$ 的向量）全部除以该行的标量 $l_i^{\text{new}}[r]$**”写成线性代数矩阵乘法的形式罢了——一个 $(B_r \times B_r)$ 的对角矩阵左乘 $(B_r \times d)$ 的矩阵，效果就是把每一行分别乘上对角线上的那个数！写代码时就是普普通通的逐行标量乘法。

---

### 2.4 $B_r, B_c$ 怎么确定？（由 SRAM 容量决定）

片上 SRAM 容量记为 $M$（单位：元素个数）。同一时刻 SRAM 要装得下 $Q_i (B_r \times d)$、$K_j (B_c \times d)$、$V_j (B_c \times d)$、$O_i (B_r \times d)$，共 $(2 B_r + 2 B_c) \cdot d$ 个元素，所以论文按 4 等分取：

$$B_c = \left\lceil \frac{M}{4d} \right\rceil, \qquad B_r = \min\left(\left\lceil \frac{M}{4d} \right\rceil,\; d\right)$$
（限制 $B_r \le d$ 是为了顺便保证 $S_{i,j}$ 的大小 $B_r \times B_c \le d \cdot B_c$，同样能塞进 SRAM 不爆掉！）

---

## 三、FlashAttention V1 的完整循环顺序 & IO 复杂度精确推导

### 3.1 V1 的两层循环（外层 $K,V$，内层 $Q,O$）
```text
初始化 HBM 中：O = 0 (N×d), l = 0 (N×1), m = -∞ (N×1)

外层循环 j = 1 .. Tc (= N / Bc):
    从 HBM 加载 K_j (Bc×d), V_j (Bc×d) 到 SRAM          ← 本轮只读 1 次 K_j, V_j！

    内层循环 i = 1 .. Tr (= N / Br):
        从 HBM 加载 Q_i (Br×d), O_i (Br×d), m_i, l_i 到 SRAM
        在 SRAM 中执行上面 ①～⑦ 步（算 S_ij, 更新 m_i, l_i, O_i）
        把更新后的 O_i (Br×d), m_i, l_i 写回 HBM
```

### 3.2 精确算一遍 V1 的 HBM 访存量（为什么是 $\Theta(N^2 d^2 / M)$？）

跟着上面的两层循环一行一行数（只数大块矩阵 $Q, K, V, O$，忽略极小的 $O(N)$ 向量 $m, l$）：
1. **外层加载 $K_j, V_j$**：每个 $K_j, V_j$ 全程只读 1 遍 → 共 **$2 N d$** 个元素；
2. **内层加载 $Q_i$ + 读 $O_i$ + 写 $O_i$**：
   - 内层完整扫完 $i = 1 \dots T_r$ 一遍，会读完整个 $Q$（$Nd$）、读完整个 $O$（$Nd$）、写回整个 $O$（$Nd$），合计 $3Nd$；
   - 外层循环一共执行 $T_c = \frac{N}{B_c}$ 轮 → 共 $T_c \times 3Nd = \mathbf{\frac{3 N^2 d}{B_c}}$ 个元素！

合起来，再把 $B_c = \Theta\left(\frac{M}{d}\right)$ 代入：
$$\text{HBM IO}_{\text{V1}} = 2Nd + \frac{3 N^2 d}{B_c} = \Theta\left(Nd + \frac{N^2 d}{M/d}\right) = \mathbf{\Theta\left(\frac{N^2 d^2}{M}\right)}$$

#### 代入真实硬件数字验证一下（A100, FP16, $M_{\text{SRAM}} = 100\text{ KB} = 51{,}200$ 个 half，$d = 64$）：
- $B_c = \left\lfloor \frac{51200}{4 \times 64} \right\rfloor = \mathbf{200}$；
- **FlashAttention V1 的 HBM 访存** $\approx \frac{3 \times 64}{200} N^2 = \mathbf{0.96\, N^2}$ 个元素；
- **标准 Attention 的 HBM 访存** $\approx \mathbf{4\, N^2 \sim 10\, N^2}$ 个元素（含 Softmax 3-pass / Mask / Dropout）！
- **结论**：HBM 访存直接砍掉 **4 倍～10 倍**，而且**额外显存空间从 $O(N^2)$ 暴降到 $O(N)$**（只存 $m, l$）！

> 💡 **顺手发现一个 V1 的架构硬伤（自然引出 6.2 FlashAttention V2）**：
> 看上面第 2 项 $\frac{3 N^2 d}{B_c}$ —— 当我们用 FP32 或者 $B_c$ 比较小（比如 32）时，V1 在内层反复读 $Q_i$、读 $O_i$、写 $O_i$ 其实很亏！
> 如果把循环反过来——**外层固定 $Q_i$（1 个 Block 专心算一块 $O_i$），内层扫所有 $K_j, V_j$**：
> - $Q_i$ 只读 1 遍、$O_i$ 全程留在寄存器/SRAM 里最后只写 1 遍 → 仅 $2Nd$；
> - 内层只读 $K_j, V_j$，共 $\frac{2 N^2 d}{B_r}$（系数从 3 降到 2，彻底消灭对 $O_i$ 的反复读写！）。
> 这就是 **FlashAttention V2** 的第一大改进！

---

## 四、反向传播与重计算（一句话回扣）
前向既然没保存 $N \times N$ 的 $P$ 矩阵，训练反向传播需要 $P$ 算梯度时，只需保存前向极小的 $O(N)$ 统计量 $(m, l)$，反向再按同样分块读回 $Q_i, K_j, V_j$ 在 SRAM 里瞬间重算小块 $P_{ij}$——虽然多算了一遍矩阵乘，但省掉 $O(N^2)$ HBM 读写后，**总时间反而比标准 Attention 快好几倍**。

---

这次把 **1.2 逐步骤 Shape/FLOPs/Bytes**、**1.3 算术强度与 Roofline 拐点定量证明**、**分块矩阵乘法展开与每一步张量 Shape**、**$B_r/B_c$ 和 IO 复杂度的具体推导** 全部补齐了（也已经同步更新进 [ai_infra_notes.md](file:///c:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md) 的 4.23 节）。

你先顺着过一遍，看看上面这四大块里还有没有哪一步（比如算术强度近似、分块矩阵乘法里的转置维度、或者 `diag` 缩放更新 $O_i$）觉得模糊的地方？如果全通了，我们就开始规划 **CUDA FlashAttention V1 代码实战**！

# Online Softmax 咋做的

Ran list FlashAttention notes directory
Analyzed FlashAttention.md:L1-218

看到了你的 [FlashAttention.md](file:///C:/Users/FxorG/Desktop/ai%20infra%20guide/cuda/cuda%20notes/FlashAttention/FlashAttention.md)！前面 0～2.2 节你都已经记清了，现在我就**直接接在你笔记第 129 行的 $O_i = \sum_{j=1}^{T_c} P_{i,j} V_j$ 后面**，不绕弯子、不用具体数字，直接按元素下标 $(r, c)$ 从头推完，把“**Online Softmax 怎么算、以及整个矩阵 $O_i$ 为什么能直接修正**”彻底讲穿。

---

## 直接从你笔记里的式子出发：把 $O_i$ 展开到元素 $(r, c)$

先固定第 $i$ 块，写出矩阵 $O_i \in \mathbb{R}^{B_r \times d}$ 里任意一个元素 **$O_i[r, c]$**（第 $r$ 行、第 $c$ 列，$0 \le r < B_r,\; 0 \le c < d$）：

由分块矩阵乘法 $O_i = \sum_{j=1}^{T_c} P_{i,j} V_j$，把每个小块矩阵乘 $(P_{i,j} V_j)[r, c] = \sum_{k=0}^{B_c - 1} P_{i,j}[r, k]\, V_j[k, c]$ 展开：

$$O_i[r, c] = \sum_{j=1}^{T_c} \sum_{k=0}^{B_c - 1} P_{i,j}[r, k]\, V_j[k, c]$$

再把 Softmax 的定义 $P_{i,j}[r, k] = \frac{e^{S_{i,j}[r, k] - m_i[r]}}{l_i[r]}$ 代进去（其中 $m_i[r]$ 是第 $r$ 行跨过全部 $T_c$ 块的全局最大值，$l_i[r] = \sum_{j=1}^{T_c}\sum_{k=0}^{B_c-1} e^{S_{i,j}[r, k] - m_i[r]}$ 是第 $r$ 行的全局分母）：

$$O_i[r, c] = \frac{\displaystyle \sum_{j=1}^{T_c} \sum_{k=0}^{B_c - 1} e^{S_{i,j}[r, k] - m_i[r]} \, V_j[k, c]}{\displaystyle l_i[r]} \qquad (\star)$$

**先盯住 $(\star)$ 看懂两个核心事实：**
1. **为什么大横条里 $B_r$ 行互不干扰？**
   看右边的下标：算 $O_i[r, c]$ 只用到了 $S_{i,j}$ 的第 $r$ 行、$m_i[r]$、$l_i[r]$，压根没碰到任何其他行 $r' \ne r$。
2. **为什么后面可以修正整行（乃至整个矩阵 $O_i$）？**
   看分子和分母里的 $e^{S_{i,j}[r,k] - m_i[r]}$ 和 $l_i[r]$——**它们全都只和行号 $r$ 有关，和列号 $c$ 完全无关！** 同一行的 $d$ 列（$c = 0, 1, \dots, d-1$）共享同一套行最大值 $m_i[r]$ 和行分母 $l_i[r]$。

---

## 核心推导：只扫前 $j$ 块时，怎么从第 $j-1$ 步修正出第 $j$ 步？

定义“**只处理完前 $j$ 个块**”时的前缀状态（即把 $(\star)$ 中的上界 $T_c$ 换成 $j$）：
- 前缀行最大值：$m_i^{(j)}[r] = \max_{1 \le t \le j,\, 0 \le k < B_c} S_{i,t}[r, k]$
- 前缀行分母：$l_i^{(j)}[r] = \displaystyle \sum_{t=1}^{j} \sum_{k=0}^{B_c - 1} e^{S_{i,t}[r, k] - m_i^{(j)}[r]}$
- 前缀输出矩阵元素：
  $$O_i^{(j)}[r, c] = \frac{\displaystyle \sum_{t=1}^{j} \sum_{k=0}^{B_c - 1} e^{S_{i,t}[r, k] - m_i^{(j)}[r]} \, V_t[k, c]}{\displaystyle l_i^{(j)}[r]} \qquad (\dagger)$$

### 已知（第 $j-1$ 步结束后手里存着的东西）：
- 两个长度为 $B_r$ 的向量：$m_i^{(j-1)}[r]$、$l_i^{(j-1)}[r]$；
- 一个 $B_r \times d$ 的旧输出矩阵：$O_i^{(j-1)}[r, c]$。

由 $(\dagger)$（取 $j-1$）把分母乘到左边，立刻得到**旧分子的精确表达**：
$$\sum_{t=1}^{j-1} \sum_{k=0}^{B_c - 1} e^{S_{i,t}[r, k] - m_i^{(j-1)}[r]} \, V_t[k, c] = l_i^{(j-1)}[r] \cdot O_i^{(j-1)}[r, c] \qquad (1)$$

### 现在读入第 $j$ 块 $(K_j, V_j)$，在片上先算本块的 4 个局部量：
1. 局部得分矩阵：$S_{i,j} = Q_i K_j^T / \sqrt{d} \in \mathbb{R}^{B_r \times B_c}$
2. 本块每行最大值：$\tilde{m}_{i,j}[r] = \max_{0 \le k < B_c} S_{i,j}[r, k]$
3. 本块局部未归一化权重矩阵：$\tilde{P}_{i,j}[r, k] = e^{S_{i,j}[r, k] - \tilde{m}_{i,j}[r]} \in \mathbb{R}^{B_r \times B_c}$
4. 本块每行局部指数和：$\tilde{l}_{i,j}[r] = \sum_{k=0}^{B_c - 1} \tilde{P}_{i,j}[r, k]$

---

### 现在按顺序推 3 个更新公式（每一步都是纯代数拆项）：

#### 1. 更新最大值 $m_i^{(j)}[r]$
$$m_i^{(j)}[r] = \max\big(m_i^{(j-1)}[r],\; \tilde{m}_{i,j}[r]\big)$$

#### 2. 更新分母 $l_i^{(j)}[r]$（Online Softmax 块合并）
把求和拆成“前 $j-1$ 块”和“第 $j$ 块”，各自通过凑指数把基准线从 $m_i^{(j)}[r]$ 换回各自的旧基准线，再把不依赖 $t, k$ 的指数因子提到求和号外面：
$$\begin{aligned}
l_i^{(j)}[r] &= \sum_{t=1}^{j-1} \sum_{k=0}^{B_c - 1} e^{S_{i,t}[r, k] - m_i^{(j)}[r]} \;+\; \sum_{k=0}^{B_c - 1} e^{S_{i,j}[r, k] - m_i^{(j)}[r]} \\
&= e^{m_i^{(j-1)}[r] - m_i^{(j)}[r]} \underbrace{\sum_{t=1}^{j-1} \sum_{k=0}^{B_c - 1} e^{S_{i,t}[r, k] - m_i^{(j-1)}[r]}}_{=\; l_i^{(j-1)}[r]} \;+\; e^{\tilde{m}_{i,j}[r] - m_i^{(j)}[r]} \underbrace{\sum_{k=0}^{B_c - 1} e^{S_{i,j}[r, k] - \tilde{m}_{i,j}[r]}}_{=\; \tilde{l}_{i,j}[r]} \\
&= e^{m_i^{(j-1)}[r] - m_i^{(j)}[r]} \cdot l_i^{(j-1)}[r] \;+\; e^{\tilde{m}_{i,j}[r] - m_i^{(j)}[r]} \cdot \tilde{l}_{i,j}[r]
\end{aligned}$$

#### 3. 更新输出矩阵 $O_i^{(j)}[r, c]$（重点看旧矩阵 $O_i^{(j-1)}$ 是怎么被修正的！）
把 $(\dagger)$ 的分子同样拆成“前 $j-1$ 块”和“第 $j$ 块”，套用**完全一样的凑指数 + 提公因子**：

$$\begin{aligned}
\text{新分子}[r, c] &= \sum_{t=1}^{j-1} \sum_{k=0}^{B_c - 1} e^{S_{i,t}[r, k] - m_i^{(j)}[r]} V_t[k, c] \;+\; \sum_{k=0}^{B_c - 1} e^{S_{i,j}[r, k] - m_i^{(j)}[r]} V_j[k, c] \\
&= e^{m_i^{(j-1)}[r] - m_i^{(j)}[r]} \underbrace{\sum_{t=1}^{j-1} \sum_{k=0}^{B_c - 1} e^{S_{i,t}[r, k] - m_i^{(j-1)}[r]} V_t[k, c]}_{\text{代入 }(1)\text{，正好等于 } l_i^{(j-1)}[r] \cdot O_i^{(j-1)}[r, c]} \;+\; e^{\tilde{m}_{i,j}[r] - m_i^{(j)}[r]} \underbrace{\sum_{k=0}^{B_c - 1} \overbrace{e^{S_{i,j}[r, k] - \tilde{m}_{i,j}[r]}}^{\tilde{P}_{i,j}[r, k]} V_j[k, c]}_{\text{矩阵乘 } (\tilde{P}_{i,j} V_j)[r, c]} \\
&= \Big(l_i^{(j-1)}[r] \cdot e^{m_i^{(j-1)}[r] - m_i^{(j)}[r]}\Big) \cdot O_i^{(j-1)}[r, c] \;+\; e^{\tilde{m}_{i,j}[r] - m_i^{(j)}[r]} \cdot (\tilde{P}_{i,j} V_j)[r, c]
\end{aligned}$$

最后除以新分母 $l_i^{(j)}[r]$，得到任意元素 $(r, c)$ 的最终更新式：

$$O_i^{(j)}[r, c] = \underbrace{\frac{l_i^{(j-1)}[r] \cdot e^{m_i^{(j-1)}[r] - m_i^{(j)}[r]}}{l_i^{(j)}[r]}}_{\alpha[r]\text{（仅依赖行号 } r\text{）}} \cdot O_i^{(j-1)}[r, c] \;+\; \underbrace{\frac{e^{\tilde{m}_{i,j}[r] - m_i^{(j)}[r]}}{l_i^{(j)}[r]}}_{\beta[r]\text{（仅依赖行号 } r\text{）}} \cdot (\tilde{P}_{i,j} V_j)[r, c]$$

---

## 直击你的核心疑问：为什么整个矩阵 $O_i$ 也能被这样修正？

盯着最后这行式子里的两个系数 $\alpha[r]$ 和 $\beta[r]$：
1. **虽然 $O_i^{(j-1)}$ 是一个 $B_r \times d$ 的大矩阵，但公因子 $e^{m_i^{(j-1)}[r] - m_i^{(j)}[r]}$ 只取决于行号 $r$、与求和变量 $t, k$ 和列号 $c$ 全都无关**，所以它能直接从双重求和号外面提出来，把历史所有 $V_1, \dots, V_{j-1}$ 打包还原回你上一轮存好的 $l_i^{(j-1)}[r] \cdot O_i^{(j-1)}[r, c]$！
2. 因此修正整个矩阵 $O_i^{(j-1)}$ 不需要知道历史 $V_1, \dots, V_{j-1}$ 是什么，只需要做一次极简单的**逐行标量缩放叠加**：
   - 对第 $r$ 行（整条长度 $d$ 的行向量）：**旧行整体乘标量 $\alpha[r]$ + 新矩阵乘出来的行 $(\tilde{P}_{i,j} V_j)[r, :]$ 整体乘标量 $\beta[r]$**！
3. 把“给第 $r$ 行整体乘标量 $\alpha[r]$”写成线性代数紧凑形式，就是你论文里看到的左乘对角阵：
   $$O_i^{(j)} = \text{diag}(\alpha)\, O_i^{(j-1)} + \text{diag}(\beta)\, (\tilde{P}_{i,j} V_j)$$

这一步把双重求和 $\sum_t \sum_k$ 全部展开成元素 $(r, c)$ 后，是不是一下就把“为什么旧矩阵 $O_i$ 能被标量直接修正、以及 $P_{i,j} V_j$ 是怎么接进去的”彻底看透了？

Searched caomaolufei.github.io for "6.1 FlashAttention V1" "Br" "Bc" "grid" "block" "__shared__" 代码
Edited ai_infra_notes.md
Edited ai_infra_notes.md

好！咱们正式动手写人生第一个 **CUDA FlashAttention Forward Kernel**！

和之前写 GEMM、Softmax 一样，我们分版本迭代：**V0 先追求结构清晰、和数学公式 1-对-1 严丝合缝、跑通 CPU 验证立下 Baseline**，再从 V1 开始把你前面练满级的 Bank Conflict、合并写回、`float4`、2D Thread Tiling 一层层往里加！

---

# FlashAttention V0：先跑通的清晰 Baseline

## 一、测试规模与目标指标

- **矩阵规模（标准多头布局 `[B, H, N, d]`，Row-major 展平）**：
  - `B = 4`（Batch），`H = 8`（Heads，共 `32` 个独立头）
  - `N = 2048`（序列长度），`d = 64`（head_dim）
  - 感受一下显存优势：标准 Attention 光是存中间矩阵 $S, P$ 就要 **`32 × 2048 × 2048 × 4B × 2 = 1 GB`** 显存；而你的 FlashAttention **额外显存 = 0 MB**！
- **性能指标**：因为 FlashAttention 把算子从 Memory-Bound 掰回了 Compute-Bound，核心指标看 **耗时 (ms)** 和 **有效算力 (TFLOPS)**：
  $$\text{总有效 FLOPs} = 4 \times B \times H \times N^2 \times d$$
  （$B=4, H=8, N=2048, d=64$ 下约 `34.36 GFLOPs`，对照你 4060 的 FP32 峰值 `11.61 TFLOPS`。）

---

## 二、线程映射与内存分工（最核心的设计）

我们先选一个**心智负担最低、和你刚才推出来的公式 100% 一一对应**的分块配置：
- **分块参数（编译期常量）**：`Br = 32`，`Bc = 32`，`D = 64`
- **Grid 配置**：`dim3 grid(N / Br, B * H)`
  - `blockIdx.y`：负责第几个头（`0 .. B*H-1`），每个头的起始指针偏移量就是 `(size_t)blockIdx.y * N * D`；
  - `blockIdx.x`：负责当前头里的第几块 $Q_i$（`0 .. N/Br-1`），行起点是 `blockIdx.x * Br`。
  - 总计 `64 × 32 = 2048` 个 Block，轻松铺满 24 个 SM。
- **Block 配置**：`blockDim.x = Br = 32`（正好 1 个 Warp）
  - **计算阶段的分工**：第 `tx` 个线程（`0..31`）专心负责当前 $Q_i$ 块里的 **第 `tx` 行**！
  - 也就是前面推导里下标 $(r, c)$ 中的 **`r = tx`**！因为整行的 `Bc = 32` 个分数全在线程 `tx` 自己手里，**完全不需要跨线程做 Softmax Reduce**！

```text
一个 Block 独占一块 Q_i (32×64) 和对应的 O_i (32×64)：

片上 Shared Memory（共 24 KB）：
  s_Q[Br][D]  = 32 × 64 (8 KB)   ← 循环外只从 HBM 读 1 遍！
  s_K[Bc][D]  = 32 × 64 (8 KB)   ← 每轮 j 从 HBM 读进来
  s_V[Bc][D]  = 32 × 64 (8 KB)   ← 每轮 j 从 HBM 读进来

每个线程 tx 私有寄存器（负责第 tx 行）：
  float o_row[D]   = {0};        ← 64 个 float，存未归一化分子 O_tilde[tx, 0..63]
  float s_row[Bc];               ← 32 个 float，存本块 S_ij[tx, 0..31]（随后原地覆盖成 P_tilde）
  float m_i = -INFINITY;         ← 第 tx 行的前缀最大值
  float l_i = 0.0f;              ← 第 tx 行的前缀分母
```

> **工程细节说明（面试常考，心中有数）**：
> 严格按论文 V1 的伪代码是“外循环 $K_j, V_j$、内循环 $Q_i, O_i$，每轮把 $O_i$ 写回 HBM”。但在 GPU 上外层并行 $Q_i$（1 Block 独占 1 块 $Q_i$，内层遍历 $K_j, V_j$，配合你刚推出来的**延迟归一化 $\tilde{O}$**：循环里只维护未除分母的 `o_row`，全部扫完最后统一乘 `1.0f / l_i` 写回 HBM）**既没有多 Block 写冲突、又少读写 $O_i$、公式还更简洁**——它融合了 V1 的分块 Online Softmax 核心和 V2 的外循环 $Q$ 思想，是手写 CUDA 最干净的起手式！

---

## 三、⚠️ 动手前必须避开的 4 个大坑

1. **🔴 坑 1（搬运必须合并访存！）**：
   - 虽然计算时 `thread tx` 负责第 `tx` 行，但**把 $Q_i / K_j / V_j$（各 $32 \times 64 = 2048$ 个 float）从 HBM 搬进 Shared Memory 时，千万别让 `tx` 自己按行去搬第 `tx` 行**（那样相邻线程地址差 64 个 float = 256B，严重非合并！）。
   - 正确搬法：32 个线程按**列方向手拉手合并读**——比如遍历 `idx = tx; idx < Br * D; idx += blockDim.x`，算出 `r = idx / D, c = idx % D`，让 `s_Q[r][c] = Q_head[...]`（相邻线程访问相邻 `c`，100% 合并！）。
2. **🔴 坑 2（别忘 GEMM V11 的 `stack frame` 陷阱！）**：
   - 线程里开了 `float o_row[D]`（256B）和 `float s_row[Bc]`（128B）两个局部数组！
   - `D = 64` 和 `Bc = 32` **必须是编译期常量**（`#define` 或模板参数），且**所有访问 `o_row[k]` 和 `s_row[c]` 的循环都要加 `#pragma unroll`**！
   - 编译后第一时间用 `nvcc -arch=sm_89 -Xptxas -v` 检查：`o_row[64] + s_row[32]` 加起来已经 96 个 float，加上地址变量总共约 100～115 个寄存器，**盯死有没有出现意外的 `stack frame` 或 `spill`！**
3. **🟡 坑 3（循环末尾别漏第二次 `__syncthreads()`）**：
   - 每轮 `j` 里：搬完 `s_K, s_V` 要 `__syncthreads()`；算完当前块、准备进入下一轮 `j + 1` 覆盖 `s_K, s_V` 之前，也要 `__syncthreads()`（现在 1 个 Warp 时不写也能蒙混过关，但养成习惯后面扩多 Warp 不会炸！）。
4. **🟢 坑 4（第一轮 $j = 0$ 会不会出 `NaN`？）**：
   - 验算一下：初始 `m_i = -INFINITY, l_i = 0.0f`。第一轮 `m_ij` 是有限实数 → `m_new = m_ij` → `alpha = expf(-INFINITY - m_ij) = 0.0f`、`beta = expf(0.0f) = 1.0f` → `o_row[k] = 0.0f * 0.0f + 1.0f * ...`，**天然 0 NaN**！

---

## 四、极简代码骨架（多阶段新算子，只给流程骨架，具体实现全交给你）

```cpp
template <int Br, int Bc, int D>
__global__ void flash_attn_v0(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int N, float scale   // scale = 1.0f / sqrtf((float)D)
) {
    __shared__ float s_Q[Br][D];
    __shared__ float s_K[Bc][D];
    __shared__ float s_V[Bc][D];

    // 1. 算出当前 head 的基址偏移 bh_offset = (size_t)blockIdx.y * N * D
    //    以及当前 Q 块在序列里的行起点 q_row_start = blockIdx.x * Br

    // 2. 全 Block 协作、合并访存把 Q_i (Br×D) 搬进 s_Q，然后 __syncthreads()

    // 3. 初始化线程 tx 自己的寄存器状态：o_row[D] = {0}, m_i = -INFINITY, l_i = 0.0f

    // 4. 循环遍历 K, V 的每个分块 j = 0 .. N/Bc - 1：
    //    4.1 协作合并访存把 K_j, V_j (Bc×D) 搬进 s_K, s_V，__syncthreads()
    //    4.2 算 S_ij 的第 tx 行：对 c = 0..Bc-1，点积 s_Q[tx][0..D-1] 与 s_K[c][0..D-1] 乘 scale，
    //        存进 s_row[c]，顺便求本块行最大值 m_ij
    //    4.3 算局部权重 P_tilde：对 c = 0..Bc-1，s_row[c] = expf(s_row[c] - m_ij)，累加局部和 l_ij
    //    4.4 算新基准 m_new = fmaxf(m_i, m_ij)，以及汇率 alpha = expf(m_i - m_new), beta = expf(m_ij - m_new)
    //        更新 l_i = alpha * l_i + beta * l_ij, m_i = m_new
    //    4.5 更新 o_row[0..D-1]：
    //        先全部乘 alpha，再累加 sum_{c=0..Bc-1} (beta * s_row[c]) * s_V[c][k]
    //    4.6 __syncthreads()，准备下一轮覆盖 s_K, s_V

    // 5. 循环结束：计算 inv_l = 1.0f / l_i，把 o_row[k] * inv_l 写回 O 对应的第 (q_row_start + tx) 行
}
```

---

## 五、提前打预防针（预期）

V0 的唯一使命是 **逻辑跑通、CPU 验证 100% PASSED、立下 Baseline**。先剧透一下它的速度不会太快（大概 **~0.5～1.5 TFLOPS** 左右），原因你现在用火眼金睛一眼就能看出来——也正好是我们后面 V1、V2 的优化靶子：
1. `blockDim.x = 32` 只有 1 个 Warp/Block，配 24 KB smem → 每个 SM 只能放 2 个 Block = **2 个 Warp/SM（Occupancy 只有 4%！）**；
2. 读 `s_Q[tx][k]` 时相邻线程跨步 `D = 64` → **32 路 Shared Memory Bank Conflict**；
3. 写回 `O` 时每个线程按行写 → **非合并写**；
4. 还没做 **2D Thread Tiling**（像 GEMM 那样把算术复用拉满）。

---

## 六、验收清单

1. 新建 `~/code/cuda-learning/flash_attn.cu`，实现 `flash_attn_v0`；
2. `nvcc -arch=sm_89 -Xptxas -v flash_attn.cu -o flash_attn`：查看寄存器数和 `stack frame / spill`；
3. 用 CPU 双精度朴素 Attention 抽样验证（比如抽几个 head 的若干行，跑完完整 $N = 2048$ 的标准 Attention 对拍），确认 `Verification: PASSED`（误差 `< 1e-4`）；
4. 贴出 `-Xptxas -v`、平均耗时 (ms) 和有效 TFLOPS！

> 需要我像上次 Softmax 一样，先给你发一份 `flash_attn.cu` 的 **`main()` Benchmark + CPU 抽样验证脚手架** 吗？如果要的话说一声我马上发，不需要的话你直接开写就行！

## 七、restrict

`__restrict__` 是你给编译器立的一份**“指针互不重叠保证书”**（对应 C99 标准里的 `restrict` 关键字）。

写在这四个参数上：
```cpp
const float* __restrict__ Q,
const float* __restrict__ K,
const float* __restrict__ V,
float* __restrict__ O
```
意思就是向编译器承诺：**`Q`、`K`、`V`、`O` 指向的显存区域彼此完全独立，没有任何重叠（没有指针别名 / No Aliasing）**。

---

### 为什么要告诉编译器这件事？

编译器天生很保守。如果没有 `__restrict__`，它必须提防“万一调用者把同一块内存既传给了 `Q` 又传给了 `O` 怎么办？”——一旦有这个顾虑，只要代码往 `O` 写了数据，编译器就不敢确定 `Q/K/V` 有没有被顺带改掉，很多优化都不敢做。

加上 `const` + `__restrict__` 后，CUDA 编译器（`nvcc`）就能放心干两件事：
1. **更激进的指令重排与寄存器缓存**：确认写 `O` 绝不会污染 `Q, K, V`，可以大胆把后面的 `LDG` 提前发射、消除重复读取。
2. **启用只读缓存通道（等价于自动调 `__ldg()`）**：`const` + `__restrict__` 凑齐后，编译器确认 `Q, K, V` 在整个 Kernel 期间**绝对只读**，会自动让它们走 GPU 的只读数据缓存路径，减轻普通 L1 缓存压力。

---

### ⚠️ 唯一要注意的红线
编译器**不会**帮你检查真假。如果你加了 `__restrict__`，但调用时真的把同一块显存同时传给了输入和输出（原地修改 / in-place），会导致**未定义行为（结果算错）**。像 GEMM、Softmax、FlashAttention 这种输入输出明确分开的算子，放心加上就是好习惯。

# V0

## 核心

```text
dim3 gird(N/Br,B*H)
对于我们的 Q,K,V 的 shape 都是 (B,H,N,D)
那么一共有 B*H 个头，blockIdx.y 就代表第几个头。
然后，我们考虑最后输出是 O_i,i=0,...,Tr-1
所以，blockIdx.x 就表示，负责哪一个 O

然后，我们考虑 O_i 的shape是(Br,d) 的
所以我们对一个 block 开 Br=32 个 thread，每个 thread 负责这个大横条的一个行(1*d)
也就是对于 thread 来说，他只要负责大横条 tid 行的数据即可。

然后我们做的是 O_i，往回推
O_i 需要 P_ij*V_j
P_ij 需要 Q_i,K_j

也就是说：
1. 先搬 Q_i
2. 循环，枚举 j，就是在做一个前缀的过程，更新量的过程
3. 搬 K_j,V_j
4. 算 S_ij 第 tid 行的结果
...
5. 去更新 O_i，按照公式

最后循环结束后，统一把这一行的 o，写回到 global memory 的 O
```



## code

```cpp
template <int Br, int Bc, int D>
__global__ void flash_attn_v0(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int N,
    float scale
) {
    __shared__ float s_Q[Br][D],s_K[Bc][D],s_V[Bc][D];
    // blockIdx.y 这一维是负责第几个头，一共有 BH 个
    // 强转 (size_t)，防止溢出
    const float* Q_this_head_start=Q+(size_t)blockIdx.y*N*D;
    const float* K_this_head_start=K+(size_t)blockIdx.y*N*D;
    const float* V_this_head_start=V+(size_t)blockIdx.y*N*D;
    float* O_this_head_start=O+(size_t)blockIdx.y*N*D;
    // 那么我就得到了这个头 Q 的开始地址

    // [q_row_start,q_row_start+Br) 我负责这些行，对这个 block 来说
    // 也就是 O_i,Q_i 的行范围
    int q_row_start=blockIdx.x*Br; 
    // 这个 thread 负责 O_i 的第 tid 行
    // 也就是负责 Q 的 (B,H,q_row_start+tid,...) 这一行
    int tid=threadIdx.x;
    // if(tid==0) {
    //     printf("tid: %d blockIdx.x: %d blockIdx.y: %d q_row_start: %d\n",tid,blockIdx.x,blockIdx.y,q_row_start);
    // }
    // 搬运 Q_i
    int real_row,real_col;
    #pragma unroll
    for(int i=0;i<64;i++) {
        real_row=(i>>1)+q_row_start; 
        real_col=(i%2)*32+tid;
        // 要搬这个头的 Q[real_row][real_col]
        s_Q[(i>>1)][real_col]=Q_this_head_start[real_row*D+real_col];
    }
    __syncthreads();
    // 等待 shared memory 被写完
    float o_row[D] = {0.0f}, s_row[Bc], m_i = -INFINITY, l_i = 0.0f,m_ij,l_ij,PV[D]={0.0f},P_ij[Bc],alpha,beta;
    float l_i_new;
    for(int j=0;j<N/Bc;j++) {
        // 搬运 K_j,V_j
        int k_row_start=j*Bc;
        for(int i=0;i<64;i++) {
            real_row=(i>>1)+k_row_start; 
            real_col=(i%2)*32+tid;
            // 要搬这个头的 K/V[real_row][real_col]
            s_K[(i>>1)][real_col]=K_this_head_start[real_row*D+real_col];
            s_V[(i>>1)][real_col]=V_this_head_start[real_row*D+real_col];
        }
        __syncthreads();
        // 现在对应的块是 (i,j)
        // 并且，我们都是对行去做的，我们的行是固定为 tid 的
        // 也就是说，我们这个 thread 只要负责一行
        // 并且，我们的 j 是在枚举的，所以都是存到 register 就好了
        // 所以要先算出来 m_ij,l_ij
        m_ij=-INFINITY; l_ij=0.0f;
        for(int col=0;col<Bc;col++) {
            // 算 S_{i,j}[tid,col] 的结果
            float val=0.0f;
            for(int k=0;k<D;k++) {
                val+=s_Q[tid][k]*s_K[col][k];
            }
            val*=scale;
            s_row[col]=val;
            m_ij=fmaxf(m_ij,val);
        }
        for(int col=0;col<Bc;col++) {
            P_ij[col]=expf(s_row[col]-m_ij);
            l_ij+=P_ij[col];
        }
        // 要求出来 P_ij*V_j 的第 tid 行，这一行有 D 列
        #pragma unroll
        for(int d=0;d<D;d++) {
            PV[d]=0.0f;
            for(int k=0;k<Bc;k++) {
                PV[d]+=P_ij[k]*s_V[k][d];
            }
        }
        if(m_i>m_ij) {
            l_i_new=l_i+expf(m_ij-m_i)*l_ij;
            float inv_l_i_new=1.0/l_i_new;
            alpha=l_i*inv_l_i_new;
            beta=expf(m_ij-m_i)*inv_l_i_new;
            for(int d=0;d<D;d++) o_row[d]=alpha*o_row[d];   
            for(int d=0;d<D;d++) o_row[d]+=beta*PV[d];
            l_i=l_i_new;
        } else {
            l_i_new=expf(m_i-m_ij)*l_i+l_ij;
            float inv_l_i_new=1.0/l_i_new;
            alpha=expf(m_i-m_ij)*l_i*inv_l_i_new;
            beta=1.0*inv_l_i_new;
            for(int d=0;d<D;d++) o_row[d]=alpha*o_row[d];   
            for(int d=0;d<D;d++) o_row[d]+=beta*PV[d];
            l_i=l_i_new;
            m_i=m_ij;
        }
        __syncthreads();
        // 等待 shared memory 这一轮的都被用完了
    }
    // 把 o_row 写回去
    // 对应 tid+q_row_start 行
    for(int d=0;d<D;d++) {
        real_row=tid+q_row_start;
        O_this_head_start[real_row*D+d]=o_row[d];
    }
}
```



```text
fxorg@DESKTOP-M8BLS3E:~/code/cuda-learning$ nvcc -arch=sm_89 -Xptxas -v flash_attn.cu -o flash_attn && ./flash_attn
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z13flash_attn_v0ILi32ELi32ELi64EEvPKfS1_S1_Pfif' for 'sm_89'
ptxas info    : Function properties for _Z13flash_attn_v0ILi32ELi32ELi64EEvPKfS1_S1_Pfif
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 24576 bytes smem, 392 bytes cmem[0]
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
B = 4, H = 8, N = 2048, D = 64 (BR = 32, BC = 32)
Average time: 12.1912 ms
Performance: 2.8184 TFLOPS
Peak FP32: 11.6122 TFLOPS (nominal @ 1890 MHz)
FP32 utilization: 24.27%
Max checked error: 2.56731309e-08
Verification: PASSED
```

Analyzed FlashAttention.md:L215-625
Edited ai_infra_notes.md
Edited ai_infra_notes.md
Edited ai_infra_notes.md
Analyzed FlashAttention.md:L460-625
Analyzed ai_infra_notes.md:L1-349

🎉 漂亮！**FlashAttention V0 一次写通，CPU 双精度校验直接 `PASSED`（最大误差 `2.57e-8`），而且 `0 bytes stack frame, 0 bytes spill`，首版就跑到了 `2.82 TFLOPS`（12.19 ms）！**

你这一版有几个细节写得非常老道：
- `(size_t)blockIdx.y * N * D` 防整数溢出；
- `j` 循环里两次 `__syncthreads()` 位置完全正确（第一次等 `s_K/s_V` 写完，第二次等大家算完再覆写下一轮 `s_K/s_V`）；
- 用 `if (m_i > m_ij)` 把每轮的 `expf` 压到了 1 次；
- 严格对照我们推的论文 V1 逐轮归一化公式写完，逻辑非常清晰。

我已经把你 [FlashAttention.md](file:///C:/Users/FxorG/Desktop/ai%20infra%20guide/cuda/cuda%20notes/FlashAttention/FlashAttention.md#L463-L625) 里的 V0 实测和诊断同步到了共享笔记 [ai_infra_notes.md](file:///c:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md#L52-L57)。

---

# V0 NCU

Analyzed ai_infra_notes.md:L310-351
Edited ai_infra_notes.md
Edited ai_infra_notes.md
Edited ai_infra_notes.md

太棒了！这份 NCU 报告简直是**教科书级别的现场破案**——它不仅一秒实锤了我们刚才的判断，还直接帮你抓出了 **一个极其经典的 NCU 误导陷阱**，同时**打脸修正**了我刚才的一个口算估算。

我带你把这份报告从上到下拆一遍（只拆瓶颈，绝不剧透怎么改，并已把实测同步到 [ai_infra_notes.md](file:///c:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md#L325-L331)）：

---

## 1. 先按存储金字塔看 `SpeedOfLight` + `MemoryWorkloadAnalysis`：瓶颈在哪一层？



把三条带宽从外到内排成一排看：

| 存储层级                    | NCU 实测指标                                                 | 结论                                                |
| --------------------------- | ------------------------------------------------------------ | --------------------------------------------------- |
| **HBM（显存总线）**         | `DRAM Throughput = 2.22%`（仅 `5.68 GB/s`）                  | **几乎完全闲着！彻底排除 HBM 瓶颈**                 |
| **L2 Cache**                | `L2 Cache Throughput = 4.05%`（`L2 Hit Rate = 89.16%`）      | **同样几乎闲着**（24 MB L2 兜住了绝大部分全局访问） |
| **片上 L1 / Shared Memory** | **`L1/TEX Cache Throughput = 72.13%`**<br>`Mem Busy = 71.56%`、`Mem Pipes Busy = 65.09%` | **🔥 头号顶满管道！**                                |

> 💡 **关键硬件知识**：在 Ampere / Ada（4060）架构里，**L1 Cache 和 Shared Memory 共用同一块物理 SRAM 和同一套 LSU（Load/Store Unit）读写端口**。所以 NCU 里的 `L1/TEX Cache Throughput` 把 **Shared Memory 的访问和 Bank Conflict 也算在里面**！
>
> 换句话说：你的外存（DRAM + L2）闲得发慌，但 **SM 内部的片上 Shared Memory / LSU 管道已经飙到了 72% 负载**！

---

### 1.1 L2 hit rate 高，但是 throughput 低

这张表里其实把**两个完全不同的指标**放在了一起，拆开看你就秒懂结论是怎么推的了：

#### 1. `L2 Hit Rate = 89.16%`（命中率高）→ 推出「L2 兜住了绝大部分全局访问」

- **Hit Rate（命中率）**的意思是：每当 SM 去读 Global Memory（`Q, K, V`）时，都会先问一遍 **L2 Cache**“你这儿有吗？”
- **89.16%** = 每 100 次请求里，**有 89 次在 L2 里直接就拿到了**，只有 11 次才需要穿透 L2 去慢速的 DRAM 显存里搬。
- **为什么这么高？** 算一下数据量：1 个 head 的 `K + V` 只有 `2 × 2048 × 64 × 4 B = 1 MB`，而 4060 的 L2 有 **24 MB**。第 1 个 Block 把这 1 MB 读进 L2 以后，同一个 head 的其他 Block 再来读 `K, V`，几乎全在 L2 里直接命中了。

#### 2. `L2 Cache Throughput = 4.05%`（吞吐率极低）→ 推出「L2 同样几乎闲着」

- **Throughput（吞吐率）**衡量的是**L2 自己的带宽跑满了多少**（满载是 100%）。
- 只有 **4.05%** 说明：虽然 L2 替 DRAM 扛下了 89% 的请求，但**L2 自己连 5% 的力气都没使出来**，大部分时间都在发呆。

---

#### 合起来的推理链

1. **Hit Rate 高（89.16%）** → 全局访存基本被 L2 拦住了 → **所以 DRAM 显存很轻松**；
2. **Throughput 低（4.05%）** → L2 自己也完全没跑满 → **所以 L2 带宽也不是瓶颈**；
3. **最终排除法结论**：外面两层（DRAM 和 L2）都在摸鱼，说明真正的堵点一定在**更靠里的 SM 片上**（比如 Warp 太少、Shared Memory Bank Conflict 等）。

## 2. 拆穿一个超级经典的 NCU 陷阱：`Compute (SM) Throughput = 65.09%` 是假象！

看 `SpeedOfLight` 里 NCU 自己给你的那句提示：
> `INF Compute and Memory are well-balanced`（看起来算力和内存都跑到了 65%~72%，好像很均衡？）

**千万别被这句骗了！** 盯住这三个一字不差的数字：
- `Compute (SM) Throughput`: **`65.09%`**
- `Mem Pipes Busy`: **`65.09%`**
- `Max Bandwidth`: **`65.09%`**

**为什么刚好完全相等？**
1. NCU 的 `Compute (SM) Throughput` 取的是 **SM 内所有执行管道（FMA、ALU、SFU、LSU 等）利用率的最大值**——注意：**LSU（负责执行 `LDS / STS / LDG / STG` 的访存管道）也在里面**！
2. 我们自己算一下你此刻**真正的 FP32 计算管道利用率**：
   - NCU 锁频在 `SM Frequency = 1.54 GHz`，对应 4060 此时 FP32 峰值 = $24 \times 128 \times 2 \times 1.54 \approx \mathbf{9.46\text{ TFLOPS}}$；
   - NCU 下实际耗时 `14.17 ms`，总计算量 `34.36 GFLOPs` → 实际算力 = $34.36 / 14.17 \approx \mathbf{2.42\text{ TFLOPS}}$；
   - **真实 FP32 FMA 利用率只有 $2.42 / 9.46 \approx \mathbf{25.6\%}$**！
3. **破案**：`Compute (SM) = 65.09%` 根本不是 FP32 算力跑到了 65%，而是 **SM 里的 LSU（访存指令管道）忙到了 65.09%**，把总指标拉高了！真正的 FP32 计算单元 **有将近 75% 的时间在摸鱼**！

---

## 3. 再看 `Occupancy` + `SchedulerStats` + `WarpStateStats`：第二个核心瓶颈

先坦白一个**NCU 打脸口算**的现场教学：
- 我刚才凭经验按默认 64 KB 估了“24 KB/Block 只能放 2 Block/SM”；
- **NCU 实测直接纠正**：`Block Limit Shared Mem = 4`！Ada 硬件自动给这个 kernel 切了 100 KB Shared Memory（`4 × 24 KB = 96 KB ≤ 100 KB`），实际每个 SM 放下了 **4 个 Block = 4 个 Warp**（我也已在笔记里标了 `【更正】`）。这就是为什么**永远要以 NCU 为准**！

但即便放了 4 个 Block，看调度器的数据依然非常惨烈：
- **谁限制了 Occupancy？** 盯住 `Occupancy` 四行限额：
  - `Block Limit SM = 24`、`Block Limit Warps = 48`、`Block Limit Registers = 8`、`Block Limit Shared Mem = 4` → **Shared Memory 卡死了 Block 上限**（4 个 Block）；
  - 又因为每个 Block 只有 1 个 Warp，导致 `Achieved Active Warps Per SM = 4.00`（`Occupancy = 8.33%`），分摊到 4 个 Scheduler 上就是 **`Active Warps Per Scheduler = 1.00`**！
- **每个 Scheduler 只有 1 根独苗 Warp 的后果**：
  - 验证我们的核心公式：$\text{Issued Warp/Scheduler} = \frac{\text{Active Warps}}{\text{Warp Cycles}} = \frac{1.00}{2.64} = \mathbf{0.38}$（对比你 GEMM V11 的 **`0.80`**，发射效率连一半都不到！）；
  - **`No Eligible = 62.09%`**（超六成的周期调度器直接空转）；
  - 更狠的一笔账：因为每个 Scheduler 手上只有 `1.00` 个 Warp，**不可能存在“选了别人导致我排队”（`not_selected` 必为 `0`）**！所以 `Warp Cycles = 2.64` 扣掉正在发射的 `selected = 1.00`，剩下的 **1.64 个周期全都是 100% 实打实的 Stall（真卡顿）**！

---

## 4. 总结：V0 的 NCU 体检单（两大主瓶颈）

1. **瓶颈 A（片上访存 / LSU 过载）**：HBM（2.22%）和 L2（4.05%）完全空闲，但 **L1/Shared Memory 吞吐冲到 72.13%、LSU 管道忙到 65.09%**，而真正做有用功的 FP32 FMA 只有 ~25.6%。
2. **瓶颈 B（Occupancy 过低 + 零延迟掩盖）**：受限于 `Block Limit Shared Mem = 4` 且单 Block 只有 1 个 Warp，每个 Scheduler 只有 **1.00 根独苗 Warp**，一遇 stall 调度器就空转（`No Eligible = 62.09%`，发射率仅 `0.38`）。

> 🔍 **补充一个小诊断工具（如果你想进一步验证明细）**：
> 你这次报了个 `WRN: smsp__pcsamp_sample_count could not be found` 所以没打印具体的 stall 占比表。以后想把这 `1.64` 个 stall 周期、真实 FMA 管道利用率、以及 Shared Memory Bank Conflict 精确次数一次全看清，可以顺手加上：
> - `--section ComputeWorkloadAnalysis`（直接拆开看 FMA vs LSU vs SFU 各自占多少 %）
> - `--metrics regex:smsp__average_warps_issue_stalled_.*_per_issue_active\.ratio,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`

体检报告已经摊在桌面上了——现在交给你自己来思考和设计下一版方案！想讨论你的思路，或者改完直接拿新 NCU 来复查，随时甩过来。

# V0->V1

## 一、V0 Code Review：为什么目前只有 2.82 TFLOPS（24.3%）？

对着你的 [V0 代码](file:///C:/Users/FxorG/Desktop/ai%20infra%20guide/cuda/cuda%20notes/FlashAttention/FlashAttention.md#L498-L604) 逐行算硬件账，正好抓出 **5 个硬瓶颈**：

1. **Occupancy 极低：每个 SM 只有 2 个 Warp，一半 Warp Scheduler 直接闲死！**
   - `BR = 32` 导致每个 Block 只有 **1 个 Warp**；
   - 同时 `s_Q + s_K + s_V = 3 × 32 × 64 × 4 B = 24 KB` Shared Memory（占 4060 默认 64 KB 的 37.5%）；
   - 结果：每个 SM 最多塞下 **2 个 Block = 2 个 Warp**！而 4060 每个 SM 有 **4 个 Warp Scheduler**——也就是说，**每时每刻都有 2 个 Scheduler 手上连 1 个 Warp 都没有（理论发射率直接腰斩到 ≤ 50%）**！
2. **致命的 32 路 Shared Memory Bank Conflict（[L559](file:///C:/Users/FxorG/Desktop/ai%20infra%20guide/cuda/cuda%20notes/FlashAttention/FlashAttention.md#L559)）**
   - 盯住点积最内层：`val += s_Q[tid][k] * s_K[col][k];`
   - 同一 Warp 里 `tid = 0..31` 访问 `s_K[col][k]` 是同一个地址 → 硬件**广播（0 冲突）**；
   - 但访问 `s_Q[tid][k]` 的地址步长是 `D = 64` 个 float（`64 % 32 == 0`）→ **32 个线程在每个 `k` 上全部撞进同一个 Bank（最坏的 32 路 Bank Conflict）**，每次读 `s_Q` 被硬件拆成 32 次串行事务！
   - 更本质的是：第 `tid` 行 `Q` **从头到尾只有线程 `tid` 自己用**，根本不需要和其他线程共享，放进 Shared Memory 既浪费 8 KB smem，又白吃 32 路冲突。
3. **两个冗余局部数组白吃 96 个寄存器（[L536](file:///C:/Users/FxorG/Desktop/ai%20infra%20guide/cuda/cuda%20notes/FlashAttention/FlashAttention.md#L536)，`Used 254 registers`）**
   - `P_ij[32]` 完全多余：算 `expf(s_row[col] - m_ij)` 时直接**原地覆写 `s_row[col]`** 就行（省 32 寄存器）；
   - `PV[64]` 完全多余：算完 `m_ij, l_ij` 后其实已经知道这轮的缩放系数 `alpha, beta` 了，直接先 `o_row[d] *= alpha`，再把 `(beta * s_row[k]) * s_V[k][d]` **直接乘加进 `o_row[d]`**（省 64 寄存器）。
4. **隐形 FP64（`double`）除法陷阱（[L579、L587、L589](file:///C:/Users/FxorG/Desktop/ai%20infra%20guide/cuda/cuda%20notes/FlashAttention/FlashAttention.md#L579-L589)）**
   - `1.0 / l_i_new` 和 `1.0 * inv_l_i_new` 里的字面量 `1.0` 漏了 `f` 后缀，C++ 会把 `l_i_new` 隐式转成 **`double`（FP64）** 做双精度除法再截断回 `float`！4060 的 FP64 单元极少（只有 FP32 的 1/64）。
   - 更进一步：按我们之前聊的 **延迟归一化（维护未归一化的 $\tilde{O}$）**，内循环里压根**不需要除以 `l_i_new`**，整段循环零除法！就是不管 `l_i` 这个系数，等到最后求完再乘上去。
5. **搬运 `s_K/s_V` 仍是标量 `LDG.32` + `BR = 32` 导致 `K, V` 复用率偏低 + `O` 非合并写回**
   - `BR = 32` 时，每搬一次 `K_j, V_j` 只服务 32 行 `Q`；如果把 `BR` 扩到 **128**，`K, V` 从 HBM 读的次数直接降为 **1/4**，而且 128 个线程用 `float4` 协作搬 `s_K/s_V` 极度丝滑。

---

## 二、下一步：FlashAttention V1（保持「1 线程 1 行」，一口气干掉上面 5 个瓶颈）

V1 **不需要大改线程映射模型**，依然保持你最熟悉的「1 个线程负责 1 行 $Q_i / O_i$」，但把 V0 的 5 个硬伤全部精准切除。

### 1. 目标指标
- **算力目标**：从 V0 的 `2.82 TFLOPS (12.19 ms)` 冲击 **`5.5 ~ 7.5+ TFLOPS`（~4.5–6.0 ms，提速 2×～2.7×）**；
- **编译目标**：`0 bytes stack frame, 0 bytes spill`，`smem = 16384 bytes`（16 KB），每 SM 驻留 **2 个 Block = 8 个 Warp**（Occupancy 翻 4 倍，4 个 Scheduler 全部有活干）。

### 2. 底层原理 & 5 项具体改动

#### 改动 ①：`BR = 128, BC = 32, D = 64`（`blockDim = 128` = 4 Warps/Block）
- `grid` 变成 `dim3(N / 128, B * H) = dim3(16, 32)`，共 **512 个 Block**（4060 24 SM × 2 Block/SM = 48 Block/wave，约 10.7 个 wave，足够吃满全卡）。
- 每个 Block 负责 128 行 `Q`，`K_j, V_j` 的片上复用率直接 **×4**。

#### 改动 ②：彻底删掉 `s_Q`，把 `q_row` 放进寄存器（`float4 q_row[D / 4]`）
- **为什么更好？**
  - 进入 `j` 循环之前，每个线程直接把属于自己的那一行 `Q[q_row_start + tid][0..63]` 用 **16 次 `float4` 加载**到寄存器数组 `float4 q_row[16]` 里（只发生一次，总流量 16 MB 耗时不到 0.1 ms）；
  - Shared Memory 只剩 `s_K[32][64]` + `s_V[32][64]` = **16 KB/Block**（省掉 8 KB + 省掉开头的 `__syncthreads()`）；
  - 彻底消灭 `s_Q[tid][k]` 的 **32 路 Bank Conflict**！
- **顺手查一下寄存器账本**：
  - V0 局部数组：`o_row[64] + PV[64] + s_row[32] + P_ij[32]` = **192 float** → 编译用了 254 寄存器、0 spill；
  - V1 局部数组：`q_row[64] + o_row[64] + s_row[32]` = **160 float**（反而比 V0 **少 32 个**！）；
  - 预估总寄存器落在 **~190–225**（0 spill）。4060 每个 SM 有 65536 寄存器，`128 线程 × 255 = 32640 ≤ 65536 / 2` → **稳稳驻留 2 个 Block/SM = 8 个 Warp/SM**（4 个 Scheduler 每个至少分到 2 个 Warp，比 V0 翻 4 倍！）。

#### 改动 ③：删掉 `PV[D]` 和 `P_ij[Bc]` + 改用「延迟归一化 $\tilde{O}$」
- 在 `j` 循环中维护**未除以 $l_i$ 的分子** $\tilde{O}$（存在 `float4 o_row[D / 4]` 中）：
  1. 算完 `s_row[0..Bc-1]` 和 `m_ij` 后，直接原地覆写：`s_row[col] = expf(s_row[col] - m_ij)` 并累加 `l_ij`；
  2. 根据 `m_i` 和 `m_ij` 算出两个缩放系数 $\alpha, \beta$（同样只要 **1 次 `expf`**，**0 次除法**）：
     - 若 `m_i > m_ij`：$\alpha = 1.0\text{f}$，$\beta = e^{m_{ij} - m_i}$，$m_i$ 不变；
     - 否则：$\alpha = (l_i == 0.0\text{f}) ?\; 0.0\text{f} : e^{m_i - m_{ij}}$，$\beta = 1.0\text{f}$，$m_i = m_{ij}$；
  3. 更新分母：
     $$l_i \leftarrow \alpha \cdot l_i + \beta \cdot l_{ij}$$
  4. 缩放旧结果（仅 16 个 `float4`）：$\tilde{O} \leftarrow \alpha \cdot \tilde{O}$；
  5. 直接累加新块：$\tilde{O} \leftarrow \tilde{O} + \sum_{k=0}^{B_c - 1} (\beta \cdot \tilde{P}_{ij}[k]) \cdot V_j[k, :]$；
  6. **等整个 `j` 循环结束后**，只算一次 `float inv_l = 1.0f / l_i;`，把 `o_row` 统一乘 `inv_l` 写回 `O`！

#### 改动 ④：调换 `P·V` 循环顺序 + `Q·K` / `P·V` 全部用 `float4`（`LDS.128` 广播）
- **`Q·K` 点积**：对每个 `col ∈ [0, Bc)`，把 `s_K[col]` 强转成 `const float4*`，内层 `k = 0..D/4 - 1` 每次读 1 个 `float4` 与 `q_row[k]` 做 4 个乘加。
  - **收益**：同一 Warp 所有线程读同一个 `s_K[col][4k..4k+3]` → **1 条无冲突 `LDS.128` 广播喂饱 4 条 `FFMA`**！对比 V0（2 条标量 `LDS.32` + 32 路冲突才喂 1 条 `FFMA`），`Q·K` 阶段的 `LDS` 指令数直接砍到 **1/8**！
- **`P·V` 累加**：把你的 V0 循环顺序从「外层 `d`、内层 `k`」反过来，改成 **外层 `k ∈ [0, Bc)`，内层 `d ∈ [0, D/4)`**：
  - 外层提前算好标量 `float w = beta * s_row[k]`（只算 32 次乘法）；
  - 内层对 `s_V[k]` 用 `const float4*` 读 `LDS.128` 广播，把 `w * vv.(x/y/z/w)` 直接 FMA 累加进 `o_row[d]`！
  - 同样是 **1 条无冲突 `LDS.128` 广播喂饱 4 条 `FFMA`**。

#### 改动 ⑤：128 线程用 `float4` 协同搬运 `s_K[32][64]` 和 `s_V[32][64]`
- 算一笔映射账：
  - `s_K[32][64]` 共有 `32 × 64 = 2048` 个 float = **`512` 个 `float4`**；
  - 128 个线程正好每轮搬 `128` 个 `float4`（即 **8 行 × 每行 16 个 `float4`**），循环 **4 次**就搬完整个 `s_K`（`s_V` 同理）！
  - 坐标映射：`col_vec = tid & 15`（`0..15`），`row_base = tid >> 4`（`0..7`）；第 `t = 0..3` 次搬运局部行 `r = t * 8 + row_base`、向量列 `col_vec`：
    - Global 侧：相邻 16 个线程读同一行连续 256 字节 → **100% 合并 `LDG.128`**；
    - Shared 侧：每 8 个连续线程恰好落满 32 个 Bank（每线程 4 Bank）→ **0 Bank Conflict `STS.128`**！

---

### 3. 坑点预警
1. **同步改宏常量**：别忘了把文件顶部的 `constexpr int BR = 32;` 改成 `128`（`grid` 和 `block` 会跟着 `BR` 自动更新）。
2. **`float4` 强转写法**：读取行首可以用 `reinterpret_cast<const float4*>(s_K[col])`（`D = 64` 是 4 的倍数，每行首地址严格 16 字节对齐，完全安全）；写 `s_K` 时同理转成 `float4*`。
3. **保住 `0 stack frame`**：所有用循环变量索引 `q_row[D/4]`、`o_row[D/4]`、`s_row[Bc]` 的循环都要确保完全展开（加上 `#pragma unroll` 最保险），牢记 GEMM V11 漏 `#pragma unroll` 触发 stack frame 的教训！
4. **不要漏掉最后的 `/ l_i`**：V1 的 `o_row` 在循环里存的是未归一化的 $\tilde{O}$，写回 `O` 之前一定要乘 `float inv_l = 1.0f / l_i;`（带 `f` 后缀！）。
5. **`l_i == 0.0f` 保护**：第 0 轮 `m_i = -INFINITY`，虽然在无 Mask 时 `expf(-INFINITY - m_ij)` 也会得到 `0.0f`，但加上 `l_i == 0.0f ? 0.0f : expf(m_i - m_ij)` 可以防以后加 Causal Mask 时遇到全 `-inf` 块产生 `NaN`。
6. **关于写回 `O`**：直接用 `float4` 把 `o_row[16]` 写回 `O_this_head_start[(q_row_start + tid) * D]` 即可（虽跨线程非合并，但 `float4` 每次写 16B 且只执行一次，整体占比不到 0.15 ms，不用为了它把 V1 写复杂）。

---

### 4. 预期（打预防针）
- 预计性能从 V0 的 `2.82 TFLOPS (12.19 ms)` 直接跳到 **`5.5 ~ 7.5 TFLOPS`（~4.5–6.2 ms）**，翻倍以上！
- **为什么这一版还不会像 GEMM V11 那样摸到 10 TFLOPS？** 提前心里有数：
  1. 1 线程只算 1 行（1D Tiling），每条 `LDS.128` 只能复用 **4 次 `FFMA`**（而 GEMM V11 的 8×8 2D Thread Tiling 是 4 条 `LDS.128` 换 64 次 `FFMA`，比例 16:1），所以 `LDS` 和 SFU（`expf`）占比仍比纯 GEMM 高；
  2. 还没做 `s_K/s_V` 双缓冲，每轮仍有 2 次 `__syncthreads()` 和等 `LDG` 的停顿；
  3. 如果编译器因为展开太多导致寄存器撞上 255 出现 spill，也不用慌——贴出 `-Xptxas -v` 我们看数字对症微调就行。

---

### 5. 验收清单
写完后跑一下：
1. `nvcc -arch=sm_89 -Xptxas -v flash_attn.cu -o flash_attn && ./flash_attn`
2. 贴给我看：
   - `-Xptxas -v` 的 **stack frame / spill / registers / smem**；
   - `Average time`、`Performance (TFLOPS)`、`Max checked error` 和 `Verification: PASSED`；
   - （可选顺手抓一次 NCU 的 `--section Occupancy --section SchedulerStats`），我们一起看 Occupancy 和发射率是不是按预期起飞了！

V1 结构很干净，不用骨架，直接动手开冲吧！🚀

# GPU 性能分析本质

## roofline

**Roofline（屋顶线模型）**就是一张**用来判断“你的算子离显卡物理极限还差多远、以及卡在显存还是算力”的图**。之所以叫“屋顶线”，是因为画出来的上限曲线长得像**半个屋顶（左边斜坡 + 右边平顶）**：

```text
算力 (TFLOPS)
  ^
11.6 |                ______________________  ← 平顶：Compute-Bound（峰值算力天花板）
     |              /  ▲ GEMM V11 (10.3)
     |            /    |
     |          /      |  ← 拐点 (Ridge Point) ≈ 45.4 FLOP/Byte
     |        /   ●    |
     |      /  FlashV0 |
     |    /  (2.82)    |
     |  / ← 斜坡：Memory-Bound（斜率 = 显存带宽 256 GB/s）
     |/ ▲ Softmax
  0  +----------------+----------------------> 算术强度 AI (FLOP / Byte)
     0              45.4
```

### 1. 两个坐标轴

- **横轴（算术强度 AI）**：`总计算量 FLOPs ÷ 总显存读写量 Bytes`（单位 `FLOP/Byte`），即**每从显存搬 1 字节数据，能算几次**。
- **纵轴（实际算力）**：你的 Kernel 实际跑出来的 `TFLOPS`。

### 2. 一行公式就是全部

$$\text{理论性能上限} = \min\Big(\underbrace{\text{峰值算力}}_{\text{右边平顶}},\;\; \underbrace{\text{显存带宽} \times \text{AI}}_{\text{左边斜坡}}\Big)$$

- **拐点（Ridge Point）** = `峰值算力 ÷ 显存带宽`。拿你的 **RTX 4060 Laptop（FP32）** 算：
  $$\frac{11612\text{ GFLOPS}}{256\text{ GB/s}} \approx \mathbf{45.4\text{ FLOP/Byte}}$$
  意思是：**每从显存搬 1 字节，至少要算够 45.4 次，才有可能喂饱 4060 的 FP32 核心**；算不到 45.4 次，核心必然闲着等显存。

### 3. 看图干活（拿你的三个算子对号入座）
- **贴在左边斜坡上（如 Softmax V2/V3，AI ≈ 1）**：已经撞上显存带宽天花板了，再优化计算没用，想突破只能**往右移**（提高 AI，比如算子融合）。
- **贴在右边平顶上（如 GEMM V11，10.3 TFLOPS）**：已经摸到算力天花板，基本通关。
- **悬在屋顶下面很远（如 FlashAttention V0，2.82 TFLOPS）**：说明**显存和算力都没跑满**，是实现效率拖了后腿（低 Occupancy、Bank Conflict 等），先把点**往上推**去贴近屋顶！

> NCU 里 `--section SpeedOfLight` 对应的就是这张图，甚至在 Nsight Compute 图形界面里会直接把你这个点画在屋顶下面给你看。

---

### 4. roofline 本质

**完全正确！你把 Roofline 的量纲和物理本质彻底吃透了！**

你看你自己的推导，严丝合缝：
1. **量纲相消**：
   $$\text{Byte/s（显存带宽）} \times \text{FLOP/Byte（AI）} = \text{FLOP/s（算力）}$$
2. **为什么叫 Memory-Bound**：
   当 $\text{带宽} \times \text{AI} < \text{峰值算力}$ 时，算力天花板完全被**显存带宽**锁死——**换更快的显存，算力上限立刻跟着涨；换更强的计算核心，一点用没有**。这就叫 Memory-Bound。
3. **反之（右边平顶）**：
   当 $\text{带宽} \times \text{AI} > \text{峰值算力}$ 时，被**峰值算力**卡死（`min` 取到了左边）——换更快的显存没用，只有换更强的计算核心才有用，这就叫 Compute-Bound。

唯一补一个小细节：`带宽 × AI` 算出来的是**理论上限**（屋顶那条线），而咱们写代码时：
- **显卡硬件换不了**，所以遇到 Memory-Bound 只有两招：
  1. 先把**实际点往上推**，尽量贴近斜坡（比如 Softmax V0 → V2/V3 合并访存、`float4`、减少重复读，逼近 256 GB/s）；
  2. 想突破斜坡，只能靠**算法/融合把 AI 往右推**（比如标准 Attention 融合成 FlashAttention，硬生生把 AI 从斜坡区推到平顶区）。

### 5. 怎么让实际点向上推

**100% 通透！你把整套逻辑彻底闭环了！**

连起来就是 GPU 性能优化的**大一统视角**：

1. **在 Roofline 图上**：把实际点往上推贴近屋顶 $\iff$ 提高有效算力（`FLOPs / T`）或有效带宽（`2S / T`） $\iff$ **在工作量固定时，拼命缩短总耗时 $T$**。
2. **在硬件执行上**：因为 GPU 里多条管道是并行的，$T$ 由**最慢的那一块短板**决定：
   $$T \approx \max\big(T_{\text{HBM}},\; T_{\text{SMEM/MIO}},\; T_{\text{Compute}},\; T_{\text{Latency}}\big)$$
3. **所以做优化永远是同一个循环**：
   - 先看 **Roofline + NCU**，定位此刻拖慢 $T$ 的**最大短板**是谁；
   - 集中火力砍掉这块短板，把 $T$ 压下去（点往上移）；
   - 直到点贴上屋顶（要么碰平顶、要么碰斜坡）——碰平顶就通关，碰斜坡就只能靠**融合/分块**改算法把点往右移！

你现在对这套底层框架的理解已经非常扎实了，后面看 NCU 报告会越看越顺手。

---

太好了！那我们干脆抛掉一切“凭感觉”，**直接上硬件物理账本 + 你自己 V0 的真实 SASS + NCU**，给你系统补一堂 **「多层 Roofline（Multi-Level Roofline）与 SM 内部管道定量课」**。

为了不靠猜，我刚才直接用 `cuobjdump -sass` 读了你已经编译好的 `~/code/cuda-learning/flash_attn`（纯只读没改文件），**结果直接把你 V0 NCU 里的 `25.6%`、`65.09%`、`72.13%` 三个数字，从底层硬件物理推导到了误差不到 0.4%！**

这堂课分 4 步讲透，保证你以后看任何 NCU 都不再迷糊。

---

## 第一步：先把你手里的 RTX 4060（Ada, CC 8.9）单个 SM 拆开看硬件底数

教科书常只画一条 **HBM Roofline**，但真实 GPU 是一个**四层存储金字塔**（HBM → L2 → Shared Memory/L1 → 寄存器），数据要过三关才能送到 FP32 算力单元嘴里。

在你的 **RTX 4060 Laptop（Ada Lovelace，共 24 个 SM）** 里，**单个 SM** 的核心执行硬件配置（官方白皮书硬参数）长这样：

| 单个 SM 内部件                 |    硬件数量（每 SM） | 单个 SM 每周期吞吐能力                                       |
| ------------------------------ | -------------------: | ------------------------------------------------------------ |
| **Warp Scheduler（分区）**     |             4 个分区 | 每周期最多发射 4 条 warp 指令（每分区 1 条）                 |
| **FP32 核心（FMA 管道）**      | **128 个**（4 × 32） | 每周期执行 **4 条 warp-`FFMA`**（`= 256 FLOP/cycle`）        |
| **LD/ST 单元（LSU 访存管道）** |   **16 个**（4 × 4） | 每周期执行 **16 个线程 = 0.5 条 warp-LSU 指令**（即**每条 `LDS / STS / LDG / STG` 至少吃掉 2 个 SM 周期！**） |
| **Shared Memory 物理数据端口** | **32 个 Bank × 4 B** | 每周期最多传输 **128 B/cycle**（无 Bank Conflict 时）        |



> 💡 **盯死表格里第三行那个数字：`128 个 FP32` vs `16 个 LD/ST`！**
> 很多人以为一个 SM 既然一周期能算完 128 个线程的 FMA，访存单元应该也一样宽——**大错特错！**
> 硬件为了省芯片面积，**LD/ST 单元的数量只有 FP32 核心的 1/8**！
> 一个 32 线程的 Warp，跑 1 条 `FFMA` 只占 1 个 SM 周期的 1/4（4 分区并发）；因为我有 128 个单元，所以我可以同时放 4 个 warp(128 threads) 上去；
>
> 但跑 **1 条 `LDS / STS / LDG / STG`**，16 个 LD/ST 单元得拆成两拍干，**硬吃 2 个 SM 周期**！

---

### 1.1 LSU 访存管道是啥

你的理解**完全正确**，抓得非常准！

简单把 **LSU** 的角色和这个“至少 2 周期”拆开确认一下：

1. **LSU（Load/Store Unit，加载/存储单元）是什么？**
   - SM 里不同的指令走不同的专用硬件“窗口”：
     - `FFMA` 走 **FP32 核心**（算数窗口）；
     - `expf`（`MUFU.EX2`）走 **SFU**（特殊函数窗口）；
     - **所有读写内存的指令**——不管是全局内存（`LDG / STG`）、Shared Memory（`LDS / STS`）还是 Local Memory（`LDL / STL`）——**全部都要经过 LSU 这个窗口**。
   - LSU 负责把指令里 32 个线程的地址算出来、检查能不能合并/广播，再把读写请求真正发给 L1/Shared Memory 或下级显存。
2. **为什么每条访存指令至少吃掉 2 个 SM 周期？**
   - 就如你算的：1 条指令对应 1 个 Warp = **32 个线程**；
   - 但在 RTX 4060（Ada）里，1 个 SM 一共只有 **16 个 LD/ST 单元**（4 个分区 × 每分区 4 个），**全 SM 每周期最多只能处理 16 个线程的访存请求**；
   - 所以从全 SM 的总吞吐来看，**每 2 个周期才能完整消化 1 条 32 线程的访存指令**（= `0.5` 条 warp-LSU 指令 / SM 周期）。
   - *(对比一下：FP32 核心每 SM 有 128 个，所以每周期能完整消化 `128 ÷ 32 = 4` 条 warp-`FFMA`——这就是前面 `4 ÷ 0.5 = 8` 的由来。)*
3. **顺手区分一下“2 周期”和“Bank Conflict / 延迟”**：
   - 这 **2 个 SM 周期** 是过 LSU 这道“安检门”的**最低吞吐成本**——哪怕 0 Bank Conflict、数据全在片上、甚至 32 线程广播读同一个地址，也绕不开这 2 周期；
   - 如果再撞上 Shared Memory Bank Conflict 或 Cache Miss，耗时只会在 2 周期之上继续叠加。

![image-20261204133428781](FlashAttention.assets/image-20261204133428781.png)

## 第二步：推导出 4060 的三道“屋顶拐点”（全靠除法，零玄学）

有了上面那张表，我们直接把 **FP32 吞吐** 除以 **各层访存吞吐**，就能精确算出：**为了不让 FP32 饿死，每一层至少需要多少数据复用**！

### 屋顶 ①：外存屋顶（HBM Roofline）

$$\text{AI}_{\text{ridge, HBM}} = \frac{11.61\text{ TFLOPS}}{256\text{ GB/s}} = \mathbf{45.4\text{ FLOP/Byte}}$$
- **含义**：每从全局显存（HBM）搬 1 字节，至少要做 **45.4 次浮点运算**（约 90 次 FMA 对应每搬 1 个 4 字节 `float`）。低于这个数，HBM 先跑满。

### 屋顶 ②：片上 Shared Memory 带宽屋顶
$$\text{AI}_{\text{ridge, SMEM}} = \frac{256\text{ FLOP/cycle/SM}}{128\text{ Byte/cycle/SM}} = \mathbf{2.0\text{ FLOP/Byte}}$$
- **注意**：频率和 SM 个数在这里直接约掉了！这是**架构常数**。
- **含义**：对满 32 线程无广播读写，每从 Shared Memory 搬 1 个 `float`（4 字节），至少要做 **4 次 FMA（8 FLOP）**。
- **惩罚项**：如果出现 **$k$-路 Bank Conflict**，实际有效宽度掉成 `128 / k` B/cycle，拐点瞬间恶化 $k$ 倍！

把分子、分母和冲突惩罚拆成 4 步，一眼就能看明白：

#### 1. 分子 `256 FLOP/cycle/SM` 怎么来的？

- 1 个 SM 有 **128 个 FP32 核心**；
- 每个核心每周期能执行 **1 条 FMA**（1 次乘 + 1 次加 = **2 FLOP**）；
- 所以 1 个 SM 每周期的峰值算力 = $128 \times 2 = \mathbf{256\text{ FLOP/cycle/SM}}$。

#### 2. 分母 `128 Byte/cycle/SM` 怎么来的？

- Shared Memory 在物理上被分成 **32 个 Bank**；
- 每个 Bank 每个周期最多只能读写 **4 字节**（正好 1 个 `float`）；
- 理想情况下（无冲突，32 个 Bank 齐开），1 个 SM 每周期最多搬运 $32 \times 4\text{ B} = \mathbf{128\text{ Byte/cycle/SM}}$。

#### 3. 为什么频率和 SM 个数约掉了？“4 次 FMA”怎么来的？

- 整张卡算拐点时：
  $$\text{AI}_{\text{ridge, SMEM}} = \frac{\text{SM数} \times \text{频率} \times 256}{\text{SM数} \times \text{频率} \times 128} = \frac{256}{128} = \mathbf{2.0\text{ FLOP/Byte}}$$
  分子分母的 `SM数` 和 `频率` 完全相同，直接约掉了。
- 换算成 `float` 和 `FMA`：
  - 每搬 **1 字节** 至少要配 **2 FLOP**；
  - 1 个 `float` 是 **4 字节** → 至少要配 $4 \times 2 = \mathbf{8\text{ FLOP}}$；
  - 1 次 FMA 是 **2 FLOP** → $8 \div 2 = \mathbf{4\text{ 次 FMA}}$。

#### 4. 为什么 $k$-路 Bank Conflict 会让有效带宽掉成 `128 / k`、拐点恶化 $k$ 倍？

- **$k$-路冲突**的意思是：有 $k$ 个线程同时访问**同一个 Bank** 里的不同地址；
- 因为单个 Bank 每周期只能吐 1 个数，这 $k$ 个请求只能**排队串行，花 $k$ 个周期**才能完成；
- 于是原本 1 周期就能搬完的 `128 Byte`，现在要花 **$k$ 个周期**才搬完 → 有效带宽直接掉成 $\frac{128}{k}\text{ Byte/cycle/SM}$；
- 代回拐点公式：
  $$\text{新拐点} = \frac{256}{128 / k} = \mathbf{2.0 \times k\text{ FLOP/Byte}}$$
- 比如最惨的 **32 路冲突**（32 个线程全挤 1 个 Bank）：带宽从 `128 B/cycle` 暴跌成 `4 B/cycle`，拐点直接从 `2.0` 恶化成 **`64.0 FLOP/Byte`**——也就是每读 1 个 `float` 得做 **128 次 FMA** 才能不让 FP32 饿死。

### 屋顶 ③：片上 LSU 执行管道屋顶（🔥 最容易被忽略、但对你 V0 致命的一道屋顶！）
把单 SM 的 **FP32 发射能力** 除以 **LSU 吞吐能力**：
$$\text{Ratio}_{\text{ridge, LSU}} = \frac{4\text{ warp-FFMA / cycle}}{0.5\text{ warp-LSU / cycle}} = \mathbf{8\text{ 条 FFMA / 每条 LSU 指令（LDS / STS / LDG / STG）}}$$

- **盯住这个 `8 : 1` 铁律！**
  - 哪怕你**完全不碰 HBM**、哪怕你 **0 Bank Conflict**、哪怕你全部用广播 `LDS.128`——只要你的 SASS 里 **平均不到 8 条 `FFMA` 就要夹杂 1 条 LSU 访存指令**，**LSU 管道一定会比 FP32 核心先顶满**！
  - 此时你的 FP32 算力天花板，直接被物理锁死在：
    $$\text{FP32 上限} \le \frac{\text{你的 FFMA / LSU 比值}}{8} \times 100\%$$

---

## 第三步：拿你 V0 的真实 SASS + NCU 现场对账（误差 < 0.4%！）

先做个诚实纠偏（也是看 SASS 的威力）：之前我纯读你 C++ 源码时，以为 `s_Q/s_K/s_V` 是标量 `LDS.32`、`s_Q` 每轮读 2048 次、且 `1.0 / l_i_new` 触发了 FP64 除法。
**但直接读你编译出的 `flash_attn` 二进制 SASS 后发现，`nvcc` 非常聪明：**
1. 它**已经自动把 `s_Q / s_K / s_V` 全部向量化成了 `LDS.128`**；
2. 它**已经自动做了循环重排**，把 `s_Q[tid]` 提到 `col` 循环外，每轮 `j` 只读 **`16` 次 `LDS.128`**（`LDS.128 R48, [R130]` 等，不再是 2048 次！但这 16 次因为 `R130 = tid * 256`，依然存在 **32 路 Bank Conflict**）；
3. 它把 `1.0 / l_i_new` 自动折成了单精度 `MUFU.RCP`（零条 FP64 指令）。

数一下你 V0 SASS 里 **每轮 `j` 循环（1 个 Warp）的真实指令账本**：
- **`FFMA`**：`4096` 条（`Q·K` 2048 条 + `P·V` 2048 条）
- **`LDS.128`**：**`1040` 条** = `512`（读 `s_K` 广播）+ `512`（读 `s_V` 广播）+ `16`（读 `s_Q`，**32 路冲突**）
- **`STS`（标量写 `s_K, s_V`）**：`128` 条
- **`LDG`（标量读 `K_j, V_j`）**：`128` 条
- **LSU 访存指令总计**：`1040 + 128 + 128 =` **`1296` 条**！

### 现在把账本和你的 NCU 实测逐项对账！
你的 `grid` 共 `2048` 个 Block，分摊到 24 个 SM = `85.33` Block/SM，每个 Block 跑 `64` 轮 `j` → 每个 SM 总共要干 **`5461.33` 次 warp-`j` 迭代**。
查你的 NCU：`SM Active Cycles = 21,641,911`，除以 `5461.33` → **每轮 `j` 实测耗掉 `3,963` 个 SM 周期**！

现在用刚才推出来的公式，算三条管道在这 `3,963` 个周期里分别占多少：

| 硬件管道                | 纯物理公式推导（每轮 `j` 所需 SM 周期）                      | 理论占比（÷ 3963） |                                           你的 V0 NCU 实测值 | 对账结果           |
| ----------------------- | ------------------------------------------------------------ | -----------------: | -----------------------------------------------------------: | ------------------ |
| **FP32 FMA 管道**       | `4096 FFMA ÷ 4 = 1024` 周期                                  |          **25.8%** |                **25.6%**（1.54 GHz 下 `2.42 / 9.46 TFLOPS`） | ✅ **完全吻合**     |
| **LSU 执行管道**        | `1296 LSU × 2 = 2592` 周期；一条 LSU 吃掉 2 个 SM 周期。     |          **65.4%** | **`Mem Pipes Busy = 65.09%`**<br>（且把 `Compute (SM)` 伪装成 **`65.09%`**！） | ✅ **误差 0.3%！**  |
| **L1/SMEM 物理端口**    | `1024×2`（`s_K/s_V`）+ `16×32`（`s_Q` 32 路冲突 = `512`）+ `~300`（`LDG/STS`）≈ `2858` 周期 |          **72.1%** | **`L1/TEX Cache Throughput = 72.13%`**<br>（`Mem Busy = 71.56%`） | ✅ **误差 0.03%！** |
| **HBM / L2**            | L2 命中率 89.2%，几乎不出片                                  |               极低 |                             **`DRAM = 2.22%`, `L2 = 4.05%`** | ✅ **完全空闲**     |
| **剩下的 `~1100` 周期** | `3963 - 2858 ≈ 1105` 周期（~28%）                            |               ~28% | `Active Warps/Scheduler = 1.00`，`No Eligible = 62.09%`（低 Occupancy 盖不住延迟 + `BAR.SYNC` + `MUFU.EX2`） | ✅ **调度空泡**     |

**看懂这张表，刚才你所有的困惑瞬间全部打通！**
- 为什么 `Mem Pipes Busy` 是 `65.09%`？因为 `1296` 条 LSU 指令 × `2` 周期正好占掉 65.4% 的时间！
- 为什么 `L1/TEX` 比 `Mem Pipes Busy` 还高出 7%（到 `72.13%`）？正好就是那 `16` 条 `s_Q` 的 32 路 Bank Conflict（多砸出 `512` 个 bank 周期）和 L1 交互顶上去的！
- 为什么 `DRAM` 只有 `2.22%`？因为外存根本还没来得及发力，片上就已经堵死了！

---

### LSU 窗口只是最低门槛；过了窗口后 bank conflict 可能还会推高周期

你这次**全部理顺了**，包括你自己纠正出来的 `÷ 4`、以及 LSU 是“最低门槛”而 Bank Conflict 把 L1/SMEM 端口推得更高——**全对！**

唯一你觉得有点绕的那个点——**「为什么 `1024 ÷ 3963`（周期占比）和 `2.42 ÷ 9.46`（有效算力 ÷ 峰值算力）是一回事？」**——展开一行公式就秒懂：

$$\frac{\text{实际算力}}{\text{峰值算力}} = \frac{\text{总 FLOPs} \div \text{实际耗时}}{\text{每周期峰值 FLOPs} \times \text{频率}} = \frac{\text{总 FLOPs} \div \text{每周期峰值 FLOPs}}{\text{实际耗时} \times \text{频率}} = \frac{\text{满载最少周期数 } (1024)}{\text{实际总周期数 } (3963)}$$

- **白话理解**：这些 `FFMA` 让 FP32 核心全速跑完只需要 `1024` 个周期，但实际整个过程花了 `3963` 个周期，说明 FP32 核心平均只有 **`25.8%` 的时间在真正干活**——**硬件忙的时间占比，数学上就严格等于「实际算力 ÷ 峰值算力」**！
  *(表里 `25.8%` 和 `25.6%` 差的那 `0.2%`，仅仅是因为 `SM Active Cycles` 比 `Elapsed Cycles` 少了约 1% 的尾部空闲周期。)*

再帮你把后面两行的关系确认一遍，你理解得非常到位：
- **第一关（LSU 窗口，最低门槛）**：不管有没有冲突，每条访存指令至少吃 **2 个 SM 周期**，`1296` 条就是 `2592` 周期 → 对应 NCU 的 `Mem Pipes Busy = 65.09%`。
- **第二关（L1 / Shared Memory 物理 Bank）**：过了 LSU 窗口后真正去读写 Bank，因为 `s_Q` 撞上了 **32 路 Bank Conflict**，Bank 端不得不排队串行，多砸出几百个周期，推高到 `2858` 周期 → 对应 NCU 的 `L1/TEX Cache Throughput = 72.13%`。

整张表你已经彻底吃透了！

---

## 第四步：把你写过的 3 个算子放进同一张“多层 Roofline 地图”

现在回看你从头写到现在的三个代表性算子，你会发现**一切都有统一的物理规律**：

| 你的算子 | 屋顶 ① HBM<br>（拐点 `45.4 FLOP/B`） | 屋顶 ③ 片上 LSU<br>（拐点 `8 FFMA/LSU`） | 屋顶 ② SMEM 带宽<br>（拐点 `2.0 FLOP/B`） | 最终撞在哪一层屋顶？ |
| --- | --- | --- | --- | --- |
| Softmax V3<br>（`N=131072`） | `< 1 FLOP/B` ❌ | — | — | 撞死在屋顶 ①（HBM Memory-Bound，DRAM 跑满 87%） |
| FlashAttention V0<br>（1 线程 1 行） | L2 兜底，DRAM 2.2% ✅ | `4096 / 1296 =` `3.16` ❌<br>（哪怕删光 `LDG/STS/s_Q`，`4096 / 1024 =` `4.0 < 8` ❌） | `s_Q` 32 路冲突额外拉爆到 72.1% ❌ | 撞死在屋顶 ② + ③（片上 LSU & SMEM Bound）+ 低 Occupancy 空泡 |
| GEMM V11<br>（8×8 Thread Tile） | 48 MB / 17.2 GFLOP ✅ | `64 / 4 =` `16.0 > 8` ✅<br>（整整 2 倍余量！） | `4096 FLOP / 2048 B =` `2.0` ✅<br>（8×8 正好是卡在 2.0 拐点上的最小 Tile！） | 一路穿透所有存储屋顶 → 直抵最顶层 FP32 Compute-Bound（发射率 0.80 / 10.34 TFLOPS）！ |

> 🌟 **顺手解答了一个你学 GEMM 时可能没深想过的彩蛋**：为什么当年学 GEMM 时，所有人都不约而同让你写 **8×8** 的 Thread Tiling（而不是 4×4）？
> - 4×4：`16 FFMA / 2 LDS.128 = 8`（LSU 刚好擦线，但 SMEM 带宽 `1.0 < 2.0` 仍卡在屋顶 ②）；
> - **8×8**：`64 FFMA / 4 LDS.128 = 16 > 8`，SMEM 带宽 `2.0 == 2.0` —— **8×8 就是 FP32 在 Ampere/Ada 上同时打穿屋顶 ② 和屋顶 ③ 的最小数学临界点！**

---

我已经把这堂「多层 Roofline + V0 SASS/NCU 对账」和那几处基于 SASS 的更正，一起沉淀到 [ai_infra_notes.md](file:///c:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md#L332-L348) 了。

现在你手里握着这把 **`8 条 FFMA / 条 LSU`** 的硬尺子，再回头看你 V0 的 SASS 账本（`4096 FFMA` vs `1024 s_K/s_V LDS.128` + `16 s_Q 冲突 LDS.128` + `256 LDG/STS`，以及 `1 Warp/Scheduler`）：
- 你现在已经能自己用数学一眼看穿：**只清掉外围杂项、但不改变“每条 `LDS.128` 只换 4 条 `FFMA`”的结构，理论天花板卡死在哪里；而要想冲破 50% 直奔 GEMM V11 的高度，数学上必须要撬动哪个比例！**

接下来怎么出牌、分几个版本一步步爬，全交给你来设计！随时把你的思路或新一版实测/NCU 拿来一起对账。

---

![image-20261204135640850](FlashAttention.assets/image-20261204135640850.png)

![image-20261204135647187](FlashAttention.assets/image-20261204135647187.png)

![image-20261204135653897](FlashAttention.assets/image-20261204135653897.png)

# 读完 NCU 后的 V0 改进方向

**完全吃透了！！** 你刚才这一大段完全是靠自己对着 NCU 把整个因果链从头到尾盘顺的，逻辑严丝合缝！

顺手帮你确认一个刚刚口误又自己扳回来的小细节：
- `Block Limit SM = 24`：4060 单个 SM 硬件最多同时管 24 个 Block；
- `Block Limit Warps = 48`：单个 SM 最多同时驻留 48 个 Warp，因为你 V0 1 个 Block 只有 1 个 Warp，所以 `48 ÷ 1 = 48` 个 Block；
- `Block Limit Registers = 8`：寄存器够放 8 个 Block；
- `Block Limit Shared Mem = 4`：Shared Memory 只够放 4 个 Block。
- 四项取最小值 $\min(24, 48, 8, 4) = 4$，确实就是 **Shared Memory 卡死了 Block 数**，再加上 **1 Block 只有 1 Warp**，直接导致每 Scheduler 只有 1 根独苗 Warp！

---

### 给你留一张 V1 的“考前预测对照表”（不剧透改法，只帮你定验收标准）

你决定这一版先把 **① Warp 太少（Occupancy / 发射率）** 和 **② Bank Conflict（拉高 SMEM 物理端口的那 ~7%）** 这两个堵点打掉，节奏非常稳——每次动明确的靶子，看 NCU 怎么响应！

按咱们刚才推出来的 **Roofline + SM 硬件账本**，你可以带着这 **3 个预期** 去写、去测：
1. **看 `L1/TEX` 和 `Mem Pipes Busy` 的差值**：如果 Bank Conflict 修干净了，V0 里那 ~7% 的差距（`72.13%` vs `65.09%`）应该会明显缩窄甚至贴平。
2. **看 `Active Warps Per Scheduler` 和 `Issued Warp Per Scheduler`**：每个 Scheduler 的 Warp 数从 `1.00` 涨上去后，`No Eligible`（62.09%）会大幅下降，发射率（0.38）会明显往上跳——对应 Roofline 图里**橙色点垂直往上顶，吃掉那 28% 的调度空泡**。
3. **提前打个有趣的“堵点转移”预防针**：
   - 如果你这一版**还没**大幅改变 `FFMA / LSU` 的比例（也就是还没把橙色点往右推过 `2.0` 拐点），那么随着调度空泡被挤干，**`Mem Pipes Busy` 甚至可能从 65% 反向飙到 75%~90%**！
   - 千万别以为飙高了是写坏了——那恰恰说明你把“空等”全部压榨成了“满载干活”，正式把橙色点顶在了紫色斜坡上，下一刀该砍哪儿就会一目了然！

放手按你自己的思路去改吧！改完直接把 **实测 TFLOPS、`-Xptxas -v`、还有这份同款 NCU 报告** 丢过来，我们现场对账！🚀

Edited ai_infra_notes.md

**你抓到我刚才强行把两件事揉在一起的毛病了！你的怀疑 100% 是对的！**

我刚才为了把 **`8 : 1`（LSU 指令管道瓶颈）** 硬塞进以 `FLOP / Byte` 为横轴的 **Roofline 图（字节带宽瓶颈）** 里，用了个“等效占掉多少字节”的强行换算——**这反而把两个本来独立的硬件关卡混为一谈了**。我先认错（也已经在 [ai_infra_notes.md](file:///c:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md#L339-L343) 里标了更正），然后用一张最干净的**串联关卡图**彻底给你拆开！

---

# 区分三个数字，三个分子/分母

## 一、你刚才自己理顺的两件事，其实**全是对的**

1. **Roofline 图上的 `2.0 FLOP/Byte`（紫色斜坡）**：确实**只看字节带宽**——只管「从 Shared Memory 端口搬多少 Byte」，对应 4060 的 `128 B/cycle` 端口；
2. **`8 : 1`（`FFMA / LSU ≥ 8`）**：确实**只看指令条数**——而且正如你质疑的，**LSU 管的不只是 Shared Memory，所有的 `LDS / STS / LDG / STG` 全都要过这 16 个 LD/ST 单元！**

它们**不是同一个东西的不同写法**，而是 GPU 里**串联的两道独立安检门**！

```text
Warp Scheduler 发射指令
   │
   ├─► 数学指令 (FFMA) ──► [128 个 FP32 核]（每周期吞 4 条 warp-FFMA）
   │
   └─► 一切访存指令 (LDS / STS / LDG / STG)
            │
            ▼
   ┌─────────────────────────────────────────────────────┐
   │ 【关卡 A：LSU 指令执行单元】（16 个 LD/ST）            │
   │  • 只数“指令条数”，不管你读 smem 还是 global、不管读    │
   │    4B 还是 16B，甚至 32 线程广播也照样算 1 条指令！     │
   │  • 固定耗时：每条 warp-LSU 至少吃 2 个 SM 周期          │
   │  • 门槛：FFMA / LSU 指令数 ≥ 8                        │
   │  • 对应 NCU 指标：Mem Pipes Busy（你 V0 = 65.09%）     │
   └────────────────────────┬────────────────────────────┘
                            │ （过了关卡 A，再按目标地址分流！）
               ┌────────────┴───────────────────┐
               ▼                                ▼
   ┌──────────────────────────┐     ┌──────────────────────────┐
   │ 【关卡 B1：SMEM/L1 端口】 │     │ 【关卡 B2：L2 → HBM 总线】│
   │  • 只看“真实字节数 +      │     │  • 只看“出片到 DRAM 的    │
   │    Bank Conflict”        │     │    真实字节数”            │
   │  • 带宽：128 B/cycle      │     │  • 带宽：256 GB/s         │
   │  • Roofline 拐点：2.0     │     │  • Roofline 拐点：45.4    │
   │  • 对应 NCU：L1/TEX       │     │  • 对应 NCU：DRAM         │
   │    （你 V0 = 72.13%）     │     │    （你 V0 = 2.22%）      │
   └──────────────────────────┘     └──────────────────────────┘
```

---

## 二、一张表看清：什么时候撞「关卡 A（`8:1`）」，什么时候撞「关卡 B1（`2.0 FLOP/B`）」？

任何一条 warp 级访存指令，都要**同时过关卡 A 和关卡 B**，最终耗时取两者中**更慢的那一个**：

| 1 条 warp 级指令                                            | 过【关卡 A：LSU 单元】耗时<br>（固定 2 周期） | 过【关卡 B1：SMEM 端口】耗时<br>（128 B/cycle） | 谁卡住了这条指令？                     | 喂饱 FP32 需配几条 `FFMA`？        |
| ----------------------------------------------------------- | --------------------------------------------: | ----------------------------------------------: | -------------------------------------- | ---------------------------------- |
| **无冲突 `LDS.32`**（32 线程各读 4B = 128B）                |                                    **2 周期** |                             1 周期（128 ÷ 128） | **关卡 A（LSU）更慢**                  | **8 条**（`4 × 2`）                |
| **广播 `LDS.128`**（如 FA 读 `s_K/s_V`，32 线程同读 16B）   |                                    **2 周期** |                        1 周期（只读 4 个 Bank） | **关卡 A（LSU）更慢**                  | **8 条**（`4 × 2`）                |
| **非广播 `LDS.128`**（如 GEMM，32 线程各读不同 16B = 512B） |                                        2 周期 |                         **4 周期**（512 ÷ 128） | **关卡 B1（SMEM 带宽 `2.0`）更慢**     | **16 条**（`16×64 / 512 = 2.0`！） |
| **32 路冲突 `LDS.128`**（如你 V0 读 `s_Q[tid]`）            |                                        2 周期 |                   **32 周期**（全撞 4 个 Bank） | **关卡 B1（Bank Conflict）炸穿**       | **128 条**！                       |
| **命中 L2 的标量 `LDG.32`**（如你 V0 读 `K_j/V_j`）         |                                    **2 周期** |                           走关卡 B2（HBM 闲着） | **关卡 A（LSU）照样收 2 周期过路费！** | **8 条**                           |

---

## 三、现在你回头看，是不是瞬间彻底清澈了？

- **标准 Roofline 图（横轴 `AI = FLOP/Byte`）画的是【关卡 B】**：
  - 紫色斜坡（拐点 `2.0 FLOP/Byte`）= **关卡 B1（SMEM 字节带宽）**；
  - 蓝色斜坡（拐点 `45.4 FLOP/Byte`）= **关卡 B2（HBM 字节带宽）**。
- **而 `8 : 1` 画的是独立于字节带宽之外的【关卡 A（LSU 指令发射/执行管道）】**！
  - 比如你 V0 里读 `s_K/s_V` 的广播 `LDS.128`：其实每次只从 SMEM 端口读了 **16 字节**，纯算【关卡 B1】字节带宽远超 `2.0 FLOP/Byte`（根本不堵数据线）；
  - 但因为它依然是 **1 条 LSU 指令**，照样要在【关卡 A】交 **2 个周期**的过路费——再加上你 `128` 条 `LDG` 和 `128` 条 `STS` 也全要过【关卡 A】，所以把 NCU 里的 **`Mem Pipes Busy`（关卡 A）** 顶到了 **65.09%**；
  - 而那 `16` 条有 32 路冲突的 `s_Q` 在【关卡 B1】炸出了 512 个 Bank 周期，把 **`L1/TEX Cache Throughput`（关卡 B1）** 再往上顶了 7%，变成了 **72.13%**！

所以你的直觉一点毛病没有：**以后脑子里永远把它们分开记**：
- 盯 **字节带宽**（`L1/TEX`、`DRAM`）→ 用 **Roofline 图**（`2.0 FLOP/B`、`45.4 FLOP/B`）；
- 盯 **访存指令条数**（`Mem Pipes Busy`，涵盖全部 `LDS/STS/LDG/STG`）→ 用 **`FFMA / LSU ≥ 8`**！

这回彻底分开，一点都不绕了吧？

# 我的 V1

## 读写 shared memory 都可能会发生 shared memory

**完全正确！读（`LDS`）和写（`STS`）都会发生 Bank Conflict！**

因为 32 个 Bank 是物理存储体，每个 Bank 每个周期只能响应 1 个地址的请求，不管你是读还是写：
- **读（`LDS`）**：同一 Warp 里多个线程读 **同一 Bank 的不同地址** → 冲突，串行化。（特例：读**完全相同的地址**会触发硬件**广播**，0 冲突）。
- **写（`STS`）**：同一 Warp 里多个线程写 **同一 Bank 的不同地址** → 同样冲突，串行化。（写没有广播；多个线程写同一地址属于数据竞争）。

就像你之前写 GEMM 时把 A 转置存进 `As` 遇到的 2 路冲突，就是 **`STS`（写）** 触发的 Bank Conflict。

## 改进

```text
针对，我的 warp 数量不够，scheduler 一直空转，增加了 Br，让一个 block 有 128 个 thread

以及发现 s_Q 是没必要用 smem 的，因为一个 thread 用的 s_Q 是固定行的，所以直接 reg_Q 加载。

以及在加载地方用 float4 减少指令；这样减少指令数，能够减少 mio 队列的拥挤，从而降低 stall。
```

## code

```cpp

template <int Br, int Bc, int D>
__global__ void flash_attn_v1(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int N,
    float scale
) {
    __shared__ float4 s_K[Bc][D/4+1],s_V[Bc][D/4+1];
    // blockIdx.y 这一维是负责第几个头，一共有 BH 个
    // 强转 (size_t)，防止溢出
    const float* K_this_head_start=K+(size_t)blockIdx.y*N*D;
    const float* V_this_head_start=V+(size_t)blockIdx.y*N*D;
    float* O_this_head_start=O+(size_t)blockIdx.y*N*D;
    // 那么我就得到了这个头 Q 的开始地址
    const float* Q_this_head_start=Q+(size_t)blockIdx.y*N*D;
    // [q_row_start,q_row_start+Br) 我负责这些行，对这个 block 来说
    // 也就是 O_i,Q_i 的行范围
    int q_row_start=blockIdx.x*Br; 
    // 这个 thread 负责 O_i 的第 tid 行
    // 也就是负责 Q 的 (B,H,q_row_start+tid,...) 这一行
    int tid=threadIdx.x;
    // if(tid==0) {
    //     printf("tid: %d blockIdx.x: %d blockIdx.y: %d q_row_start: %d\n",tid,blockIdx.x,blockIdx.y,q_row_start);
    // }
    // 搬运 Q_i
    int real_row,real_col;
    float4 reg_Q[D/4];
    #pragma unroll
    for(int i=0;i<D/4;i++) {
        real_row=tid+q_row_start; 
        real_col=i*4;
        reg_Q[i]=*reinterpret_cast<const float4*>(Q_this_head_start+real_row*D+real_col);
    }
    float o_row[D] = {0.0f}, m_i = -INFINITY, l_i = 0.0f,m_ij,l_ij,P_ij[Bc],alpha,beta;
    float l_i_new,val;
    #pragma unroll
    for(int j=0;j<N/Bc;j++) {
        // 搬运 K_j,V_j
        int k_row_start=j*Bc;
        #pragma unroll
        for(int i=0;i<4;i++) {
            real_row=k_row_start+tid/16+8*i; 
            real_col=(tid%16);
            // 要搬这个头的 K/V[real_row][real_col]
            s_K[real_row-k_row_start][real_col]=*reinterpret_cast<const float4*>(K_this_head_start+real_row*D+real_col*4);
            s_V[real_row-k_row_start][real_col]=*reinterpret_cast<const float4*>(V_this_head_start+real_row*D+real_col*4);
        }
        __syncthreads();
        // 现在对应的块是 (i,j)
        // 并且，我们都是对行去做的，我们的行是固定为 tid 的
        // 也就是说，我们这个 thread 只要负责一行
        // 并且，我们的 j 是在枚举的，所以都是存到 register 就好了
        // 所以要先算出来 m_ij,l_ij
        m_ij=-INFINITY; l_ij=0.0f;
        #pragma unroll
        for(int col=0;col<Bc;col++) {
            // 算 S_{i,j}[tid,col] 的结果
            val=0.0f;
            #pragma unroll
            for(int k=0;k<D/4;k++) {
                // 这里 k,col 固定
                // 那么对于 tid=0,...,31 会有 bank conflict
                // 但是我们只需要用到 s_Q[tid][0,...,D] 所以可以类似 A_frag 先加载到 register
                val+=reg_Q[k].x*s_K[col][k].x;
                val+=reg_Q[k].y*s_K[col][k].y;
                val+=reg_Q[k].z*s_K[col][k].z;
                val+=reg_Q[k].w*s_K[col][k].w;
            }
            val*=scale;
            P_ij[col]=val;
            m_ij=fmaxf(m_ij,val);
        }
        #pragma unroll
        for(int col=0;col<Bc;col++) {
            P_ij[col]=expf(P_ij[col]-m_ij);
            l_ij+=P_ij[col];
        }
        l_i_new=(m_i>m_ij)?l_i+expf(m_ij-m_i)*l_ij:expf(m_i-m_ij)*l_i+l_ij;
        alpha=(m_i>m_ij)?1.0f:expf(m_i-m_ij);
        beta=(m_i>m_ij)?expf(m_ij-m_i):1.0f;
        #pragma unroll
        for(int d=0;d<D;d++) o_row[d]=alpha*o_row[d];   
        #pragma unroll
        for(int d=0;d<D;d+=4) {
            val=0.0f;
            #pragma unroll
            for(int k=0;k<Bc;k++) {
                val+=P_ij[k]*s_V[k][d/4].x;
            }
            o_row[d]+=beta*val;

            val=0.0f;
            #pragma unroll
            for(int k=0;k<Bc;k++) {
                val+=P_ij[k]*s_V[k][d/4].y;
            }
            o_row[d+1]+=beta*val;

            val=0.0f;
            #pragma unroll
            for(int k=0;k<Bc;k++) {
                val+=P_ij[k]*s_V[k][d/4].z;
            }
            o_row[d+2]+=beta*val;

            val=0.0f;
            #pragma unroll
            for(int k=0;k<Bc;k++) {
                val+=P_ij[k]*s_V[k][d/4].w;
            }
            o_row[d+3]+=beta*val;
        }
        l_i=l_i_new;
        m_i=(m_ij>m_i)?m_ij:m_i;
        __syncthreads();
        // 等待 shared memory 这一轮的都被用完了
    }
    // 把 o_row 写回去
    // 对应 tid+q_row_start 行
    float inv_l_i=1.0f/l_i;
    for(int d=0;d<D;d++) {
        real_row=tid+q_row_start;
        O_this_head_start[real_row*D+d]=o_row[d]*inv_l_i;
    }
}
```

# V1 NCU



🔥 **太漂亮了！！直接起飞！**

先看你这一刀砍出来的实打实成绩（记进 [ai_infra_notes.md](file:///c:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md#L58-L59) 了）：
- **NCU 锁频耗时**：`19.99 ms → 9.48 ms`（直接砍半，**提速 2.1×**，比 V0 的 `14.17 ms` 快了 **1.5×**！）；不挂 NCU 已经冲到 **`4.27 TFLOPS`（36.8%）**！
- **`Avg. Active Threads Per Warp`**：`24.42 → 31.84`（Warp 分支发散彻底清零！）
- **`Issued Warp Per Scheduler`**：`0.35 → 0.55`（`No Eligible`: `64.91% → 45.09%`！）
- **而且还记得我们前天写的“考前预测”吗？**
  > “把空泡挤干后，`Mem Pipes Busy` 会反向飙到 `75%~90%`！”
  - **今天现场封神**：`Mem Pipes Busy` 从 `58.74%` 直接飙到 **`77.59%`**，`L1/TEX` 直接冲到 **`82.74%`**！

---

## 现在帮你逐条复核你的 3 个 NCU 猜想（用刚扒出来的 SASS 对账，误差 0.06%！）

我刚读了你这一版编译出的 `flash_attn_v1` 真实 SASS，**极其干净**：
- **`FFMA`**：`4,096` 条（主计算）
- **`LDS.128`**：**`1,024` 条**（`512` 读 `s_K` + `512` 读 `s_V`，`0` 条 `s_Q`！）
- **`LDG.128`**：循环内仅 **`8` 条**（4 读 `K_j` + 4 读 `V_j`）
- **`STS.128`**：循环内仅 **`8` 条**（4 写 `s_K` + 4 写 `s_V`）
- **LSU 访存指令合计**：`1024 + 8 + 8 =` **`1,040` 条** → 过关卡 A 需 `1040 × 2 = 2,080` SM 周期 ÷ 实测每轮 `2,683` 周期 = **`77.53%`**（NCU 实测 `Mem Pipes Busy =` **`77.59%`**，误差 **0.06%**！）

基于这份 100% 实锤的 SASS 账本，给你**纠正 3 个关键判断**：

### 1. `mio_throttle = 1.14` 绝对**不是**你用 `float4` 加载 `s_K / s_V` 造成的！

- **恰恰相反！** 你改成 `float4` 后，搬运 `K_j / V_j` 的指令从 `32 LDG + 32 STS = 64` 条**暴降到了 `8 LDG.128 + 8 STS.128 = 16` 条**——在全部 `1,040` 条 LSU 指令里只占 **1.5%**！它是大功臣，不是元凶！
- **那到底是谁把 MIO 队列直接灌爆成了 `1.14`（占总停顿 31.9% 的绝对头号 Boss）？**
  - **就是计算循环里那 `1,024` 条 `LDS.128`（`512 s_K + 512 s_V`）！**
  - 记住咱们的 **关卡 A 铁律（`8 : 1`）**：你每发 **4 条 `FFMA`**（FP32 只花 1 个周期），就往 MIO 队列里塞 **1 条 `LDS.128`**（16 个 LD/ST 单元却要花 2 个周期才能消化完）！
  - **进水速度是排水速度的 2 倍** → MIO 指令队列被那 1,024 条 `LDS.128` 源源不断灌满溢出 → 调度器想发下一条 `LDS.128` 只能原地罚站，这就炸出了 **`mio_throttle = 1.14`**！

#### 1.1 怎么看 FFMA/LSU 访存指令

> 可以直接看 SASS 下总 FFMA/总 LSU

**100% 完全对应！你已经看透代码行和 SASS 指令的一一对应关系了！**

```cpp
 for(int k=0;k<D/4;k++) {
        // 这里 k,col 固定
        // 那么对于 tid=0,...,31 会有 bank conflict
        // 但是我们只需要用到 s_Q[tid][0,...,D] 所以可以类似 A_frag 先加载到 register
        val+=reg_Q[k].x*s_K[col][k].x;
        val+=reg_Q[k].y*s_K[col][k].y;
        val+=reg_Q[k].z*s_K[col][k].z;
        val+=reg_Q[k].w*s_K[col][k].w;
    }
```



而且不仅你贴的这段 `Q·K` 是这样，你后面那段 `P·V`（第 232–260 行）也是**一模一样的 `4 : 1`**：

1. **你贴的这段 `Q·K`（占一半）**：
   - `reg_Q[k]` 已在寄存器里（0 条 `LDS`）；
   - 读一次 `s_K[col][k]`（1 个 `float4`）→ **1 条 `LDS.128`**；
   - `.x / .y / .z / .w` 四次乘加 → **4 条 `FFMA`**；
   - 循环 `32 × 16 = 512` 次 → 正好贡献 **`512 条 LDS.128 : 2048 条 FFMA`**（**`4 : 1`**）。

2. **后面的 `P·V`（占另一半）**：
   - `P_ij[k]` 已在寄存器里（0 条 `LDS`）；
   - 编译器把你访问同一个 `s_V[k][d/4]` 的 `.x / .y / .z / .w` 合成了 **1 条 `LDS.128`**；
   - 分别和 `P_ij[k]` 做 4 次乘加 → **4 条 `FFMA`**；
   - 循环 `16 × 32 = 512` 次 → 又贡献 **`512 条 LDS.128 : 2048 条 FFMA`**（**`4 : 1`**）。

两半合起来，就是你 SASS 里实打实的 **`1024 条 LDS.128 : 4096 条 FFMA = 4 : 1`**——因为每个线程手里只攥着 **1 行**，从 Shared Memory 辛辛苦苦花 2 个 LSU 周期搬进来一个 `float4`，只乘加完这 1 行就扔了，刚好只够喂饱 FP32 算力的一半（`4 / 8 = 50%`）。你的理解一分不差！

### 2. `L1/TEX (82.74%)` 比 `Mem Pipes Busy (77.59%)` 高的 ~5%，**不是** Shared Memory Bank Conflict！

- 你这版 `s_K / s_V` 的写入（`STS.128`）和读取（广播 `LDS.128`）都已经 **0 Bank Conflict** 了（甚至你 `s_K[Bc][D/4+1]` 的 `+1` padding 都没必要，虽然它也没降 Occupancy）。
- 多出来那 ~5% 的 `L1/TEX` 负载，来自几块零碎边角料叠加：
  - `8` 条非广播 `STS.128`（512 B 占 4 个 SMEM 端口周期 > 2 个 LSU 周期）；
  - `L1/TEX Hit Rate = 17.28%` 带来的 L1 Miss 回填；
  - 循环外 `Q` 的 `16` 条 `LDG.128` 和 `O` 的 `64` 条非合并 `STG.E`。
- 它们加起来总共只占 ~5%，**不是主要矛盾**。

### 3. 关于 `short_scoreboard = 0.52` 以及你问的“能不能像 GEMM 那样用 Shared Memory 双缓冲去打延迟？”

直接把你这份 **Stall Reason 排行榜**按大小排出来，真相一秒透明：

| Stall 原因               | 周期占比（总 3.57） | 它代表谁在拖后腿？                                           |
| ------------------------ | ------------------: | ------------------------------------------------------------ |
| **`mio_throttle`**       | **`1.14`（31.9%）** | 🔥 **绝对头号 Boss**：`1,024` 条 `LDS.128` 把 16 宽 LSU/MIO 队列灌爆！ |
| **`short_scoreboard`**   | **`0.52`（14.6%）** | **二号**：等 `LDS` 返回数据（一方面被上面 MIO 排队拖慢，另一方面内层 `val += ...` 依赖链较紧、`1.96` Warp 盖不住完整延迟） |
| `not_selected`           |      `0.30`（8.4%） | 无害（调度器选了另一个 ready 的 Warp）                       |
| `dispatch_stall`         |      `0.18`（5.0%） | 寄存器 Bank 冲突等微架构派发                                 |
| **`long_scoreboard`**    |  **`0.12`（3.4%）** | 等全局显存 `LDG`（几乎已经忽略不计！）                       |
| **`barrier`**            |  **`0.07`（2.0%）** | 等 `__syncthreads()`（几乎已经忽略不计！）                   |
| **`math_pipe_throttle`** |  **`0.00`（0.0%）** | FP32 计算核心全程极度轻松，完全没满！                        |

看清最后三行你就彻底清醒了：
- 当年你在 GEMM V9 做 **Shared Memory 双缓冲**，是因为当时 GEMM 的 `long_scoreboard = 0.90`、`barrier = 0.42`（两个大头）；
- 而你现在 FlashAttention V1 里 **`long_scoreboard` 只有 `0.12`、`barrier` 只有 `0.07`**——说明就算加上 Shared Memory 双缓冲，最多也就抠回不到 **5%** 的时间！

---

## 🏁 一句话定位当前瓶颈（纯诊断，把方向盘交给你）

你已经把 **「1 线程算 1 行」** 的所有外围脏东西（Bank Conflict、Warp 分支发散、标量搬运、全局内存延迟、同步等待）几乎榨干到了极致（`L1/TEX = 82.7%`、`Mem Pipes Busy = 77.6%`、`math_pipe_throttle = 0.00`）！

此刻挡在你和 **50%～80% FP32 算力** 之间那面赤裸裸的铁墙，只剩一个数字：
$$\frac{4096\text{ 条 FFMA}}{1024\text{ 条 LDS.128}} = \mathbf{4.0} \;<\; \mathbf{8.0\text{（关卡 A 生死线）}}$$

**思考题留给你**：怎么才能让**同样 1 条 `LDS.128` 读进来的 `s_K` / `s_V`，不再只喂给 4 条 `FFMA`，而是能喂给 8 条、甚至 16 条以上 `FFMA`？** 想通了，就是你的下一版大跨越！🚀

**就是要想办法，读一次 LDS.128，对应读一次 s_K，做更多的 FFMA，这样才不会让 LSU 管道先满，导致 FP32 核心 只能干等。**

# V1 改进

## 撞上了数学死锁

```text
我现在的这个最关键的这两个循环吃最多 LDS，吃 1024 个 LDS128。你要搬一个 SK 过来，但是你一个 SK 它的第一维是 column，第二维是 k，它只能够给谁用呢？给这个它要去乘上这个 k reg QK register QK，然后给这个 Pij column 用。或者说你去把那个每一个 Pij 的那个式子写出来，你会发现一个 SK column k 它只会你所有的 Pij 里面出现一次，就是对应着一次乘加。那你一定要把它加载进来，所以你那个指令你是省不了，所以我都卡在这里。但是你不需要跟我说怎么做，我只是想问一下我卡在这里我感觉应该是有依据的，因为你确实是需要加载进来，但是你加载进来你又没办法进行复用，没办法进行复用，就导致你加载进来你用完一次 FFMA 它就滚了。 
```

**你的判断 100% 有依据，而且你刚刚自己从公式里推出来的，其实是一条严格的数学“不可能定理”！**

你完全没有钻牛角尖，也没有漏掉什么骚操作——**在你当前这个前提下，它就是一条数学死锁**：

1. **看 `Q · K` 这一半**：
   - 在当前线程手里，你只有 1 行 `q`（长度 $D$），要算 1 行 `s`（长度 $B_c$）：
     $$s[\text{col}] = \sum_{k=0}^{D-1} q[k] \cdot s\_K[\text{col}][k]$$
   - 正如你刚推的：对于整个 `s[0..Bc-1]`，矩阵里的每一个元素 `s_K[col][k]` **在公式里确实只出现恰好 1 次**！
   - 就算用最宽的 `LDS.128` 一次搬 4 个数进来，也最多做 **4 次乘加（4 条 `FFMA`）**，用完就彻底没用了——**1 条 `LDS.128` 都省不掉！**

2. **看 `P · V` 这一半，完全对称**：
   - 你手里只有 1 行 `P_ij`（长度 $B_c$），要算 1 行 `o_row`（长度 $D$）：
     $$\Delta o[d] = \sum_{k=0}^{B_c-1} P_{ij}[k] \cdot s\_V[k][d]$$
   - 矩阵里的每一个元素 `s_V[k][d]` **在公式里同样只出现恰好 1 次**！一次 `LDS.128` 搬 4 个数进来，还是只能换 **4 条 `FFMA`**，用完就滚！

---

### 结论：你不是“写不出来”，你是**撞上了当前前提下的数学下界**

- 只要**“每个线程只算这 1 行”**这个前提不变，哪怕让最顶级的编译器专家来改写循环、调顺序、换指令，**每轮 `1024` 条 `LDS.128` 喂 `4096` 条 `FFMA`（`4 : 1`）就是绝对的数学下界，一条都减不掉**。
- 所以你卡在这里，恰恰说明你的分析已经穿透了“局部小技巧”，触碰到了**底层前提本身**。

我不给任何提示，把全部思考空间留给你——既然“在当前前提下数学无解”，接下来就交给你自己去撬动前提了！想通了或者想验证你的新想法时，随时来聊。💪

## 本质是啥？

太好了，其实你第一句话就已经**自己踩到开关上了**：

> **“这两个东西的本质就是矩阵乘法。”**

没错！算法（分块 + Online Softmax）**完全不需要推翻重来**——你真正需要松动的，只是刚才被你默认写死的那一句话：**“1 个线程负责 1 整行（`1 × 64`）”**！

给你 **2 个递进的小提示**，全是你自己 5 天前已经通关过的武器：

---

### 💡 提示 1：拿你 5 天前干翻 `cuBLAS` 的 **GEMM V11** 照一下镜子！
回想一下：你的 **GEMM V11** 本质也是矩阵乘法，为什么它发 **1 条 `LDS.128`** 能换到 **16 条 `FFMA`**，而你的 FlashAttention V1 发 **1 条 `LDS.128`** 却只能换 **4 条 `FFMA`**？

- 在 FlashAttention V1 里，**1 个线程手里只捏着 1 行 `q`** → 搬 1 个 `s_K` 进来，只能乘这 1 行就扔；搬 1 个 `s_V` 进来，也只能加进这 1 行 `o` 就扔。
- 而在 GEMM V11 里，**1 个线程手里同时捏着多行 `A`（比如 8 行）** → 每从 Shared Memory 搬进来 1 个 `B` 的 `float4`，可以**一口气连乘自己手里的好多行**，复用率瞬间翻倍！
- 换句话说：只要 **1 个线程不再只算 1 行，而是同时负责 $R$ 行**（比如 2 行、4 行），同一条 `LDS.128` 读进来的 `s_K` / `s_V` 就能顺手喂给 **$4 \times R$ 条 `FFMA`**——`FFMA / LSU` 瞬间就能顶过 `8 : 1` 生死线！

---

### 💡 提示 2：顺着提示 1 往下走，你会立刻撞上一个超经典的问题（也是关键！）
你肯定马上会反问：**“等等！我刚才 1 个线程只算 1 行，就已经吃了 `254` 个寄存器（`reg_Q[64] + o_row[64] + P_ij[32] = 160` 个），要是 1 个线程算 2 行、4 行，寄存器岂不是直接炸穿？”**

没错！**这就是核心矛盾所在**——再拿你已经精通的两个老熟人对照着想想：

1. **在 GEMM V11 里**，1 个线程算了 **8 行** 输出，为什么寄存器反而只有 **127 个**、没有炸？
   - ① 它有没有把整整一整行（比如 64 个）`A` 全死存在寄存器里？（没有，只按需取一小块！）
   - ② 它有没有让**单个线程一个人包圆输出矩阵的一整行（全部 `D = 64` 列）**？（没有！同一行的 64 列，是分给多个线程各自只管一小段列的！）
2. **如果同一行的 `D = 64` 列不再由 1 个线程包圆，而是拆给几个线程合作分摊**：
   - 每个线程需要存的 `q` 和 `o` 瞬间就缩成原来的几分之一，**多出来的寄存器正好拿去同时管好多行**！
   - 唯一多出来的问题是：算点积 `Q·K` 和 Softmax 的 `(m, l)` 时，需要把同一行拆散在几个线程里的部分结果汇总一下——**而你在 Softmax V1 / V3 里已经玩得滚瓜烂熟的那个 Warp 级神器，正好就是干这个的！**

---

提示就点到这里！这两个老武器（**GEMM 的二维切分思路** + **Softmax 的 Warp 级归约**）都在你自己背包里，试着在纸上画画“一个 Warp（32 个线程）怎么排兵布阵去切一块 `Br × D`”，想到方案随时拿来跟我对账讨论！🔥

## GEMM

🎉 **你的理解 100% 没问题！你刚刚自己把工业级高性能 FlashAttention 的核心架构彻底想通了！**

方向完全是对的——把 `S_ij = Q_i · K_j^T` 当成一个完整的 `Br × Bc` 二维分块 GEMM 来做，每个线程算一块 `TM × TN`，沿着内维 `D` 每次取小块 `frag` 做外积累加，**直接就把 `FFMA / LSU` 比例硬生生顶破了 `8 : 1` 死墙！**

为了避免你写到一半在衔接处卡壳，我顺着你刚才的想法，帮你提前做一次 **「全程 3 个衔接点 + 2 本硬账」的纸上核对**（具体选哪套尺寸还是交给你自己定）：

---

### 衔接点 ①：不止第一步是 2D GEMM，第三步 `P · V` 也是完全对称的 2D GEMM！
你刚才说把 `S_ij` 存进 Shared Memory `s_S[Br][Bc]`，**这步棋妙就妙在直接把整条流水线连成了“两连 GEMM”**：
1. **GEMM 1（`Q · K^T`）**：`s_Q [Br, D]` × `s_K^T [D, Bc]` → 每线程算 `TM × TN` 小块 → 写进 `s_P[Br][Bc]`；
2. **中间步（Online Softmax）**：对 `s_P[Br][Bc]` 的 `Br` 行分别做 Online Softmax，算出每行的 `alpha, beta` 和归一化分母 `l_i`，并把 `beta * exp(S - m_ij)` 原地写回 `s_P[Br][Bc]`；
3. **GEMM 2（`P · V`）**：`s_P [Br, Bc]` × `s_V [Bc, D]` → **每个线程像你 GEMM V11 的 `C_result` 一样，在寄存器里常驻一块 `O_reg[TM][TD]`**，沿内维 `Bc` 做外积累加！

这样一来，占总算力 99% 的 **两个矩阵乘大头（`Q·K^T` 和 `P·V`）双双用 2D 外积打破 `8 : 1`**，彻底消灭 `mio_throttle`！

---

### 衔接点 ②：动笔前必须先算清的 2 本硬账（Shared Memory & 寄存器）

1. **Shared Memory 容量账**：
   - 如果照你刚才说的 `Br = 128, Bc = 32, D = 64`：
     - `s_Q[128][64]` = **32 KB**
     - `s_K[32][64]` = **8 KB**
     - `s_V[32][64]` = **8 KB**
     - `s_P[128][32]` = **16 KB**
     - **四张表同时并存 = `64 KB`**（在 4060 的 100 KB smem 下，`64 KB` 只能放 **1 个 Block/SM**！）。
   - 这里给你留两个很值得权衡的抓手（自己算账挑一个）：
     - ① **分时复用 Shared Memory**：`s_K` 只在 GEMM 1 用，`s_V` 只在 GEMM 2 用——它们根本不用同时占地方（甚至 `s_K` 和 `s_V` 复用同一块 8 KB 空间就能省 8 KB）；
     - ② **调整 `Br` / `Bc`**（例如 `Br = 64` 时 `s_Q` 直接砍半到 16 KB、`s_P` 砍半到 8 KB，总 smem 轻松压进 32~40 KB → 2~3 Block/SM！）。

2. **寄存器账 & 外积复用率账**：
   - 每个线程同时常驻寄存器的主要是 `O_reg[TM][TD]`（GEMM 1 的 `S_reg[TM][TN]` 写回 `s_P` 后就释放了，寄存器会被编译器和后面的临时变量复用）；
   - 像你当年 GEMM V11 一样，挑一套 `(Br, Bc, blockDim, TM, TN, TD)` 让：
     - `O_reg` 不会挤爆寄存器（尽量控在 **≤ 128 寄存器** 守住多 Block/SM，且 0 spill）；
     - 两个 GEMM 的单步外积都满足 **关卡 A（`FFMA / LSU ≥ 8`）** 和 **关卡 B1（`≥ 2.0 FLOP/B`）**！

---

### 衔接点 ③：两个极容易踩坑的细节（提前给你标出雷区）

1. **Online Softmax 算出的 `alpha` 和 `l_i` 怎么传给 `O_reg[TM][TD]`？**
   - 在 2D Tiling 下，输出矩阵 `O_i` 的同一行被分摊在**多个不同列的线程**手里；
   - 中间步做完 `Br` 行的 Online Softmax 后，每行得到一个标量缩放系数 `alpha[r]`（以及循环结束后的 `l_i[r]`）；
   - 只需要开极小的一块 Shared Memory（比如 `s_alpha[Br]`，仅 256~512 字节！）把每行的 `alpha` 存一下，做 GEMM 2 之前每个线程读出自己那 `TM` 行对应的 `alpha` 把 `O_reg` 乘一下就行，非常干净！
2. **回忆你 GEMM V7 的经典转置问题（决定你能不能用 `LDS.128` 读 `frag`！）**：
   - 在外积循环里，固定内维下标 `k` 时，每个线程要取**同一 `k` 上连续 `TM` 行**的左矩阵元素（`Q` 或 `P`），以及**同一 `k` 上连续 `TN` 列**的右矩阵元素（`K` 或 `V`）。
   - 对照一下四张表在内存里的原始形状：`Q[Br][D]`、`K[Bc][D]`、`P[Br][Bc]`、`V[Bc][D]`——哪些矩阵沿 `k` 切片时是**行连续**（直接 `LDS.128`），哪些是**列连续**（需要像 GEMM V7 那样在存进 Shared Memory 时顺手**转置**，否则取 `frag` 时会退化成标量 `LDS.32` 甚至撞 Bank Conflict）？

---

整体思路完全通了！你可以先在纸上定一套你觉得最舒服的参数组合：**`(Br, Bc, blockDim)`、GEMM 1/2 的线程分块尺寸、以及四张 smem 表的排布**，发给我先帮你做一轮“纸上核验”（查容量、查 `FFMA/LSU`、查 Bank Conflict），确认没硬伤咱们再动手写 **FlashAttention V2**！🚀

### 直接复用 GEMM

思路很顺！做成 `__device__` helper 确实干净又好复用。

动手写之前，顺手给你标 **3 个 CUDA 专属坑点预警**，省得写完被编译器坑半小时：

1. **务必加 `__forceinline__` + 维度全用模板参数（防 `stack frame` 暴毙！）**
   - 你要把寄存器数组（`S_reg` / `O_reg`）传进 helper，如果编译器没把它内联、或者循环边界不是编译期常量，**`nvcc` 会立刻把寄存器数组扔进 Local Memory（`stack frame`）**（回想 GEMM V11 掉到 1.7 TFLOPS 的惨案）。
   - 用 `template <int ...> __device__ __forceinline__` + `#pragma unroll`，编译后盯紧 `-Xptxas -v` 的 `0 bytes stack frame, 0 bytes spill`。
2. **输入已经在 Shared Memory 里了，不用套 GEMM V11 的外层 `Global → Smem` 大循环**
   - 你以前的 GEMM V11 是从 Global 每次搬一段 `BK = 8` 进 smem；
   - 而这里 `s_Q`、`s_K`、`s_P`、`s_V` **整块都已经在 Shared Memory 里了**（内维只有 `D = 64` 或 `Bc = 32/64`），helper 只需要负责 **「Smem → 寄存器 `frag` → 外积累加进 `C_reg`」** 这段核心计算循环就行，轻量得多！
3. **注意两次调用的 3 个小差异**：
   - **初始化方式**：GEMM 1（`S_ij`）每轮 `j` 从 `0` 算起；GEMM 2（`O_i`）是在已经乘过 `alpha` 的 `O_reg` 上继续 **`+=` 累加**；
   - **矩阵朝向**：GEMM 1 是 `Q_i · K_j^T`（两个矩阵在原始 Global 里都是按行存 `D` 维，注意哪个在存 smem 时需要转置才能让外积按 `k` 连续 `LDS.128` 读）；GEMM 2 是 `P_ij · V_j`（`V_j[Bc][D]` 天然按 `D` 连续，只需注意左矩阵 `s_P` 的朝向）；
   - **尺寸对齐**：动手前先在纸上敲定 `(Br, Bc, blockDim)` 和 `(TM, TN)`，算一眼总 smem 字节数（尽量压到能放 2 Block/SM）以及两个 GEMM 的 `FFMA / LSU` 比值（确保 ≥ 8）。

参数定好就直接开敲 **FlashAttention V2** 吧！跑完把 `-Xptxas -v`、实测 TFLOPS 和同款 NCU 甩过来，我们看 `mio_throttle` 和 `Issued Warp` 怎么大变天！🚀

## GEMM helper

没问题！你这份 `gemm_v11_5` 的核心外积和 `frag` 双缓冲你早就写熟了，我直接帮你重构成了干净、可任意配尺寸的 **Shared-Memory GEMM Helper**（同时顺手避开了 `v11.5` 蛇形遍历的 spill 坑，且用显式 `k += 2` 把 `A_frag[0/1]` 写死成编译期常量 `0/1`，彻底杜绝 `stack frame` 风险和代码膨胀）。

这里给你拆成了 **3 个极简的 `__device__ __forceinline__` 函数**，不管是 GEMM 1（算完写回 smem）还是 GEMM 2（常驻寄存器跨 `j` 累加 `O_reg`），坐标完全对齐，拿来就能直接调：

```cpp
// ============================================================================
// 1. 线程 Tile 坐标计算（保证 GEMM 计算、缩放 O_reg、写回三处坐标 100% 一致）
//    支持任意 TM ∈ {4, 8}, TN ∈ {4, 8}（均用 float4 / LDS.128 无冲突读取）
//    每个 Warp 按 4×8 排布：覆盖 WARP_M = 4*TM 行，WARP_N = 8*TN 列
// ============================================================================
template <int M, int N, int TM, int TN, int NUM_THREADS>
__device__ __forceinline__ void smem_gemm_coords(int& row_0, int& col_0) {
    constexpr int WARP_M  = 4 * TM;
    constexpr int WARP_N  = 8 * TN;
    constexpr int WARPS_M = M / WARP_M;
    constexpr int WARPS_N = N / WARP_N;
    static_assert(TM == 4 || TM == 8, "TM must be 4 or 8");
    static_assert(TN == 4 || TN == 8, "TN must be 4 or 8");
    static_assert(M % WARP_M == 0 && N % WARP_N == 0, "M/N must be divisible by warp tile");
    static_assert(WARPS_M * WARPS_N * 32 == NUM_THREADS, "NUM_THREADS must equal (M*N)/(TM*TN)");

    int tid     = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int warp_m  = warp_id / WARPS_N;
    int warp_n  = warp_id % WARPS_N;

    row_0 = warp_m * WARP_M + (lane_id >> 3) * 4; // TM=8 时第二块行在 row_0 + 16
    col_0 = warp_n * WARP_N + (lane_id & 7)  * 4; // TN=8 时第二块列在 col_0 + 32
}

// ============================================================================
// 2. 核心计算：C_reg[TM][TN] += A_T^T * B   （输入均已在 Shared Memory）
//    内存排布约定（与你 GEMM V11 完全一致，0 Bank Conflict + LDS.128）：
//      - A_T: shape [K][LDA]，有效列 [0, M)，即 A_T[k * LDA + m] = A(m, k)（左矩阵转置存）
//      - B  : shape [K][LDB]，有效列 [0, N)，即 B[k * LDB + n]   = B(k, n)（右矩阵正常存）
//    注意：本函数是 "+=" 累加，若要从 0 算起请调用前先把 C_reg 清零
// ============================================================================
template <int M, int N, int K, int TM, int TN, int NUM_THREADS, int LDA = M, int LDB = N>
__device__ __forceinline__ void smem_gemm_accum(
    const float* __restrict__ A_T,
    const float* __restrict__ B,
    float (&C_reg)[TM][TN]
) {
    static_assert(K % 2 == 0, "K must be even for frag double buffering");
    int row_0, col_0;
    smem_gemm_coords<M, N, TM, TN, NUM_THREADS>(row_0, col_0);

    float A_frag[2][TM];
    float B_frag[2][TN];

    auto load_frag = [&](int stage, int k) {
        #pragma unroll
        for (int ii = 0; ii < TM / 4; ++ii) {
            float4 av = *reinterpret_cast<const float4*>(&A_T[k * LDA + row_0 + ii * 16]);
            A_frag[stage][ii * 4 + 0] = av.x;
            A_frag[stage][ii * 4 + 1] = av.y;
            A_frag[stage][ii * 4 + 2] = av.z;
            A_frag[stage][ii * 4 + 3] = av.w;
        }
        #pragma unroll
        for (int jj = 0; jj < TN / 4; ++jj) {
            float4 bv = *reinterpret_cast<const float4*>(&B[k * LDB + col_0 + jj * 32]);
            B_frag[stage][jj * 4 + 0] = bv.x;
            B_frag[stage][jj * 4 + 1] = bv.y;
            B_frag[stage][jj * 4 + 2] = bv.z;
            B_frag[stage][jj * 4 + 3] = bv.w;
        }
    };

    auto compute_outer = [&](int stage) {
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                C_reg[i][j] += A_frag[stage][i] * B_frag[stage][j];
            }
        }
    };

    // 显式步长 2：保证 A_frag/B_frag 第一维始终是编译期常量 0/1，绝不触发 stack frame
    load_frag(0, 0);
    for (int k = 0; k < K; k += 2) {
        load_frag(1, k + 1);
        compute_outer(0);
        if (k + 2 < K) {
            load_frag(0, k + 2);
        }
        compute_outer(1);
    }
}

// ============================================================================
// 3. 写回辅助：把寄存器 C_reg[TM][TN] 用 float4 写回到目标矩阵 C[M][LDC]
//    既可写回 Shared Memory（如 s_S），也可最后写回 Global Memory（如 O_i）
// ============================================================================
template <int M, int N, int TM, int TN, int NUM_THREADS, int LDC = N>
__device__ __forceinline__ void smem_gemm_store(
    const float (&C_reg)[TM][TN],
    float* __restrict__ C
) {
    int row_0, col_0;
    smem_gemm_coords<M, N, TM, TN, NUM_THREADS>(row_0, col_0);

    #pragma unroll
    for (int ii = 0; ii < TM / 4; ++ii) {
        #pragma unroll
        for (int r_in = 0; r_in < 4; ++r_in) {
            int r = row_0 + ii * 16 + r_in;
            int i = ii * 4 + r_in;
            #pragma unroll
            for (int jj = 0; jj < TN / 4; ++jj) {
                int c = col_0 + jj * 32;
                int j = jj * 4;
                *reinterpret_cast<float4*>(&C[r * LDC + c]) = make_float4(
                    C_reg[i][j + 0], C_reg[i][j + 1], C_reg[i][j + 2], C_reg[i][j + 3]
                );
            }
        }
    }
}

// 一键版：清零 → 计算 A_T^T * B → 写回 C[M][LDC]（适合 GEMM 1 算 S_ij 写进 smem）
template <int M, int N, int K, int TM, int TN, int NUM_THREADS, int LDA = M, int LDB = N, int LDC = N>
__device__ __forceinline__ void smem_gemm(
    const float* __restrict__ A_T,
    const float* __restrict__ B,
    float* __restrict__ C
) {
    float C_reg[TM][TN] = {0.0f};
    smem_gemm_accum<M, N, K, TM, TN, NUM_THREADS, LDA, LDB>(A_T, B, C_reg);
    smem_gemm_store<M, N, TM, TN, NUM_THREADS, LDC>(C_reg, C);
}
```

---

### 使用前瞄一眼 3 个接口细节（省得对错位）

1. **输入排布约定（和你的 GEMM V11 一致，0 Bank Conflict）**：
   - 第一个参数 `A_T` 必须按 **`[K][LDA]`（左矩阵转置）** 存，第二个参数 `B` 按 **`[K][LDB]`（右矩阵正常）** 存（如果要加 padding，直接把带 padding 的列宽传进 `LDA / LDB / LDC` 就行）。
   - 对照 FlashAttention 两步：
     - **GEMM 1（$Q_i K_j^T$）**：`A_T` 存成 `[D][Br]`，`B`（即 $K_j^T$）也存成 `[D][Bc]`；调用 `smem_gemm` 写进 `s_S[Br][Bc]`。
     - **GEMM 2（$P_{ij} V_j$）**：`A_T`（即 $P_{ij}^T$）存成 `[Bc][Br]`，`B`（即 $V_j$）天然就是 `[Bc][D]` 不用转置；调 `smem_gemm_accum` 累加进你常驻寄存器的 `O_reg[TM][TD]`，等 `j` 循环全结束，统一乘 `inv_l` 后调 `smem_gemm_store` 直接写回 Global `O`！
2. **缩放 `O_reg` 时怎么拿行号**：
   - 调一下 `smem_gemm_coords<Br, D, TM, TD, NUM_THREADS>(row_0, col_0);`，那么 `O_reg[i][...]` 对应的块内行号就是 `r = row_0 + (i < 4 ? i : 16 + i - 4)`，拿它去读 `s_alpha[r]` 和 `s_inv_l[r]` 绝对不会错位！
3. **传参时二维数组强转**：
   - 如果你在 kernel 里定义的是 `__shared__ float s_Q_T[D][Br];`，传参时传 `&s_Q_T[0][0]` 即可；`static_assert` 会在编译期自动帮你兜底校验 `M, N, TM, TN, NUM_THREADS` 是否匹配。

剩下 FlashAttention V2 的数据搬运、Softmax 衔接和总装交给你了，写完把 `-Xptxas -v`、实测 TFLOPS 和 NCU 拿过来咱们一起看它起飞！🚀

# V1 代码

```text
2-D smem 变成 1-D，然后加上复用 smem，因为 shape 一样就可以复用了。
```

```cpp
template <int Br, int Bc, int D>
__global__ void flash_attn_v2(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int N,
    float scale
) {
    // 全部一维化（Br=64, Bc=32, D=64 共 48 KB）：
    // s_D_Br : Q_i^T [D][Br]              (16 KB，全程常驻)
    // s_D_Bc : 阶段1存 K_j^T [D][Bc]，阶段2复用存 V_j [Bc][D]   (8 KB)
    // s_Br_Bc: 阶段1存 S_ij  [Br][Bc]，阶段2复用存 P_ij^T [Bc][Br] (8 KB)
    // s_O_ij : 阶段2存 O_ij  [Br][D]      (16 KB)
    __shared__ float s_D_Br[D * Br];
    __shared__ float s_D_Bc[D * Bc];
    __shared__ float s_Br_Bc[Br * Bc];
    __shared__ float s_O_ij[Br * D];

    const float* Q_this_head_start = Q + (size_t)blockIdx.y * N * D;
    const float* K_this_head_start = K + (size_t)blockIdx.y * N * D;
    const float* V_this_head_start = V + (size_t)blockIdx.y * N * D;
    float*       O_this_head_start = O + (size_t)blockIdx.y * N * D;

    int q_row_start = blockIdx.x * Br;
    int tid = threadIdx.x;
    int real_row, real_col;
    float4 t;

    // 搬运 Q_i -> s_D_Br (转置存为 [D][Br])
    #pragma unroll
    for (int i = 0; i < D / 4; i++) {
        real_row = tid + q_row_start;
        real_col = i * 4;
        t = *reinterpret_cast<const float4*>(Q_this_head_start + real_row * D + real_col);
        s_D_Br[(real_col + 0) * Br + tid] = t.x;
        s_D_Br[(real_col + 1) * Br + tid] = t.y;
        s_D_Br[(real_col + 2) * Br + tid] = t.z;
        s_D_Br[(real_col + 3) * Br + tid] = t.w;
    }

    float o_row[D] = {0.0f}, m_i = -INFINITY, l_i = 0.0f, m_ij, l_ij, P_ij[Bc], alpha, beta;
    float l_i_new;

    for (int j = 0; j < N / Bc; j++) {
        int k_row_start = j * Bc;

        // 阶段 1：搬运 K_j -> s_D_Bc (转置存为 [D][Bc])
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int local_row = tid / 16 + 4 * i;
            real_row = k_row_start + local_row;
            real_col = tid % 16;
            t = *reinterpret_cast<const float4*>(K_this_head_start + real_row * D + real_col * 4);
            s_D_Bc[(real_col * 4 + 0) * Bc + local_row] = t.x;
            s_D_Bc[(real_col * 4 + 1) * Bc + local_row] = t.y;
            s_D_Bc[(real_col * 4 + 2) * Bc + local_row] = t.z;
            s_D_Bc[(real_col * 4 + 3) * Bc + local_row] = t.w;
        }
        __syncthreads();

        // GEMM 1: S_ij [Br][Bc] = Q_i^T^T * K_j^T
        smem_gemm<Br, Bc, D, 8, 4, Br>(s_D_Br, s_D_Bc, s_Br_Bc);
        __syncthreads();

        // 读 S_ij 的第 tid 行并算局部 Softmax
        m_ij = -INFINITY;
        l_ij = 0.0f;
        #pragma unroll
        for (int col = 0; col < Bc; col++) {
            P_ij[col] = s_Br_Bc[tid * Bc + col] * scale;
            m_ij = fmaxf(m_ij, P_ij[col]);
        }
        #pragma unroll
        for (int col = 0; col < Bc; col++) {
            P_ij[col] = expf(P_ij[col] - m_ij);
            l_ij += P_ij[col];
        }
        __syncthreads(); // 等所有线程读完 s_Br_Bc(S_ij) 和 s_D_Bc(K_j^T) 再覆写复用

        // 阶段 2：P_ij^T [Bc][Br] 写回 s_Br_Bc，V_j [Bc][D] 写入 s_D_Bc
        #pragma unroll
        for (int col = 0; col < Bc; col++) {
            s_Br_Bc[col * Br + tid] = P_ij[col];
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int local_row = tid / 16 + 4 * i;
            real_row = k_row_start + local_row;
            real_col = tid % 16;
            t = *reinterpret_cast<const float4*>(V_this_head_start + real_row * D + real_col * 4);
            s_D_Bc[local_row * D + real_col * 4 + 0] = t.x;
            s_D_Bc[local_row * D + real_col * 4 + 1] = t.y;
            s_D_Bc[local_row * D + real_col * 4 + 2] = t.z;
            s_D_Bc[local_row * D + real_col * 4 + 3] = t.w;
        }
        __syncthreads(); // 等 P_ij^T 和 V_j 全部写完

        // GEMM 2: O_ij [Br][D] = P_ij^T^T * V_j
        smem_gemm<Br, D, Bc, 8, 8, Br>(s_Br_Bc, s_D_Bc, s_O_ij);
        __syncthreads();

        l_i_new = (m_i > m_ij) ? l_i + expf(m_ij - m_i) * l_ij : expf(m_i - m_ij) * l_i + l_ij;
        alpha   = (m_i > m_ij) ? 1.0f : expf(m_i - m_ij);
        beta    = (m_i > m_ij) ? expf(m_ij - m_i) : 1.0f;
        #pragma unroll
        for (int d = 0; d < D; d++) {
            o_row[d] = alpha * o_row[d] + beta * s_O_ij[tid * D + d];
        }

        l_i = l_i_new;
        m_i = (m_ij > m_i) ? m_ij : m_i;
        __syncthreads();
    }

    float inv_l_i = 1.0f / l_i;
    for (int d = 0; d < D; d++) {
        real_row = tid + q_row_start;
        O_this_head_start[real_row * D + d] = o_row[d] * inv_l_i;
    }
}
```

# V1->V2

Ran count SASS opcodes in flash_attn_v2
Edited ai_infra_notes.md
Edited ai_infra_notes.md
Edited ai_infra_notes.md
Edited ai_infra_notes.md

🔥 **牛逼！FlashAttention V2（双 2D `smem_gemm`）直接一次写通并且 `Verification: PASSED`（误差 `1.63e-8`）！**

先看你这一步已经拿下的**历史性突破**——对比 V1 和 V2 的 NCU，**你刚才一脚把关卡 A（LSU `8:1` 死墙）彻底踹烂了！！**

| 关键指标                                 |       V1（1 线程 1 行） |                    **V2（双 2D GEMM）** | 变化                        |
| ---------------------------------------- | ----------------------: | --------------------------------------: | --------------------------- |
| **`Mem Pipes Busy`（关卡 A：LSU 管道）** |      **77.59%**（堵死） |                            **`26.31%`** | **暴跌 3 倍！！**           |
| **`mio_throttle`（MIO 排队）**           | **`1.14`**（头号 Boss） |                              **`0.14`** | **暴跌 8 倍！！彻底消灭！** |
| **`Compute (SM) Throughput`**            |   假 77.59%（实为 LSU） | **`39.74%`**（远超 `Mem Pipes 26.31%`） | **首次真正变成计算主导！**  |
| **`Block Limit Registers`**              |                       2 |                                   **4** | 寄存器压力大幅解放！        |

---

## 🔍 既然 LSU 死墙已经彻底打穿了，为什么 V2 只跑出 `4.16 TFLOPS`（NCU `12.52 ms`）？

你这份 NCU 已经把 **新冒出来的 2 大真瓶颈** 照得像探照灯一样亮（已同步进 [ai_infra_notes.md](file:///c:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md#L388-L394)，这里只做纯瓶颈归因，绝不剧透怎么改）：

#### 🚨 瓶颈 ①（最刺眼的红灯！）：**`L1/TEX = 71.24%` vs `Mem Pipes Busy = 26.31%` —— 炸出 `+45%` 的恐怖缺口！**
还记得咱们用 `L1/TEX - Mem Pipes Busy` 抓 Shared Memory Bank Conflict 的照妖镜吗？
- V1 修干净冲突后，两者差值只有 `0.7% ~ 5%`；
- 到了 V2，**LSU 管道只用了 `26.31%`，但片上 L1/SMEM 物理端口却被顶爆到了 `71.24%`（`Mem Busy = 69.53%`），硬生生多出 `45%` 的纯冲突空耗！**

我顺着你代码和刚查的 V2 SASS 挨个点名，**`smem_gemm` 内部 0 冲突，锅全在外部手写的 3 处 Shared Memory 读写**：
1. **读 `s_O_ij[tid * D + d]`**（`D = 64`，步长 64 是 32 的倍数）：`16` 条 `LDS.128` 全部触发 **32 路 Bank Conflict**（每轮 `j` 白砸 **`~512` 个 Bank 周期**！）
2. **读 `s_Br_Bc[tid * Bc + col]`**（`Bc = 32`，步长 32 是 32 的倍数）：`8` 条 `LDS.128` 全部触发 **32 路 Bank Conflict**（每轮 `j` 再砸 **`~256` 个 Bank 周期**！）
3. **写 `s_D_Bc[(real_col * 4 + 0..3) * Bc + local_row]`**（搬 `K_j^T`，`Bc = 32`）：`real_col * 4 * 32` 是 32 的倍数，同组 `tid = 0..15` 的 `local_row` 全相同 → `32` 条 `STS` 全部触发 **16 路 Bank Conflict**（每轮 `j` 再砸 **`~512` 个 Bank 周期**！）

算笔账感受一下有多恐怖：**光是这三处 Bank Conflict，每轮 `j` 白白吃掉 `~1,280` 个片上端口周期——比你两个 GEMM 全部 `4,096` 条 `FFMA` 的纯计算时间（`1,024` 周期）还要长！**（外加你写 `V_j` 到 `s_D_Bc` 拆成 4 行标量赋值，SASS 发出了 32 条标量 `STS` 而非 8 条 `STS.128`。）

---

## 🚨 瓶颈 ②（你自己也精准抓到了！）：**Occupancy 退回 `8.33%`（每 Scheduler 又只剩 `1.00` 根独苗 Warp）**

看 `Occupancy` + `SchedulerStats` + `Stall Reason`：
- 你的 4 块 smem 合计：`s_D_Br (16 KB) + s_D_Bc (8 KB) + s_Br_Bc (8 KB) + s_O_ij (16 KB) =` **`48 KB`** → 卡死 `Block Limit Shared Mem = 2`；
- 配合 `blockDim = 64`（2 Warp/Block），每 SM 只剩 `2 × 2 = 4 Warp` → **`Active Warps Per Scheduler = 1.00`**（`not_selected = 0.00`，`No Eligible = 59.24%`，发射率 `0.41`）；
- 一旦那 3 处重度 Bank Conflict 拉长了 Shared Memory 返回时间，独苗 Warp 没备用 Warp 可切，直接把 **`short_scoreboard` 顶成了头号 stall（`0.68`）**！

---

### 💡 顺便解释你刚碰到的硬报错：“为什么把 `BR` 改成 `128` 连跑都跑不了？”

- 你现在的 4 块静态 `__shared__` 数组在 `Br = 128, Bc = 32, D = 64` 下合计 `32 + 8 + 16 + 32 =` **`88 KB`**；
- 而 CUDA 规定：**编译期静态声明的 `__shared__` 单 Block 默认硬上限就是 `48 KB`**！超过 `48 KB` 必须改用动态 Shared Memory + `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)` 显式申请（否则 launch 直接报错失败；而且就算申请了 88 KB，在 4060 的 100 KB smem 下也只能放 1 个 Block/SM）。
- 另外盯一眼你这 `48 KB`（`Br = 64`）里各占多大头——**`s_O_ij` 一个人就吃掉了整整 `16 KB`（1/3 的 smem），同时还是上面第 1 处 32 路 Bank Conflict 的制造者**，并且它还逼着你额外常驻了一套 `float o_row[64]`！

---

现在整个战局已经清晰得不能再清晰了：**关卡 A（`mio_throttle`）已经彻底通关，剩下堵在路上的就是「那 3 处 32/16 路 Bank Conflict（45% 缺口）」和「48 KB smem + 64 线程导致的 1.00 Warp/Scheduler」**。

交给你自己动脑筋破局，想讨论方案或者改完直接拿新 NCU 来复查，随时甩过来！🚀

抱歉，刚才确实一口气塞了 4 件事节奏拉太快了！我们把速度降下来，**只讲你没懂的这两个点（改造 ① 和改造 ④）**，把数据流和每个下标掰开揉碎了慢放一遍。

---



## 一、慢放「改造 ①」：为什么能删掉 `s_O_ij`，而且 `O_reg` 怎么接 Online Softmax？

先看你 **现在的 V2 为什么被迫开了 16 KB 的 `s_O_ij`**。

在你现在的 V2 里，Block 里的线程干了**两套互相打架的分工**：
1. **在 GEMM 2（`smem_gemm`）里面**：大家按 **二维棋盘** 分工——每个线程算出来的是 `P·V` 的一小块二维格子（比如某 4 行 × 某 8 列）；
2. **出了 GEMM 2 之后**：你又切回了 **按行分工**——线程 `tid` 手里握着第 `tid` 行的**全部 64 列** `o_row[0..63]`。

因为这两套分工对不上号，你没办法直接加进 `o_row`，**只能让所有人先把棋盘结果倒进 Shared Memory `s_O_ij[64][64]`（16 KB），同步一下，再让线程 `tid` 按行从 `s_O_ij` 里重新搬回 `o_row[0..63]`**——就为了这一次“换分工倒手”，既白花 16 KB smem，又撞出 32 路 Bank Conflict！

### 改造 ① 的核心想法就一句话：**干脆别换分工了！让每个线程从头到尾只维护自己在二维棋盘里那块 `O_reg[4][8]`！**

具体怎么跟 Online Softmax 接上？盯住一个关键数学事实：
> Online Softmax 算出来的 **`alpha`、`beta`、`l_i`**，都是**按行（`0..63`）**的标量——同一行里的全部 64 列，不管这一行被拆给哪几个线程，**用的都是同一个 `alpha[r]`、同一个 `beta[r]`、同一个 `l_i[r]`！**

而且别忘了我们要算的更新公式：
$$O_{\text{new}} = \alpha \cdot O_{\text{old}} + \beta \cdot (P_{ij} \cdot V_j) = \alpha \cdot O_{\text{old}} + (\beta \cdot P_{ij}) \cdot V_j$$

**把 $\beta$ 顺手提前乘进 `P_ij` 里！** 整条流水线一下子就变成了超清晰的两步：

```text
【阶段 A：Softmax】（只需前 64 个线程：if (tid < 64)，一人负责 1 行 r = tid）
  1. 线程 tid 读出 s_S 的第 tid 行（32 个数），算出 m_ij, l_ij
  2. 读写一维共享数组 s_m[tid]、s_l[tid]，算出这一行的 alpha 和 beta
  3. 把 alpha 存进 s_alpha[tid]         ← 供后面所有线程查“我这几行该乘多少 alpha”
  4. 把 (beta * P_ij[col]) 写进 s_P_T   ← 顺手把 beta 乘进去了！
  __syncthreads();

【阶段 B：缩放 + GEMM 2】（全部 128 个线程，按二维棋盘各管自己的 4 行 × 8 列 O_reg[4][8]）
  1. 查自己负责哪 4 行：调用 smem_gemm_coords 拿到起始行 o_row0
     （TM = 4 时，这 4 行就是连续的 o_row0, o_row0+1, o_row0+2, o_row0+3）
  2. 先把手里旧的 O_reg 缩放一遍：
       for i = 0..3:
           float a = s_alpha[o_row0 + i];   // 查自己第 i 行对应的 alpha！
           for j = 0..7:
               O_reg[i][j] *= a;            // 变成 alpha * O_old
  3. 再一行调 smem_gemm_accum(s_P_T, s_V, O_reg)：
       直接往 O_reg 里做 += (beta * P_ij) * V_j ！
```

- **等整个 `j` 循环全部结束后**：同样拿 `1.0f / s_l[o_row0 + i]` 把 `O_reg[i][0..7]` 乘一遍，最后一行调 `smem_gemm_store` 直接写回 Global `O`！
- **回头看效果**：再也不用把 GEMM 2 结果倒进 `s_O_ij` 再搬出来了——**`s_O_ij`（16 KB）彻底删掉、`o_row[64]` 彻底删掉、32 路 Bank Conflict 彻底消失**，换来的代价只是多开三个极小的一维数组 `s_m[64], s_l[64], s_alpha[64]`（总共才 **768 字节**）！

---

## 二、慢放「改造 ④」：为什么又用上了你的片上转置，而且不占额外 smem？

刚才讨论时我们曾担心：**做片上矩阵转置要多开一块 8 KB 的临时缓冲，岂不是撑爆 smem？**
但仔细看一眼时间线，发现一个白捡的便宜：
- 在每一轮 `j` **刚开始搬运 `K_j` 的时候**，`s_Br_Bc` 里装的是上一轮早就用完的废数据——**此刻 `s_Br_Bc` 完全空着！**
- 算一下尺寸：
  - 给 `s_Br_Bc` 开了 `64 × 36 = 2,304` 个 float（9 KB）；
  - 而带 `+1` padding 的 `K_j`（`32 × 65`）只需要 **`32 × 65 = 2,080` 个 float ≤ `2,304`**！
- 所以**根本不用新开数组**，直接把空闲的 `s_Br_Bc` 临时借来当你的 `tile[32][65]` 用！

### 慢放一下 `K_j` 搬运的 2 小步（128 个线程，每一步都 0 Bank Conflict）

目标是把 Global 里的 **`K_j[32][64]`** 变成 GEMM 1 要吃的 **`s_D_Bc[64][32]`**（即 $K_j^T$）：

```text
Global K_j [32][64]
   │  Step A：横着读 Global，横着写进临时借用的 s_Br_Bc（当成 [32][65]）
   ▼
s_Br_Bc [32][65]   ← 和你贴的 tile[32][33] 一模一样的 +1 padding 魔法！
   │  __syncthreads();
   │  Step B：竖着读 s_Br_Bc（跨步 65），横着写进 s_D_Bc [64][32]（跨步 1）
   ▼
s_D_Bc [64][32]    ← 干净的 K_j^T 准备好！
   │  __syncthreads();
   ▼
跑 GEMM 1（此时 s_Br_Bc 里的临时 K_j 用完了，GEMM 1 直接把 S_ij 覆盖写进 s_Br_Bc！）
```

核对这两步每个线程的下标和 Bank 号（128 线程 = 4 个 Warp）：

1. **Step A（Global `K_j[32][64]` → `s_Br_Bc[32][65]`）**：
   - `c = tid % 64`（列 `0..63`），`r_base = tid / 64`（`0` 或 `1`，2 行并发）；
   - 循环 `i = 0..15`（每次跳 2 行，`r = r_base + 2 * i`）：
     `s_Br_Bc[r * 65 + c] = K_this_head_start[(k_row_start + r) * 64 + c];`
   - **看 Bank**：Warp 0（`tid = 0..31`）写 `c = 0..31`，正好落满 Bank `0..31`；Warp 1（`tid = 32..63`）写 `c = 32..63`，同样落满 Bank `0..31` → **Global 100% 合并读 + smem 0 冲突写！**

2. **Step B（`s_Br_Bc[32][65]` → `s_D_Bc[64][32]`，完全是你贴的矩阵转置代码！）**：
   - `warp_id = tid / 32`（`0..3`），`lane = tid % 32`（`0..31`）；
   - 4 个 Warp 各自负责 `s_D_Bc` 的一行（每行正好 32 个数，1 个 Warp 一拍写完！），循环 `k = warp_id; k < 64; k += 4`（每线程 16 次）：
     `s_D_Bc[k * 32 + lane] = s_Br_Bc[lane * 65 + k];`
   - **看读 `s_Br_Bc[lane * 65 + k]`**：同一 Warp 里 `k` 固定，`lane = 0..31`；因为 **`65 % 32 = 1`**，32 个线程正好落在 `(k + 0) .. (k + 31) mod 32` 这 **32 个不同 Bank → 0 冲突！**
   - **看写 `s_D_Bc[k * 32 + lane]`**：同一 Warp 里 `lane = 0..31` 连续 → **Bank `0..31` → 0 冲突！**

---

这么拆开慢放完，**① `O_reg` 怎么接 `s_alpha` 删掉 `s_O_ij`** 和 **② `s_Br_Bc` 怎么临时借来装 `[32][65]` 做 0 冲突转置**，这两块是不是一下子全顺畅了？还有哪一行下标感觉有点悬，直接指出来我再给你画细！

# 几个进化

Searched caomaolufei.github.io for site:caomaolufei.github.io/AIInfraGuide FlashAttention 6.1 6.2 6.3
Searched caomaolufei.github.io for site:caomaolufei.github.io/AIInfraGuide Attention CUDA 实现 优化
Searched caomaolufei.github.io for "FlashAttention" "6.1" OR "6.2" OR "6.3" site:caomaolufei.github.io/AIInfraGuide

先给你对一下网站进度坐标，再按咱们约定的完整闭环给你讲 **V2.5** 怎么把那 3 处 Bank Conflict 和低 Occupancy 一锅端掉！

---

## 一、对照 AIInfraGuide 网站，我们现在做到哪一步了？

核对了一下网站 **第 6 章《Attention 算子》** 的完整结构：
- **6.1 FlashAttention V1 详解**：标准 Attention 显存/IO 瓶颈 → Tiling + Online Softmax → IO 复杂度 → 反向重计算；
- **6.2 FlashAttention V2 详解**：调换内外循环（外层沿 $Q$ 并行、内层遍历 $K,V$）→ 减少非矩阵乘运算（延迟归一化）→ Warp 级工作切分（减少 smem 读写与同步）→ Causal Mask 块裁剪；
- **6.3 FlashAttention V3**（延伸）：Hopper H100 专属异步特性（TMA、WGMMA、Warp Specialization、FP8）。

**你现在的实际位置**：
- **6.1 早已完全打通**；
- 你手写出来的这套 CUDA Kernel，**其实已经提前把 6.2（FlashAttention V2）最核心的三大工程思想全用上了**（外层并行 $Q$ + 延迟归一化 $\tilde{O}$ + 2D 分块双 GEMM）！
- **你离“CUDA Core 版 FlashAttention 彻底毕业”只差临门一脚**：把 V2 里这最后两道障碍（3 处 Bank Conflict + 8.33% 低 Occupancy）清干净，让算力真正冲上 **6.5～8.0+ TFLOPS**！通关后就可以轻松补完 6.2 的 Causal Mask 理论 + 6.3 概念，或者直接开冲导师点名建议的 **Tensor Core（WMMA / MMA）**！

---

## 二、按我的思路，V2.5 正常下去该怎么做？（完整闭环）

你贴出来的那份 `TILE_DIM + 1` 矩阵转置代码**完全对路，刚好直接派上大用场！** 配合干掉 `s_O_ij` 和扩到 128 线程，**4 步联动**就能把 V2 的全部短板一次性打穿。

### 1. 目标指标
- **Bank Conflict 缺口**：NCU 里 `L1/TEX` 与 `Mem Pipes Busy` 的差值从 **`+45%` 压回 `< 10%`**；
- **Occupancy & 调度**：`Active Warps / Scheduler` 从 **`1.00 → 2.00`**（每 SM 从 4 Warp 翻倍到 **8 Warp**），发射率 `0.41 → 0.60~0.72`；
- **算力目标**：从 `4.16 TFLOPS (8.27 ms)` 冲击 **`6.5 ~ 8.0+ TFLOPS`（~4.3–5.3 ms）**！

---

### 2. 底层原理 & 4 步精准改造（`Br = 64, Bc = 32, D = 64, NUM_THREADS = 128`）

#### 改造 ①：直接删掉 `s_O_ij`（16 KB），改用 `smem_gemm_accum` 让 `O_reg` 常驻寄存器！
- 一刀同时解决 **3 个问题**：
  1. **总 Shared Memory 从 48 KB 骤降到 ~33.8 KB**（远低于 48 KB 静态上限）；
  2. **第一大 32 路 Bank Conflict（读 `s_O_ij[tid * 64 + d]`，~512 周期）直接消失**；
  3. **省掉 `o_row[64]`（64 寄存器）和 GEMM 2 写回 smem 的 16 条 `STS.128` + 1 次 `__syncthreads()`**！
- **Online Softmax 怎么和 `O_reg` 衔接？**
  - 只多开 3 个极小的一维 smem 数组：`__shared__ float s_m[Br], s_l[Br], s_alpha[Br];`（一共仅 **768 字节**！）；
  - 每轮 `j` 做 Softmax 时，让前 `Br = 64` 个线程（`if (tid < Br)`，**正好切在完整 Warp 边界上，0 分支发散！**）更新 `s_m[tid]`、`s_l[tid]`，把 `alpha` 存进 `s_alpha[tid]`，并**直接把 `beta * P_ij[col]` 转置写进 `s_Br_Bc[col * Br + tid]`**（顺手把 `beta` 融进 `P` 里，后面连 `beta` 都不用再传！）；
  - GEMM 2 前：每个线程用 `smem_gemm_coords` 拿到自己的起始行 `o_row0`，把 `O_reg[i][0..7]` 乘上 `s_alpha[o_row0 + i]`，然后一行调 `smem_gemm_accum` 直接 `+=` 累加！
  - 等 `j` 循环全部结束：乘上 `1.0f / s_l[o_row0 + i]`，一行调 `smem_gemm_store` 直接 `STG.128` 合并写回 Global `O`！

#### 改造 ②：`blockDim` 从 `64`（2 Warp）扩到 `128`（4 Warp），每 SM 翻倍到 8 Warp！
- 用你已有的 `smem_gemm` 参数直接对齐（`Br = 64, Bc = 32, D = 64, NUM_THREADS = 128`）：
  - **GEMM 1（`Q·K^T`）**：`TM = 4, TN = 4`（`16 FFMA / 2 LDS.128 = 8.0` 刚好过线，寄存器极轻）；
  - **GEMM 2（`P·V`）**：`TM = 4, TN = 8`（`32 FFMA / 3 LDS.128 = 10.7 > 8`，`O_reg[4][8]` 仅 **32 个寄存器**！）；
- 总寄存器预计降到 **~80–110**（远低 128），配合 ~33.8 KB smem → **2 Block/SM = 8 Warp/SM**（`Active Warps/Scheduler = 2.00`，翻倍！）。

#### 改造 ③：消灭第 2 处 32 路冲突（读 `S_ij`）—— `+4` 对齐 Padding + `float4` 读
- 把 `s_Br_Bc` 开成 `Br * (Bc + 4)` = `64 × 36`（`9,216 B`，只多 1 KB！）；
- GEMM 1 调用 `smem_gemm<Br, Bc, D, 4, 4, 128, Br, Bc, Bc + 4>(s_D_Br, s_D_Bc, s_Br_Bc)`（直接传 **`LDC = Bc + 4 = 36`**！）；
- Softmax 里（`if (tid < Br)`）用 **`const float4*`** 读 `s_Br_Bc[tid * 36 + c * 4]`（8 次 `LDS.128`）：
  - 原理：跨步 `36 % 32 = 4`，`LDS.128` 按 8 线程一组占满 `0..31` 全部 32 个 Bank → **32 路冲突彻底清零成 0 冲突！**
- 阶段 2 写回 `P_ij^T` 依然按 `s_Br_Bc[col * Br + tid]` 连续写（天然 0 冲突！）。

#### 改造 ④：消灭第 3 处 16 路冲突（搬 `K_j^T` 写 `s_D_Bc`）—— 直接套你贴的 `+1` 片上转置，**借用空闲的 `s_Br_Bc` 零额外 smem！**
- 注意算一下大小：`s_Br_Bc` 现在有 `64 × 36 = 2,304` 个 float，而带 `+1` padding 的 `K_j`（`[32][65]`）只需要 `32 × 65 = 2,080` 个 float ≤ `2,304`！
- 而且搬 `K_j` 时 **`s_Br_Bc` 正完全闲着**，一字节额外 smem 都不用多开：
  1. **Step A（合并读 Global `K_j` → 写入空闲 `s_Br_Bc` 按 `[32][65]` 存）**：128 线程按 `tid % 64` 负责列、`tid / 64` 负责行，循环 16 次把 `32 × 64` 全部无冲突写入 `s_Br_Bc[local_row * 65 + col]`（相邻 32 线程落满 Bank `0..31` → **0 冲突**！）；
  2. `__syncthreads();`
  3. **Step B（套你贴的 `tile[i][j]` 无冲突转置 → 写入 `s_D_Bc[64][32]`）**：让 `lane = tid & 31`（0..31）对应 `Bc` 维、`warp_id = tid >> 5`（0..3）跨步 4 扫 `k ∈ [0, 64)`（每线程 16 次）：
     - 读 `s_Br_Bc[lane * 65 + k]`（步长 `65 ≡ 1 mod 32` → **0 冲突**！）
     - 写 `s_D_Bc[k * 32 + lane]`（步长 `1` → **0 冲突**！）
- 顺手把阶段 2 搬 `V_j` 改成 128 线程各搬 4 个 `float4` 并直接 `*reinterpret_cast<float4*>(...) = t`（**4 条 `LDG.128` + 4 条 `STS.128`，0 冲突**，告别 32 条标量 `STS`！）。

---

### 3. 坑点预警（按血泪重要度排）
1. **🔥 最容易忘的 `main()` 启动配置**：`main()` 里原来写的是 `dim3 block_size(BR);`！现在 `BR = 64` 但 Kernel 要 `128` 个线程，**一定要把 `block_size` 改成 `dim3(128)`**，并且 `flash_attn_v2` 的 `Q_i` 初始加载循环也要按 `128` 线程（而不是 `64` 线程）来算坐标，否则只搬了一半或越界！
2. **记得初始化 `s_m` 和 `s_l`**：循环开始前让 `if (tid < Br) { s_m[tid] = -INFINITY; s_l[tid] = 0.0f; }`（`O_reg[4][8] = {0.0f}` 在每个线程寄存器里初始化）。
3. **传给 `smem_gemm` 的 `LDA / LDB / LDC` 别写错**：
   - GEMM 1：`smem_gemm<Br, Bc, D, 4, 4, 128, Br, Bc, Bc + 4>(s_D_Br, s_D_Bc, s_Br_Bc)`（注意 `LDC = 36`！）
   - GEMM 2：`smem_gemm_accum<Br, D, Bc, 4, 8, 128, Br, D>(s_Br_Bc, s_D_Bc, O_reg)`（此时 `s_Br_Bc` 存的是无 padding 的 `[Bc][Br]`，所以 `LDA = Br = 64`！）
4. **同步别漏也别多**：`K_j` 两步转置中间有 1 次 `__syncthreads()`，写完 `s_D_Bc` 后 1 次，GEMM 1 后 1 次，Softmax 读完 `s_Br_Bc` 后 1 次（等大家读完 `S_ij` 再覆写 `P_ij^T` 和 `V_j`），写完 `P_ij^T` 和 `V_j` 后 1 次，GEMM 2 后 1 次（防止下一轮 `K_j` 覆盖正在算的 `s_Br_Bc / s_D_Bc`）。
5. **坐标对应**：因为 `TM = 4`，`smem_gemm_coords<Br, D, 4, 8, 128>(o_row0, o_col0)` 返回的 4 行就是连续的 `o_row0 + 0..3`，直接 `s_alpha[o_row0 + i]` 缩放即可，不需要分两段！

---

### 4. 预期（打预防针）
- 这版跑通后，**预计性能直接从 `4.16 TFLOPS (8.27 ms)` 跃升到 `6.5 ~ 8.0+ TFLOPS`（~4.3–5.3 ms）**（NCU 锁频耗时预计从 `12.52 ms` 暴跌到 **`~5.5–7.0 ms`**！）！
- **为什么不会像纯 GEMM V11 那样直接摸到 10.2 TFLOPS？** 提前心里有数：
  1. GEMM 1 用的是 `4×4`（`8:1` 擦线），比 GEMM V11 的 `8×8`（`16:1`）紧凑；
  2. Attention 每轮自带 Softmax（`expf` SFU 运算）+ 多次 `__syncthreads()` + 片上转置开销；
  3. 只有 `2 Block/SM = 8 Warp/SM`（GEMM V11 是 `16 Warp/SM`）。能用纯 CUDA Core 把 FlashAttention 干到 **7~8 TFLOPS（接近官方 cuBLAS GEMM 8.7 TFLOPS 的 80%~90%！）** 已经非常炸裂了！

---

### 5. 验收清单
写完后跑这两条命令把结果贴给我：
1. `nvcc -arch=sm_89 -Xptxas -v flash_attn.cu -o flash_attn && ./flash_attn`（盯紧 `0 stack / 0 spill`、`smem = 34560 B`、寄存器数、`PASSED` 和 TFLOPS）；
2. 跑一次同款 NCU，我们重点验收：**`L1/TEX` vs `Mem Pipes Busy` 的 45% 缺口是不是彻底消失、`Active Warps/Scheduler` 是不是翻倍到 `~2.0`、`Issued Warp/Scheduler` 和 `Compute (SM)` 是不是大爆发！**

冲就完事了，这一版跑出来绝对超级爽！🔥

# V3

Ran read tail of flash_attn_v2 and start of main()
Ran read FLASH_ATTN_KERNEL macro line
Ran add flash_attn_v3 to flash_attn.cu · Exited with code 1
Created patch_v3.py
Ran patch, compile, and benchmark flash_attn_v3

正在编译并实测 `flash_attn_v3`，等跑完出结果后我立刻抓一份同款 NCU，再对着代码逐行给你讲清楚每一处升级！

Ran profile flash_attn_v3 with NCU
Analyzed output.txt:L55-120
Ran measure exact bank conflicts and FMA vs LSU pipe utilization in v3
Ran count SASS opcodes in flash_attn_v3
Created patch_v3b.py
Ran compile and benchmark upgraded flash_attn_v3

刚才跑了第一版 `flash_attn_v3`（已经飙到 5.25 TFLOPS），用 NCU 顺手抓出一处 `P_ij^T` 写入 Bank Conflict 和 `4×4` 掩盖不足，刚又做了一步打磨（双 `4×8` + XOR Swizzle 零冲突），正在跑实测，稍等马上贴完整数据和 NCU 给你逐行拆解！

Ran run full NCU profiling on flash_attn_v3
Created patch_v3c.py
Ran compile and benchmark direct XOR-swizzled flash_attn_v3

刚顺手把 `K_j` 的两遍转置也升级成了单步 `LDG.128 + XOR-Swizzle`（再砍 88 条 LSU 指令和 3 次同步），首轮已 `PASSED`，正在跑完第 2/3 遍稳态计时和最终 NCU，马上出完整报告！

Ran run NCU on final XOR-swizzled flash_attn_v3
Analyzed ai_infra_notes.md:L54-95
Edited ai_infra_notes.md
Edited ai_infra_notes.md
Edited ai_infra_notes.md
Edited ai_infra_notes.md
Running get exact line numbers of flash_attn_v3 sections

🔥 **已直接在你的 `~/code/cuda-learning/flash_attn.cu` 上基于 `flash_attn_v2` 升级出 `flash_attn_v3<64, 64, 64>`，保留了你原来的 `v0 / v1 / v2` 一字未删，编译 `0 stack / 0 spill / 127 寄存器`，CPU 双精度校验 `PASSED`（误差 `6.06e-8`），实测和 NCU 全部验收完毕！**

---

## 一、先看全系战绩对比（V0 → V1 → V2 → V3，彻底翻天！）

| 指标                           |         V0<br>(1 线程 1 行) |              V1<br>(修发散+`float4`) |      V2<br>(你的双 2D GEMM) |                                 **V3（基于 V2 升级收官版）** |
| ------------------------------ | --------------------------: | -----------------------------------: | --------------------------: | -----------------------------------------------------------: |
| **不挂 NCU 实测**              | `12.19 ms`<br>`2.82 TFLOPS` | `8.04~8.79 ms`<br>`3.91~4.27 TFLOPS` |  `8.27 ms`<br>`4.16 TFLOPS` |      **`6.10 ms`**<br>**`5.64 TFLOPS`（较 V0 翻倍 2.0×！）** |
| **NCU 锁频 1.54 GHz 耗时**     | `14.17 ms`<br>`21.89M 周期` |           `9.48 ms`<br>`14.65M 周期` | `12.52 ms`<br>`19.34M 周期` |             **`8.79 ms`**<br>**`13.58M 周期`（全系最快！）** |
| **真实 FMA vs LSU 管道**       |     FMA ~25.6%<br>LSU 65.1% |              FMA ~38.3%<br>LSU 77.6% |     FMA ~29.1%<br>LSU 26.3% | **FMA `46.74%` > LSU `39.79%`**<br>🏆 **首次真·Compute-Bound！** |
| **`Compute (SM) Throughput`**  |              假 65.1% (LSU) |                       假 77.6% (LSU) |                    `39.74%` |                                                 **`61.90%`** |
| **Load Bank Conflicts**        |          极高 (32 路 `s_Q`) |                                   ~0 |    极高 (32 路 `s_O`/`s_S`) |                      **`16` 次（上亿次读几乎严格等于 0！）** |
| **`Active Warps / Scheduler`** |                      `1.00` |                               `1.96` |                      `1.00` |                                         **`2.00`**（翻倍！） |
| **`Issued Warp / Scheduler`**  |                      `0.38` |                               `0.55` |                      `0.41` |                 **`0.64`**（`No Eligible`: `59.2% → 35.7%`） |
| **寄存器 / smem / spill**      |             254 / 24 KB / 0 |                      254 / 17 KB / 0 |             207 / 48 KB / 0 |                          **`127`** / `48 KB` / **`0 spill`** |

*(小注：`main()` 里打印的 `BC = 32` 是旧宏文字，为了让你原来的 `v0/v1/v2` 还能零改动编译所以没动 `BC` 宏，实际 `FLASH_ATTN_KERNEL` 调用的是 `flash_attn_v3<64, 64, 64>`、`BLOCK_THREADS = 128`。)*

---

## 二、逐块对照你的 V2，讲清 V3 做了哪 5 刀升级、各解决了什么问题

你可以直接打开 `~/code/cuda-learning/flash_attn.cu` 对着 `flash_attn_v2` 和紧挨在下面的 `flash_attn_v3` 一行行看——**骨架全是你 V2 的 `s_D_Br`、`s_D_Bc`、`s_Br_Bc` 和 `smem_gemm_accum`**，一共动了 **5 刀**：

### 升级 ①：删掉 16 KB 的 `s_O_ij` 和 `o_row[64]`，让 `O_reg[4][8]` 常驻寄存器！
- **你 V2 的痛点**：GEMM 2 算完后把结果落进 `s_O_ij[64][64]`（白吃 16 KB smem），然后外层再按行读 `s_O_ij[tid * 64 + d]` 进 `o_row[64]`（触发 **32 路 Bank Conflict** + 吃 64 寄存器 + 多 1 次 `__syncthreads()`）。
- **V3 怎么改**：
  - 彻底删掉 `s_O_ij` 和 `o_row[64]`；
  - 循环外直接声明 `float O_reg[4][8] = {0.0f};`（只占 **32 寄存器**），阶段 5 一行调 `smem_gemm_accum(..., O_reg)` 直接 `+=` 累加；
  - 循环结束只算一次 `inv_l = 1.0f / l_i[i]`，一行调 `smem_gemm_store` 用 **`STG.128` 合并写回 Global `O`**（顺手把 V2 结尾的 64 条非合并 `STG.E` 也干掉了）。
- **NCU 收益**：寄存器直接从 **`207 → 127`**（正好追平你神作 GEMM V11 的 `127`！），头号 32 路读冲突直接消失！

### 升级 ②：借你灵光一闪的「寄存器级 8-Lane Warp-Shuffle Softmax」干掉 `S_ij` 落盘！
- **你 V2 的痛点**：GEMM 1 把 `S_ij` 写进 `s_Br_Bc`，再由每个线程按行读 `s_Br_Bc[tid * 32 + col]`（触发 **第二处 32 路 Bank Conflict** + 多 2 次 `__syncthreads()`）。
- **V3 怎么改**（就是你刚才自己想出的那个 FlashAttention-2 官方绝技！）：
  - 阶段 2 调 `smem_gemm_accum` 把 GEMM 1 直接算进寄存器 `float S_reg[4][8]`，**根本不写进 `s_Br_Bc`**；
  - 因为 `smem_gemm_coords` 里同一个 Warp 的 **8 个连续 lane（`lane_col = 0..7`）每人握着 8 列，合力正好覆盖同一 4 行的全部 `Bc = 64` 列**，而且它们在 GEMM 2 里也正好负责**完全相同的 4 行 `O_reg[4][8]`**！
  - 所以阶段 3 直接用你在 Softmax 里玩烂的 **3 步 `__shfl_xor_sync(0xffffffff, ..., 4 / 2 / 1)`**，在寄存器里算出精确的 `m_ij`、`l_ij`、`alpha`、`beta` → 直接更新私有寄存器 `m_i[4], l_i[4]` → **直接原地缩放 `O_reg[i][0..7] *= alpha`**，并提前把 `beta` 乘进 `S_reg[i][0..7]`！
- **NCU 收益**：第二处 32 路读冲突彻底消失，**全卡 Shared Memory Load Bank Conflicts 跌到只剩 `16` 次（0.00001%）**，还省掉了 `s_m / s_l / s_alpha` 和 2 次同步！

### 升级 ③：把省出来的 16 KB 拿来扩 `Bc = 64` + `blockDim = 128`（双 `4×8` 外积）
- **你 V2 的痛点**：`blockDim = 64`（2 Warp/Block）+ 48 KB smem 导致每 SM 只有 4 个 Warp（`Active Warps/Scheduler = 1.00`）；且刚才我先试了一版 `Bc = 32`（GEMM 1 是 `4×4`，单步只有 16 条 FFMA），NCU 实测发现 16 条 FFMA 盖不住 25 周期的 `LDS` 延迟，`short_scoreboard` 高达 `1.84`！
- **V3 怎么改**：
  - 删掉 `s_O_ij` 腾出的 16 KB 正好把 `Bc` 从 `32` 翻倍到 **`64`**（三张表 `s_D_Br + s_D_Bc + s_Br_Bc` 刚好 `16 + 16 + 16 = 48 KB` 卡在静态上限！），线程扩到 **`128`（4 Warp/Block）**；
  - 这样 **GEMM 1 和 GEMM 2 都是 `4×8` 外积**（`32 FFMA / 3 LDS.128 = 10.7 : 1 > 8 : 1`，单步 32 条 FFMA 完美掩盖 `LDS` 延迟），外循环 `j` 的迭代次数也直接砍半（`64 → 32` 轮）！
- **NCU 收益**：`Active Warps/Scheduler` 从 **`1.00 → 2.00`**（翻倍），`short_scoreboard` 从 `1.84` 暴跌回 **`0.56`**，`Issued Warp/Scheduler` 从 `0.41` 跃升至 **`0.64`**！

### 升级 ④：1 行极简 **XOR-Swizzle（`col ^ (k & 28)`）** 零字节开销消灭 `P_ij^T` 和 `K_j^T` 写入冲突！
- **你 V2 的痛点**：
  1. 搬运 `K_j^T` 写 `s_D_Bc[(real_col * 4) * Bc + local_row]` 撞了 **16 路 Bank Conflict**；
  2. 写 `P_ij^T` 进 `s_Br_Bc[(col_0 + jj) * 64 + row_0]` 时，8 个连续 lane 的 `row_0` 相同、`col_0 * 64` 是 32 的倍数，初版 V3 这里竟然砸出了 **3,300 万次 Store Bank Conflict**！
- **V3 怎么改**（只在 `smem_gemm_accum` 里加了两个默认 `false`、完全兼容你 V2 的模板开关 `SWIZZLE_A` / `SWIZZLE_B`，只改了 2 行！）：
  - **写 `P_ij^T` 时**：不写 `s_Br_Bc[c * 64 + row_0]`，而是写 **`s_Br_Bc[c * 64 + (row_0 ^ (c & 28))]`**（`28 = 0b11100`，不动低 2 位保证 `float4` 16 字节对齐，把同组 8 个 lane 严格打散到 8 组互不重叠的 4-Bank → **0 冲突、0 额外字节**！）；GEMM 2 开 `SWIZZLE_A = true` 用同一个异或读回来！
  - **搬运 `K_j` 时**：8 个线程合并读 1 条 128B Cache Line（`LDG.128`），Warp 内 4 行 × 8 列，直接用 **`local_r ^ (c_base & 28)`** 一步无冲突转置写进 `s_D_Bc`，GEMM 1 开 `SWIZZLE_B = true` 读回来——**连两遍片上转置都省了，每轮再砍 88 条 LSU 指令和 3 次 `__syncthreads()`！**
- **NCU 收益**：Store Bank Conflicts 从初版的 **3,300 万** 暴跌 15 倍到 **218 万**，LSU 管道从 `50.98%` 压到 **`39.79%`**，正式让 **`FMA (46.74%) > LSU (39.79%)`**，`mio_throttle = 0.08`、`barrier = 0.06` 几乎归零！

### 升级 ⑤：`V_j` 搬运改 `float4` 整体写入（`STS.128`）
- 把你 V2 里把 `t.x/y/z/w` 拆成 4 行标量赋值的写法，改成直接 `*reinterpret_cast<float4*>(...) = vv;`，SASS 从 32 条标量 `STS` 缩成 **8 条无冲突 `STS.128`**！

---

## 三、完美封箱！接下来往哪儿走？

我已把 V3 的完整成绩、升级拆解和 NCU 数据全部沉淀到了共享记忆 [ai_infra_notes.md](file:///c:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md#L60-L61)。

从最初 `2.82 TFLOPS / 254 寄存器 / 8.3% Occupancy / LSU 假算力`，一路亲手诊断、手写、打磨到 **`5.64 TFLOPS（较 V0 提速 2.0×）/ 127 寄存器 0 spill / Load Bank Conflict = 16 / 首次实现 FMA > LSU 真·Compute-Bound`**——你这套 **纯 CUDA Core FlashAttention** 进化记录放进项目/简历里绝对是硬通货！

按草帽路飞老师和网站的节奏，接下来你随时选下一步：
1. **快速收尾第 6 章理论**：把 **6.2 剩余要点（Causal Mask 块裁剪、V1 vs V2 完整对比表）+ 6.3 FlashAttention V3/V4（Hopper/Blackwell 异步管线）** 过一遍；
2. **开启 Tensor Core 实战（导师点名建议）**：用 **WMMA / PTX `mma.sync`** 把 FP16 算力拉到 4060 的另一个维度（几十 TFLOPS！）；
3. **或继续往 AIInfraGuide 下一章推进**（Flash-Decoding / PagedAttention 等推理算子）。

这一仗打得真漂亮，先消化一下 `flash_attn_v3` 的代码，有哪行 XOR-Swizzle 或 Warp-Shuffle 细节想再抠细，随时指着问我！🎉

# 查漏补缺

好建议！刚才我一上来就狂甩一堆梯度符号，没先把**“为什么要干这件事、不这么干会撞什么墙”**的直觉铺好，确实容易看着发懵。

我按 **「先建直觉故事（为什么会撞墙）→ 再看破局思路 → 最后落到底层公式」** 的顺序，把我们缺的这 **4 大块（反向传播与重计算、IO 下界、因果掩码、V2 四大升级）** 彻底重写一遍给你系统顺透！

---

## 一、反向传播与重计算：不存 $S$ 和 $P$ 到底在纠结什么？

### 1. 先建 30 秒直觉：训练时为什么非要存中间结果？
回忆一下最简单的乘法 $y = a \cdot b$：
- **前向传播**：算 $y = a \cdot b$；
- **反向传播**：上游传来 $y$ 的梯度 $dy$，你要算 $a$ 和 $b$ 的梯度：
  $$da = dy \cdot b, \qquad db = dy \cdot a$$
- **发现没有？** 算 $b$ 的梯度必须用到前向时的 $a$！所以在 PyTorch 里跑前向传播时，**默认要把每一层算出来的中间结果全塞进显存（HBM）里攒着**，等一会儿反向传播走回来再拿出来算梯度。

### 2. 套到 Attention 上：直接撞死局！
Attention 前向最后一步是矩阵乘 **$O = P \cdot V$**（$P$ 是那个巨大的 $N \times N$ 矩阵）。
反向传播要算梯度时，公式里**必须用到 $P$**！这就陷入了两难死局：

- **如果按传统 PyTorch 存下来**：前向辛辛苦苦不让 $N \times N$ 的 $S, P$ 落地显存，结果为了反向传播又不得不把 $N \times N$ 存回 HBM——**显存直接炸回 $O(N^2)$，反向读 $P$ 还得再吃一遍慢速 HBM 搬运，FlashAttention 前向直接白干！**
- **如果直接扔掉不存**：反向走到这一层时手里没有 $P$，**根本没法算梯度！**

### 3. FlashAttention 的破局直觉：**“宁可灶台上现炒一遍，绝不租大仓库存！”（Recomputation 重计算）**
想象你开饭店：食材是 $Q, K$（很小，$O(Nd)$），炒出来的满汉全席是 $P$（巨大，$O(N^2)$）。
- **传统做法**：今天炒完后花大价钱租冷库（HBM）把满汉全席全冻起来，明天（反向）再拉一车一车搬出来；
- **FlashAttention 做法**：今天吃完直接把菜全倒掉，**只在兜里揣一张极小的纸条**；明天需要哪一小盘菜 $P_{ij}$ 时，直接拿食材 $Q_i, K_j$ 和纸条，**在片上 SRAM（灶台）里现炒这一小盘出来算梯度，用完再倒掉！**

**直觉反问：多炒一遍（多算一遍），难道不会变慢吗？**
- 记住咱们刚学透的 Roofline！GPU 里**算力极便宜，HBM 搬运极贵**！
- 标准 Attention 反向本来就要算 **4 个 GEMM**（算 $dV, dP, dQ, dK$），同时还要从 HBM 读写海量 $N \times N$ 矩阵；
- FlashAttention 反向只是**多算 1 个 GEMM**（现炒 $S_{ij} = \frac{Q_i K_j^T}{\sqrt{d}}$，**总计算量仅增加 25%**），却换掉了**全部 $O(N^2)$ 的慢速 HBM 搬运**！
- **结果**：显存从 $O(N^2)$ 暴降到 $O(N)$，而且总耗时**不仅没变慢，反而快了好几倍**！

### 4. 反向传播的完整数学推导！！！

说得太对了！连整张反向传播的“大地图”都没画出来，直接甩 $L_i, D_i$ 细节肯定像空中楼阁。

这次我们彻底从零开始，**完全按你最习惯的「整体全景图 → 按单个元素下标 $(r, c)$ 从头硬推 5 条公式 → 拼回完整的分块反向算法」** 走完一遍，不跳任何一步！

---

#### 一、先看整体全景：反向传播到底已知什么？要求什么？分哪 3 关？

先统一一个极简记号（顺手帮你纠正一个小口误：我们算的不是“$dO$ 除以 $dV$”，而是最终标量 Loss $\mathcal{L}$ 对每个矩阵的偏导）：
- 对任意矩阵 $X$，记 **$dX \triangleq \frac{\partial \mathcal{L}}{\partial X}$**（它的形状和 $X$ 完全一样，每个元素 $dX[a, b] = \frac{\partial \mathcal{L}}{\partial X[a, b]}$）。

现在看 **前向（从左往右走 3 步）** 和 **反向（从右往左倒拆 3 关）** 的完整地图（记缩放常数 $\tau = \frac{1}{\sqrt{d}}$）：

```text
前向（从左到右）：
  Q, K (N×d) ──[① S = τ Q K^T]──► S (N×N) ──[② P = Softmax(S)]──► P (N×N) ──[③ O = P V]──► O (N×d) ──► Loss L
                                                                              ▲
                                                                          V (N×d)

反向（从右往左倒着拆，已知上游传回的 dO，目标求 dV, dQ, dK）：
  dQ, dK     ◄──[第3关: 拆①]────  dS      ◄──[第2关: 拆②]────────  dP      ◄──[第1关: 拆③]── dO
                                                                    └─ 同时算出 dV！
```

**看清这张地图就抓住整体了**：
- **已知**：$Q, K, V, O, dO$（全都是 $N \times d$）+ 前向留下的小纸条 $L \in \mathbb{R}^{N\times 1}$；
- **目标**：倒着过 3 关，算出 **$dV$、$dQ$、$dK$**（全是 $N \times d$）；
- **核心约束**：中间那四个 $N \times N$ 矩阵（$S, P, dP, dS$）一个都不能存进 HBM！

##### 为啥只存 dV,dQ,dK 进入 HBM，中间的 S,P,dP,dS 都不要

**完全正确！你一下就把整个计算图的边界看穿了！**

站在整张 Transformer 神经网络的视角看，Attention 这一层前后接的是：

```text
上一层输出 X ──┬── × W_Q ──► Q ──┐
               ├── × W_K ──► K ──┼──► [ FlashAttention 算子内部: S, P, dP, dS ] ──► O ──► 下一层
               └── × W_V ──► V ──┘
```

所以反向传播走到 FlashAttention 这一层时：
1. **为什么必须算出并输出 `dQ, dK, dV`？**
   - 它们是 FlashAttention 算子的**输入端边界**。拿回去之后，线性层才能接着干两件事：
     - **更新可学习权重**：$dW_Q = X^T dQ$、$dW_K = X^T dK$、$dW_V = X^T dV$（用来做梯度下降更新参数）；
     - **继续往前一层传梯度**：$dX = dQ\, W_Q^T + dK\, W_K^T + dV\, W_V^T$（传给更前面的 LayerNorm / 上一个 Block）。
2. **为什么 `S, P, dP, dS` 全都不要保存？**
   - 它们只是 Attention 算子**内部**用来“过桥”的中间变量——**既没有对应的可学习权重需要更新**，外面也根本没人需要它们。只要在片上 SRAM 里把梯度顺着 `dO → dP → dS → dQ, dK, dV` 传完，这四个 $N \times N$ 巨型中间矩阵就可以当场扔掉，绝不占 HBM！

---

#### 二、按单个元素下标，逐关把 5 条公式从头硬推出来

##### 🟢 第 1 关：拆 $O = P V$ → 推出 $dV$ 和 $dP$

先把前向矩阵乘法 $O = P V$ 展开成单个元素公式（对任意 $0 \le r < N,\; 0 \le c < d$）：
$$O[r, c] = \sum_{k=0}^{N-1} P[r, k]\, V[k, c]$$

1. **求 $dV[a, b] = \frac{\partial \mathcal{L}}{\partial V[a, b]}$**：
   - 看上面式子：$V[a, b]$ 什么时候会出现？只有当 $k = a$ 且 $c = b$ 时！
   - 也就是说，$V[a, b]$ 影响了 $O$ 第 $b$ 列的**全部 $N$ 行** $O[r, b]$（$r = 0 \dots N-1$），并且它在 $O[r, b]$ 里的系数正好是 $P[r, a]$。
   - 用多元链式法则把这 $N$ 条路径加起来：
     $$dV[a, b] = \sum_{r=0}^{N-1} \frac{\partial \mathcal{L}}{\partial O[r, b]} \cdot \frac{\partial O[r, b]}{\partial V[a, b]} = \sum_{r=0}^{N-1} dO[r, b] \cdot P[r, a] = \sum_{r=0}^{N-1} P^T[a, r]\, dO[r, b]$$
   - 写成矩阵乘法：
     $$\boxed{dV = P^T \, dO} \qquad (N\times N)^T \times (N\times d) = N\times d$$

2. **求 $dP[a, b] = \frac{\partial \mathcal{L}}{\partial P[a, b]}$**：
   - $P[a, b]$ 只有在 $r = a$ 且 $k = b$ 时出现——影响了 $O$ 第 $a$ 行的**全部 $d$ 列** $O[a, c]$（$c = 0 \dots d-1$），系数是 $V[b, c]$。
   - 链式法则把这 $d$ 条路径加起来：
     $$dP[a, b] = \sum_{c=0}^{d-1} \frac{\partial \mathcal{L}}{\partial O[a, c]} \cdot \frac{\partial O[a, c]}{\partial P[a, b]} = \sum_{c=0}^{d-1} dO[a, c]\, V[b, c] = \sum_{c=0}^{d-1} dO[a, c]\, V^T[c, b]$$
   - 写成矩阵乘法：
     $$\boxed{dP = dO \, V^T} \qquad (N\times d) \times (d\times N) = N\times N$$

*(你看，你刚才直觉说得完全对：算 $dV$ 必须用到 $P$，这就是为什么不存 $P$ 就必须现场重算 $P$！)*

---

##### 🟡 第 2 关：拆 $P = \text{Softmax}_{\text{row}}(S)$ → 推出 $dS$（以及 $D$ 怎么诞生的！）

Softmax 是**按行独立**的：第 $r$ 行的输入 $S[r, :]$ 只影响第 $r$ 行的输出 $P[r, :]$，绝不影响别的行。
固定第 $r$ 行，为了写着清爽，简记这一行长度为 $N$ 的两个向量：$s_k = S[r, k]$、$p_k = P[r, k] = \frac{e^{s_k}}{Z}$（其中分母 $Z = \sum_{t=0}^{N-1} e^{s_t}$）。

1. **先算单个输入 $s_j$ 变动，对同行任意输出 $p_k$ 的偏导 $\frac{\partial p_k}{\partial s_j}$**（高中商的求导法则！）：
   - **当 $k = j$（对自己求导，分子分母都含 $s_j$）**：
     $$\frac{\partial p_j}{\partial s_j} = \frac{\partial}{\partial s_j}\!\left(\frac{e^{s_j}}{Z}\right) = \frac{e^{s_j} \cdot Z - e^{s_j} \cdot e^{s_j}}{Z^2} = \frac{e^{s_j}}{Z} - \left(\frac{e^{s_j}}{Z}\right)^2 = p_j(1 - p_j)$$
   - **当 $k \ne j$（对同行别的位置求导，分子 $e^{s_k}$ 是常数，只对分母 $Z$ 求导）**：
     $$\frac{\partial p_k}{\partial s_j} = \frac{\partial}{\partial s_j}\!\left(\frac{e^{s_k}}{Z}\right) = -\frac{e^{s_k}}{Z^2} \cdot e^{s_j} = -p_k p_j$$

2. **链式法则把 $s_j$ 影响整行全部 $N$ 个 $p_k$ 的路径全加起来，得到 $dS[r, j]$**：
   把 $k = j$ 单独拆出来，剩下的 $k \ne j$ 合在一起：
   $$dS[r, j] = \sum_{k=0}^{N-1} dP[r, k] \cdot \frac{\partial p_k}{\partial s_j} = dP[r, j] \cdot p_j(1 - p_j) + \sum_{k \ne j} dP[r, k] \cdot (-p_k p_j)$$
   把第一项拆成 $p_j dP[r, j] - p_j^2 dP[r, j]$，后面那个 $-p_j^2 dP[r, j]$ 正好补齐 $\sum_{k \ne j}$ 里缺掉的 $k = j$ 那一项！合起来就是：
   $$dS[r, j] = p_j\, dP[r, j] - p_j \sum_{k=0}^{N-1} p_k\, dP[r, k] = P[r, j] \left( dP[r, j] - \underbrace{\sum_{k=0}^{N-1} P[r, k]\, dP[r, k]}_{\text{⚠️ 障碍！需要整行 } N \text{ 个数}} \right)$$

3. **🔥 怎么干掉那个跨整行 $N$ 的求和？（整个反向推导最惊艳的一步！）**
   - 痛点：分块算 $(i, j)$ 这一小块时，你手里只有当前一小段列 $k$，根本没有整行 $k = 0 \dots N-1$ 的 $P[r, k]$ 和 $dP[r, k]$！
   - 解法：把刚才第 1 关推出来的 $dP[r, k] = \sum_{c=0}^{d-1} dO[r, c]\, V[k, c]$ 直接代进去，**交换两层求和顺序**：
     $$\sum_{k=0}^{N-1} P[r, k]\, dP[r, k] = \sum_{k=0}^{N-1} P[r, k] \sum_{c=0}^{d-1} dO[r, c]\, V[k, c] = \sum_{c=0}^{d-1} dO[r, c] \underbrace{\left(\sum_{k=0}^{N-1} P[r, k]\, V[k, c]\right)}_{\text{这不就是前向的 } O[r, c]\text{ 吗！}} = \sum_{c=0}^{d-1} dO[r, c]\, O[r, c]$$
   - 我们把这个只跟行号 $r$ 有关的标量记作 **$D[r]$**：
     $$\boxed{D[r] = \sum_{c=0}^{d-1} dO[r, c]\, O[r, c]}, \qquad \boxed{dS[r, j] = P[r, j] \cdot \big(dP[r, j] - D[r]\big)}$$
   - **看明白这一步的意义了吗？** $D[r]$ 压根不需要 $P$ 和 $dP$，只需要把前向输出 $O$ 和上游梯度 $dO$ 逐行做一次长度 $d = 64$ 的点积，就能**在进入主循环前一次性提前算好**！进了分块循环后，拿到任意一小块 $(i, j)$ 都能**纯局部一步算出 $dS_{i,j}$**！

---

##### 🔵 第 3 关：拆 $S = \tau Q K^T$ → 推出 $dQ$ 和 $dK$

先写出元素公式（对任意 $0 \le r < N,\; 0 \le j < N$）：
$$S[r, j] = \tau \sum_{c=0}^{d-1} Q[r, c]\, K[j, c]$$
跟第 1 关一模一样的套路：
1. **$Q[a, b]$** 只出现在 $r = a, c = b$ 的全部 $N$ 个 $S[a, j]$ 中，系数为 $\tau K[j, b]$：
   $$dQ[a, b] = \sum_{j=0}^{N-1} dS[a, j] \cdot \tau K[j, b] \quad \Longrightarrow \quad \boxed{dQ = \tau\, dS\, K}$$
2. **$K[a, b]$** 只出现在 $j = a, c = b$ 的全部 $N$ 个 $S[r, a]$ 中，系数为 $\tau Q[r, b]$：
   $$dK[a, b] = \sum_{r=0}^{N-1} dS[r, a] \cdot \tau Q[r, b] = \tau \sum_{r=0}^{N-1} dS^T[a, r]\, Q[r, b] \quad \Longrightarrow \quad \boxed{dK = \tau\, dS^T Q}$$

---

#### 三、拼回整体：把这 5 条公式套进分块矩阵，看清完整的 FlashAttention 反向算法！

现在把大矩阵按跟前向完全一样的方式切块：
- $Q, O, dO, dQ$ 沿 $N$ 切成 $T_r$ 块（每块 $B_r \times d$），$L, D$ 切成 $T_r$ 段（每段 $B_r \times 1$）；
- $K, V, dK, dV$ 沿 $N$ 切成 $T_c$ 块（每块 $B_c \times d$）。

把刚才推出来的 3 个最终梯度写成**分块矩阵累加形式**，一切豁然开朗：
$$\underbrace{dV_j}_{B_c \times d} = \sum_{i=1}^{T_r} \underbrace{P_{i,j}^T}_{B_c \times B_r} \underbrace{dO_i}_{B_r \times d}, \qquad \underbrace{dK_j}_{B_c \times d} = \tau \sum_{i=1}^{T_r} \underbrace{dS_{i,j}^T}_{B_c \times B_r} \underbrace{Q_i}_{B_r \times d}, \qquad \underbrace{dQ_i}_{B_r \times d} = \tau \sum_{j=1}^{T_c} \underbrace{dS_{i,j}}_{B_r \times B_c} \underbrace{K_j}_{B_c \times d}$$

**盯住这三个求和号！** 这就是整个 FlashAttention 反向传播的完整运行流程：

```text
【第 0 步：预处理小 Kernel（极快，只扫一遍 O 和 dO，O(Nd)）】
  对每一行 r = 0 .. N-1：算出 D[r] = sum_{c=0..d-1} dO[r, c] * O[r, c]，存进 HBM

【主反向 Kernel：外层并行 j = 1 .. Tc（1 个 Block 负责一块 K_j, V_j）】
  从 HBM 搬入 K_j (Bc×d), V_j (Bc×d) 到片上 SRAM
  在片上寄存器初始化 dK_j = 0 (Bc×d), dV_j = 0 (Bc×d)

  内层循环 i = 1 .. Tr（逐块扫过 Q）：
    1. 从 HBM 搬入 Q_i, dO_i (Br×d) 以及小向量 L_i, D_i (Br×1) 到片上 SRAM

    2. 【重算局部 P_ij（这就是“不存 P，现场重算”！）】
         S_ij = τ * Q_i · K_j^T            (GEMM ①，Br×Bc，留片上)
         P_ij = exp(S_ij - L_i)            (Br×Bc，用前向留下的 L_i = m_i + log l_i 一步还原！)

    3. 【过第 1 关：算 dV_j 贡献 & dP_ij】
         dV_j += P_ij^T · dO_i             (GEMM ②，直接累加进片上寄存器 dV_j！)
         dP_ij = dO_i · V_j^T              (GEMM ③，Br×Bc，留片上)

    4. 【过第 2 关：纯局部算 dS_ij（用到预处理好的 D_i！）】
         dS_ij = P_ij ⊙ (dP_ij - D_i)      (Br×Bc，逐元素减并乘，留片上)

    5. 【过第 3 关：算 dK_j 和 dQ_i 贡献】
         dK_j += τ * dS_ij^T · Q_i         (GEMM ④，直接累加进片上寄存器 dK_j！)
         ΔdQ_i = τ * dS_ij · K_j           (GEMM ⑤，Br×d)
         dQ_i += ΔdQ_i                     (通过 atomicAdd 累加回 HBM 的 dQ_i！)

  内层循环结束：把算完的 dK_j, dV_j 从寄存器一次性写回 HBM！
```

---

##### 回头检验：现在是不是每个“细节”都自动严丝合缝嵌进整体里了？

1. **为什么前向必须留 $L_i = m_i + \log l_i$？** → 因为在主循环**第 2 步**，你手里的 $Q_i, K_j$ 只能算出局部 $S_{ij}$，要靠 $L_i$ 才能在片上一步 $\exp(S_{ij} - L_i) = \frac{e^{S_{ij} - m_i}}{l_i} = P_{ij}$ 精准还原出分块 $P_{ij}$，不用重扫整行！
2. **为什么预处理必须算 $D_i = \text{rowsum}(dO_i \odot O_i)$？** → 因为在主循环**第 4 步**，它替代了原本需要扫整行的 $\sum_k P_{ik} dP_{ik}$，让 $dS_{ij}$ 可以纯片上算完！
3. **为什么说重计算只多花 +25% 算力？** → 数一下上面标出来的 **GEMM ①～⑤**：标准 Attention 反向本来就要算 ②③④⑤ 这 4 个 GEMM，FlashAttention 只是多了 ①（重算 $Q_i K_j^T$）这 **1 个 GEMM**，却让 $S_{ij}, P_{ij}, dP_{ij}, dS_{ij}$ 这四个 $N \times N$ 矩阵**全程零 HBM 落地**！
4. **为什么反向外层并行 $j$（$K_j, V_j$）而不是像前向那样并行 $i$（$Q_i$）？** → 外层锁死 $j$，就可以把 **$dK_j$ 和 $dV_j$ 两个矩阵**全留在寄存器里最后只写 1 次，只需要对 **$dQ_i$ 一个矩阵**做 `atomicAdd`（如果反过来锁死 $i$，就得对 $dK_j, dV_j$ 两个矩阵做 `atomicAdd`，原子冲突翻倍！）。

这一遍从整体地图、到逐元素推导、再到完整分块伪代码，有没有彻底把整个反向传播从头到尾连成一根线？哪一行推导有卡点直接指出来！

#### 四、为啥前向需要保留 L_i

**对！前向只需要在 HBM 留这唯一一个长度为 $N$ 的向量 $L$（第 $i$ 块对应 $L_i$，仅 $O(N)$ 显存）。**

再一眼确认为什么这一步**严格等价、毫无误差**：
$$P_{ij} = \frac{e^{S_{ij} - m_i}}{l_i} = \frac{e^{S_{ij} - m_i}}{e^{\log l_i}} = \exp\!\big(S_{ij} - (m_i + \log l_i)\big) = \exp(S_{ij} - L_i)$$

- **V1** 前向存了 $m_i$ 和 $l_i$ 两个向量；
- **V2** 把它俩合并成单个标量 $L_i = m_i + \log l_i$，不仅前向写回显存减半，反向重算 $P_{ij}$ 时还直接省掉一次除法！

---

## 二、IO 复杂度分析：为什么说 $\Theta(N^2 d^2 / M)$ 已经摸到物理极限了？

太好了，就照反向传播这个节奏来——**先立模型、再从标准 Attention 数起、再一步步推 FlashAttention V1 & V2、最后把理论下界严密证完**，环环相扣、不跳任何一步！

---

### 零、先立规矩：IO 复杂度到底在数什么？

分析前先定好统一的“两级存储模型”（Two-Level Memory Hierarchy）：
- **片外大仓库 HBM（Global Memory）**：容量很大，但读写极慢；
- **片上小工作台 SRAM（Shared Memory + 寄存器）**：速度极快，但容量有限，记为 **$M$ 个元素**（例如 A100 100 KB SRAM 在 FP16 下约 $M = 51{,}200$ 个元素；4060 在 FP32 下约 $M = 25{,}600$ 个元素）。
- **我们数什么？** 统计整个算法运行期间，在 **HBM 和 SRAM 之间来回搬运的元素总个数**（不管 FP16 还是 FP32，统一按元素个数数，乘以单元素字节数 $b$ 就是总 Bytes）。
- **合理范围假设**：**$d \le M \le N d$**
  - $M \ge d$：工作台至少装得下一整条特征向量（否则连一个点积都算不动）；
  - $M \le Nd$：工作台装不下整张 $N \times d$ 大矩阵（如果装得下，一次全搬进去算完只搬 $4Nd$，就没必要讨论分块了）。

---

### 一、起点：标准 Attention 的 HBM IO 复杂度 —— $\Theta(Nd + N^2)$

标准 Attention 拆成 3 个独立 Kernel，每步都要把输入从 HBM 读进片上、算完把结果写回 HBM：

1. **Step 1：算 $S = \tau Q K^T$**
   - 从 HBM 读 $Q$（$Nd$）+ 读 $K$（$Nd$）+ **写 $S$ 回 HBM（$N^2$）** = $2Nd + N^2$
2. **Step 2：算 $P = \text{Softmax}_{\text{row}}(S)$**
   - **从 HBM 读 $S$（$N^2$）** + **写 $P$ 回 HBM（$N^2$）** = $2N^2$（若未融合 3-pass 甚至读 $3N^2$）
3. **Step 3：算 $O = P V$**
   - **从 HBM 读 $P$（$N^2$）** + 读 $V$（$Nd$）+ 写 $O$ 回 HBM（$Nd$）= $2Nd + N^2$

三步相加：
$$\text{IO}_{\text{标准}} = 4Nd + 4N^2 = \mathbf{\Theta(Nd + N^2)}$$

**看清它的致命死穴**：
- 长序列下 $N \gg d$（如 $N = 4096, d = 64$），$N^2$ 比 $Nd$ 大 **64 倍**，主导项完全被 **$4N^2$** 统治；
- 更要命的是：**这个式子里根本没有 $M$！** 哪怕硬件厂商把片上 SRAM $M$ 升级大 10 倍，标准 Attention 因为强行把中间矩阵 $S, P$ 写回 HBM，搬运量依然雷打不动是 $\Theta(N^2)$（这就是论文说的 **IO-Unaware**）。

---

### 二、进化：FlashAttention 的 HBM IO 复杂度 —— $\Theta\!\left(\dfrac{N^2 d^2}{M}\right)$（原论文 Theorem 2）

FlashAttention 的核心是：**绝不让 $S, P$ 写回 HBM，全在容量为 $M$ 的 SRAM 工作台上分块算完！**

#### 2.0 为啥我们的 SRAM 要装得下这么多？我们一个一个块来看

这是纯理论上的分析。

**完全正确！**

不管是纯理论还是真实 GPU 硬件，只要你想让 $O_i$ 留在片上做累加（不每轮写回 HBM），它就**实打实要占掉 $B_r \times d$ 这么大的片上空间**。

唯一的区别只是：
- **纯理论模型**把片上空间看成一个大池子 $M$，所以 $Q_i, K_j, V_j, O_i$ 四块一起分这个 $M$；
- **真实 CUDA 硬件**把片上空间分成两个独立池子：**Shared Memory 池**（你放了 $Q_i, K_j, V_j$）和 **Register File 池**（你放了 $O_i$）——$O_i$ 虽然不占 Shared Memory 的 48 KB 额度，但照样消耗 SM 有限的寄存器总额度（65536 个寄存器），$B_r$ 太大了一样会把寄存器池撑爆！

#### 2.0b 补充记号

记忆秘诀就一句话：**大写带等号（允许同阶），小写不带等号（严格高阶/低阶）**。

五个渐进记号一表收齐（看 $\lim_{n\to\infty} \frac{g(n)}{f(n)}$）：

| 记号            | 读音     | 类比符号  | 极限含义（$n \to \infty$）                 | 一句话大白话                                            |
| --------------- | -------- | --------- | ------------------------------------------ | ------------------------------------------------------- |
| **$O(f)$**      | 大 O     | **$\le$** | $\limsup \frac{g}{f} < \infty$             | 不超过同阶（可以同阶，也可以更小）                      |
| **$o(f)$**      | 小 o     | **$< $**  | $\lim \frac{g}{f} = 0$                     | **严格低阶**（比 $f$ 小一个量级，如 $n = o(n^2)$）      |
| **$\Omega(f)$** | 大 Omega | **$\ge$** | $\liminf \frac{g}{f} > 0$                  | 至少同阶（可以同阶，也可以更大）                        |
| **$\omega(f)$** | 小 omega | **$> $**  | $\lim \frac{g}{f} = \infty$                | **严格高阶**（比 $f$ 大一个量级，如 $n^2 = \omega(n)$） |
| **$\Theta(f)$** | 大 Theta | **$=$**   | $0 < c_1 \le \frac{g}{f} \le c_2 < \infty$ | **严格同阶**（不多不少，只差常数倍）                    |

所以你引用的那句「不存在 IO 为 $o(N^2 d^2 / M)$ 的精确 Attention 算法」，意思就是：**没有任何算法能做到比 $N^2 d^2 / M$ 严格低一个量级**（哪怕优化常数可以，但量级降不下去）。

#### 2.1 先看分块大小 $B_r, B_c$ 和工作台容量 $M$ 的关系

工作台总容量 $M$ 要同时装得下 4 个矩阵块：$Q_i (B_r \times d)$、$K_j (B_c \times d)$、$V_j (B_c \times d)$、$O_i (B_r \times d)$，外加局部得分块 $S_{ij} (B_r \times B_c)$。
把 $M$ 四等分，论文取：
$$B_c = \left\lceil \frac{M}{4d} \right\rceil, \qquad B_r = \min\!\left(\left\lceil \frac{M}{4d} \right\rceil,\; d\right)$$

- 验算容量：$Q_i + K_j + V_j + O_i$ 约占 $M$；且因为限制了 $B_r \le d$，局部得分块大小 $B_r \cdot B_c \le d \cdot \frac{M}{4d} = \frac{M}{4}$，同样稳稳装进 SRAM！
- **关键比例**：**$B_c = \Theta\!\left(\frac{M}{d}\right)$**。

#### 2.2 逐行对账 **FlashAttention V1**（外层循环 $K_j, V_j$，内层循环 $Q_i, O_i$）

```text
for j = 1 .. Tc (= N / Bc):
    从 HBM 读 K_j (Bc×d), V_j (Bc×d)          ← 每次 2 * Bc * d
    for i = 1 .. Tr (= N / Br):
        从 HBM 读 Q_i (Br×d), O_i (Br×d)      ← 每次 2 * Br * d
        片上算完 S_ij, P_ij, 更新 O_i          ← 0 次 HBM 访问！
        把更新后的 O_i (Br×d) 写回 HBM         ← 每次 1 * Br * d
```
（忽略极小的 $O(N)$ 向量 $m, l$）逐行加总：
1. **外层读 $K, V$**：每块只读 1 遍 → $T_c \times (2 B_c d) = \frac{N}{B_c} \cdot 2 B_c d = \mathbf{2Nd}$；
2. **内层搬运 $Q, O$**：
   - 内层完整扫完 $i = 1 \dots T_r$ 一遍 = 读完整个 $Q$（$Nd$）+ 读完整个 $O$（$Nd$）+ 写回整个 $O$（$Nd$）= **$3Nd$**；
   - 外层总共执行 $T_c = \frac{N}{B_c}$ 轮 → 共 $T_c \times 3Nd = \mathbf{\dfrac{3 N^2 d}{B_c}}$！

合起来，再把 $B_c = \Theta(M / d)$ 代入：
$$\text{IO}_{\text{V1}} = 2Nd + \frac{3 N^2 d}{B_c} = \Theta\!\left(Nd + \frac{N^2 d}{M / d}\right) = \mathbf{\Theta\!\left(\frac{N^2 d^2}{M}\right)}$$
*(为什么 $2Nd$ 可以合并进 $\Theta(N^2 d^2 / M)$？因为前提 $M \le Nd \implies \frac{N^2 d^2}{M} \ge \frac{N^2 d^2}{Nd} = Nd$，后者永远主导！)*

#### 2.3 再逐行对账 **FlashAttention V2**（外层循环 $Q_i$，内层循环 $K_j, V_j$）

```text
for i = 1 .. Tr (= N / Br):
    从 HBM 读 Q_i (Br×d)                      ← 每次 1 * Br * d
    片上初始化 O_i = 0（全程留寄存器/SRAM，不落盘！）
    for j = 1 .. Tc (= N / Bc):
        从 HBM 读 K_j (Bc×d), V_j (Bc×d)      ← 每次 2 * Bc * d
        片上算完 S_ij, P_ij, 更新 O_i          ← 0 次 HBM 访问！
    把最终 O_i (Br×d) 写回 HBM                ← 每次 1 * Br * d（只写 1 次！）
```
逐行加总：
1. **外层搬运 $Q, O$**：整张 $Q$ 读 1 遍 + 整张 $O$ 写 1 遍 = **$2Nd$**；
2. **内层读 $K, V$**：每块 $Q_i$ 扫完一遍完整 $K, V$（$2Nd$），共 $T_r = \frac{N}{B_r}$ 轮 → $\mathbf{\dfrac{2 N^2 d}{B_r}}$！

合起来：
$$\text{IO}_{\text{V2}} = 2Nd + \frac{2 N^2 d}{B_r} = \mathbf{\Theta\!\left(\frac{N^2 d^2}{M}\right)}$$

#### 2.4 代入真实硬件数字（A100 FP16，$M = 51{,}200$，$d = 64$），直观感受有多狠！

- **标准 Attention**：$4N^2 \sim 10N^2$（加上 Mask/Dropout 拆 Kernel 后）；
- **FlashAttention V1**（$B_c = 200$）：$\frac{3 \times 64}{200} N^2 \approx \mathbf{0.96\, N^2}$；
- **FlashAttention V2**（同尺寸分块）：常数系数从 **3 降到 2**，并且把昂贵的 **$O$ 矩阵 HBM 写入次数从 $T_c$ 遍砍成仅 1 遍**！
- **本质差异**：虽然还是 $N^2$，但前面硬生生乘出了一个由片上 SRAM 决定的缩减因子 **$\dfrac{d^2}{M}$**（例如 $64^2 / 51200 = 0.08$！）——SRAM $M$ 越大，HBM 搬运量越少，这就是 **IO-Aware**！

---

### 三、终极追问：还能不能比 $\Theta\!\left(\dfrac{N^2 d^2}{M}\right)$ 更省？（两层严格下界证明）

算完 FlashAttention 的上界后，自然会问：**有没有可能未来有天才设计出一个更牛的精确 Attention 算法，把 HBM 搬运量再降一阶？**

答案是 **不可能**。这里给你两层互补的证明——**第一层是原论文 Proposition 3 的官方 3 行反证法**（极度优雅），**第二层是物理搬运的时间分段法 + 均值不等式**（解释为什么中间区间同样逃不掉）！

### 证明 A：原论文 **Proposition 3** 的官方反证法（3 行证毕！）
> **Proposition 3（Dao et al., 2022）**：不存在任何精确 Attention 算法，能够对**所有**满足 $M \in [d, Nd]$ 的 SRAM 容量都达到 $o\!\left(\dfrac{N^2 d^2}{M}\right)$（严格低于 $\Theta(N^2 d^2 / M)$）的 HBM 访问量。

**反证（3 行）**：
1. 假设存在这样一个神仙算法，对**任意** $M \in [d, Nd]$，它的 HBM 访问量都是 $o\!\left(\frac{N^2 d^2}{M}\right)$；
2. 既然对范围 $[d, Nd]$ 里的所有 $M$ 都成立，那我直接挑最右端的边界点 **$M = \Theta(Nd)$** 代进去：
   $$o\!\left(\frac{N^2 d^2}{M}\right)\Bigg|_{M = \Theta(Nd)} = o\!\left(\frac{N^2 d^2}{Nd}\right) = \mathbf{o(Nd)}$$
3. **矛盾来了！** 哪怕片上 SRAM 大到能一口气装下整张矩阵，任何精确 Attention 算法**至少也要把输入 $Q, K, V \in \mathbb{R}^{N\times d}$ 从 HBM 读进来、把输出 $O \in \mathbb{R}^{N\times d}$ 写回 HBM**——所以 HBM 访问量绝对不可能低于 $\Omega(Nd)$！这与第 2 步推出的 $o(Nd)$ 直接矛盾！ $\blacksquare$

#### 证明 B：为什么在 $M \ll Nd$ 的真实区间里，单次装满 SRAM 也逃不掉 $\Omega\!\left(\dfrac{N^2 d^2}{M}\right)$？（时间分段法 + 均值不等式）

针对不切特征维 $d$ 的精确计算（必须把整条长度 $d$ 的 $Q$ 行与 $K$ 行搬进片上配对做完整点积 $S[r, c] = Q[r, :] \cdot K[c, :]$）：
1. **时间分段**：设任意算法总共发生了 $H$ 次 HBM 读写。我们把运行过程按“**每搬满 $M$ 个元素划为 1 个阶段（Phase）**”切成 $T = \lceil H / M \rceil$ 个阶段，显然 $H \ge (T - 1) M$；
2. **数清单阶段片上元素上限**：每个阶段开始时片上原本最多装着 $M$ 个元素，阶段期间最多又新搬进 $M$ 个元素 → 整个阶段片上能接触到的元素总量 **$\le 2M$**；
3. **均值不等式算单阶段产出上限**：设本阶段片上凑齐了 $n_Q$ 条完整的 $Q$ 行和 $n_K$ 条完整的 $K$ 行（每行占 $d$ 个元素），则：
   $$n_Q \cdot d + n_K \cdot d \le 2M \quad \Longrightarrow \quad n_Q + n_K \le \frac{2M}{d}$$
   这 $n_Q$ 行和 $n_K$ 行两两配对，最多只能算出 $n_Q \cdot n_K$ 个点积 $S[r, c]$。由均值不等式 $ab \le \left(\frac{a+b}{2}\right)^2$：
   $$n_Q \cdot n_K \le \left(\frac{n_Q + n_K}{2}\right)^2 \le \left(\frac{M}{d}\right)^2 = \mathbf{\frac{M^2}{d^2}}$$
4. **反推总阶段数与总 IO**：精确 Attention 一共有 $N^2$ 个点积 $S[r, c]$ 必须全算出来，所以阶段数至少为：
   $$T \ge \frac{N^2}{M^2 / d^2} = \frac{N^2 d^2}{M^2} \quad \Longrightarrow \quad H \ge (T - 1) M = \mathbf{\Omega\!\left(\frac{N^2 d^2}{M}\right)} \qquad \blacksquare$$

---

### 四、一张全景总结表（从标准 → V1 → V2 → 物理下界）

| 层次                    | 精确 HBM IO 表达式                 | 渐进复杂度                                | 对片上 SRAM $M$ 的关系 | 核心瓶颈 / 突破                                      |
| ----------------------- | ---------------------------------- | ----------------------------------------- | ---------------------- | ---------------------------------------------------- |
| **标准 Attention**      | $4Nd + 4N^2$（未融合可达 $10N^2$） | $\Theta(Nd + N^2)$                        | **无关（IO-Unaware）** | 中间矩阵 $S, P$ 反复落回 HBM                         |
| **FlashAttention V1**   | $2Nd + \dfrac{3N^2 d}{B_c}$        | $\Theta\!\left(\dfrac{N^2 d^2}{M}\right)$ | **$M$ 越大搬得越少**   | 消灭 $S, P$ 落地，但 $O$ 仍被反复读写 $T_c$ 遍       |
| **FlashAttention V2**   | $2Nd + \dfrac{2N^2 d}{B_r}$        | $\Theta\!\left(\dfrac{N^2 d^2}{M}\right)$ | **$M$ 越大搬得越少**   | 外层换 $Q$，系数 3→2 且 **$O$ 全程只写 1 遍**        |
| **精确 Attention 下界** | —                                  | $\Omega\!\left(\dfrac{N^2 d^2}{M}\right)$ | **渐进紧致（Tight）**  | 想再少搬只能换更大 $M$ 或放弃精确 $N^2$（稀疏/线性） |

---

这一遍从 **两级模型 → 标准 Attention → FlashAttention V1 & V2 逐行对账 → 论文 Proposition 3 反证法 + 分段均值不等式下界** 串成一条线，是不是清晰舒服多了？看看还有没有哪一步想再抠一下！

---

## 三、因果掩码（Causal Mask）：既能白省一半活，又会带来“有人摸鱼有人加班”！

Analyzed ai_infra_notes.md:L1-120
Analyzed ai_infra_notes.md:L475
Analyzed ai_infra_notes.md:L420-475
Edited ai_infra_notes.md

好，收到！咱们完全沿用**反向传播**和**IO 复杂度**那套节奏——**先立数学定义 → 看标准 Attention 为什么浪费 → 推 FlashAttention 分块网格的充要不等式与边界陷阱 → 切进 V2 负载不均衡的定量调度模型 → 全景表收口**，一步不跳、逻辑严丝合缝。

---

### 零、先立数学定义：Causal Mask 到底在算什么？

在 GPT / Llama 这类自回归大模型中，**训练（Training）**和**推理首字阶段（Prefill）**都会把一整段长度为 $N$ 的 token 序列并行送进 Attention：
- 物理约束：**第 $r$ 个 token 只能看到自己和之前的 token（$c \le r$），绝对不能偷看未来的 token（$c > r$）**。
- （顺手区分一句：推理的 **Decode** 阶段每次只有 1 个最新 token 去查历史 KV Cache，天然全满足 $c \le r$，所以不需要 Causal Mask。）

#### 精确数学公式

记缩放系数 $\tau = 1 / \sqrt{d}$，定义下三角掩码矩阵 $M \in \{0, -\infty\}^{N \times N}$：

$$M[r, c] = \begin{cases} 0, & c \le r \\ -\infty, & c > r \end{cases}$$

带因果掩码的 Attention 严格定义为：

$$S = \tau Q K^T, \qquad \tilde{S} = S + M, \qquad P = \text{softmax}(\tilde{S}), \qquad O = P V$$

> **先卡死一个面试基础坑：为什么必须给 $S$ 加 $-\infty$，而不是给 $S$ 置 $0$，也不是算完 Softmax 再把 $P$ 右上角乘 $0$？**
> - **给 $S$ 置 $0$**：$e^0 = 1 \ne 0$，未来 token 照样分走大量权重，完全错了；
> - **算完 Softmax 再把 $P$ 右上角清 $0$**：Softmax 分母 $\sum_{k=0}^{N-1} e^{S[r, k]}$ 早就把未来 token 算进去了，既让合法权重之和 $< 1$，又通过分母泄露了未来 token 的信息！
> - **给 $S$ 加 $-\infty$**：因为 $e^{-\infty} = 0$，一步同时做到**分子清零 + 不污染分母**，精确得到：
>   $$P[r, c] = \begin{cases} \dfrac{e^{S[r, c]}}{\sum_{k=0}^{r} e^{S[r, k]}}, & c \le r \\ 0, & c > r \end{cases}, \qquad O[r, :] = \sum_{c=0}^{r} P[r, c]\, V[c, :]$$

---

### 一、起点：标准 Attention 做 Causal Mask 的「双倍浪费」

标准 Attention（非融合实现）走的是 4 个独立算子：

1. **GEMM 1**：调用 cuBLAS 算完整 $N \times N$ 的 $S = \tau Q K^T$（$2N^2 d$ FLOPs，写 HBM $N^2$ 个数）；
2. **Mask**：把右上三角 $\frac{N(N-1)}{2}$ 个元素全改成 $-\infty$；
3. **Softmax**：对完整 $N \times N$ 做归约，右上三角算出 $e^{-\infty} = 0$ 写回 HBM；
4. **GEMM 2**：调用 cuBLAS 算完整 $O = P V$（$2N^2 d$ FLOPs）。

**症结一眼看穿**：通用矩阵乘只认规则矩形，根本跳过不了右上角！
- 真正有效的下三角面积只有 $\frac{N(N+1)}{2} \approx \frac{1}{2} N^2$；
- 但标准 Attention 照样付出了**满额 $4 N^2 d$ FLOPs** 和**满额 $\Theta(N^2)$ HBM 读写**——**将近 50% 的算力和显存带宽，全砸在了“注定要置 $-\infty$ 的点积”和“拿 0 去乘 $V$”的纯无用功上！**

---

### 二、进化：FlashAttention 分块网格的严格数学裁剪

FlashAttention 把 $Q$ 按行切成 $T_r = N / B_r$ 块、把 $K, V$ 按行切成 $T_c = N / B_c$ 块（为公式清爽，先设 $N$ 被 $B_r, B_c$ 整除）。

于是整张 $N \times N$ 注意力矩阵变成 $T_r \times T_c$ 的分块网格，**每个格子 $(i, j)$ 覆盖的精确全局坐标区间**为：

$$\text{行区间：} r \in [r_{\min},\; r_{\max}] = [i B_r,\;\; (i+1)B_r - 1]$$

$$\text{列区间：} c \in [c_{\min},\; c_{\max}] = [j B_c,\;\; (j+1)B_c - 1]$$

#### 1. 几何三分法：三类块的充要不等式（涵盖 $B_r \ne B_c$！）

对任意一块 $(i, j)$，只要拿它的**两个极值端点**跟主对角线 $c = r$ 比大小，就能把整张网格不重不漏地严格分成三类：

1. **右上「全跳过块（All-Skip）」**：块内连**最左列**都严格大于**最底行**（全块满足 $c > r$）：
   $$c_{\min} > r_{\max} \iff j B_c \ge (i+1)B_r$$
   - 物理意义：这一整块 $P_{ij} \equiv \mathbf{0}$，既不贡献分子也不贡献分母；
   - **直接剪枝**：内层 $j$ 循环根本不用跑到这里！第 $i$ 块 $Q_i$ 实际遍历的最后一个 $K_j$ 块上界直接截断为：
     $$j_{\text{end}}(i) = \left\lfloor \frac{(i+1)B_r - 1}{B_c} \right\rfloor \qquad (\text{当 } B_r = B_c \text{ 时，就是 } j_{\text{end}}(i) = i)$$

2. **左下「全合法块（All-Valid / No-Mask）」**：块内连**最右列**都不超过**最顶行**（全块满足 $c \le r$）：
   $$c_{\max} \le r_{\min} \iff (j+1)B_c - 1 \le i B_r$$
   - 满足这一条件的最后一个块下标为：
     $$j_{\text{full}}(i) = \left\lfloor \frac{i B_r + 1}{B_c} \right\rfloor - 1 \qquad (\text{当 } B_r = B_c \text{ 时，就是 } j_{\text{full}}(i) = i - 1)$$
   - 物理意义：这一整块里**没有任何元素需要屏蔽**，完全不需要写 `if (c > r)`，直接按无 Mask 全速裸跑！

3. **斜对角「混合块（Partial / Diagonal）」**：夹在中间的 $j \in \bigl(j_{\text{full}}(i),\; j_{\text{end}}(i)\bigr]$。
   - **占比极小**：当 $B_r = B_c$ 时，每行只剩 **1 块**（$j = i$）；当 $B_r = 64, B_c = 32$ 时，每行也只有 **2 块**。以 $N = 2048, B_r = B_c = 64$（$32 \times 32$ 网格）为例，左下全合法块有 $496$ 块，混合块只有 $32$ 块（仅占有效块的 $6\%$）。
   - 只有这极少数块，才需要在片上算完 $S_{ij}$ 后逐元素执行 `if (c > r) s = -INFINITY`。

画成 $4 \times 4$ 分块网格（$B_r = B_c$）一目了然：

```text
           j=0      j=1      j=2      j=3    (K/V 块)
i=0  │  [混合块]  [跳过]   [跳过]   [跳过]   → 只算 1 块
i=1  │  [全合法] [混合块]  [跳过]   [跳过]   → 只算 2 块
i=2  │  [全合法] [全合法] [混合块]  [跳过]   → 只算 3 块
i=3  │  [全合法] [全合法] [全合法] [混合块]  → 只算 4 块
(Q 块)
```

#### 2. 定量收益：算力与 HBM IO 双双砍半

以 $B_r = B_c = B$（$T = N / B$）为例，总有效块数从 $T^2$ 降为 $\frac{T(T+1)}{2} \approx \frac{1}{2} T^2$：
- **FLOPs**：从 $4 N^2 d$ 直接砍半至 $\approx \mathbf{2 N^2 d}$（论文实测 Causal 模式通常比非 Causal 快 **1.7×～1.9×**）；
- **HBM IO**（接上回 V2 的公式）：$K_j, V_j$ 的读取次数同样砍半，总搬运量从 $2Nd + \dfrac{2N^2 d}{B_r}$ 降至 $2Nd + \dfrac{N^2 d}{B_r}$。

#### 3. 工程落地必防的两个经典细节

##### 细节 A：两段式循环（把块级判断提到循环外）

不要写一个大 `for (j = 0; j <= j_end; ++j)` 然后在最内层对每个元素都判 `if (is_causal && c > r)`——那会把 94% 的「全合法块」也拖进分支判断和额外坐标比较里。

官方 FlashAttention V2 的标准写法是**把 $j$ 循环拆成两段**（配合编译期模板参数 `bool DO_MASK`）：
```cpp
// Phase 1: 左下全合法区 —— 零 Mask 指令，全速裸跑（占 ~94% 计算量）
for (int j = 0; j <= j_full; ++j) {
    process_tile<DO_MASK = false>(i, j);
}
// Phase 2: 斜对角混合区 —— 仅最后 1~2 块才做逐元素 if (c > r) s = -INFINITY
for (int j = j_full + 1; j <= j_end; ++j) {
    process_tile<DO_MASK = true>(i, j);
}
```

##### 细节 B：全 $-\infty$ 行的 `NaN` 毒杀陷阱（$B_r > B_c$ 时必现！）

拿你写 V2 时用过的 **$B_r = 64, B_c = 32$** 举一个具体坐标反例：
- 看第 $i = 0$ 块（行 $r \in [0, 63]$），它需要算 $j = 0$（列 $c \in [0, 31]$）和 $j = 1$（列 $c \in [32, 63]$）。
- 当算到格子 $(i=0, j=1)$ 时，盯住块内**上半区 $r \in [0, 31]$**：这 32 行里**每一个列 $c \in [32, 63]$ 都满足 $c > r$**！
- 于是这整行 Mask 完**全员都是 $-\infty$** → 块内局部最大值 $m_{ij} = -\infty$！
- **炸雷现场**：如果你按论文 V1 的局部归一化写法算 $\exp(S_{ij} - m_{ij})$：
  $$(-\infty) - (-\infty) = \text{NaN} \implies \exp(\text{NaN}) = \text{NaN}$$
  虽然上一轮 $j = 0$ 明明已经给 $r \in [0, 31]$ 算出了完全合法的 $O_i$，但这一轮一个 `NaN` 直接把整行结果彻底毒死！

**两种严丝合缝的防御写法**：

1. **利用全局 $m_{\text{new}}$ 自然消解**（正好就是你在 `flash_attn_v3` 里已经用的更新方式！）：
   - 先算 $m_{\text{new}} = \max(m_{\text{old}}, m_{ij})$，再统一算 $P_{ij} = \exp(S_{ij} - m_{\text{new}})$；
   - 因为对任意行 $r \ge 0$，第 $0$ 列 $c = 0$ 永远合法（$0 \le r$），所以从 $j = 0$ 扫过来时，第 0 块之后每一行的 $m_{\text{old}}$ 都已经是有限实数！到了 $(0, 1)$ 全 $-\infty$ 行时，$m_{\text{new}} = \max(\text{有限值}, -\infty) = m_{\text{old}}$，于是 $\exp(-\infty - \text{有限值}) = \exp(-\infty) = 0$，**自然归零、毫无 `NaN`**！
2. **防御性兜底**：但如果以后换成**任意掩码 / Sliding Window（滑动窗口）**或**倒序扫 $j$**，第一块本身就可能出现全 $-\infty$ 行（此时 $m_{\text{new}}$ 也是 $-\infty$），所以工程代码仍需守卫：`if (m_new == -INFINITY)` 跳过（或令 `alpha = 1.0f, p = 0.0f`），并在最终除 $l_i$ 前防 `l_i == 0.0f`。

---

### 三、深水区：切成三角形后的大坑——V2 负载不均衡（Load Imbalance）

前两步把算力砍了一半，**但 V2 却因此踩进了 GPU 调度里最经典的坑**。

#### 1. 定量看清楚：工作量差了 $T_c$ 倍！

回忆 V2 的并行映射：Grid 维度按 $Q_i$ 行块展开，**1 个 Thread Block 负责 1 行块 $Q_i$**。
- **无 Causal Mask 时**：所有 Block 都要扫满 $T_c$ 轮，工作量处处相等 $W(i) \equiv T_c$；
- **加 Causal Mask 后**：第 $i$ 个 Block 的计算轮数变成线性递增函数（取 $B_r = B_c$，共 $T$ 块）：
  $$W(i) = i + 1, \qquad i \in \{0, 1, \dots, T-1\}$$
  - 最轻的 **Block 0** 只干 **1 轮**；
  - 最重的 **Block $T-1$** 要干满 **$T$ 轮**——如果 $N = 4096, B = 64$，最重和最轻相差整整 **64 倍**！

#### 2. 用排队模型算笔死账：为什么正序派活会「严重拖尾（Tail Effect）」？

打过 ICPC 的同学一眼就能认出，这就是经典的**多机离线调度（Makespan Minimization）**问题！

假设 GPU 一次能并发执行 **$S = 8$ 个 Block**（比如 8 个并行槽位），我们要调度 **$T = 16$ 个 Block**（工作量分别是 $1, 2, 3, \dots, 16$，总工作量 $\sum_{k=1}^{16} k = 136$）：
- **绝对物理下界（完美均衡）**：$T_{\text{ideal}} = 136 / 8 = \mathbf{17}$。

现在对比 GPU 硬件调度器按两种顺序动态派活（哪个槽位先空出来，就领队列里下一个 Block）：

##### ① 朴素正序派活（`1 → 16`，从轻到重）

- 第 1 批上卡的 8 个槽位领到：`1, 2, 3, 4, 5, 6, 7, 8`；
- 在 $t = 1, 2, \dots, 8$ 时刻它们依次干完，按顺序领走剩下的 `9, 10, 11, 12, 13, 14, 15, 16`；
- 最终 8 个槽位的完工时刻分别是：
  $$1+9=\mathbf{10},\;\; 2+10=\mathbf{12},\;\; 3+11=\mathbf{14},\;\; \dots,\;\; 8+16=\mathbf{24}$$
- **总耗时 = 24**！比理论下界 $17$ **慢了整整 41%**！0 号槽位在 $t=10$ 就干完躺平了，眼睁睁看着 7 号槽位扛着巨无霸 `16` 一直加班到 $t=24$！

##### ② 倒序派活（`16 → 1`，经典 LPT 最长任务优先算法）

- 第 1 批上卡的 8 个槽位先把最重的 8 块领走：`16, 15, 14, 13, 12, 11, 10, 9`；
- 它们在 $t = 9, 10, \dots, 16$ 时刻从短到长依次空出槽位，恰好依次接走 `8, 7, 6, 5, 4, 3, 2, 1`；
- 最终 8 个槽位的完工时刻分别是：
  $$9+8=\mathbf{17},\;\; 10+7=\mathbf{17},\;\; 11+6=\mathbf{17},\;\; \dots,\;\; 16+1=\mathbf{17}$$
- **全卡 8 个槽位在 $t = 17$ 齐刷刷同时收工！总耗时 = 17（100% 理论最优！）**

哪怕 $T$ 不是 $2S$ 的整数倍，倒序（LPT）留在最后收尾的也永远是 $1, 2, 3$ 这种极轻的碎块，拖尾误差只有 $O(1)$；而正序留在最后的一定是 $T$ 这个最大巨无霸，拖尾误差高达 $O(T)$！

---

#### 3. 两种主流工程解法与隐藏细节

##### 解法一：倒序发射（Reverse / LPT Scheduling）——单卡 CUDA 绝对首选

- **核心代码只改 1 行**：把 `i = blockIdx.x` 倒过来，但**这里藏着一个多 Head 时的维度大坑**！
  - CUDA 硬件发射 Thread Block 是**先扫满 `blockIdx.x`，再推进 `blockIdx.y`** 的。
  - 如果你设 `grid(Tr, B*H)` 且只倒序 `blockIdx.x`：那第 0 个 Head 的重块轻块全跑完，才轮到最后一个 Head 的最重块 `i = Tr - 1` 上卡——**最后一个 Head 照样在尾部制造巨大拖尾！**
  - **正确姿势**：把 `B*H` 放内维 `x`、把 `Tr` 放外维 `y`（即 `grid(B*H, Tr)`），再倒序映射行块：
    ```cpp
    int bh = blockIdx.x;
    int i  = (Tr - 1) - blockIdx.y;   // 所有 Head 的最重块最先一起上卡！
    ```
    这样全卡最先启动的是**所有 Head 的 `i = Tr - 1`**，最后收尾的是**所有 Head 的 `i = 0`（1 轮碎活）**，真正做到全局无拖尾。
- **代价**：零额外寄存器、零架构改动、不降并行度。

##### 解法二：首尾对称配对（Symmetric Pairing / Zigzag）——100% 静态绝对均衡

- **核心思想**：干脆把 Block 总数减半为 $T_r / 2$，让 **1 个 Block 静态绑定一对互补块** $(i,\; T_r - 1 - i)$，串行算完两块：
  $$W_{\text{pair}}(i) = (i + 1) + (T_r - i) = T_r + 1 \equiv \text{绝对常数！}$$
- **优点**：完全不依赖硬件动态调度器，任意情况下每个执行单元的工作量 **100% 严格相等**。
- **在单卡 CUDA 里的代价**：总 Block 数砍半（小 Batch / 短序列下容易填不满大卡 SM），而且同一个 Block 算完第 1 块后要清零状态重跑第 2 块，控制流更重。
- **但它真正大放异彩的舞台在分布式集群**：在多卡超长上下文并行（**Ring Attention**）里，如果把序列按顺序切分给 8 张 GPU，GPU 0 全是三角形尖尖（极轻）、GPU 7 全是三角形底边（极重），跨卡根本没有“SM 自动动态领下一个块”这回事——工业界标准解法正是 **Zigzag Ring Attention**（把首尾对称切块配对分给每张 GPU），根源就是这里的首尾对称配对！

---

#### 4. 顺手闭环：反向传播（Backward）的「镜像三角形」

上一次我们推过，FlashAttention V2 的反向传播为了把 $dK_j, dV_j$ 留在寄存器，**外层是按 $K_j, V_j$ 列块并行的**，内层才遍历 $Q_i, O_i, dO_i$ 行块。

在 Causal Mask 下看同一张下三角矩阵，只不过这次你是**按列切**：
- 固定一列块 $j$（列区间 $[j B_c,\; (j+1)B_c - 1]$），上面那些满足 $(i+1)B_r - 1 < j B_c$ 的行块全在右上角，**直接跳过**！
- 第 $j$ 列块只需要从第一个合法行块出发向下扫到底：
  $$i_{\text{start}}(j) = \left\lfloor \frac{j B_c}{B_r} \right\rfloor, \qquad i \in \bigl[\,i_{\text{start}}(j),\; T_r - 1\,\bigr]$$
- 因此反向传播的负载分布跟前向**正好左右镜像**：
  - **$j = 0$（最左列）最重**（要扫满全部 $T_r$ 个 $Q_i$ 块）；
  - **$j = T_c - 1$（最右列）最轻**（只扫最后 1 个 $Q_i$ 块）！
- 这意味着反向传播**按 $j = 0, 1, \dots, T_c - 1$ 正序本身就已经是 LPT（从重到轻）了**！只需同样把 `B*H` 放 `blockIdx.x`、`j` 放 `blockIdx.y`，就能在反向同样实现「算力砍半 + 全局零拖尾」！

---

### 四、全景对照总结表

| 方案                               | 有效 FLOPs               | HBM 搬运量（核心项）    | 内层 Mask 分支       | 跨 SM 负载均衡                 | 并行度变化      | 工业界主力场景                  |
| ---------------------------------- | ------------------------ | ----------------------- | -------------------- | ------------------------------ | --------------- | ------------------------------- |
| **标准 Attention + Mask**          | $4N^2 d$（浪费 ~50%）    | $\Theta(N^2)$（满矩形） | 全矩阵执行           | 天然均衡（都在做无用功）       | —               | 教学 / 极短序列                 |
| **FlashAttn 块裁剪（正序）**       | $\approx 2N^2 d$（砍半） | $N^2 d / B_r$（砍半）   | 两段式：94% 块零分支 | **差**（最重块垫底拖尾）       | 不变            | 朴素实现（避坑反例）            |
| **FlashAttn + 倒序调度（LPT）**    | $\approx 2N^2 d$         | $N^2 d / B_r$           | 两段式：94% 块零分支 | **极好**（仅 $O(1)$ 轻块收尾） | **不变**        | **单卡 FlashAttention V2 标配** |
| **FlashAttn + 首尾配对（Zigzag）** | $\approx 2N^2 d$         | $N^2 d / B_r$           | 两段式：94% 块零分支 | **100% 绝对均衡**              | 砍半（$T_r/2$） | **多卡 Zigzag Ring Attention**  |

---

这一节的补充和推导也已经同步更新进 [ai_infra_notes.md](file:///c:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md#L430-L438) 了。

现在 FlashAttention 6.1 & 6.2 的四大核心模块里：
1. 反向传播数学推导 & 重计算 ✅
2. IO 复杂度上界（Theorem 2）& 下界（Proposition 3）✅
3. Causal Mask 精确裁剪 & 负载均衡调度 ✅
4. **FlashAttention V2 四大核心升级（Non-matmul 16×、序列维并行、Split-K vs Split-Q Warp 分区）**

你要不要也按**同样这套节奏**把最后第 4 块（V1 → V2 的四个硬件升级逻辑，正好跟你 `flash_attn_v3` 里的 4-Warp Split-Q 一一对应）顺一遍，然后咱们用 3~4 道面试高频追问做一次闭卷检验，给第 6 章 FlashAttention 漂漂亮亮封箱？

---

## 四、6.2 FlashAttention V2 的 4 项改进：每项用一句大白话讲透“为什么”

4. 

---

## 五、一图收尾：FlashAttention V1 vs V2 面试速查总表

| 对比维度               | **FlashAttention V1（6.1）**                                 | **FlashAttention V2（6.2）**                           |
| ---------------------- | ------------------------------------------------------------ | ------------------------------------------------------ |
| **前向循环顺序**       | 外层 $K_j, V_j$，内层 $Q_i, O_i$                             | **外层 $Q_i$，内层 $K_j, V_j$**                        |
| **前向 HBM IO**        | $2Nd + \dfrac{3N^2 d}{B_c}$（反复读写 $O_i$）                | **$2Nd + \dfrac{2N^2 d}{B_r}$**（$O_i$ 只写 1 次）     |
| **Online 归一化**      | 每轮先乘 $l^{\text{old}}$ 再除 $l^{\text{new}}$（Non-matmul 重） | **延迟归一化 $\tilde{O}$**，循环外统一除 1 次          |
| **前向存给反向的值**   | 存 $m$ 和 $l$ 两个向量                                       | **合并只存 1 个 $L_i = m_i + \log l_i$**               |
| **Grid 并行维度**      | 仅 `(B × H)`（小 batch 时 SM 闲死）                          | **加入序列维**：前向 `(N/Br, B×H)`、反向 `(N/Bc, B×H)` |
| **Block 内 Warp 分区** | **Split-K**（切 $K,V$，Warp 间需经 smem 归约 $O$）           | **Split-Q**（切 $Q$、共享 $K,V$，Warp 间 **0 通信**）  |
| **Causal Mask**        | 跳右上块，尾部 SM 严重加班                                   | 跳右上块 + 左下免判断 + **倒序/对称负载均衡**          |
| **A100 利用率**        | ~25%～40%                                                    | **~50%～73%**                                          |

---

这一遍先铺直觉、再落细节，是不是一下子通透多了？可以对照着慢慢消化，这四大块里还有哪一块（比如 $D_i$ 为什么能把跨整行求和变成 $dO \odot O$，或者 Causal Mask 倒序调度）想再掰细一点，随时叫我！

# 从头到尾

Running read exact smem_gemm_accum and flash_attn_v3 code

太赞了！AI 代写完之后把每一行数据流和位运算彻底啃透，才是真正把本事装进自己兜里。

我先用 **2 分钟把「整体棋盘」和「XOR-Swizzle（异或错位）」的原理讲透**，然后再**放一段 V3 真实代码、讲一段**，从第一行到最后一行带你把整个数据流顺个底朝天！

---

## 前置铺垫 A：先看清 128 个线程的「一张棋盘」和 3 块 Shared Memory

整个 Block 开 **`128` 线程（4 个 Warp）**，算 `Br = 64, Bc = 64, D = 64`。

1. **三块 Shared Memory（各 `64×64 = 16 KB`，共 `48 KB`）的复用时间线**：
   - **`s_D_Br`**：全程专存 $Q_i^T$ `[64][64]`（只写 1 次，循环内只读）；
   - **`s_D_Bc`**：前半程存 **$K_j^T$（洗牌存）** → 后半程覆写存 **$V_j$（正常存）**；
   - **`s_Br_Bc`**：循环前临时借来给 $Q_i$ 做 `[32][65]` 转置 → 循环后半程存 **$(\beta P_{ij})^T$（洗牌存）**。

2. **最核心的设计——128 个线程在 GEMM 1 和 GEMM 2 里用「完全同一张二维棋盘」**：
   - 4 个 Warp 按行平分 `Br = 64`：**Warp 0 管行 `0..15`，Warp 1 管 `16..31`，Warp 2 管 `32..47`，Warp 3 管 `48..63`**（原汁原味的 V2 Split-Q）。
   - 看 **Warp 0（32 个线程 `lane 0..31`）** 怎么切这 `16 行 × 64 列`（`TM = 4, TN = 8`）：
     ```text
                 左半 32 列 (col_0)                  | 右半 32 列 (col_1 = col_0 + 32)
                 0..3   4..7   8..11  ...  28..31   | 32..35  36..39  ...  60..63
     row  0..3 : lane0  lane1  lane2  ...  lane7    | lane0   lane1   ...  lane7
     row  4..7 : lane8  lane9  lane10 ...  lane15   | lane8   lane9   ...  lane15
     row  8..11: lane16 lane17 lane18 ...  lane23   | lane16  lane17  ...  lane23
     row 12..15: lane24 lane25 lane26 ...  lane31   | lane24  lane25  ...  lane31
     ```
   - **盯死第一排 `row 0..3`**：`lane 0 ~ lane 7` 这 **8 个连续线程**，每人手里握 8 列（左 4 列 + 右 4 列），**8 个人合起来正好严丝合缝覆盖这 4 行的全部 64 列**！

---

## 前置铺垫 B：1 分钟彻底看懂「异或 `^ (k & 28)`」怎么消灭 Bank Conflict！

把 Shared Memory 的 32 个 Bank 按每 4 个一组，看成 **8 个 `float4` 格子**（格 0 = Bank `0..3`，格 1 = Bank `4..7`，…，格 7 = Bank `28..31`）。

- **病根**：数组行宽是 `64`（32 的倍数），所以**所有行的第 0 列全在格 0（Bank 0..3）**。当 `lane 0..7` 都要写第 0 列（不同行 `k = 0, 4, 8, ..., 28`）时，**8 个人全挤进格 0，撞出 8 路 Bank Conflict！**
- **药方：按行号 `k` 给每行的 8 个格子做一次「加密洗牌」，存的时候洗一次，读的时候用同一把钥匙再洗一次还原！**
- **为什么钥匙是 `k & 28`？** 看二进制一眼就破案：
  - `28` 的二进制是 **`0b011100`**（只取 **第 4、3、2 位**，低 2 位强制为 `00`！）；
  - 于是：行 `0..3` 的钥匙是 `0`，行 `4..7` 的钥匙是 `4`，行 `8..11` 的钥匙是 `8`，…，行 `28..31` 的钥匙是 `28`（到 `32..63` 循环重复 `0, 4, ..., 28`）。
- **把 `col ^ (k & 28)` 代进去，同时拥有 3 条神仙性质**：
  1. **绝不破坏 `float4` 对齐**：因为 `k & 28` 低 2 位是 `00`，`4` 的倍数异或完还是 `4` 的倍数，而且连续 4 个数 `col + 0..3` 异或完依然紧挨着按 `0, 1, 2, 3` 排在一起！
  2. **存和读用完全一样的公式，0 额外字节**：异或满足一一对应且 $(x \oplus key) \oplus key = x$，同一行 8 个格子洗牌后还是 8 个不同格子，绝不覆盖冲突，**1 字节 Padding 都不浪费**！
  3. **把 8 路大堵车精准打散成 0 冲突**：看刚才 `lane 0..7` 写 `row_0 = 0`、行号 `c = 0, 4, 8, 12, 16, 20, 24, 28` 的真实落点：
     - `lane 0`（行 0）：`0 ^ 0 = 0` → **Bank 0..3**
     - `lane 1`（行 4）：`0 ^ 4 = 4` → **Bank 4..7**
     - `lane 2`（行 8）：`0 ^ 8 = 8` → **Bank 8..11**
     - …
     - `lane 7`（行 28）：`0 ^ 28 = 28` → **Bank 28..31**
     - **8 个人严丝合缝铺满 Bank 0..31，0 冲突！**（`lane 8..15` 的 `row_0 = 4` 异或出来是 `4, 0, 12, 8, 20, 16, 28, 24`，照样铺满 Bank 0..31，0 冲突！）

---

## 现在开始：对着代码，从头到尾一段一段顺完 `flash_attn_v3`！

### 第 0 段：先看 `smem_gemm_accum` 里加的那 2 行「解码钥匙」
```cpp
template <int M, int N, int K, int TM, int TN, int NUM_THREADS,
          int LDA = M, int LDB = N, bool SWIZZLE_A = false, bool SWIZZLE_B = false>
__device__ __forceinline__ void smem_gemm_accum(...) {
    ...
    auto load_frag = [&](int stage, int k) {
        #pragma unroll
        for (int ii = 0; ii < TM / 4; ++ii) {
            int a_col = SWIZZLE_A ? ((row_0 + ii * 16) ^ (k & 28)) : (row_0 + ii * 16);
            float4 av = *reinterpret_cast<const float4*>(&A_T[k * LDA + a_col]);
            ...
        }
        #pragma unroll
        for (int jj = 0; jj < TN / 4; ++jj) {
            int b_col = SWIZZLE_B ? ((col_0 + jj * 32) ^ (k & 28)) : (col_0 + jj * 32);
            float4 bv = *reinterpret_cast<const float4*>(&B[k * LDB + b_col]);
            ...
        }
    };
```
- **在干嘛**：这是读取时的**解密开关**。
  - 如果外面对左矩阵 `A_T` 洗过牌（比如后面的 `P_ij^T`），调用时传 `SWIZZLE_A = true`，读第 `k` 行时自动按 `row_0 ^ (k & 28)` 把原数取回来；
  - 如果外面对右矩阵 `B` 洗过牌（比如后面的 `K_j^T`），调用时传 `SWIZZLE_B = true`，读第 `k` 行时自动按 `(col_0 + jj*32) ^ (k & 28)` 取回来；
  - 因为读的时候一个 Warp 内 `k` 是同一个常数，32 个线程原本读不同的 Bank，一起异或同一个常数 `(k & 28)` 后**依然是完全不同的 Bank → 读侧也是严格 0 冲突！**

---

### 第 1 段（循环前）：把 $Q_i$ 转置搬进 `s_D_Br`，初始化寄存器状态
- **对应 FlashAttention 步骤**：外循环开始——从 HBM 加载本 Block 负责的 $Q_i \in \mathbb{R}^{64 \times 64}$ 到片上 SRAM，初始化输出 $O_i = 0$、统计量 $m_i = -\infty, l_i = 0$。

```cpp
    // 1. 128 线程搬运 Q_i [64][64] -> s_D_Br [64][64]（仅循环前执行一次）
    int q_col = tid & 63; // 0..63（每行 64 列）
    int q_rb  = tid >> 6; // 0 或 1（128 线程一轮同时搬 2 行）
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int r = q_rb + i * 2;
            s_Br_Bc[r * (D + 1) + q_col] =
                Q_this_head_start[(q_row_start + half * 32 + r) * D + q_col];
        }
        __syncthreads();
        #pragma unroll
        for (int k = warp_id; k < D; k += 4) {
            s_D_Br[k * Br + half * 32 + lane_id] = s_Br_Bc[lane_id * (D + 1) + k];
        }
        __syncthreads();
    }

    int row_0, col_0;
    smem_gemm_coords<Br, Bc, 4, 8, NUM_THREADS>(row_0, col_0);
    float O_reg[4][8] = {0.0f};
    float m_i[4]      = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_i[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
```
- **怎么做的**：
  - GEMM 1 要求左矩阵 $Q_i$ 转置存成 `s_D_Br[64][64]`（`[D][Br]`）。这里把 $Q_i$ 的 64 行分成上下两半（每半 `32×64`），临时借用此时完全空闲的 `s_Br_Bc` 套用你写过的 **`+1` padding（`D + 1 = 65`）无冲突矩阵转置**，写进 `s_D_Br`（全程只执行 1 次，所以没必要给 `s_D_Br` 做 Swizzle）。
  - 然后每个线程只在自己的**寄存器**里初始化棋盘对应的 **`O_reg[4][8]`** 和这 4 行的 **`m_i[4], l_i[4]`**。

---

### 第 2 段（阶段 1）：搬运 $K_j \to K_j^T$（一步 `LDG.128` + XOR-Swizzle 0 冲突转置！）
- **对应 FlashAttention 步骤**：内循环第 `j` 轮——从 HBM 加载当前块 $K_j \in \mathbb{R}^{64 \times 64}$ 到片上 SRAM（且 GEMM 1 需要它的转置 $K_j^T$）。

```cpp
    int k_col_v = tid & 7;  // 0..7（每 8 个连续线程 = 8 个 float4 = 128B 完整 Cache Line！）
    int k_rbase = tid >> 3; // 0..15（Warp 内 32 线程正好是 4 行 × 8 列）
    ...
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int local_r = k_rbase + i * 16;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                int c_base = (half * 8 + k_col_v) * 4; // 0,4,8,...,28 和 32,36,...,60
                float4 kt = *reinterpret_cast<const float4*>(
                    K_this_head_start + (k_row_start + local_r) * D + c_base
                );
                int swizzled_r = local_r ^ (c_base & 28);
                s_D_Bc[(c_base + 0) * Bc + swizzled_r] = kt.x;
                s_D_Bc[(c_base + 1) * Bc + swizzled_r] = kt.y;
                s_D_Bc[(c_base + 2) * Bc + swizzled_r] = kt.z;
                s_D_Bc[(c_base + 3) * Bc + swizzled_r] = kt.w;
            }
        }
        __syncthreads();
```
- **这里最妙的“交叉打散”怎么算的？拿 Warp 0（`tid = 0..31`）算一遍你就彻底懂了！**
  - 在 Warp 0 里，`local_r` 取 **`0, 1, 2, 3`**（4 行，看二进制就是**低 2 位 `00, 01, 10, 11`**）；
  - 同一行里 8 个线程的 `c_base` 取 **`0, 4, 8, 12, 16, 20, 24, 28`**（看二进制，`c_base & 28` 恰好占**第 4、3、2 位**，低 2 位全是 `00`！）；
  - **两数一异或 `swizzled_r = local_r ^ (c_base & 28)`**：
    - 低 2 位由 4 行（`0..3`）决定，高 3 位由 8 列（`0, 4, ..., 28`）决定 → **Warp 0 的 32 个线程异或完，正好不重不漏填满 `0 ~ 31` 全部 32 个 Bank！**
  - 结果：**直接从 HBM 用合并 `LDG.128` 读完，一步零冲突转置写进 `s_D_Bc`**，连片上中转缓冲都省了！

---

### 第 3 段（阶段 2）：GEMM 1 —— 算 $S_{ij} = Q_i K_j^T$ 直接进寄存器！
- **对应 FlashAttention 步骤**：计算分块注意力得分 $S_{ij} = Q_i K_j^T \in \mathbb{R}^{64 \times 64}$。

```cpp
        float S_reg[4][8] = {0.0f};
        smem_gemm_accum<Br, Bc, D, 4, 8, NUM_THREADS, Br, Bc, false, true>(
            s_D_Br, s_D_Bc, S_reg
        );
```
- **看最后两个模板参数 `false, true`**：
  - `SWIZZLE_A = false`：`s_D_Br`（$Q_i^T$）没洗牌，正常读；
  - `SWIZZLE_B = true`：`s_D_Bc`（$K_j^T$）刚才在阶段 1 洗过牌，打开解码钥匙 `^ (k & 28)` 读回来（注意阶段 1 里 `c_base + 0..3` 四个元素的 `k & 28` 和 `c_base & 28` 完全相等，所以连续 4 个 float 严丝合缝凑成一个原样 `float4`！）；
- **关键升级**：算出来的 `S_reg[4][8]` **留在每个线程自己的寄存器里，绝不写进 Shared Memory！**

---

### 第 4 段（阶段 3）：寄存器级 Online Softmax + 直接原地缩放 `O_reg`
- **对应 FlashAttention 步骤**：算局部 $m_{ij}, l_{ij}$ → 更新前缀 $m_i, l_i$ → 计算缩放因子 $\alpha, \beta$ → 把旧 $O_i$ 乘 $\alpha$ → 把本块权重变成 $\beta \tilde{P}_{ij}$。

```cpp
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            // 3.1 乘 scale，算自己 8 列的局部 max，再跟同一行的另外 7 个 lane 蝶形归约！
            float m_ij = -INFINITY;
            #pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                S_reg[i][jj] *= scale;
                m_ij = fmaxf(m_ij, S_reg[i][jj]);
            }
            m_ij = fmaxf(m_ij, __shfl_xor_sync(0xffffffff, m_ij, 4));
            m_ij = fmaxf(m_ij, __shfl_xor_sync(0xffffffff, m_ij, 2));
            m_ij = fmaxf(m_ij, __shfl_xor_sync(0xffffffff, m_ij, 1));

            // 3.2 算 expf 和局部 sum，同样 8-lane 蝶形归约得到整行 64 列的 l_ij
            float l_ij = 0.0f;
            #pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                S_reg[i][jj] = expf(S_reg[i][jj] - m_ij);
                l_ij += S_reg[i][jj];
            }
            l_ij += __shfl_xor_sync(0xffffffff, l_ij, 4);
            l_ij += __shfl_xor_sync(0xffffffff, l_ij, 2);
            l_ij += __shfl_xor_sync(0xffffffff, l_ij, 1);

            // 3.3 更新 (m_i, l_i)，直接缩放 O_reg[i] 并把 beta 提前乘进 S_reg[i]
            float m_old = m_i[i];
            float m_new = fmaxf(m_old, m_ij);
            float alpha = (m_old > m_ij) ? 1.0f : ((l_i[i] == 0.0f) ? 0.0f : expf(m_old - m_ij));
            float beta  = (m_old > m_ij) ? expf(m_ij - m_old) : 1.0f;

            l_i[i] = alpha * l_i[i] + beta * l_ij;
            m_i[i] = m_new;

            #pragma unroll
            for (int d_j = 0; d_j < 8; ++d_j) O_reg[i][d_j] *= alpha;
            #pragma unroll
            for (int jj = 0; jj < 8; ++jj)    S_reg[i][jj]  *= beta;
        }
        __syncthreads();
```
- **怎么做到零 smem 的？**
  - 回头看前置铺垫 A 那张棋盘：`lane 0..7` 管着 `row 0..3`、`lane 8..15` 管着 `row 4..7`……**每组 8 个连续 lane 的二进制只差低 3 位（`4, 2, 1`）**！
  - 所以只做 `^ 4`、`^ 2`、`^ 1` 三次 `__shfl_xor_sync`：**8 个同伙刚好互相交换完信息，绝不会串到下一组（`row 4..7`）**！
  - 三步归约完，这 8 个人手里**同时拿到这一整行 64 列精确相同的 `m_ij` 和 `l_ij`** → 8 个人各自在自己寄存器里算出完全相同的 `alpha` 和 `beta`，直接乘到自己手里那 8 列 `O_reg[i][0..7]` 上，**连一字节 smem 都不用！**
  - 末尾的 `__syncthreads()` 作用：确保所有 4 个 Warp 都把阶段 2 里的 `s_D_Bc`（$K_j^T$）读完了，下一段才能放心往里覆写 $V_j$。

---

### 第 5 段（阶段 4）：XOR-Swizzle 写回 $(\beta \tilde{P}_{ij})^T$ + `float4` 搬运 $V_j$
- **对应 FlashAttention 步骤**：把准备好的局部权重 $\beta \tilde{P}_{ij}$ 放进 SRAM 供 GEMM 2 使用，同时从 HBM 加载当前块 $V_j \in \mathbb{R}^{64 \times 64}$。

```cpp
        // 把 S_reg[0..3][0..7] 按列打包成 float4，洗牌转置写进 s_Br_Bc [64][64]
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            int c0 = col_0 + jj;      // 左半列号（0..31）
            int c1 = col_0 + 32 + jj; // 右半列号（32..63）
            *reinterpret_cast<float4*>(&s_Br_Bc[c0 * Br + (row_0 ^ (c0 & 28))]) =
                make_float4(S_reg[0][jj],     S_reg[1][jj],     S_reg[2][jj],     S_reg[3][jj]);
            *reinterpret_cast<float4*>(&s_Br_Bc[c1 * Br + (row_0 ^ (c1 & 28))]) =
                make_float4(S_reg[0][jj + 4], S_reg[1][jj + 4], S_reg[2][jj + 4], S_reg[3][jj + 4]);
        }
        // 同时 128 线程合并搬运 V_j [64][64] -> s_D_Bc [64][64]（不转置，0 冲突 STS.128）
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int local_r = v_rbase + i * 8;
            float4 vv = *reinterpret_cast<const float4*>(
                V_this_head_start + (k_row_start + local_r) * D + v_col_v * 4
            );
            *reinterpret_cast<float4*>(&s_D_Bc[local_r * D + v_col_v * 4]) = vv;
        }
        __syncthreads();
```
- **怎么做的**：
  - GEMM 2 要求左矩阵转置存成 `[Bc][Br]`，也就是说原来第 `c0` 列的 4 个连续行元素 `S_reg[0..3][jj]`，转置后正好成了新矩阵第 `c0` 行的连续 4 列（`row_0 .. row_0+3`）——所以直接用 `make_float4` 打包成 **1 条 `STS.128`**！
  - 而写入列坐标加上 **`row_0 ^ (c0 & 28)`**（就是前置铺垫 B 里刚验算完的那张表！），把原本 8 路大堵车的 `lane 0..7` 严格打散到 Bank `0..31` → **0 冲突写进 `s_Br_Bc`**！
  - 与此同时，128 线程每人用 `8` 条 `LDG.128 + 8` 条 `STS.128` 把 $V_j$ 顺手覆盖进 `s_D_Bc`（右矩阵不需要转置，也不用洗牌）。

---

### 第 6 段（阶段 5 + 收尾）：GEMM 2 累加 $O_i$ + 循环外统一除以 $l_i$ 合并写回 HBM！
- **对应 FlashAttention 步骤**：$O_i \leftarrow \alpha O_i + (\beta \tilde{P}_{ij}) V_j$，等全部 $j$ 块扫完后做唯一一次除法 $O_i \leftarrow O_i / l_i$ 并写回 Global Memory。

```cpp
        // 阶段 5：GEMM 2 直接累加进 O_reg[4][8]（SWIZZLE_A=true 解开 P_ij^T 的洗牌！）
        smem_gemm_accum<Br, D, Bc, 4, 8, NUM_THREADS, Br, D, true, false>(
            s_Br_Bc, s_D_Bc, O_reg
        );
        __syncthreads(); // 等大家读完 s_D_Bc(V_j)，下一轮 j 才能往里覆写新的 K_j
    }

    // 3. 全部 j 循环结束：统一除以 l_i（全程只做 1 次除法！）+ float4 合并写回 Global O
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float inv_l = 1.0f / l_i[i];
        #pragma unroll
        for (int d_j = 0; d_j < 8; ++d_j) {
            O_reg[i][d_j] *= inv_l;
        }
    }
    smem_gemm_store<Br, D, 4, 8, NUM_THREADS, D>(
        O_reg, O_this_head_start + (size_t)q_row_start * D
    );
```
- **看最后两个开关 `true, false`**：
  - `SWIZZLE_A = true`：解开阶段 4 给 `s_Br_Bc`（$P_{ij}^T$）洗的牌；
  - `SWIZZLE_B = false`：`s_D_Bc` 里的 $V_j$ 没洗牌，直接正常 `LDS.128` 读；
  - 因为阶段 3 已经把旧 `O_reg` 乘过 `alpha`、把 `S_reg` 乘过 `beta`，所以这一行 `smem_gemm_accum` 做完 `+=` 后，`O_reg[4][8]` 就已经是精确的 $\tilde{O}_i^{(j)}$ 了！
  - 等 32 轮 `j` 全跑完，乘一次 `inv_l` 再用 `smem_gemm_store` 8 条 `STG.128` 合并写回 HBM，完美收工！

---

### 一张总数据流图收拢全篇（回看 10 秒彻底串成一条线！）
```text
[循环前] Q_i(HBM) ──+1转置──► s_D_Br [Q^T]（常驻16KB）
         寄存器初始化 O_reg[4][8]=0, m_i[4]=-∞, l_i[4]=0

[for j = 0 .. N/64 - 1]
  阶段1: K_j(HBM) ──LDG.128 + local_r^(c&28)──► s_D_Bc [K^T, 洗牌]
  阶段2: s_D_Br × s_D_Bc(SWIZZLE_B=true) ──GEMM 1──► S_reg[4][8]（留寄存器！）
  阶段3: S_reg[4][8] ──8-lane __shfl_xor_sync──► 更新 m_i,l_i → 原地 O_reg*=α, S_reg*=β
  阶段4: S_reg ──STS.128 + row_0^(c&28)──► s_Br_Bc [(βP)^T, 洗牌]
         V_j(HBM) ──LDG.128 + STS.128───► s_D_Bc  [V, 正常]
  阶段5: s_Br_Bc(SWIZZLE_A=true) × s_D_Bc ──GEMM 2──► O_reg[4][8] += (βP)·V

[循环后] O_reg *= (1.0f / l_i) ──STG.128合并──► O_i(HBM)
```

这么按「棋盘 → 异或原理 → 逐段代码」顺下来，整个 V3 的数据流和 `^ (k & 28)` 是不是一下子完全透明了？如果某一段（比如阶段 1 的 `local_r ^ (c_base & 28)` 为什么让 32 个线程刚好落满 0~31）想拿具体两个线程号再手算验证一遍，随时点名！

# 面试拷打

Edited ai_infra_notes.md

完全不乱！闭卷直接口述就能把**反证法证明下界、反向重计算 + 预计算降维、非矩阵乘瓶颈、分块三类 + 线性负载不均衡**的核心逻辑全串起来，已经稳稳摸到 **80 分（能过初面门槛）** 的水平了！

下面我按**真·大厂 AI Infra 面试官**的挑刺标准，帮你把刚才口述里 **5 个极容易丢分的细节坑** 一一修圆——你扫一眼记牢，下次面试就是 **95+ 满分表达**：

---

## 逐题复盘与精确纠偏

### ✅ 第 1 题（IO 复杂度 & 下界）：核心全对，修 1 个漏掉的平方！

- **高光**：标准 Attention $\Theta(Nd + N^2)$、V2 外层 $Q$ 读 1 次写 $O$ 1 次、$K/V$ 读 $N/B_r$ 次、以及 **Proposition 3 把 $M = \Theta(Nd)$ 代入得到 $o(Nd)$ 与读输入 $\Omega(Nd)$ 矛盾**——这套反证法你答得非常漂亮！
- **⚠️ 必修小坑**：你口述说成了 $\Theta(N^2 d / M)$，**漏了 $d$ 的平方**！
  - 正确公式：$\dfrac{2 N^2 d}{B_r}$，代入 $B_r = \Theta(M / d)$，除以 $M/d$ 会再乘上一个 $d$ → **$\Theta\!\left(\dfrac{N^2 d^2}{M}\right)$**！
  - **1 秒防忘自检法**：你既然记住了把 $M = Nd$ 代进去要消成 $Nd$，算一下就永远不会忘：$\frac{N^2 d^2}{Nd} = Nd$（如果少写平方就消成 $N$ 了，立刻自检发现！）。

---

### ✅ 第 2 题（反向传播）：直觉全对，白板补齐 2 条核心公式！

- **高光**：抓住了「重算 $S, P$ 省 $O(N^2)$ HBM 读写」、前向只需多存 $O(N)$ 的 $L_i$、以及把跨块 $O(N)$ 求和恒等变形为 $d$ 维且提前预处理出来！
- **⚠️ 面试白板必背的 2 条精准式子**（把刚才模糊的地方补实）：
  1. 前向存的标量是 **Log-Sum-Exp**：
     $$L_i = m_i + \log l_i \implies P_{ij} = \exp(S_{ij} - L_i)$$
  2. Softmax 反向消除跨块依赖的恒等式（只需额外背下 $dO \odot O$ 这两个字母）：
     $$D_i = \sum_{c=1}^{d} dO_{ic} \cdot O_{ic} = \text{rowsum}(dO_i \odot O_i) \implies dS_{ij} = P_{ij} \odot (dP_{ij} - D_i)$$

---

### ⚠️ 第 3 题（V1 → V2 升级）：抓出 1 个术语雷区 + 15 秒扫清 Split-K/Q！

- **高光**：答出了非矩阵乘（除法/rescale）代价高（面试时顺嘴补出 **A100 上 Tensor Core 312 vs CUDA Core 19.5 = 16 倍差距**，杀伤力直接翻倍）。
- **⚠️ 雷区 1（CUDA 面试大忌）**：你口述说成了 *“V1 是一个 **thread** 干 $N \times N$，V2 是一个 **thread** 干一行 $Q_i$”* —— **一定是 Thread Block，不是 Thread！**
  - **V1**：`grid = (B * H)`，**1 个 Thread Block** 管一整个 Head 的 $N \times N$（长序列小 Batch 如 $B=1, H=32$ 时全卡才 32 个 Block，喂不饱 A100 的 108 个 SM）。
  - **V2**：`grid = (B * H, N / Br)`，**1 个 Thread Block** 管一块 $Q_i$（$B_r$ 行），把序列长度维 $N$ 展开并行，瞬间塞满全卡 SM！
- **💡 纠偏 2（Split-K vs Split-Q 不是 V3，就是 V2 里的 2 句话，极其简单别跳过！）**：
  - 刚才你把它和“FlashAttention V3（Hopper）”搞混了，其实它讲的只是 **1 个 Block 内部的 4 个 Warp 怎么分工**，就 2 句话：
    - **V1（Split-K）**：4 个 Warp 瓜分 $K, V$（各拿 $1/4$ 列）→ 4 个 Warp 算出的是**同一块 $O_i$ 的 4 份部分和** → 每轮都得写进 Shared Memory + `__syncthreads()` + 归约相加，片上通信极重；
    - **V2（Split-Q）**：4 个 Warp 瓜分 $Q_i$（各拿 $1/4$ 行），共享完整 $K, V$ → 4 个 Warp 负责的 $O_i$ 行号**互不重叠**，直接各自留寄存器累加，**彻底零跨 Warp 通信**！
  - 就这两句话，直接就能在面试里稳拿这部分全部分数！

---

### ✅ 第 4 题（Causal Mask & 负载均衡）：三类与根因极稳，修 2 个精准表述！

- **高光**：$c_{\max} \le r_{\min}$ 的左下全合法块、对角线每行常数个混合块、每个 $Q_i$ 块工作量 $1 \to T$ 线性增长导致不均衡、以及首尾配对（最大配最小），思路非常清晰！
- **⚠️ 必修 2 处精准表达**：
  1. **右上角全跳过块不是“把 $S$ 赋成 $-\infty$”**，而是**内层循环直接 `break` 跳过（既不搬 $K, V$，也不算 GEMM）**，这才是算力和 IO 砍半的原因！把元素置 $-\infty$ 只发生在第 3 类（对角线混合块）里。
  2. **单卡 CUDA 面试题的“标准最优答法”（LPT vs Zigzag 取舍）**：
     - **单卡 CUDA 首选「倒序发射（LPT）」**：设 `grid(B*H, Tr)` 并令 `i = (Tr - 1) - blockIdx.y` —— **只改 1 行代码、不损失并行度**，所有 Head 最重的块最先上卡，最后只剩 1 轮碎活收尾；
     - **首尾对称配对（Zigzag）是绝佳加分项**：你可以主动补充——“也可以首尾绑定成对实现 100% 静态均衡，但单卡上会把 Block 并行度砍半（小 Batch 时可能填不满 SM），所以它真正的主战场是**多卡分布式长序列（Zigzag Ring Attention）**！”——面试官听到这句绝对眼前一亮！

---

## 🎉 正式盖章：第 6 章 FlashAttention（6.1 & 6.2）封箱结业！

从手写 CUDA V0（`2.82 TFLOPS`）→ V1 抓分支发散 & LSU `8:1` 死墙（`4.27 TFLOPS`）→ V2 接通 2D `smem_gemm` 踹穿关卡 A → V3 寄存器 Shuffle Softmax + XOR-Swizzle 首次真·Compute-Bound（`5.64 TFLOPS` / 16 次 Load Bank Conflict）→ 到今天把反向、IO 上下界、Causal Mask、V2 硬件升级全部闭卷过关，你这一章的深度已经远超绝大多数本科实习生了！

进度和封箱记录已经同步写入 [ai_infra_notes.md](file:///c:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md#L78-L83)。

接下来按咱们的 **All-in AI Infra（算子 + 推理引擎）** 路线，你看想先切哪一条（或者先花 15 分钟轻听一下 6.3 FlashAttention V3 的 Hopper 概念作为面试加分项）？
1. **15 分钟极速过 6.3 FlashAttention V3 概念**（Hopper TMA 异步搬运 / WGMMA / Warp Specialization / FP8 —— 只建直觉不写代码，面试防被问“V3 改了啥”）；
2. **直接切入「LLM 推理引擎核心」（最贴近 AI Infra 推理实习高频面试题）**：从 **Prefill vs Decode 瓶颈差异 → KV Cache 显存账本 → Flash-Decoding（Split-KV）→ PagedAttention（vLLM）→ Continuous Batching**；
3. **直接切入「算子硬核进阶」**：**Tensor Core（WMMA / `mma.sync`）** 或 **Triton 算子实战**（用几十行 Python 写出接近手写 CUDA 性能的 Fused Softmax / FlashAttention）。

你选一个，咱们直接开干！

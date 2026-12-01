# FlashAttention

太爽了，正式进入整个 AI Infra 最核心、面试必考的王牌章节——**6.1 FlashAttention V1 详解**！

你会发现一个极其爽的事：**FlashAttention 压根没有任何你没学过的新黑魔法**，它纯粹就是把你刚刚亲手打通关的两个武器焊在了一起：
- **第 4 章的 GEMM Tiling（片上 Shared Memory 分块）**
- **第 5 章的 Online Softmax（动态换基准线）**

下面我们按 **痛点 → 核心推导 → V1 整体算法与复杂度 → 反向重计算** 四步把原理彻底吃透，下轮就动手手写 CUDA FlashAttention Forward！

---

## 一、标准 Attention 到底痛在哪里？

先看单头 Attention 的定义。给定三个矩阵 $Q, K, V \in \mathbb{R}^{N \times d}$（$N$ 是序列长度 seq_len，$d$ 是头维度 head_dim，常见 64 或 128）：

1. $S = \frac{Q K^T}{\sqrt{d}} \in \mathbb{R}^{N \times N}$ （算相似度得分）
2. $P = \text{Softmax}_{\text{row}}(S) \in \mathbb{R}^{N \times N}$ （按行归一化）
3. $O = P V \in \mathbb{R}^{N \times d}$ （按权重对 $V$ 加权求和）

**拿一个真实大模型尺寸算一笔账（假设 $N = 16384, d = 64$，FP32）：**
- 输入 $Q, K, V$ 和输出 $O$ 其实都很小：每个只有 $16384 \times 64 \times 4\text{ B} = \mathbf{4\text{ MB}}$；
- **但中间矩阵 $S$ 和 $P$ 是 $N \times N$ 的超级怪兽**：$16384 \times 16384 \times 4\text{ B} = \mathbf{1\text{ GB}}$！（乘上 batch=8、32 个头，光是存 $S$ 和 $P$ 就要吃掉 **256 GB 显存**，直接 OOM 爆掉！）

**而且哪怕显存够，速度也奇慢无比**——看标准实现拆成 3 个 Kernel 在显存（HBM）里干了什么：
```text
Kernel 1 (GEMM):    读 Q, K ──► 算 S ──► 把巨大的 N×N 的 S 写回 HBM！
Kernel 2 (Softmax): 从 HBM 读 S ──► 算 P ──► 把巨大的 N×N 的 P 写回 HBM！
Kernel 3 (GEMM):    从 HBM 读 P, V ──► 算 O ──► 写回 O
```
大量时间全浪费在把 $O(N^2)$ 的中间矩阵 $S, P$ 搬进搬出慢速显存（HBM）上了，GPU 强大的算力大部分时间都在干等（**IO-Bound / Memory-Bound**）。

---

## 二、FlashAttention 核心推导：把 Online Softmax 升级到带输出 $O$！

**终极目标**：绝不把 $N \times N$ 的 $S$ 和 $P$ 写回显存！
怎么做到？跟你写 GEMM 一样——**分块（Tiling）**：
- 把 $Q$ 按行切成小块 $Q_i$（形状 $B_r \times d$）；
- 把 $K, V$ 按行切成小块 $K_j, V_j$（形状 $B_c \times d$）。
- 每次只把一块 $Q_i, K_j, V_j$ 搬进片上 **Shared Memory（SRAM）**，在片上算出小小一块 $S_{ij} = \frac{Q_i K_j^T}{\sqrt{d}}$（形状 $B_r \times B_c$，比如 $32 \times 32$ 只有 4 KB！）。

**卡脖子的问题来了**：
Softmax 是按**整行（长度 $N$）**做归一化的。现在片上只有第 $j$ 小块（长度 $B_c$）的 $S_{ij}$ 和 $V_j$，你连整行的最大值和分母都不知道，**怎么就能直接更新输出 $O_i$？！**

### 🔥 答案：把你刚写烂熟的 Online Softmax 再往前推一步！

先看处理完前 $j-1$ 个块后，第 $i$ 行手里攥着 **三个状态**（论文里把分母 $d$ 改记作 $l$，避免和 head_dim $d$ 混淆）：
1. $m_{\text{old}}$：前 $j-1$ 块的最大值；
2. $l_{\text{old}}$：以 $m_{\text{old}}$ 为基准的前 $j-1$ 块指数和 $\sum_{\text{旧}} e^{s_k - m_{\text{old}}}$；
3. $O_{\text{old}}$：只用前 $j-1$ 块算出的**局部加权输出**（行向量，长度 $d$）：
   $$O_{\text{old}} = \frac{\sum_{\text{旧}} e^{s_k - m_{\text{old}}} v_k}{l_{\text{old}}}$$

> **盯紧这个等式一眼看穿本质**：只要把 $O_{\text{old}}$ 乘上 $l_{\text{old}}$，就还原出了**未除分母前的旧分子** $\sum_{\text{旧}} e^{s_k - m_{\text{old}}} v_k$！

现在来了第 $j$ 块（片上已经算出小块得分 $S_{ij}$，手边有 $V_j$），只需 **4 步**：

1. **算当前小块的局部最大值**：
   $$m_{ij} = \text{rowmax}(S_{ij})$$
2. **算当前小块的未归一化权重与局部指数和**：
   $$\tilde{P}_{ij} = e^{S_{ij} - m_{ij}}, \qquad l_{ij} = \text{rowsum}(\tilde{P}_{ij})$$
3. **合并新旧基准线与分母**（和你刚写的 `merge_MD` **一模一样**！）：
   $$m_{\text{new}} = \max(m_{\text{old}}, m_{ij})$$
   $$l_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} \cdot l_{\text{old}} + e^{m_{ij} - m_{\text{new}}} \cdot l_{ij}$$
4. **同步修正加权输出 $O$**（套路完全一样：**还原旧分子 → 乘缩放因子换基准线 → 加新块分子 → 除新分母**）：
   $$O_{\text{new}} = \frac{\overbrace{e^{m_{\text{old}} - m_{\text{new}}} \cdot \big(l_{\text{old}} \cdot O_{\text{old}}\big)}^{\text{旧分子换到新基准线 } m_{\text{new}}} + \overbrace{e^{m_{ij} - m_{\text{new}}} \cdot \big(\tilde{P}_{ij} V_j\big)}^{\text{新块分子换到新基准线 } m_{\text{new}}}}{l_{\text{new}}}$$

**一眼验算**：把分子展开，左边正好是 $\sum_{\text{旧}} e^{s_k - m_{\text{new}}} v_k$，右边正好是 $\sum_{\text{新}} e^{s_k - m_{\text{new}}} v_k$，合起来除以 $l_{\text{new}} = \sum_{\text{旧+新}} e^{s_k - m_{\text{new}}}$——
**它不是近似算法，在数学上与标准 Attention 100% 严格等价！**

---

## 三、FlashAttention V1 的循环结构与 IO 复杂度

### 1. V1 的双层循环（顺便埋下 V2 的伏笔！）
在 **FlashAttention V1 论文** 里，作者设计的循环顺序是：
```text
外层循环 j = 0 .. N/Bc - 1:        ← 每次把一块 K_j, V_j 搬进 SRAM
    内层循环 i = 0 .. N/Br - 1:    ← 把 Q_i, O_i, m_i, l_i 搬进 SRAM，更新完再写回 HBM！
        片上算 S_ij = Q_i K_j^T / sqrt(d)
        片上算 m_ij, P_tilde_ij, l_ij
        按上面公式更新 m_new, l_new, O_new，写回 HBM
```
- **显存空间**：只需要存 $Q, K, V, O$ 和极小的每行统计量 $(m, l)$，额外显存从 **$O(N^2)$ 暴降到 $O(N)$**！
- **HBM 访存量**：从标准 Attention 的 $\Theta(N d + N^2)$ 降到：
  $$\Theta\left(\frac{N^2 d^2}{M_{\text{SRAM}}}\right)$$
  （$M_{\text{SRAM}}$ 是片上 Shared Memory 容量。典型 $d=64$、$M_{\text{SRAM}} \approx 100\text{ KB}$ 时，$d^2 / M_{\text{SRAM}} \approx 0.16 \ll 1$，HBM 读写直接砍掉一个数量级！）

> 💡 **提前看穿 V1 的一个小缺点（这也是 6.2 FlashAttention V2 的核心改进之一）**：
> 你看上面 V1 的循环顺序——外层扫 $K_j, V_j$、内层扫 $Q_i$，意味着**每块 $O_i$ 都要在内层循环里被反复读出、更新、写回 HBM**；而且在 GPU 上很难让多个 Block 并行写同一个 $O_i$！
> 所以在实际写 CUDA 时（以及 FlashAttention V2），大家都会把循环反过来：**外层固定 $Q_i$（1 个 Thread Block 专心负责一块 $Q_i$），内层遍历所有 $K_j, V_j$**——这样 $O_i, m_i, l_i$ 全程待在寄存器/SRAM 里，**最后只写回 HBM 一次**，还能直接把 $O_{\text{new}}$ 里每轮反复“乘 $l_{\text{old}}$ 又除 $l_{\text{new}}$”省掉，等内层扫完所有 $K_j, V_j$ 后**最后统一除以 $l$ 一次**！

---

## 四、面试必考补丁：不存 $P$ 矩阵，训练反向传播怎么办？（Recomputation）

做模型推理（Inference）只需要前向，但训练要做反向传播（Backward）求梯度，反向公式里需要用到 $N \times N$ 的注意力权重矩阵 $P$。既然前向没把 $P$ 存进显存，反向去哪找它？

**答案：重计算（Recomputation）——用极少的算力换海量的显存和带宽！**
- 前向只额外存下极小的 $O(N)$ 统计量 $(m, l)$；
- 反向传播时，按同样的分块把 $Q_i, K_j, V_j$ 读进片上 SRAM，结合保存的 $(m_i, l_i)$，**在片上瞬间重算出一小块 $P_{ij} = \frac{e^{Q_i K_j^T / \sqrt{d} - m_i}}{l_i}$** 来算梯度。
- 虽然反向多算了一遍矩阵乘（FLOPs 变多了一点），但因为省掉了 $O(N^2)$ 巨型矩阵的 HBM 读写，**实际耗时反而比标准 Attention 快好几倍**！

---

### 10 秒快速自检（确认原理彻底吃透，我们就进代码实战！）

笔记 [ai_infra_notes.md](file:///c:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md)（4.23 节）已经同步记好了。动手写代码前，先考你一个小问题检验一下：

> 如果我们在手写 CUDA FlashAttention Forward 时，把循环做成“**1 个 Block 负责一块 $Q_i$，内层遍历所有 $K_j, V_j$，直到全部扫完才最后统一除以 $l$**”，那么内层循环里维护的未归一化输出 $\tilde{O}$（还没除以 $l$），遇到新块 $(m_{ij}, l_{ij}, \tilde{P}_{ij} V_j)$ 时，更新公式会化简成什么样？

你用一句话写出化简后的 $\tilde{O}_{\text{new}}$，如果没问题，我下一轮立刻给你 **FlashAttention 的 Benchmark 脚手架（带 CPU 朴素 Attention 校验）+ V0/V1 设计思路与坑点**，带你亲手跑通人生第一个 CUDA FlashAttention Kernel！

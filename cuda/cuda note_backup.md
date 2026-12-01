# 1.2 cuda 编程模型

## cuda 程序的执行流程

```text
CPU
│
├── 创建 / 初始化数据
│
├── 在 GPU 上申请显存
│
├── 把数据从 CPU 搬到 GPU
│
├── 启动 Kernel
│
│       ↓
││     GPU
││      ↓
││   大量线程并行计算
││
├── 等待 GPU
│
├── 把结果从 GPU 搬回 CPU
│
└── 后续处理
```

## 函数修饰符

![image-20261123175019425](cuda%20note.assets/image-20261123175019425.png)

## Kernel

一段会让大量 GPU 线程并行执行的函数。

```cpp
__global__ void doubleArray(float* x) {
    ...
}
```

例如这个，CPU 可以启动这个 kernel，让 GPU 产生很多 Thread 去执行这个函数，但是每个 Thread 负责不同数据。达到一个并行的效果。

## Gird/Block/Thread

```text
Grid（网格） = 整个学校——一次 Kernel 启动产生的所有线程的集合
Block（线程块） = 一个班级——Block 内线程可以协作（共享内存、同步）
Thread（线程） = 一个学生——最小的执行单位

一次 kernel 启动，产生一个 Grid。
然后 Grid 往下是 Block
Block 往下是 Thread。
```

## threadIdx,blockIdx

![image-20261123175348541](cuda%20note.assets/image-20261123175348541.png)

```text
blockDim 指的是 block 的维度，也就是一个 block 下面对应的 thread 长啥样；比如 128，就是一个 block 下面有 128 个 thread。

都是从 0 开始编号。
```

## 一维索引

最常用的模式——将线程映射到一维数组：

```cpp
// 全局线程 ID = Block 编号 × Block 大小 + Block 内线程编号
int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
```

对于一个 `gridDim=4, blockDim=8` 的配置，全局索引分布如下：

```cpp
Block 0: [ 0  1  2  3  4  5  6  7]
Block 1: [ 8  9 10 11 12 13 14 15]
Block 2: [16 17 18 19 20 21 22 23]
Block 3: [24 25 26 27 28 29 30 31]
```

## Grid-stride Loop

当数据量大于线程总数时，使用循环让每个线程处理多个元素：

```cpp
__global__ void processLargeArray(float* data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;  // 总线程数

    // 每个线程以 stride 为步长遍历
    for (int i = idx; i < N; i += stride) {
        data[i] = data[i] * 2.0f;
    }
}
```

```text
就是比如只有 128 个 thread，编号 0-127。
那么第 i 个 thread 就负责 mod 128=i 的那些数据。
```

## Kernel 函数

## dim3

```cpp
// 1D：处理向量
dim3 grid(256);        // 256 个 Block
dim3 block(256);       // 每个 Block 256 个线程

// 2D：处理图像/矩阵
dim3 grid(16, 16);     // 16x16 = 256 个 Block
dim3 block(16, 16);    // 每个 Block 16x16 = 256 个线程

// 3D：处理体数据
dim3 grid(8, 8, 8);    // 8x8x8 = 512 个 Block
dim3 block(8, 8, 4);   // 每个 Block 8x8x4 = 256 个线程

```



### [4.1 Kernel 定义规则](https://caomaolufei.github.io/AIInfraGuide/cuda/模块二-cuda编程与算子优化/12-cuda编程模型/#41-kernel-定义规则)

```cpp
__global__ void myKernel(float* input, float* output, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        output[idx] = input[idx] * 2.0f;
    }
}
```

Kernel 函数的约束：

- 返回类型必须是 `void`
- 不能使用可变参数（variadic）
- 不能是类的虚函数
- 不能递归（Compute Capability < 2.0，现代 GPU 均已支持）
- 参数通过值传递，指针必须指向设备内存

### [4.2 启动语法 `<<<...>>>`](https://caomaolufei.github.io/AIInfraGuide/cuda/模块二-cuda编程与算子优化/12-cuda编程模型/#42-启动语法-)

```cpp
kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(args...);
```

| 参数             | 类型            | 必填 | 说明                       |
| :--------------- | :-------------- | :--- | :------------------------- |
| `gridDim`        | `dim3` 或 `int` | 是   | Grid 中 Block 的数量       |
| `blockDim`       | `dim3` 或 `int` | 是   | 每个 Block 中线程的数量    |
| `sharedMemBytes` | `size_t`        | 否   | 动态共享内存大小（默认 0） |
| `stream`         | `cudaStream_t`  | 否   | 执行流（默认 0，即默认流） |

### [4.3 计算启动配置](https://caomaolufei.github.io/AIInfraGuide/cuda/模块二-cuda编程与算子优化/12-cuda编程模型/#43-计算启动配置)

给定数据大小 N 和 Block 大小，计算需要多少个 Block：

```cpp
int N = 1000000;
int blockSize = 256;
int gridSize = (N + blockSize - 1) / blockSize;  // 向上取整

myKernel<<<gridSize, blockSize>>>(input, output, N);
```

📌 **关键点**：`(N + blockSize - 1) / blockSize` 是整数除法向上取整的标准写法。当 N 不是 blockSize 整数倍时，最后一个 Block 中会有一些线程”越界”，因此 Kernel 内必须做边界检查 `if (idx < N)`。

### [4.4 错误检查](https://caomaolufei.github.io/AIInfraGuide/cuda/模块二-cuda编程与算子优化/12-cuda编程模型/#44-错误检查)

Kernel 启动是异步的，错误不会立即被捕获：

```cpp
myKernel<<<grid, block>>>(args);

// 检查启动错误
cudaError_t err = cudaGetLastError();
if (err != cudaSuccess) {
    printf("Kernel launch error: %s\n", cudaGetErrorString(err));
}

// 等待执行完成并检查运行时错误
err = cudaDeviceSynchronize();
if (err != cudaSuccess) {
    printf("Kernel execution error: %s\n", cudaGetErrorString(err));
}
```

## Block 大小选择

### [5.2 为什么必须是 32 的倍数](https://caomaolufei.github.io/AIInfraGuide/cuda/模块二-cuda编程与算子优化/12-cuda编程模型/#52-为什么必须是-32-的倍数)

GPU 的执行以 **Warp**（32 个连续线程）为最小调度单位。如果 Block 大小不是 32 的倍数，最后一个 Warp 中的部分线程会被浪费：

```
Block 大小 = 100 → 4 个 Warp，但第 4 个 Warp 中只有 4 个线程活跃
Block 大小 = 128 → 4 个 Warp，全部线程都活跃 ✅
Copy
```

### [5.3 Occupancy API（自动选择）](https://caomaolufei.github.io/AIInfraGuide/cuda/模块二-cuda编程与算子优化/12-cuda编程模型/#53-occupancy-api自动选择)

CUDA 提供 API 来自动计算最优 Block 大小：

```cpp
int blockSize;
int minGridSize;

// 自动计算使占用率最大化的 Block 大小
cudaOccupancyMaxPotentialBlockSize(
    &minGridSize,
    &blockSize,
    myKernel,       // kernel 函数指针
    0,              // 动态共享内存大小
    0               // Block 大小上限（0 = 不限制）
);

int gridSize = (N + blockSize - 1) / blockSize;
myKernel<<<gridSize, blockSize>>>(args);
```

## SM,Block,Warp,Thread 的关系

Block 是：

> CUDA 编程模型里的逻辑协作单位。

Warp 则更接近：

> **GPU 硬件真正调度线程时的重要执行单位。**

可以粗略画：

```text
GPU
│
├── SM 0
│
├── SM 1
│
├── SM 2
│
└── ...
```

当 Kernel 启动以后：

```text
Grid
↓
很多 Block
```

这些 Block 会被调度到不同 SM 上。

例如：

```text
Block 0 → SM 0

Block 1 → SM 1

Block 2 → SM 2

Block 3 → SM 0

...
```

一个 Block 一旦被调度到某个 SM：

> 这个 Block 会在这个 SM 上完成。

然后 Block 内：

```text
Thread
↓
按 Warp 分组
↓
SM 调度 Warp 执行
```

所以可以粗略记：

```text
Grid
↓
Block
↓
分配到 SM
↓
Block 内 Thread 组成 Warp
↓
SM 调度 Warp
```

这张图特别重要。

## Warp

### [6.1 什么是 Warp](https://caomaolufei.github.io/AIInfraGuide/cuda/模块二-cuda编程与算子优化/12-cuda编程模型/#61-什么是-warp)

如果说 Block 是逻辑上的协作单位，那 Warp 就是**物理上的执行单位**。SM（Streaming Multiprocessor）以 Warp 为粒度调度执行——一个 Warp 包含 32 个连续线程，它们在同一时钟周期内执行**同一条指令**（SIMT，Single Instruction Multiple Threads）。

比如：

$$
y_i=x_i\times2
$$

Warp 里面：

```text
Thread 0:
y[0] = x[0] * 2


Thread 1:
y[1] = x[1] * 2


...


Thread 31:
y[31] = x[31] * 2
```

这就是 GPU 特别擅长的模式。

### [6.2 Warp 分歧（Divergence）](https://caomaolufei.github.io/AIInfraGuide/cuda/模块二-cuda编程与算子优化/12-cuda编程模型/#62-warp-分歧divergence)

当 Warp 内的线程走不同的分支路径时，发生 **Warp 分歧**——GPU 不得不串行执行两个分支：

我们希望一个 warp(32 个 thread) 是进入同一个分支的。

```cpp
// ❌ 容易导致分歧
if (threadIdx.x % 2 == 0) {
    // 偶数线程执行这里
    result = pathA(data);
} else {
    // 奇数线程执行这里
    result = pathB(data);
}

// ✅ 以 Warp 为边界分支，避免分歧
if (threadIdx.x / 32 < 2) {
    // 前两个 Warp 执行 pathA
    result = pathA(data);
} else {
    // 后续 Warp 执行 pathB
    result = pathB(data);
}
```

💡 **提示**：只要同一个 Warp 内的 32 个线程走相同分支，就不会有分歧惩罚。分歧发生在 Warp 内部，不同 Warp 之间走不同分支完全没有代价。

### warp 分歧慢的原因

你可以先粗略理解成：

```text
先执行 A 分支
↓
B 那一半线程暂时不干活

再执行 B 分支
↓
A 那一半线程暂时不干活
```

本来希望：

```text
32 个线程齐步走
```

现在变成：

```text
一部分工作
另一部分等着
```

所以效率下降。

# 1.3 cuda 内存模型

## 各种 memory

```text
Thread
│
├── Register
└── Local Memory


Block
│
└── Shared Memory


整个 Grid / GPU
│
├── Global Memory
├── Constant Memory
└── Texture Memory

            快
            ↑

        Register
            │
    Shared Memory / L1
            │
          L2
            │
   Global Memory / HBM

            ↓
            慢
```

## 本章核心

```text
Global Memory
=
容量大
但是远


Shared Memory
=
Block 内共享
很适合做 Tile Cache


Register
=
Thread 私有
最快
适合 accumulator / 临时变量

数据移动路线：
HBM
↓
Shared Memory
↓
Register
↓
Compute
```

## Global Memory

### 合并访问 Coalesced Access

GPU 最喜欢的是：

```text
Thread 0  → data[0]
Thread 1  → data[1]
Thread 2  → data[2]
Thread 3  → data[3]
...
Thread 31 → data[31]
```

也就是说：

> **相邻 Thread 访问相邻的内存地址。**

**核心：GPU 从 HBM 取数据，不是一个一个取；而是按照一定大小的 Memory Transaction 成块地取数据。**

所以：

```text
连续 Thread
+
连续地址
```

通常是非常好的模式。

## Shared Memory

Shared Memory 是：

> **位于 SM 上的高速片上存储，并且同一个 Block 内的 Thread 可以共享。**

可以继续用之前那个比喻：

```text
Global Memory
=
城市外的大仓库


Shared Memory
=
办公室里的共享文件柜


Register
=
每个人自己桌上的纸
```

### Shared Memory Bank

“**每 32 个元素分成一组 Bank**”，而是 **Shared Memory 本身有 32 个 Bank，连续的 32-bit word 会轮流映射到这 32 个 Bank 上**。

如果先假设每个元素是 `float`，也就是 4 Bytes，那么可以粗略理解成：

$$
\text{bank}(i)=i\bmod 32
$$

所以：

```text
shared[0]  → Bank 0
shared[1]  → Bank 1
...
shared[31] → Bank 31

shared[32] → Bank 0
shared[33] → Bank 1
...
```

所以你刚才说的：

```text
shared[0]
shared[32]
```

确实都会映射到：

$$
\text{Bank 0}
$$

如果**同一个 Warp 里的两个线程，在同一条内存访问指令中，访问 Bank 0 里的不同地址**，例如：

```text
Thread 0 → shared[0]

Thread 1 → shared[32]
```

那么就会发生：

$$
\text{Bank Conflict}
$$

因为它们访问的是：

```text
同一个 Bank
+
不同地址
```

于是这个 Bank 的访问需要部分串行化，性能会下降。

但是有一个重要例外。

如果多个线程读取的是**完全相同的地址**，例如：

```text
Thread 0  → shared[0]
Thread 1  → shared[0]
Thread 2  → shared[0]
...
```

这种情况通常可以进行：

```text
Broadcast
```

所以不按照普通 Bank Conflict 来理解。

你现在可以直接记成：

$$
\text{Bank 编号}
\approx
\text{word index}\bmod 32
$$

以及：

$$
\text{同一个 Warp}
+
\text{同一个 Bank}
+
\text{不同地址}
\Rightarrow
\text{Bank Conflict}
$$

所以你刚才举的：

```text
shared[0]
shared[32]
```

这个例子就是非常标准的 Bank Conflict 直觉。

## Register

对应函数里的局部变量。

```text
更多 Register
↓
Thread 自己计算更舒服
↓
减少内存访问


但是


更多 Register
↓
SM 能同时放的 Thread / Warp 变少
↓
Occupancy 可能下降
```

## Constant Memory

**一小块所有 Thread 都能读取，但 GPU Kernel 不能随便修改的全局只读内存。**

假设一个 Warp：

```text
32 个 Thread
```

全部要读取：

```text
同一个参数
```

例如：

```text
某个卷积系数

某个常数表中的同一个位置
```

这时候 Constant Cache 可以很好地：

```text
读取一次
↓
广播给整个 Warp
```

所以这种模式非常适合 Constant Memory。

---

# 1.4 vector add

## 为啥 `cudaMalloc` 传的是二重指针

对，关键就在于：**`cudaMalloc` 需要修改你这个指针变量本身。**

你现在有：

```cpp
float* d_A;
```

此时 `d_A` 里面还没有有效地址。

`cudaMalloc` 要做的是：

```text
在 GPU 上申请一块内存
↓
拿到这块内存的地址
↓
把这个地址写进 d_A
```

所以它必须拿到：

```cpp
&d_A
```

而 `d_A` 是 `float*`，那么：

```cpp
&d_A
```

自然就是：

```cpp
float**
```

也就是二级指针。

你可以把它和普通 `malloc` 对比：

```cpp
d_A = (float*)malloc(size);
```

`malloc` 是**直接 return 新地址**。

而 CUDA 的设计是：

```cpp
cudaMalloc(&d_A, size);
```

它的返回值拿去返回：

```cpp
cudaError_t
```

也就是“申请成功还是失败”，所以真正申请出来的地址就通过参数 `&d_A` 写回去。

而 `cudaMemcpy`：

```cpp
cudaMemcpy(d_A, h_A, size, ...);
```

只是说：

> 从 `h_A` 指向的地方复制到 `d_A` 指向的地方。

它**不需要修改 `d_A` 这个指针变量本身**，所以传一级指针就够了。

一句话：

> `cudaMalloc` 要改“指针本身”，所以传 `&d_A`；`cudaMemcpy` 只使用“指针指向的内存”，所以传 `d_A`。

## CUDA_CHECK

```cpp
#define CUDA_CHECK(call)                                                      \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d - %s\n",                     \
                    __FILE__, __LINE__, cudaGetErrorString(err));              \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

```



所以你可以记：

```cpp
do { ... } while (0)

不是为了循环
而是为了让多行宏包装成“一条语句”
```

这样用户就可以很自然地写：

```cpp
CUDA_CHECK(cudaMalloc(...));
```

比如你写：

```
CUDA_CHECK(cudaMalloc(&d_A, size));
```

预处理器会把宏参数 `call` 直接替换成：

```
cudaMalloc(&d_A, size)
```

所以宏里面这句：

```
cudaError_t err = call;
```

展开后其实就是：

```
cudaError_t err = cudaMalloc(&d_A, size);
```

而 `cudaMalloc(...)` 的返回值本来就是：

```
cudaError_t
```

所以正好赋给 `err`。

## 计时

### `cudaEvent_t`

关键就在这：**`cudaEvent_t` 本身已经是一个“句柄/类似指针”的东西。**

```cpp
cudaEvent_t start;
```

可以粗略理解成：

```cpp
Event* start;
```

所以：

```cpp
cudaEventCreate(&start);
```

需要 `&start`，因为 `Create` 要**给 start 赋一个新地址/句柄**，相当于：

```cpp
void create(Event** p);
```

而：

```cpp
cudaEventRecord(start);
```

这里 `start` 已经指向那个 Event 了。`Record` 是去**修改 start 指向的 Event 对象内部状态**，不是修改 `start` 这个变量本身。

所以一句话：

> `Create(&start)`：要修改 **start 里面存的值**。  
> `Record(start)`：要修改 **start 指向的对象**。

这和：

```cpp
int* p;
malloc(&p);   // 类似这种“给 p 一个地址”的概念
use(p);       // 用 p 指向的东西
```

是一个思路。

### record 向 gpu 队列放标记；sync 是等待标记

对，关键区别是：

```cpp
cudaEventRecord(stop);
```

不是“停下来等 GPU”，而是：

> 往 GPU 队列里插一个 **stop 时间点标记**。

GPU 可能此时还没执行完 kernel。

而：

```cpp
cudaEventSynchronize(stop);
```

是：

> CPU 在这里等，直到 GPU 真正执行到 `stop` 这个标记。

所以顺序相当于：

```text
GPU 队列：
[start标记]
[kernel]
[stop标记]
```

然后：

```cpp
cudaEventSynchronize(stop);
```

就是 CPU 说：“等 GPU 跑到 stop 标记那里再继续。”

所以不能只 `Synchronize(stop)`，因为你得先：

```cpp
cudaEventRecord(stop);
```

告诉 CUDA **“stop 到底在哪儿”**。

一句话记住：

**Record = 放标记，Synchronize = 等标记被执行到。**

## 一份完整代码

```cpp
#include <cstdio>
#include <cstdlib>
#define CUDA_CHECK(call) \
    do{\
        cudaError_t err=call;\
        if(err!=cudaSuccess) {\
            fprintf(stderr,"CUDA error at %s:%d - %s\n",__FILE__,__LINE__,cudaGetErrorString(err));\
            exit(EXIT_FAILURE);\
        }\
    } while(0)
__global__ void vector_add(const float* A,const float* B,float* C,int N) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx<N) {
        C[idx]=A[idx]+B[idx];
    }
}

int main() {
    int N=1<<20;
    size_t size=N*sizeof(float);

    // 分配 host 内存
    float* h_A=(float*)malloc(size);
    float* h_B=(float*)malloc(size);
    float* h_C=(float*)malloc(size);

    for(int i=0;i<N;i++) {
        h_A[i]=(float)i;
        h_B[i]=(float)(i*2);
    }
    // 分配 device 内存
    // 因为要修改 d_A 的值，所以我们要把 d_A 的地址传进去
    float *d_A,*d_B,*d_C;
    cudaMalloc(&d_A,size);
    cudaMalloc(&d_B,size);
    cudaMalloc(&d_C,size);

    // 把 input 从 host 拷贝到 device
    cudaMemcpy(d_A,h_A,size,cudaMemcpyHostToDevice);
    cudaMemcpy(d_B,h_B,size,cudaMemcpyHostToDevice);

    // 配置并且启动 kernel
    int block_size=256;
    int grid_size=(N+block_size-1)/block_size;
    cudaEvent_t start,stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    vector_add<<<grid_size,block_size>>>(d_A,d_B,d_C,N);

    // 先向 gpu 队列放 stop 这个标记
    cudaEventRecord(stop);
    // 再等待 gpu 跑到 stop 标记，再继续 cpu
    // 所以这里 cpu 会阻塞等待；等到 gpu 跑到 stop 再说
    cudaEventSynchronize(stop);
    
    float miliiseconds=0;
    cudaEventElapsedTime(&miliiseconds,start,stop);
    printf("GPU Kernel time: %.4f ms\n",miliiseconds);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    // 把结果从 device copy 回 host
    cudaMemcpy(h_C,d_C,size,cudaMemcpyDeviceToHost);

    // 在 host 中验证结果
    for(int i=0;i<N;i++) {
        if(fabsf(h_C[i]-(h_A[i]+h_B[i]))>1e-5f) {
            printf("failed\n");
            break ;
        }
    }
    printf("passed\n");

    // 释放内存
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);
    free(h_C);

    return 0;
}
```

# 2.1 warp 与执行模型

## warp

GPU 硬件调度和执行的最小单位，固定包含 **32 个连续线程**。

### [1.2 Warp Scheduler](https://caomaolufei.github.io/AIInfraGuide/cuda/模块二-cuda编程与算子优化/21-warp与执行模型/#12-warp-scheduler)

每个 SM 配备若干 Warp Scheduler（现代架构通常 4 个），每个时钟周期能从就绪的 Warp 中选择一个发射指令。这带来一个关键的延迟隐藏机制：

SM 去调度 warp

```cpp
Warp A 发射内存读取指令 → 等待数据返回（~400 cycles）
Warp Scheduler 切换到 Warp B → 执行计算指令
切换到 Warp C → 执行计算指令
...
Warp A 数据就绪 → 重新调度执行
Copy
```

💡 **提示**：Warp 之间的切换是**零开销的**（zero-overhead context switch），因为每个 Warp 的寄存器状态始终驻留在 SM 上，不需要保存/恢复。这与 CPU 的线程切换有本质区别。

## lane

```text
一个 warp 内部的编号。
一个 warp 通常有 32 个线程，所以：
laneId = 0 ~ 31

threadIdx.x = 0  -> lane 0
threadIdx.x = 1  -> lane 1
...
threadIdx.x = 31 -> lane 31

threadIdx.x = 32 -> 下一个 warp 的 lane 0
threadIdx.x = 33 -> 下一个 warp 的 lane 1
```



## 带 sync 是啥意思

这里的 `_sync` 表示：**mask 里指定的那些 lane，要先都执行到这个指令，再一起完成这次操作。**

比如：

```cpp
__all_sync(0xFFFFFFFF, pred);
```

就是 32 个 lane 都要到这里，CUDA 才能正确判断“是不是所有线程的 `pred` 都为 true”。

所以不是“等所有线程执行完程序”，而是：

> **等参与的线程都到达这个 `_sync` 指令。**

而且如果 `mask` 不是 `0xFFFFFFFF`，那就只等 mask 里指定的线程。

## Warp Shuffle

传统的线程间数据交换需要通过共享内存：

```text
线程A写入共享内存 → __syncthreads() → 线程B读取共享内存
Copy
```

这有两个问题：(1) 需要消耗宝贵的共享内存资源；(2) 需要同步屏障带来延迟。

Warp Shuffle 让同一 Warp 内的线程可以**直接读取彼此的寄存器值**，无需经过任何共享内存，也不需要显式同步——就像同学之间直接传纸条，不用先放到讲台上再取。

### 四个指令

```cpp
T __shfl_sync(unsigned mask, T var, int srcLane, int width=32);
T __shfl_up_sync(unsigned mask, T var, unsigned delta, int width=32);
T __shfl_down_sync(unsigned mask, T var, unsigned delta, int width=32);
T __shfl_xor_sync(unsigned mask, T var, int laneMask, int width=32);

```

![image-20261123230033910](cuda%20note.assets/image-20261123230033910.png)

```text
注意，怎么去区分 up,down，画数据传输箭头。
我们看 down。
比如 0~31，down 是让 31 的值 -> 20 的感觉。那比如你选中 delta=20，那你 19 其实就没有值，也就是 0 了。
```

### shuffle 是会先拍一个 snapshot，再进行这一轮

对，你问到关键了。**它不会出现你说的“lane 2 先更新，然后 lane 0 读到了 lane 2 更新后的值”这种情况。**

这一句：

```cpp
val += __shfl_down_sync(mask, val, offset);
```

可以理解成两步：

```cpp
tmp = __shfl_down_sync(mask, val, offset); // 先交换旧 val
val = val + tmp;                           // 再更新自己的 val
```

`__shfl_down_sync` 执行时，各个 lane 读取的是**这一轮开始时对方传进去的 `val`**。

**先让所有参与线程拿到这一轮需要的 RHS 值 →同步后， 再各自更新自己的 `val`。**

例如 offset=2 时，这一轮开始：

```text
lane0 = 6
lane1 = 8
lane2 = 10
lane3 = 12
```

Shuffle 先得到：

```text
lane0 读取 lane2 的 10
lane1 读取 lane3 的 12
```

然后才各自更新：

```text
lane0 = 6 + 10 = 16
lane1 = 8 + 12 = 20
```

即使 lane2 自己这轮也在算别的，**lane0 不会读到 lane2 更新之后的新值**。

所以这里没有“谁先加谁后加”的问题。

你可以把每一轮想象成：

> **先对所有 lane 当前的 `val` 拍一张快照 → 根据快照交换数据 → 各自计算新 `val`。**

这正是 shuffle 特别适合做这种 reduction 的原因。

### [4.5 实用示例：Warp 内求和](https://caomaolufei.github.io/AIInfraGuide/cuda/模块二-cuda编程与算子优化/21-warp与执行模型/#45-实用示例warp-内求和)

```cpp
__device__ float warp_reduce_sum(float val) {
    // 蝶形归约：log2(32) = 5 步完成
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;  // 只有 lane 0 持有正确结果
}
```

归约过程可视化（以 8 线程为例）：

```cpp
初始: [1] [2] [3] [4] [5] [6] [7] [8]

Step 1 (offset=4): 每个线程加上偏移4处线程的值
       [1+5] [2+6] [3+7] [4+8] [5] [6] [7] [8]
       = [6]  [8]  [10]  [12]

Step 2 (offset=2): 每个线程加上偏移2处线程的值
       [6+10] [8+12] [10] [12] ...
       = [16]  [20]

Step 3 (offset=1): 每个线程加上偏移1处线程的值
       [16+20] [20] ...
       = [36]    ← lane 0 持有所有元素之和
Copy
```

## warp vote

```cpp
// 所有线程的 predicate 都为 true 时返回 true
int __all_sync(unsigned mask, int predicate);

// 任意线程的 predicate 为 true 时返回 true
int __any_sync(unsigned mask, int predicate);

// 返回一个 32-bit 位图，每个 bit 对应一个 lane 的 predicate 值
unsigned __ballot_sync(unsigned mask, int predicate);

```

实用场景——提前退出优化：

```cpp
__global__ void search_kernel(int* data, int target, int* found) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int pred = (data[tid] == target);

    // 如果 Warp 内所有线程都没找到，整个 Warp 可以跳过后续处理
    if (__any_sync(0xFFFFFFFF, pred)) {
        // 至少一个线程找到了目标
        if (pred) {
            atomicExch(found, tid);
        }
    }
}
```

### 这里为啥需要 atomic

对，你理解得对。

```cpp
atomicExch(found, tid);
```

意思是：**原子地把 `tid` 写进 `*found`**。

因为可能有很多 thread 同时发现：

```cpp
data[tid] == target
```

它们都会想写同一个：

```cpp
*found
```

如果普通写：

```cpp
*found = tid;
```

就会发生 data race。

`atomicExch` 保证这个写操作是原子的，不会几个线程把这个内存位置“同时写乱”。

而一般情况下：

```cpp
data[0]  // thread 0
data[1]  // thread 1
data[2]  // thread 2
```

每个线程访问不同地址，就没有 data race，所以不需要 atomic。

不过这里即使用了 `atomicExch`，如果多个线程都找到目标，**最终 `found` 是哪个 tid 并不确定**，只是保证写入过程安全。

## warp reduce

```cpp
__device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

__global__ void block_reduce_kernel(float* input, float* output, int N) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    // 每个线程加载一个元素
    float val = (tid < N) ? input[tid] : 0.0f;

    // 第一步：Warp 内归约
    val = warp_reduce_sum(val);

    // 第二步：每个 Warp 的 lane 0 将结果写入共享内存
    __shared__ float warp_sums[32];  // 最多 32 个 Warp（1024线程/32）
    int laneId = threadIdx.x % 32;
    int warpId = threadIdx.x / 32;

    if (laneId == 0) {
        warp_sums[warpId] = val;
    }
    __syncthreads();

    // 第三步：第一个 Warp 对 warp_sums 做最终归约
    int numWarps = blockDim.x / 32;
    val = (threadIdx.x < numWarps) ? warp_sums[threadIdx.x] : 0.0f;

    if (warpId == 0) {
        val = warp_reduce_sum(val);
    }

    // lane 0 写出本 Block 的归约结果
    if (threadIdx.x == 0) {
        output[blockIdx.x] = val;
    }
}

```

```cpp
// 第三步：第一个 Warp 对 warp_sums 做最终归约
    int numWarps = blockDim.x / 32;
    val = (threadIdx.x < numWarps) ? warp_sums[threadIdx.x] : 0.0f;

我要让第一个 warp 对我得到的每组 warp sum 进行最后一次求和，所以我要先初始化他们的 value；这里默认 blockDim.x 是 32 的倍数。
    
然后我让第一个 warp 去做求和就好了。为啥要用第一个 warp 而不是分散开，因为 SM 的调度单位是 warp，而且我们用到了 shuffle
```

# 2.2 内存访问优化

## K,M,G,T,P

很简单，按 1000 倍一级记：

- `K` = kilo = \(10^3\) = 千
- `M` = mega = \(10^6\) = 百万
- `G` = giga = \(10^9\) = 十亿
- `T` = tera = \(10^{12}\) = 万亿
- `P` = peta = \(10^{15}\)

所以：

```text
1 TFLOPS = 10^12 FLOPS
1 GFLOPS = 10^9 FLOPS
1 TB/s   = 10^12 Byte/s
1 GB/s   = 10^9 Byte/s
```

你这个例子：

```text
2 TB/s × 0.083 FLOP/Byte
= 2 × 10^12 × 0.083
≈ 1.66 × 10^11 FLOP/s
= 166 GFLOPS
```

因为：

```text
10^11 = 100 × 10^9
```

所以是 `166 G`。

最好记一句：

**K=3，M=6，G=9，T=12，P=15，每次 +3。**

## CUDA 反人类的编号！

对，CUDA 这里确实容易反直觉。

它的编号规则是：

```cpp
linear_tid =
    threadIdx.x
    + threadIdx.y * blockDim.x
    + threadIdx.z * blockDim.x * blockDim.y;
```

也就是说 **x 变化最快，其次 y，再其次 z**。

所以对于：

```cpp
blockDim = (32, 8)
```

编号是：

```text
(0,0) -> 0
(1,0) -> 1
(2,0) -> 2
...
(31,0) -> 31

(0,1) -> 32
(1,1) -> 33
...
```

不是：

```text
(0,0)
(0,1)
(0,2)
...
```

你可以把它想成 C/C++ 二维数组的 row-major：

```cpp
a[y][x]
```

也是 `x` 这一维在内存里连续变化。

所以对于 `block(32,8)`，**一个 warp 正好就是固定 y，然后 x=0~31。** 这点对理解 coalesced memory access 特别重要。

## matrix transpose

```cpp
#define TILE_DIM 32
#define ROW_STRIDE 8
extern "C" __global__ void solve(const float* A, const float* B, float* C, int N, int M, int K) {
    __shared__ float tile[TILE_DIM][TILE_DIM+1];
    // 考虑块内的 (i,j) 取取得 input[j][i] input[j+8][i]...
    // 那么对于同一条指令，也就是固定的 offset，同一个 warp 对应 j 一样
    // 所以第一维一样，warp 内只有 i 不一样，但是连续，所以在内存上访问也是连续的
    // 符合我们 global memory 合并访问的需要
    // 需要注意，我们需要先得到这个 block 负责的 A 的区间
    // 对第一维，那么就是每 tile_dim 个对应一个 block
    int i=threadIdx.x,j=threadIdx.y;
    int input_row_offset=blockIdx.y*TILE_DIM;
    int input_col_offset=blockIdx.x*TILE_DIM;
    int real_row,real_col;
    for(int offset=0;offset<TILE_DIM;offset+=ROW_STRIDE) {
        real_row=j+offset+input_row_offset,real_col=i+input_col_offset;
        if(real_row<N&&real_col<M) {
            tile[j+offset][i]=A[real_row*M+real_col];
        }
    }
    __syncthreads();
    // 还是一样 我们负责把 output 的 (j+offset,i) 找到，并且往回填充
    // 比如原先负责的行是 32~63 列是 0~31
    // 那么比如 [33][1]->[1][33]
    // 那么现在我们要填充 output 的位置是行 0~31，列 32~63
    int output_row_offset=input_col_offset,output_col_offset=input_row_offset;
    for(int offset=0;offset<TILE_DIM;offset+=ROW_STRIDE) {
        real_row=j+offset+output_row_offset,real_col=i+output_col_offset;
        if(real_row<M&&real_col<N) {
            C[real_row*N+real_col]=tile[i][j+offset];
        }
    }
}
```

## blockIdx 编号规则

其实 `blockIdx` 的编号规则和 `threadIdx` **几乎完全一样**，只是一个给 block 编号，一个给 thread 编号。

比如你这样定义：

```
dim3 block(32, 8);
dim3 grid(3, 2);

kernel<<<grid, block>>>();
```

![image-20261124175327309](cuda%20note.assets/image-20261124175327309.png)

意味着有 3×2 = 6 个 block，每个 block 有 32×8 = 256 个线程。

每个格子是一个 block，内部都有独立的 256 个线程。

如果想计算 block 的一维编号，也是 x 变化最快：

```
int block_id = blockIdx.y * gridDim.x + blockIdx.x;
```

不过，**block 负责哪些数据，是由你自己写代码决定的，不是 CUDA 自动分配的。**

比如我们之前的矩阵转置，每个 block 负责一个 32×32 的数据区域：

```
int offset_row = blockIdx.y * 32;
int offset_col = blockIdx.x * 32;
```

那么：

| blockIdx (x,y) | 负责的行 | 负责的列 让 x 负责列 |
| -------------- | -------- | -------------------- |
| (0,0)          | 0\~31    | 0\~31                |
| (1,0)          | 0\~31    | 32\~63               |
| (2,0)          | 0\~31    | 64\~95               |
| (0,1)          | 32\~63   | 0\~31                |
| (1,1)          | 32\~63   | 32\~63               |
| (2,1)          | 32\~63   | 64\~95               |

记住三个层级：

- `gridDim`：整个 grid 有多少个 block。
- `blockIdx`：当前 block 在 grid 里的坐标。
- `threadIdx`：当前 thread 在 block 里的坐标。

另外，block 的编号顺序不代表实际执行顺序，GPU 可以自行调度。

## [4. 向量化加载](https://caomaolufei.github.io/AIInfraGuide/guides/模块二-cuda编程与算子优化/22-内存访问优化/#4-向量化加载)

### `reinterpret_cast`：换一种方式看同一块内存

假设：

```cpp
address.s_addr
```

是一个 4-byte 整数。原来的指针类型是：

```cpp
const std::uint32_t*
```

但现在想逐 byte 读取它，所以把地址重新解释成：

```cpp
const unsigned char*
```

内存没有发生复制或转换：

```text
原来：
[address.s_addr：4 bytes 整体]

reinterpret_cast 后：
bytes[0] bytes[1] bytes[2] bytes[3]
```

这正是 `reinterpret_cast` 的典型用途：

```text
同一块内存
-> 换一种底层类型观察
```

C++ 允许通过 `char*`、`unsigned char*` 或 `std::byte*` 查看任意对象的底层 byte representation，所以这里合法。

### [4.1 什么是向量化加载](https://caomaolufei.github.io/AIInfraGuide/guides/模块二-cuda编程与算子优化/22-内存访问优化/#41-什么是向量化加载)

向量化加载指的是用一条指令读取多个连续元素（如 `float4` 一次读 4 个 float，16 Bytes）。好处是：

1. **减少指令数**：4 次 `LDG.32` → 1 次 `LDG.128`
2. **提高带宽利用率**：单次事务传输更多有效数据
3. **减少调度开销**：更少的内存指令排队

### [4.2 常用向量类型](https://caomaolufei.github.io/AIInfraGuide/guides/模块二-cuda编程与算子优化/22-内存访问优化/#42-常用向量类型)

| 📊 类型    | 大小     | 等价        |
| :-------- | :------- | :---------- |
| `float2`  | 8 Bytes  | 2 个 float  |
| `float4`  | 16 Bytes | 4 个 float  |
| `int4`    | 16 Bytes | 4 个 int    |
| `double2` | 16 Bytes | 2 个 double |

💡 **提示**：GPU 一条 cache line 为 128 Bytes。一个 Warp 的 32 个线程每人加载一个 `float4`（16B）= 512B，需要请求 4 条 cache line。对比每人加载一个 `float`（4B）= 128B 只需 1 条 cache line。虽然 cache line 请求数增多了，但每条加载指令处理的数据量是 4 倍，总指令数减少 75%。

### [4.3 基本用法](https://caomaolufei.github.io/AIInfraGuide/guides/模块二-cuda编程与算子优化/22-内存访问优化/#43-基本用法)

```cpp
// 标量版本：每个线程加载 1 个 float
__global__ void scalar_copy(float* dst, float* src, int N) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N) {
        dst[tid] = src[tid];
    }
}

// 向量化版本：每个线程加载 4 个 float
__global__ void vectorized_copy(float* dst, float* src, int N) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int idx = tid * 4;  // 每个线程负责4个元素

    if (idx + 3 < N) {
        // 就是换个视角看这片内存，我们把 src 指向的内存用 float4* 的视角去看，这样它走一步是移动了 float4 的
        // reinterpret_cast<float4*>(src) 也就是这个指针是 float4* 类型的
        float4 val = reinterpret_cast<float4*>(src)[tid];
        reinterpret_cast<float4*>(dst)[tid] = val;
    }
}
```

### [4.4 对齐要求](https://caomaolufei.github.io/AIInfraGuide/guides/模块二-cuda编程与算子优化/22-内存访问优化/#44-对齐要求)

向量化加载有严格的对齐要求：

```cpp
// float4 要求 16B 对齐
// cudaMalloc 分配的地址是 256B 对齐的 → 满足

// 但如果有偏移，需要特殊处理
float* base = ...; // 256B 对齐
float* offset_ptr = base + 3;  // 偏移 12B，不满足 16B 对齐

// ✅ 安全做法：先标量处理头部未对齐部分，再向量化处理主体
__global__ void safe_vectorized(float* data, int offset, int N) {
    // 处理头部未对齐的元素
    int align_offset = (4 - (offset % 4)) % 4;
    // ... 标量处理前 align_offset 个元素

    // 主体向量化处理
    float4* aligned_ptr = reinterpret_cast<float4*>(data + offset + align_offset);
    // ...
}
Copy
```

## memory bound 优化思路

```text
Kernel 慢
↓
它是不是 Memory-Bound？
│
├── 不是
│     ↓
│   看计算
│
└── 是
      ↓
检查 Global Memory
      ↓
是否 Coalesced？
│
├── 否
│     ↓
│   改 Thread → Data Mapping
│   改 Data Layout
│   AoS → SoA
│
└── 是
      ↓
有没有 Shared Memory？
      ↓
有没有 Bank Conflict？
│
├── 有
│     ↓
│   Padding / Swizzle
│
└── 没有
      ↓
能不能 Vectorized Load？
      ↓
float4 / int4
      ↓
是否已经接近 Bandwidth Peak？
│
├── 是
│     ↓
│   基本优化完成
│
└── 否
      ↓
减少冗余访问
增加 Data Reuse
```

# 2.3 Occupancy 与资源分配

## Occupancy

原文用了一个非常好理解的比喻：

```text
SM = 停车场

Warp = 车

SM 最大 Warp 数 = 总车位

当前 Active Warp = 当前停了多少辆车
```

假设一个 SM：

```text
最多能驻留 64 个 Warp
```

现在实际只能驻留：

```text
32 个 Warp
```

那么 Occupancy：

$$
\mathrm{Occupancy}
=
\frac{32}{64}
=
50\%
$$

正式定义就是：

$$
\mathrm{Occupancy}
=
\frac{\mathrm{每个\ SM\ 上活跃\ Warp\ 数}}
{\mathrm{每个\ SM\ 支持的最大\ Warp\ 数}}
$$

---

## 为啥它重要

```text
时间线：
Warp 0: [计算] [等待内存...400cycles...] [计算]
Warp 1:        [计算] [等待内存...400cycles...] [计算]
Warp 2:               [计算] [等待内存...400cycles...]
...

如果活跃 Warp 足够多，调度器总能找到就绪的 Warp 来填充等待期

那么在 warp0 访问内存需要等待的 400 cycles 期间，GPU 会调度其他就绪的 warp 在 SM 上进行计算。
假设一个 warp 能提供 4 cycles 的有效计算。
那么我们至少需要 100 个 warp 才能填满 400 周期的等待时间。

所以我们需要活跃 warp 足够多。
```

## SM 拥有的资源是有限的

比如按照原文的 A100 示例：

```text
每 SM 最大 Thread：
2048

每 SM 最大 Warp：
64

每 SM 最大 Block：
32

Register：
65536

Shared Memory：
164 KB

每 Block 最大 Thread：
1024
```

## 资源分配以 block 为单位

```text
一个 block 要么完整进入 SM，要么完全不进入。如果一个 SM 剩余资源很多，但是不够一个 block，那这部分就会浪费。
```

## 影响 Occupancy 的三大因素

### Register

寄存器以 **256 个为一组**（Allocation Granularity）分配给一个 Warp。也就是分配给每个 warp 的寄存器数量要对 256 对齐。

**示例**（A100，65536 寄存器/SM）：

| 每线程寄存器数 | 每 Warp 实际需要寄存器数  | SM 可容纳 Warp 数 | Occupancy |
| :------------- | :------------------------ | :---------------- | :-------- |
| 32             | 32×32=1024                | 65536/1024=64     | 100%      |
| 48             | 48×32=1536                | 65536/1536=42     | 42/64≈65% |
| 64             | 64×32=2048                | 65536/2048=32     | 50%       |
| 128            | 128×32=4096               | 65536/4096=16     | 25%       |
| 255            | 255×32=8160 → 对齐到 8192 | 65536/8192=8      | 12.5%     |

### shared memory

| 每 Block 共享内存 | SM 可容纳 Block 数              | 每 Block 256线程时总线程        | Occupancy |
| :---------------- | :------------------------------ | :------------------------------ | :-------- |
| 8 KB              | 20（但受最大 Block 数 32 限制） | min(20,32)×256=5120→cap at 2048 | 100%      |
| 32 KB             | 5                               | 5×256=1280                      | 62.5%     |
| 64 KB             | 2                               | 2×256=512                       | 25%       |
| 164 KB            | 1                               | 1×256=256                       | 12.5%     |

### block 大小

Block 大小同时受两个限制：

1. 每 Block 最大 1024 个线程
2. 每 SM 最大 Block 数量（A100 为 32）**就是限制你一个 SM 最多 32 个 block**

**一个容易被忽视的限制**：如果你的 Block 大小很小（如 32 个线程 = 1 个 Warp），即使每个 Block 资源消耗很低，也可能被”每 SM 最大 Block 数”限制：

| Block 大小      | 每 SM Block 数上限 | 总 Warp 数 | Occupancy |
| :-------------- | :----------------- | :--------- | :-------- |
| 32 (1 Warp)     | 32（Block 数限制） | 32         | 50%       |
| 64 (2 Warps)    | 32（Block 数限制） | 64         | 100%      |
| 128 (4 Warps)   | 16（2048/128）     | 64         | 100%      |
| 256 (8 Warps)   | 8（2048/256）      | 64         | 100%      |
| 512 (16 Warps)  | 4（2048/512）      | 64         | 100%      |
| 1024 (32 Warps) | 2（2048/1024）     | 64         | 100%      |

📌 **关键点**：Block 大小建议至少 128 或 256，既能避免被 Block 数限制，又能让编译器有更多优化空间。通常 **256** 是个不错的默认选择。

## [📝 总结](https://caomaolufei.github.io/AIInfraGuide/cuda/模块二-cuda编程与算子优化/23-occupancy与资源分配/#-总结)

本质上还是一个 trade off，需要实际跑出来再去调。

| 核心概念       | 要点                                                         |
| :------------- | :----------------------------------------------------------- |
| Occupancy 定义 | 活跃 Warp 数 / SM 最大 Warp 数                               |
| 延迟隐藏       | Occupancy 越高，越能通过 Warp 切换掩盖内存延迟               |
| 寄存器限制     | 每线程寄存器越多 → Occupancy 越低；可用 `__launch_bounds__` 控制 |
| 共享内存限制   | Block 共享内存越大 → SM 容纳 Block 越少 → Occupancy 越低     |
| Block 大小限制 | block size 太小，导致 block 数量多，但是可能被”每 SM 最大 Block 数”限制 |
| 非越高越好     | Compute-bound Kernel 中低 Occupancy + 高数据复用可能性能更优 |
| 调优方法       | Nsight Compute 定位瓶颈 → 针对性调整 → 实测验证              |

# 2.4 同步与原子操作

## memory fence

**Memory Fence（内存栅栏）的核心作用就两个：定顺序、刷缓存。** 它保证在**“栅栏”之前执行的内存写入**，一定会在“栅栏”之后的代码执行前，真正**对目标范围内的其他线程可见**。

> 至于目标范围怎么定，看调用哪一个。
>
> ```cpp
> // Block 级：确保写入对同一 Block 内的线程可见
> __threadfence_block();
> 
> // Device 级：确保写入对同一 GPU 上所有线程可见
> __threadfence();
> 
> // System 级：确保写入对系统内所有设备（包括 CPU、其他 GPU）可见
> __threadfence_system();
> 
> ```
>
> 

### 为什么需要它？看一个经典场景

假设线程 A 算完一个数，放进 `data`，然后把 `flag` 改成 `1`，通知线程 B 来取：

C++

```cpp
// 线程 A（发数据）
data = 42;            // 1. 写入计算结果
__threadfence();      // <--- 内存栅栏
flag = 1;             // 2. 举旗子通知线程 B

// 线程 B（等数据）
while (flag == 0);    // 死等旗子举起来
int res = data;       // 读取结果
```

如果没有中间那行 `__threadfence()`，线程 B 很可能读到错的旧数据，原因有两个：

- **指令重排**：编译器或 GPU 硬件为了优化速度，可能会把 `flag = 1` 挪到 `data = 42` 前面执行。
- **缓存延迟**：线程 A 写的 `data = 42` 可能还停留在它的局部缓存或写缓冲区里没来得及同步出去，而 `flag = 1` 却先一步被线程 B 看到了。

加上 Fence 之后，就像在代码中间立了一道**单向闸门**：线程 A 执行到这里会停顿一下，确保闸门前的所有写入（`data = 42`）都彻底同步到了其他线程能看见的地方，才允许执行后面的 `flag = 1`。

## atomicCAS 实现其他的原子操作

```cpp
// atomicCAS 语义：
// old = *addr;
// if (old == compare) *addr = val;
// return old;

// 用 CAS 实现 atomicAdd for double（旧架构不直接支持 double atomicAdd）
__device__ double atomicAddDouble(double* addr, double val) {
    unsigned long long int* addr_as_ull = (unsigned long long int*)addr;
    unsigned long long int old = *addr_as_ull;
    unsigned long long int assumed;

    do {
        assumed = old;
        old = atomicCAS(addr_as_ull, assumed,
                       __double_as_longlong(
                           __longlong_as_double(assumed) + val));
    } while (assumed != old);
    // CAS 失败意味着其他线程修改了值，需要重试

    return __longlong_as_double(old);
}

```

这两张图分别讲了两件事：**原子操作为什么会慢（5.3）**，以及**怎么用最底层的 `atomicCAS` 自己造原子操作（5.4）**。

---

## 一、5.3 原子操作的性能代价：本质就是“排队”

原子操作的特点是“同一时间只允许一个线程改同一个内存地址”，你可以把它想象成**上只有一个坑位的厕所**。快不快，全看有多少人同时抢同一个坑位：

* **大家改不同地址**：每人一个坑位，不用排队，速度和普通读写差不多。
* **同一 Warp 内抢同一个地址**：一个 Warp 有 32 个线程，本来是齐头并进的，现在被迫排成一列一个个进（串行化），最差会慢 32 倍。
* **跨 Block 大量线程抢同一个地址**：成千上万个线程挤在同一个坑位门口排队，性能直接崩盘，变成严重瓶颈。

至于底下说的延迟数字，是因为“厕所离得远近不同”：
* **全局内存**在芯片外面或远端（L2 / DRAM），跑一趟要花 **400~600 个时钟周期**。
* **共享内存**就在计算单元（SM）内部，离得近，跑一趟只要 **20~100 个时钟周期**。

---

## 二、5.4 `atomicCAS`：万能原子操作

这段代码看着吓人，其实核心逻辑非常简单，拆成两部分看就通了。

### 1. `atomicCAS` 到底在干嘛？

CAS 是 **Compare-And-Swap（比较并交换）** 的缩写。它的语义翻译成人话就是：

> “帮我看一眼地址 `*addr` 里现在的值是不是我以为的 `compare`。**如果是**，说明没人动过它，帮我把它改成新值 `val`；**如果不是**，就别改。不管成没成功，都把刚才看到的旧值 `old` 返回给我。”

### 2. 下面那段 `atomicAddDouble` 代码为什么写得那么绕？

旧版 GPU 硬件没有直接提供 `double` 类型的原子加法，但提供了 `atomicCAS`，所以程序员得自己用 CAS 拼一个出来。代码里有两个让人眼花的地方：

**第一，为什么满屏都是 `unsigned long long int`？**
因为硬件自带的 `atomicCAS` 只认 64 位整数（`unsigned long long int`），不认 `double`。但它们俩占的内存大小一样（都是 64 位），所以代码里做了一堆类型转换（`__double_as_longlong` 等），纯属**“套个整数马甲骗过硬件”**，算加法时再转回 `double`。

**第二，`do ... while` 循环在干嘛？**
这就是 CAS 的经典套路——**“先猜、再试、被插队就重来”**：

1. **记下旧值**：先把内存里当前的值读出来，存在 `old` 里。
2. **存为假设值**：`assumed = old;` —— 我假设内存里现在就是这个值。
3. **算新值并尝试写入**：调用 `atomicCAS`，意思是“如果内存里还是 `assumed`，就帮我写成 `assumed + val`”，同时把内存里**实际**的旧值存回 `old`。
4. **检查有没有被插队（`while (assumed != old)`）**：
   * **如果 `assumed == old`**：说明我刚才算加法的时候，没有别的线程插队改过它！写入成功，循环结束。
   * **如果 `assumed != old`**：坏了，刚才有别的线程抢先改了这个地址！我的写入自动作废，而且 `old` 里现在装的正好是别人刚改完的最新值，于是回到第 2 步，拿这个最新值重新算、重新试，直到成功为止。

这就是为什么说 `atomicCAS` 是“万能”的——只要把第 3 步里的加法换成减法、乘法、取最大值，任何硬件不支持的原子操作都能用这个“试错循环”写出来。

## 几个原子操作优化性能的代码

### 分层规约

```text
就是先让一个 warp 的 sum 给记到 lane 0 的 val 上面。

然后对于一个 block，我们要求得其所有 warp 的 lane 0 的 val 的和。

那么对一个 block 我开一个 shared memory 上的 block_sum，然后让 val atomicAdd 即可。

然后对于每个 block 的 thread0，我要把这个 block 给 atomicAdd 到全局的 sum。
```

```cpp
__global__ void hierarchical_reduce(float* input, float* output, int N) {
    __shared__ float block_sum;
    if (threadIdx.x == 0) block_sum = 0.0f;
    __syncthreads();

    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    float val = (gid < N) ? input[gid] : 0.0f;

    // 第一层：Warp 内归约（无需原子操作）
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }

    // 第二层：每个 Warp 的 lane 0 原子加到共享内存
    // 只有 blockDim.x/32 个线程竞争 → 冲突很小
    if (threadIdx.x % 32 == 0) {
        atomicAdd(&block_sum, val);
    }
    __syncthreads();

    // 第三层：每个 Block 的 thread 0 原子加到全局结果
    // 只有 gridDim.x 个线程竞争（远少于总线程数）
    if (threadIdx.x == 0) {
        atomicAdd(output, block_sum);
    }
}

```

## shared memory 当桶

```text
这份代码默认，grid 只有 1 维 block，比如 5 个 block；然后一个 block 也是只有 1 维 thread，比如 256 个 thread。

然后我们让每个 thread 负责 data[tid]。但是我们先计数到 block 的 shared_memory 上，再从 shared memory 计数到全局。
```



```cpp
// ❌ 每个线程直接对全局内存做 atomicAdd
__global__ void histogram_naive(int* data, int* hist, int N) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N) {
        atomicAdd(&hist[data[tid]], 1);  // 全局内存原子，慢
    }
}

// ✅ 先在共享内存聚合，再写回全局
__global__ void histogram_shared(int* data, int* hist, int N, int numBins) {
    __shared__ int local_hist[256];  // 假设 bin 数 <= 256

    // 初始化局部直方图
    if (threadIdx.x < numBins) {
        local_hist[threadIdx.x] = 0;
    }
    __syncthreads();

    // 在共享内存上做原子加（快得多）
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N) {
        atomicAdd(&local_hist[data[tid]], 1);
    }
    __syncthreads();

    // 将局部结果原子加回全局（只有 numBins 次全局原子操作）
    if (threadIdx.x < numBins) {
        atomicAdd(&hist[threadIdx.x], local_hist[threadIdx.x]);
    }
}

```

## 每个 thread 维护私有计数器，register

```cpp
__global__ void privatized_histogram(int* data, int* hist, int N) {
    // 每个线程维护私有计数器（适用于 bin 数很少的情况）
    int private_hist[4] = {0, 0, 0, 0};  // 假设只有4个 bin

    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = tid; i < N; i += stride) {
        private_hist[data[i]]++;  // 纯寄存器操作，无冲突
    }

    // 最终写回（大幅减少原子操作次数）
    for (int bin = 0; bin < 4; bin++) {
        if (private_hist[bin] > 0) {
            atomicAdd(&hist[bin], private_hist[bin]);
        }
    }
}

```

## Cooperative Groups

**Cooperative Groups（协作组）本质上是 CUDA 的“自由拉群”工具。** 它把原本死板的线程同步机制包装成了灵活的“线程组对象”，让你既可以**往小了切**（比如只同步 8 个或 16 个线程），也可以**往大了扩**（直接同步整个 GPU 上的所有 Block）。

### 一、它有什么用？（解决了传统 CUDA 的三个痛点）

1. **突破固定粒度**：以前只有两个极端——要么全 Block 一起等（`__syncthreads()`），要么 32 线程的 Warp 一起等（`__syncwarp()`）。现在想按 4 人、8 人、16 人分组同步都行。
2. **实现官方“全局屏障”**：还记得前面第 4 节截图里说的“GPU 传统上没有全局屏障”吗？Cooperative Groups 直接补上了这块拼图，支持跨所有 Block 的 `grid.sync()`。
3. **代码更安全、更易复用**：以前调用一个 `__device__` 函数，你根本不知道里面藏没藏同步操作，一不小心放进 `if` 分支就死锁。现在必须把“线程组”当作参数传进去，从接口上就强制规定了哪些线程必须一起参与。

---

### 二、逐段拆解你贴的代码

#### 1. 7.2 常用线程组：怎么“拉群”
这段代码展示了三种最常用的拉群方式：
* `cg::this_thread_block()`：把当前整个 Block 拉成一个群，`block.sync()` 就完全等价于传统的 `__syncthreads()`。
* `cg::tiled_partition<16>(block)`：把当前 Block 均匀切成若干个 16 人的固定小群（Tile）。调用 `tile16.sync()` 时，只同步这 16 个人，完全不管隔壁小组在干嘛。
* `cg::coalesced_threads()`：只把当前**活跃**的线程临时拉群。比如代码进了某个 `if` 分支，原本 32 个线程只有 10 个满足条件，这个函数就把这 10 个活着的线程凑成一个临时群，避免等待那些没进分支的线程导致卡死。

#### 2. 7.3 协作组归约：对比 6.1 看爽点在哪里
这段代码做的事和前面 6.1 的 Warp 归约一模一样，只是换成了 Cooperative Groups 的写法：
* **写法更干净**：6.1 里要手写 `for (int offset = 16; ...)` 和难懂的掩码 `__shfl_down_sync(0xFFFFFFFF, val, offset)`；这里直接用 `warp.size() / 2` 和 `warp.shfl_down(val, offset)`，不用自己操心掩码。
* **通用性极强**：如果以后需求变了，你想改成每 16 个线程做一次归约，只需把 `<32>` 改成 `<16>`，归约函数内部的逻辑一行都不用动。
* **换皮属性**：`block.group_index().x`、`block.group_dim().x`、`block.thread_rank()` 其实就是以前 `blockIdx.x`、`blockDim.x`、`threadIdx.x` 的面向对象写法。

#### 3. 7.4 Grid 级同步：全 GPU 集合点名
这是 Cooperative Groups 最重磅的功能。代码分两阶段：
1. **第一阶段**：全 GPU 所有线程各自把 `data[gid]` 乘 2。
2. **`grid.sync()`**：全 GPU 的所有 Block 停下来互相等待，确保第一阶段彻底算完、结果全局可见。
3. **第二阶段**：安全地去读隔壁位置（可能属于另一个 Block 算出来）的数据。

---

### 三、为什么 7.4 特别警告“可能死锁”？

这是理解 Grid 级同步最关键的一个底层常识：

* **普通启动方式是“分批上场”**：假设你的 GPU 一次最多只能同时装下 100 个 Block，而你启动了 1000 个 Block。平时 GPU 会先跑 100 个，等它们彻底结束腾出位置，再换下一批 100 个上场。
* **加上 `grid.sync()` 后就会卡死**：如果前 100 个 Block 跑到 `grid.sync()` 停下来，死等后面 900 个 Block 过来集合；但后面 900 个 Block 因为 GPU 没空位根本上不了场——两边互相干等，直接**死锁**。

所以用 `grid.sync()` 必须满足两个硬条件：
1. 启动时必须换用专门的 `cudaLaunchCooperativeKernel`（不能用普通的 `<<<grid, block>>>`），它会在启动前检查硬件能不能一次性装下所有 Block，装不下直接报错，防止跑起来死锁。
2. **Grid 大小有上限**：总 Block 数绝对不能超过 GPU 能同时驻留的最大数量。因此如果数据量超大，通常要配合“网格跨步循环（Grid-Stride Loop）”，让有限的常驻 Block 自己循环处理完所有数据。

### 可以直接拿到一维编号

| **写法**              | **含义**                     | **一维情况下等价于**                               |
| --------------------- | ---------------------------- | -------------------------------------------------- |
| `tile.thread_rank()`  | 线程在当前 Tile 内的编号     | `threadIdx.x % tile_size`（32 线程时就是 lane ID） |
| `block.thread_rank()` | 线程在当前 Block 内的编号    | `threadIdx.x`                                      |
| `grid.thread_rank()`  | 线程在整个 Grid 里的全局编号 | `blockIdx.x * blockDim.x + threadIdx.x`            |

# 性能分析

## 带宽

* **有效带宽（Effective Bandwidth）**
  * 笔记里写“处理”，换成**“读写（或传输）”**会更准确——“处理”容易和计算吞吐量（FLOPS）混淆，带宽衡量的始终是数据搬运的速度。
  * **为什么叫“有效”**：它只计算你的算法**真正需要**从显存读入和写出的数据量，不包含因为访存不合并（uncoalesced）等原因被硬件浪费掉的额外传输。
  * **我要知道，读了多少数据，写了多少。**
  * 常用计算公式：
    $$\text{有效带宽} = \frac{\text{读取字节数} (B_r) + \text{写入字节数} (B_w)}{\text{Kernel 执行时间} (t)}$$
  
* **理论峰值带宽（Theoretical Peak Bandwidth）**
  * 你的理解非常到位，就是 GPU 显存硬件规格决定的**最高传输上限**（由显存位宽、显存频率等决定）。
  * 实际跑程序时几乎不可能达到 100%（一般优化得很好的访存密集型 Kernel 能跑到 80%~90% 就很优秀了）。

在性能分析时，通常就是把这两个数相除（$\frac{\text{有效带宽}}{\text{理论峰值带宽}}$），算出**带宽利用率**，从而判断你的 Kernel 在访存上还有多少优化空间。可以传输这么多数据。

## Nsight Compute

```bash
ncu \
    --kernel-name regex:block_reduce_kernel \
    --launch-skip 5 \
    --launch-count 1 \
    ./reduce
```

### bandwith 与 DRAM throughput 的区别

| **指标名称**                             | **单位** | **统计视角**                            | **核心公式**                                                 |
| ---------------------------------------- | -------- | --------------------------------------- | ------------------------------------------------------------ |
| **Effective Bandwidth** （有效带宽）     | `GB/s`   | **算法逻辑视角** （只算真正有用的数据） | `算法必须读写的字节数 ÷ 耗时`                                |
| **DRAM Throughput** （NCU 里的显存吞吐） | `%`      | **硬件物理视角** （总线实际跑过的全算） | `(显存总线实际流量 ÷ 耗时) ÷ 理论峰值`                       |
| **带宽利用率** （Bandwidth Utilization） | `%`      | **统称** （分物理和有效两种）           | • 物理利用率 = **DRAM Throughput** • 有效利用率 = `有效带宽 ÷ 理论峰值` |

#### 为什么要区分“物理”和“有效”？用运快递就能懂

假设你有一条公路，每天最多能跑 **100 吨** 货车（理论峰值带宽）。

- **情况一：完美装车（就像你刚才的归约代码）** 货车里装的全是实打实的货物，没有一点浪费。公路上跑了 60 吨货车，你实际收到 60 吨真货。此时 **`有效带宽 ÷ 峰值` ≈ `DRAM Throughput`**（都是 60%）。
- **情况二：DRAM Throughput 很高（80%），但 Effective Bandwidth 很低（15%）** 这说明货车里 **塞满了没用的泡沫**，公路堵得水泄不通，但你真正收到的货很少。 在 CUDA 里，这几乎一定是非合并访存（Uncoalesced Access）导致的：GPU 每次从显存搬数据有最小粒度（通常是 32 字节），如果你的线程跳着读数组，硬件被迫把一整块 32 字节全搬过来，结果你只用了其中 4 字节，剩下 28 字节全扔了。硬件总线累得半死（`DRAM Throughput` 极高），但算出来的有效带宽惨不忍睹。**GPU 每次从显存搬 32 bytes，有效地却只有 4 bytes；这样看上去 DRAM Throughput 很高，但是很多无用功。**
- **情况三：Effective Bandwidth 极高（甚至超过显存峰值），但 DRAM Throughput 很低（15%）** 这是**天大的好事**，说明你的数据在 **L1 / L2 缓存里被反复复用了**。 比如算法逻辑上要把同一块数据读 10 遍，结果第 1 遍从大仓库（DRAM）搬来后，后面 9 遍全直接在门卫室（L2 缓存）拿了。大仓库根本没怎么出货（`DRAM Throughput` 很低），但你的业务处理速度飞快（`Effective Bandwidth` 极高）。

### warp state/stall reason

```text
就是我的 SM 调度 warp，执行一条指令后，warp 进入等待。

NCU 可以统计 warp 等待地原因；这就是 warp stall reasons。
```

| Stall 类型       | 可以先怎么理解                                      |
| ---------------- | --------------------------------------------------- |
| Long Scoreboard  | 等待较长延迟的内存数据依赖                          |
| Short Scoreboard | 等待较短延迟的数据依赖，例如部分 Shared Memory 操作 |
| Barrier          | 等待线程同步                                        |
| Wait             | 等待固定延迟指令的依赖                              |
| Not Selected     | Warp 已经就绪，但 Scheduler 选择了其他 Warp         |

# memory bound 的经典：reduce

## V0

```cpp
// V0: 朴素的树形规约（步长从小到大）
__global__ void reduce_v0(float* input, float* output, int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // 将全局内存数据加载到共享内存
    smem[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();

    // 树形规约：步长从 1 开始逐步翻倍
    for (int step = 1; step < blockDim.x; step *= 2) {
        if (tid % (2 * step) == 0) {
            smem[tid] += smem[tid + step];
        }
        __syncthreads();
    }

    // 每个 Block 的结果写回全局内存
    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

```

![image-20261126235028599](cuda%20note.assets/image-20261126235028599.png)

```text
第一轮的时候，看成每两个一组。

第二轮，每 4 个一组。

注意，一组的和记在这一轮的左端点，相同编号的 thread id 上。

这样，其实我们每一轮利用到的 thread id 不连续，就会导致一个 warp 出现分化，有的工作有的不工作。

RTX4060 LAPTOP
Average time: 9.3235 ms
Effective bandwidth: 57.81 GB/s
Peak bandwidth: 256.03 GB/s
Bandwidth utilization: 22.58%
Result: 134217728
Expected: 134217728
Verification: PASSED
```

## V1

```cpp

```

![image-20261126235345844](cuda%20note.assets/image-20261126235345844.png)

```text
我们把，这一组的值，存到组编号对应的 thread 上。

比如说，第二轮，0，1，2，3 三组。
第 i 组让 thread i 去做。

这样，我们每次活跃的 thread 其实都是一段前缀，保证了 thread 编号的连续，自然降低了 warp divergence

那么，我们问题是让第 i 组的和存到 smem 的哪里？

1. 第 i 组存到 smem[i]
	那么，会有 smem[i]=smem[i*2]+smem[i*2+1]
	并且要求 RHS 都是旧值，所以需要先拍一个 snapshot 再进行赋值
2. 第 i 组存到第 i 组的左端点 smem[i*blocksize]
	那么我们直接合并就好 smem[i*blocksize]+=smem[i*blocksize+blocksize/2]
	
RTX4060 LAPTOP
Average time: 4.6823 ms
Effective bandwidth: 115.11 GB/s
Peak bandwidth: 256.03 GB/s
Bandwidth utilization: 44.96%
Result: 134217728
Expected: 134217728
Verification: PASSED
```

### V1 的一个性能卡点

```cpp
if(tid*block_size<blockDim.x)
不要写除法！
```

### code

```cpp
__global__ void block_reduce_kernel_v1_temp(float* input,float* output,int n) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    smem[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();
    for(int block_size=2;block_size<=blockDim.x;block_size<<=1) {
        int temp;
        if(tid*block_size<blockDim.x) {
            temp=smem[tid*2]+smem[tid*2+1];
        }
        __syncthreads();
        if(tid*block_size<blockDim.x) {
            smem[tid]=temp;
        }
        __syncthreads();
    }
    if(tid==0) {
        output[blockIdx.x]=smem[0];
    }
}

__global__ void block_reduce_kernel_hw_v1_left_end_point(float* input,float* output,int n) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    smem[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();
    for(int block_size=2;block_size<=blockDim.x;block_size<<=1) {
        if(tid*block_size<blockDim.x) {
            smem[tid*block_size]+=smem[tid*block_size+(block_size>>1)];
        }
        __syncthreads();
    }
    if(tid==0) {
        output[blockIdx.x]=smem[0];
    }
}
```

## V2 优化 shared memory 的 bank conflict

考虑对一个 block，我们一开始要求
$$
\sum_{i\in[0,step)} smem[i],step=blockDim.x
$$
如果，我们想让 step/2，需要干什么呢？

我们只要让 `smem[i]+=smem[i+step/2]`

这样我们比如初始 `step=256`，现在我们只要求 `[0,128)` 的 `smem[i]` 的和了。

同理下去，设一个 `step`，表示我们现在只要求得 `[0,step)` 的和。终点是 `step=1`。

```text
避免 bank conflict？
我们考虑一个 warp 访问的 smem
lane0: i,i+step
lane1: i+1,i+1+step

也就是 lane 连续，i 连续，那你的 bank 在 mod 32 意义下也是连续，不会有同值的情况，所以不会冲突。

RTX4060 LAPTOP
Average time: 4.8474 ms
Effective bandwidth: 111.19 GB/s
Peak bandwidth: 256.03 GB/s
Bandwidth utilization: 43.43%
Result: 134217728
Expected: 134217728
Verification: PASSED
```

```cpp
__global__ void block_reduce_kernel_v2_step(float* input,float* output,int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    smem[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();
    for(int step=blockDim.x/2;step>=1;step>>=1) {
        if(tid<step) {
            smem[tid]+=smem[tid+step];
        }
        __syncthreads();
    }
    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}
```

## V3 让一个 thread 搬两个元素

```text
考虑一个 block，实际搬运 blockDim.x*2 个元素。

那么一个是 gid=blockIdx.x*blockDim.x*2+threadIdx.x
一个是 gid+blockDim.x

我现在实际搬运的元素，是我的块大小的两倍。

也就是，我的 block 数量只取
ceil(n,blockDim.x*2)。

比如 n=256，那么我只需要 1 个 block，128 个 thread
每个 thread i，负责搬运 i,i+128 这两个数据。

RTX4060 LAPTOP
Average time: 3.3637 ms
Effective bandwidth: 159.92 GB/s
Peak bandwidth: 256.03 GB/s
Bandwidth utilization: 62.46%
Result: 134217728
Expected: 134217728
Verification: PASSED
```

```cpp
__global__ void block_reduce_kernel_v3_one_thread_carry_two_elem(float* input,float* output,int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x*2 + threadIdx.x;

    if(gid<n) smem[tid]=input[gid];
    if(gid+blockDim.x<n) smem[tid]+=input[gid+blockDim.x];
    __syncthreads();
    for(int step=blockDim.x/2;step>=1;step>>=1) {
        if(tid<step) {
            smem[tid]+=smem[tid+step];
        }
        __syncthreads();
    }
    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

```



## V4 如果我现在需要的前缀和，已经在一个 warp 里，我直接 warp reduce

### V4 思想

```text
后续 step<=32 的时候，我只需要求得 smem[0,step) 的和，然后 thread[0,step) 都是在同一个 warp

所以我当 step=32 的时候，直接 warp_reduce
```



### warp reduce

```text
其实思想，跟 step 一样。
维护一个 offset，表示我现在只需要求得 lane[0,offset) 这些的值。
那么怎么从 offset=32 -> 16?
其实就是让 lane[0] 对应的 val +=lane[16]
lane[1]+=lane[17]
这样 lane[i]+=lane[i+16]。
我们用到 __shfl_down_sync，效果类似先拍一个 snapshot，带同步语义。
做完后只需要对 lane[0,16) 求和。

终点:offset=1

RTX4060 LAPTOP
Average time: 2.9966 ms
Effective bandwidth: 179.51 GB/s
Peak bandwidth: 256.03 GB/s
Bandwidth utilization: 70.11%
Result: 134217728
Expected: 134217728
Verification: PASSED
```

```cpp
__device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(
            0xFFFFFFFF, val, offset
        );
    }

    return val;
}
__global__ void block_reduce_kernel_v4_warp_reduce(float* input,float* output,int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x*2 + threadIdx.x;

    if(gid<n) smem[tid]=input[gid];
    if(gid+blockDim.x<n) smem[tid]+=input[gid+blockDim.x];
    __syncthreads();
    for(int step=blockDim.x/2;step>=32;step>>=1) {
        if(tid<step) {
            smem[tid]+=smem[tid+step];
        }
        __syncthreads();
    }
    // 现在只需要处理 [0,32) 的 smem 和
    // 我让 tid[0,32) 去处理
    if(tid<32) {
        smem[tid]=warp_reduce_sum(smem[tid]);
    }
    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}
```

## 我们不能认为一个 warp 的 thread 永远同步！

其中：

```cpp
volatile float* smem
```

主要用于限制编译器对这些内存访问进行某些优化，例如将读取长期保留在 Register 中。

但是：

> volatile 并不等于同步，也不提供线程间的 Barrier。

Volta 及之后的 GPU 引入了 Independent Thread Scheduling。

因此，不能把 Warp 内线程永远严格同步作为正确性的保证。

## V5 循环展开

```cpp
for(int step=blockDim.x/2;step>=32;step>>=1) {
        if(tid<step) {
            smem[tid]+=smem[tid+step];
        }
        __syncthreads();
    }
```

### 利用模板、static_assert, if constexpr

```cpp
static_assert(
        BLOCK_SIZE == 64 ||
        BLOCK_SIZE == 128 ||
        BLOCK_SIZE == 256 ||
        BLOCK_SIZE == 512 ||
        BLOCK_SIZE == 1024
    );
```



对，`static_assert`**&#x20;是编译期断言，而不是运行时断言。**

比如：

```cpp
reduce_v5<256><<<grid, 256>>>(input, output, N);
```

编译通过。

但如果写：

```cpp
reduce_v5<100><<<grid, 100>>>(input, output, N);
```

**编译时就会报错**，根本不会生成对应的可执行代码。

区别：

|       | `static_assert` | `assert`  |
| ----- | --------------- | --------- |
| 检查时机  | 编译期             | 运行期       |
| 条件    | 必须是编译期常量表达式     | 可以是运行时表达式 |
| 失败结果  | 编译失败            | 程序运行时触发断言 |
| 运行时开销 | 无               | 可能有       |

这里的 `BLOCK_SIZE` 是模板参数，编译期就已经确定了，所以可以使用 `static_assert`。

同理，下面的 `if constexpr` 也是**编译期进行条件判断**，不满足条件的分支会被直接丢弃，不需要 GPU 在运行时再判断。

### template 的模板实参必须满足编译期常量的要求

```cpp
int block_size;
reduce<block_size><<<>>>
你这样就会失败，因为不能传个变量进去。
    
所以我们需要 constexpr，让 block_size 是个编译期常量。
```

### 为啥子？

```text
因为，在 complie 阶段，complier 会根据需要，去实例化 reduce<block_size>，但是如果你是个不确定的值，那就没办法实例化成功。

如果是个常量。
那么就会看到 reduce<BLOCKSIZE> template definition
然后将比如 256 代入
然后生成这个具体版本的 code
然后运行的时候调用这个版本
```

### V5 code

```cpp
template<int BLOCKSIZE>
__global__ void block_reduce_kernel_v4_loop_unrolling(float* input,float* output,int n) {
    static_assert(BLOCKSIZE==512||BLOCKSIZE==1024||BLOCKSIZE==256||BLOCKSIZE==128);
    extern __shared__ float smem[BLOCKSIZE];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x*2 + threadIdx.x;

    smem[tid]=gid<n?input[gid]:0.0f;
    if(gid+blockDim.x<n) smem[tid]+=input[gid+blockDim.x];
    __syncthreads();
    if constexpr(BLOCKSIZE>=2*512) {
        if(tid<512) smem[tid]+=smem[tid+512];
    }
    __syncthreads();
    if constexpr(BLOCKSIZE>=2*256) {
        if(tid<256) smem[tid]+=smem[tid+256];
    }
    __syncthreads();
    if constexpr(BLOCKSIZE>=2*128) {
        if(tid<128) smem[tid]+=smem[tid+128];
    }
    __syncthreads();
    if constexpr(BLOCKSIZE>=2*64) {
        if(tid<64) smem[tid]+=smem[tid+64];
    }
    __syncthreads();
    if constexpr(BLOCKSIZE>=2*32) {
        if(tid<32) smem[tid]+=smem[tid+32];
    }
    __syncthreads();
    // 现在只需要处理 [0,32) 的 smem 和
    // 我让 tid[0,32) 去处理
    if(tid<32) {
        smem[tid]=warp_reduce_sum(smem[tid]);
    }
    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}
```

```text
RTX4060 LAPTOP
Average time: 2.6690 ms
Effective bandwidth: 201.54 GB/s
Peak bandwidth: 256.03 GB/s
Bandwidth utilization: 78.72%
Result: 134217728
Expected: 134217728
Verification: PASSED
```

## V6 用两层 warp reduce

```text
比如一个 block 有 256 个 thread，我们需要对这 256 个 thread 求和。

那么 256/32=8 个 warp。
我们先让 8 个 warp 内部自己 reduce，得到 8 个 val 存在 smem。
接下来对这 8 个 warp 再次进行一个 reduce 即可。

需要注意，warp_reduce 针对的是 32 个 thread，所以没 thread 的地方赋值 0。

RTX4060 LAPTOP
Average time: 2.7971 ms
Effective bandwidth: 192.32 GB/s
Peak bandwidth: 256.03 GB/s
Bandwidth utilization: 75.11%
Result: 134217728
Expected: 134217728
Verification: PASSED
```

```cpp
template<int BLOCKSIZE>
__global__ void block_reduce_kernel_v6_warp_reduce(float* input,float* output,int n) {
    __shared__ float warp_sum[32];
    int tid = threadIdx.x;
    int gid = blockIdx.x * BLOCKSIZE*2 + threadIdx.x;
    float val=0.0f;
    val+=gid<n?input[gid]:0.0f;
    if(gid+BLOCKSIZE<n) val+=input[gid+BLOCKSIZE];
    int lane=tid%32,warp_id=tid/32;
    val=warp_reduce_sum(val);
    if(lane==0) {
        warp_sum[warp_id]=val;
    }
    __syncthreads();
    // 让所有的 warp_sum 都完成写入
    // 然后我对 warp_sum 再进行一次规约
    // 现在，我 warp_reduce 工作的 thread 都是第 0 个 warp 的！
    // 且满足 tid<总 warp 数量
    if(tid<32) {
        val=tid*32<BLOCKSIZE?warp_sum[tid]:0.0f;
        val=warp_reduce_sum(val);
        if(tid==0) output[blockIdx.x]=val;
    }
}
```

## V7 增加 Grid Stride Loop,向量化加载 float4

### Grid Stride Loop

```text
就是比如我们总 Thread 数 T=8

那么 Thread0:
input[0],input[0+8],input[0+8*2]

也就是 Thread i 负责 input[x],x mod T=i；注意 i 是 thread 在所有 thread 中的编号。

那么这样能够减少我们的 block，去处理大量数据。

那我只要规定好 blockDim,gridDim 了之后，一定可以用 for 去拿到所有的 input。

甚至我不需要管 T 与 N 的大小关系，大不了后面的 thread val=0
```

### float4

```text
比如原先 N 个元素
那么我现在看成 N4=N/4 个元素，只不过每个元素是 float4 类型而已。

注意，比如 N=19，那么 N4=4。
但是还有 16，17，18 这三个元素在尾巴。
tail_start=N4*4
if(tail_start+gid<N) 那么还要加上尾巴
```

### code

```cpp
template<int BLOCKSIZE>
__global__ void block_reduce_kernel_v7(float* input,float* output,int n) {
    __shared__ float warp_sum[32];
    int tid = threadIdx.x;
    int gid = blockIdx.x * BLOCKSIZE + threadIdx.x;
    int stride=gridDim.x*BLOCKSIZE;
    // grid stride loop 拿到每个 thread 对应管辖的值
    float val=0.0f;
    const float4* input_4=reinterpret_cast<float4*>(input);
    int n4=n/4;
    float s0=0.0f,s1=0.0f,s2=0.0f,s3=0.0f;
    for(int i=gid;i<n4;i+=stride) {
        float4 data=input_4[i];
        s0+=data.x;
        s1+=data.y;
        s2+=data.z;
        s3+=data.w;
    }
    int tail_start=n4*4;
    if(gid+tail_start<n) val+=input[gid+tail_start];
    val+=s0+s1+s2+s3;
    int lane=tid%32,warp_id=tid/32;
    val=warp_reduce_sum(val);
    if(lane==0) {
        warp_sum[warp_id]=val;
    }
    __syncthreads();
    // 让所有的 warp_sum 都完成写入
    // 然后我对 warp_sum 再进行一次规约
    // 现在，我 warp_reduce 工作的 thread 都是第 0 个 warp 的！
    // 且满足 tid<总 warp 数量
    if(tid<32) {
        val=tid*32<BLOCKSIZE?warp_sum[tid]:0.0f;
        val=warp_reduce_sum(val);
        if(tid==0) output[blockIdx.x]=val;
    }
}
```

```cpp
int device_id;

    cudaGetDevice(&device_id);

    int num_sms;

    cudaDeviceGetAttribute(
        &num_sms,
        cudaDevAttrMultiProcessorCount,
        device_id
    );
    constexpr int block_size = 256;
    int grid_size = num_sms*6;
```

```cpp
RTX4060 LAPTOP
Average time: 2.6135 ms
Effective bandwidth: 205.43 GB/s
Peak bandwidth: 256.03 GB/s
Bandwidth utilization: 80.23%
Result: 134217728
Expected: 134217728
Verification: PASSED
```

# GEMM

## 性能指标: FP32 utilization

![image-20261128232742326](cuda%20note.assets/image-20261128232742326.png)

## 变量不一定默认 0

对，但是**是否默认初始化为 0，和它是不是 Global Memory 没有直接关系**。

在 CUDA 中：

| 变量类型                         | 是否默认初始化为 0 |
| ---------------------------- | ---------- |
| `float val;`                 | 否          |
| `float accum[8][8];`         | 否          |
| `__shared__ float smem[32];` | 否          |
| `cudaMalloc()` 分配的内存         | 否          |

所以你如果要做累加：

```
float accum[8][8] = {0};
```

这样就可以把整个二维数组初始化为 0，然后安全地执行：

```
accum[i][j] += val;
```

否则，你就是在一个未初始化的值上进行累加，结果是不可靠的。

**养成一个习惯：如果一个变量第一次使用就是&#x20;**`+=`**，一定要检查它是否已经初始化。**

## 加载数据

![img](cuda%20note.assets/920667478e2e62039eb264dc836eee6d.jpeg)

![img](cuda%20note.assets/22c81a8d551ccb9cb33a1eed853f55b0.jpeg)

## block tiling V1

```cpp
#define BM 128
#define BN 128
#define BK 8
#define BLOCK_SIZE 256
__global__ void gemm_v2(const float* A,const float* B,float* C,int M,int N,int K) {
    __shared__ float A_tile[BM][BK],B_tile[BK][BN];
    int tid=threadIdx.x;
    int row_offset=BM*blockIdx.y;
    int col_offset=BN*blockIdx.x;
    for(int k_offset=0;k_offset<K;k_offset+=BK) {
        // 取 A tile
        
        int row=tid/8,col=tid%8;
        for(int i=0;i<128;i+=32) {
            // tid 负责取回 A_tile[row+i][col]
            // 然后这个是相对顺序，需要加上对应的 offset
            A_tile[row+i][col]=((row+i+row_offset)<M&&col+k_offset<K)?A[(row+i+row_offset)*K+col+k_offset]:0.0f;
        }
        row=tid/32; col=tid%32;
        for(int i=0;i<128;i+=32) {
            // tid 负责取回 B_tile[row][col+i]
            // 也是需要加上对应 offset
            B_tile[row][col+i]=((row+k_offset)<K&&col+i+col_offset<N)?B[(row+k_offset)*N+col+i+col_offset]:0.0f;
        }
        __syncthreads();
        // 等待这个 block 的所有 thread 都加载完
        row=tid/16; col=tid%16;
        // printf("tid: %d, row: %d, col: %d\n",tid,row,col);
        for(int c_row_offset=0;c_row_offset<128;c_row_offset+=16) {
            for(int c_col_offset=0;c_col_offset<128;c_col_offset+=16) {
                // 实际上算的是 C[c_row_offset+row][c_col_offset+col]
                int real_row=c_row_offset+row+row_offset,real_col=c_col_offset+col+col_offset;
                if(real_row<M&&real_col<N) {
                    // 记得清空
                    if(k_offset==0) C[real_row*N+real_col]=0.0f;
                    float val=0.0f;
                    for(int k=0;k<BK;k++) {
                        val+=A_tile[c_row_offset+row][k]*B_tile[k][c_col_offset+col];
                    }
                    C[real_row*N+real_col]+=val;
                }
            }
        }
        __syncthreads();
    }
}
```

```text
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
M = 2048, N = 2048, K = 2048
SM count: 24
GPU clock: 1890.00 MHz
Average time: 20.2903 ms
Performance: 0.8467 TFLOPS
Peak FP32: 11.6122 TFLOPS
FP32 utilization: 7.29%
Max checked error: 0.00002027
Verification mode: SAMPLED
Verification: PASSED

但是，我们会写入 K/BK 次 C 的 global memory；这是低效的。
但是我们一个 thread 负责 8*8 个 C，所以我们可以开 register 存中间结果。
等到最后写入一次。
```

## block tiling V2，优化写入 C

```cpp
#define BM 128
#define BN 128
#define BK 8
#define BLOCK_SIZE 256
__global__ void gemm_v2(const float* A,const float* B,float* C,int M,int N,int K) {
    __shared__ float A_tile[BM][BK],B_tile[BK][BN];
    int tid=threadIdx.x;
    int row_offset=BM*blockIdx.y;
    int col_offset=BN*blockIdx.x;
    float C_result[8][8]={0};
    int row,col;
    for(int k_offset=0;k_offset<K;k_offset+=BK) {
        // 取 A tile
        
        row=tid/8,col=tid%8;
        #pragma unroll
        for(int i=0;i<128;i+=32) {
            // tid 负责取回 A_tile[row+i][col]
            // 然后这个是相对顺序，需要加上对应的 offset
            A_tile[row+i][col]=((row+i+row_offset)<M&&col+k_offset<K)?A[(row+i+row_offset)*K+col+k_offset]:0.0f;
        }
        row=tid/32; col=tid%32;
        #pragma unroll
        for(int i=0;i<128;i+=32) {
            // tid 负责取回 B_tile[row][col+i]
            // 也是需要加上对应 offset
            B_tile[row][col+i]=((row+k_offset)<K&&col+i+col_offset<N)?B[(row+k_offset)*N+col+i+col_offset]:0.0f;
        }
        __syncthreads();
        // 等待这个 block 的所有 thread 都加载完
        row=tid/16; col=tid%16;
        // printf("tid: %d, row: %d, col: %d\n",tid,row,col);
        #pragma unroll
        for(int c_row_offset=0;c_row_offset<128;c_row_offset+=16) {
            #pragma unroll
            for(int c_col_offset=0;c_col_offset<128;c_col_offset+=16) {
                // 实际上算的是 C[c_row_offset+row][c_col_offset+col]
                int real_row=c_row_offset+row+row_offset,real_col=c_col_offset+col+col_offset;
                if(real_row<M&&real_col<N) {
                    #pragma unroll
                    for(int k=0;k<BK;k++) {
                        C_result[c_row_offset/16][c_col_offset/16]+=A_tile[c_row_offset+row][k]*B_tile[k][c_col_offset+col];
                    }
                }
            }
        }
        __syncthreads();
    }
    row=tid/16; col=tid%16;
    for(int c_row_offset=0;c_row_offset<128;c_row_offset+=16) {
        #pragma unroll
        for(int c_col_offset=0;c_col_offset<128;c_col_offset+=16) {
            // 实际上算的是 C[c_row_offset+row][c_col_offset+col]
            int real_row=c_row_offset+row+row_offset,real_col=c_col_offset+col+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[c_row_offset/16][c_col_offset/16];
            }
        }
    }
}
```

```text
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
M = 2048, N = 2048, K = 2048
SM count: 24
GPU clock: 1890.00 MHz
Average time: 16.4202 ms
Performance: 1.0463 TFLOPS
Peak FP32: 11.6122 TFLOPS
FP32 utilization: 9.01%
Max checked error: 0.00008484
Verification mode: SAMPLED
Verification: PASSED
```

## thread tiling register

### 优化思路

```cpp
for(int c_row_offset=0;c_row_offset<128;c_row_offset+=16) {
            #pragma unroll
            for(int c_col_offset=0;c_col_offset<128;c_col_offset+=16) {
                // 实际上算的是 C[c_row_offset+row][c_col_offset+col]
                int real_row=c_row_offset+row+row_offset,real_col=c_col_offset+col+col_offset;
                if(real_row<M&&real_col<N) {
                    #pragma unroll
                    for(int k=0;k<BK;k++) {
                        C_result[c_row_offset/16][c_col_offset/16]+=A_tile[c_row_offset+row][k]*B_tile[k][c_col_offset+col];
                    }
                }
            }
        }
```

```text
观察这个代码，我们每次在最内层，我们都要访问一次共享内存里面的 A tile跟 B tile。
但是你发现在 k固定的情况下，就是如果说我们把这个 k的这个循环挪到最外层，那么它里面需要用到的 A tile其实是只会有八个，需要会用到的 B tile也是只会有八个。
因为一个 thread负责八个行，八个列。那么也就是说你可以先把要用到的 A tile跟 B tile存到 register里面，再进行运算。
```

### code

```cpp
__global__ void gemm_v3(const float* A,const float* B,float* C,int M,int N,int K) {
    __shared__ float A_tile[BM][BK],B_tile[BK][BN];
    int tid=threadIdx.x;
    int row_offset=BM*blockIdx.y;
    int col_offset=BN*blockIdx.x;
    float C_result[8][8]={0};
    int row,col;
    float A_frag[8],B_frag[8];
    for(int k_offset=0;k_offset<K;k_offset+=BK) {
        // 取 A tile
        
        row=tid/8,col=tid%8;
        #pragma unroll
        for(int i=0;i<128;i+=32) {
            // tid 负责取回 A_tile[row+i][col]
            // 然后这个是相对顺序，需要加上对应的 offset
            A_tile[row+i][col]=((row+i+row_offset)<M&&col+k_offset<K)?A[(row+i+row_offset)*K+col+k_offset]:0.0f;
        }
        row=tid/32; col=tid%32;
        #pragma unroll
        for(int i=0;i<128;i+=32) {
            // tid 负责取回 B_tile[row][col+i]
            // 也是需要加上对应 offset
            B_tile[row][col+i]=((row+k_offset)<K&&col+i+col_offset<N)?B[(row+k_offset)*N+col+i+col_offset]:0.0f;
        }
        __syncthreads();
        // 等待这个 block 的所有 thread 都加载完
        row=tid/16; col=tid%16;
        // printf("tid: %d, row: %d, col: %d\n",tid,row,col);
        #pragma unroll
        for(int k=0;k<BK;k++) {
            #pragma unroll
            for(int c_row_offset=0;c_row_offset<128;c_row_offset+=16) {
                // row 0~15,c_row_offset 最大是 112
                // 所以一定<128
                A_frag[c_row_offset/16]=A_tile[c_row_offset+row][k];
            }
            #pragma unroll
            for(int c_col_offset=0;c_col_offset<128;c_col_offset+=16) {
                B_frag[c_col_offset/16]=B_tile[k][c_col_offset+col];
            }
            #pragma unroll
            for(int c_row_offset=0;c_row_offset<128;c_row_offset+=16) {
                #pragma unroll
                for(int c_col_offset=0;c_col_offset<128;c_col_offset+=16) {
                    // 实际上算的是 C[c_row_offset+row][c_col_offset+col]
                    int real_row=c_row_offset+row+row_offset,real_col=c_col_offset+col+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[c_row_offset/16][c_col_offset/16]+=A_frag[c_row_offset/16]*B_frag[c_col_offset/16];
                    }
                }
            }

        }
        __syncthreads();
    }
    row=tid/16; col=tid%16;
    for(int c_row_offset=0;c_row_offset<128;c_row_offset+=16) {
        #pragma unroll
        for(int c_col_offset=0;c_col_offset<128;c_col_offset+=16) {
            // 实际上算的是 C[c_row_offset+row][c_col_offset+col]
            int real_row=c_row_offset+row+row_offset,real_col=c_col_offset+col+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[c_row_offset/16][c_col_offset/16];
            }
        }
    }
}
```

```text
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
M = 2048, N = 2048, K = 2048
SM count: 24
GPU clock: 1890.00 MHz
Average time: 4.4495 ms
Performance: 3.8611 TFLOPS
Peak FP32: 11.6122 TFLOPS
FP32 utilization: 33.25%
Max checked error: 0.00008484
Verification mode: SAMPLED
Verification: PASSED
```

## warp tiling

### 为什么需要 warp tiling

![image-20261128232357742](cuda%20note.assets/image-20261128232357742.png)

```text
原因就是我们原先 warp 的排布是，我们原先是对于每一个 thread，我们先排列，排满16个列了之后，接着再开下一行。那你这样子的话，我们对于一个 warp 来说，它有32个 thread，它是占满了两行16个列，也就是对应这个 warp 排布里面2乘16的版本。但是它只有两行，所以你对于一个固定的 K 来说，你看同一条指令，这些 warp 它访问的 A是只有两个的，因为你对于一个固定的 K 来说，它们只有两行嘛。但是你对于它有16个 bit，就是因为它会有16列，那你这样合计就是有18个不同的行列。但是如果跟我们改成4乘8的话，就是你一个 warp，32个 thread 去负责一个4乘8，那这样子只会有12个不同的地址。
```



### 对比原先

![image-20261128224725627](cuda%20note.assets/image-20261128224725627.png)

### 现在

![image-20261128224740856](cuda%20note.assets/image-20261128224740856.png)

![image-20261128224755389](cuda%20note.assets/image-20261128224755389.png)

![image-20261128224804861](cuda%20note.assets/image-20261128224804861.png)

![image-20261128224815685](cuda%20note.assets/image-20261128224815685.png)

```text
这里我补充一下，为什么你这个一个的行 stride 是等于4，列 stride 是等于8。因为你的你先一起排开，它是负责一个4乘8的。那你的行 stride 是要让你跳出去这些负责的行。

那你这一行是覆盖的0到3，那你要跳4是对的。反正你这些它行有多少，列有多少，对应的 stride 就有多少，你这样填就好。
```

![img](cuda%20note.assets/f47ba3b0e4183fb2bdeb89f1051c0152.jpeg)

![img](cuda%20note.assets/a68e6824bfc7ce58172319d19dbc530c.jpeg)

### v4 code

```cpp
__global__ void gemm_v4(const float* A,const float* B,float* C,int M,int N,int K) {
    __shared__ float A_tile[BM][BK],B_tile[BK][BN];
    int tid=threadIdx.x;
    int row_offset=BM*blockIdx.y;
    int col_offset=BN*blockIdx.x;
    float C_result[8][8]={0};
    int row,col;
    float A_frag[8],B_frag[8];
    int lane_id=tid%32,warp_id=tid/32;
    int warp_row_offset=(int)(warp_id/2)*32,warp_col_offset=(int)(warp_id%2)*64;
    for(int k_offset=0;k_offset<K;k_offset+=BK) {
        // 取 A tile
        // 取数据是不变的
        row=tid/8,col=tid%8;
        #pragma unroll
        for(int i=0;i<128;i+=32) {
            // tid 负责取回 A_tile[row+i][col]
            // 然后这个是相对顺序，需要加上对应的 offset
            A_tile[row+i][col]=((row+i+row_offset)<M&&col+k_offset<K)?A[(row+i+row_offset)*K+col+k_offset]:0.0f;
        }
        row=tid/32; col=tid%32;
        #pragma unroll
        for(int i=0;i<128;i+=32) {
            // tid 负责取回 B_tile[row][col+i]
            // 也是需要加上对应 offset
            B_tile[row][col+i]=((row+k_offset)<K&&col+i+col_offset<N)?B[(row+k_offset)*N+col+i+col_offset]:0.0f;
        }
        __syncthreads();
        // 等待这个 block 的所有 thread 都加载完

        // printf("tid: %d, row: %d, col: %d\n",tid,row,col);
        row=lane_id/8; col=lane_id%8;
        #pragma unroll
        for(int k=0;k<BK;k++) {
            #pragma unroll
            for(int warp_row_step=0;warp_row_step<32;warp_row_step+=4) {
                // row: 0~3
                // warp_row_step 最大是 28
                // 反正不会越界就对了，因为只是对应到 tile 上
                // 存到第几个行上
                A_frag[warp_row_step/4]=A_tile[row+warp_row_step+warp_row_offset][k];
            }
            #pragma unroll
            for(int warp_col_step=0;warp_col_step<64;warp_col_step+=8) {
                B_frag[warp_col_step/8]=B_tile[k][col+warp_col_step+warp_col_offset];
            }
            #pragma unroll
            for(int warp_row_step=0;warp_row_step<32;warp_row_step+=4) {
                #pragma unroll
                for(int warp_col_step=0;warp_col_step<64;warp_col_step+=8) {
                    // 先算在块内的 C 的哪个位置
                    // 行: row+warp_row_step+warp_row_offset
                    // 列: col+warp_col_step+warp_col_offset
                    // 然后转成 real 再加 row_offset,col_offset
                    // 存到 C_result 的[这是这个 thread 的第几个行][这个 thread 的第几个列]
                    int real_row=row+warp_row_step+warp_row_offset+row_offset;
                    int real_col=col+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step/4][warp_col_step/8]+=A_frag[warp_row_step/4]*B_frag[warp_col_step/8];
                    }
                }
            }

        }
        __syncthreads();
    }
    // 把 C 的结果从 register 加载回 global memory
    row=lane_id/8; col=lane_id%8;
    #pragma unroll
    for(int warp_row_step=0;warp_row_step<32;warp_row_step+=4) {
        #pragma unroll
        for(int warp_col_step=0;warp_col_step<64;warp_col_step+=8) {
            // 先算在块内的 C 的哪个位置
            // 行: row+warp_row_step+warp_row_offset
            // 列: col+warp_col_step+warp_col_offset
            // 然后转成 real 再加 row_offset,col_offset
            int real_row=row+warp_row_step+warp_row_offset+row_offset;
            int real_col=col+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step/4][warp_col_step/8];
            }
        }
    }
}
```

```text
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
M = 2048, N = 2048, K = 2048
SM count: 24
GPU clock: 1890.00 MHz
Average time: 4.6561 ms
Performance: 3.6897 TFLOPS
Peak FP32: 11.6122 TFLOPS
FP32 utilization: 31.77%
Max checked error: 0.00008484
Verification mode: SAMPLED
Verification: PASSED
```



## float4 加载

![img](cuda%20note.assets/89a4794ca2f986fb5f5fab7d36940c52_720.jpg)

```cpp
__global__ void gemm_v5(const float* A,const float* B,float* C,int M,int N,int K) {
    __shared__ float A_tile[BM][BK],B_tile[BK][BN];
    int tid=threadIdx.x;
    int row_offset=BM*blockIdx.y;
    int col_offset=BN*blockIdx.x;
    float C_result[8][8]={0};
    int row,col,real_row,real_col;
    float A_frag[8],B_frag[8];
    int lane_id=tid%32,warp_id=tid/32;
    int warp_row_offset=(int)(warp_id/2)*32,warp_col_offset=(int)(warp_id%2)*64;
    for(int k_offset=0;k_offset<K;k_offset+=BK) {
        row=tid/2; col=(tid%2)*4;
        real_row=row+row_offset; real_col=col+k_offset;
        const float4* data=reinterpret_cast<const float4*>(A+real_row*K+real_col);
        A_tile[row][col]=data->x;
        A_tile[row][col+1]=data->y;
        A_tile[row][col+2]=data->z;
        A_tile[row][col+3]=data->w;

        row=tid/32; col=(tid%32)*4;
        real_row=row+k_offset; real_col=col+col_offset;
        data=reinterpret_cast<const float4*>(B+real_row*N+real_col);
        B_tile[row][col]=data->x;
        B_tile[row][col+1]=data->y;
        B_tile[row][col+2]=data->z;
        B_tile[row][col+3]=data->w;

        __syncthreads();
        // 等待这个 block 的所有 thread 都加载完

        // printf("tid: %d, row: %d, col: %d\n",tid,row,col);
        row=lane_id/8; col=lane_id%8;
        #pragma unroll
        for(int k=0;k<BK;k++) {
            #pragma unroll
            for(int warp_row_step=0;warp_row_step<32;warp_row_step+=4) {
                // row: 0~3
                // warp_row_step 最大是 28
                // 反正不会越界就对了，因为只是对应到 tile 上
                // 存到第几个行上
                A_frag[warp_row_step/4]=A_tile[row+warp_row_step+warp_row_offset][k];
            }
            #pragma unroll
            for(int warp_col_step=0;warp_col_step<64;warp_col_step+=8) {
                B_frag[warp_col_step/8]=B_tile[k][col+warp_col_step+warp_col_offset];
            }
            #pragma unroll
            for(int warp_row_step=0;warp_row_step<32;warp_row_step+=4) {
                #pragma unroll
                for(int warp_col_step=0;warp_col_step<64;warp_col_step+=8) {
                    // 先算在块内的 C 的哪个位置
                    // 行: row+warp_row_step+warp_row_offset
                    // 列: col+warp_col_step+warp_col_offset
                    // 然后转成 real 再加 row_offset,col_offset
                    // 存到 C_result 的[这是这个 thread 的第几个行][这个 thread 的第几个列]
                    real_row=row+warp_row_step+warp_row_offset+row_offset;
                    real_col=col+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step/4][warp_col_step/8]+=A_frag[warp_row_step/4]*B_frag[warp_col_step/8];
                    }
                }
            }

        }
        __syncthreads();
    }
    // 把 C 的结果从 register 加载回 global memory
    row=lane_id/8; col=lane_id%8;
    #pragma unroll
    for(int warp_row_step=0;warp_row_step<32;warp_row_step+=4) {
        #pragma unroll
        for(int warp_col_step=0;warp_col_step<64;warp_col_step+=8) {
            // 先算在块内的 C 的哪个位置
            // 行: row+warp_row_step+warp_row_offset
            // 列: col+warp_col_step+warp_col_offset
            // 然后转成 real 再加 row_offset,col_offset
            real_row=row+warp_row_step+warp_row_offset+row_offset;
            real_col=col+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step/4][warp_col_step/8];
            }
        }
    }
}
```

## V6 更改每个 lane 的管辖行，列范围，使得连续，便于后面向量化加载

![img](cuda%20note.assets/2bb1996b5e554e3154678e8898657601_720.jpg)

### code

```cpp
__global__ void gemm_v6(const float* A,const float* B,float* C,int M,int N,int K) {
    __shared__ float A_tile[BM][BK],B_tile[BK][BN];
    int tid=threadIdx.x;
    int row_offset=BM*blockIdx.y;
    int col_offset=BN*blockIdx.x;
    float C_result[8][8]={0};
    int row,col,real_row,real_col;
    float A_frag[8],B_frag[8];
    int lane_id=tid%32,warp_id=tid/32;
    int warp_row_offset=(int)(warp_id/2)*32,warp_col_offset=(int)(warp_id%2)*64;
    for(int k_offset=0;k_offset<K;k_offset+=BK) {
        row=tid/2; col=(tid%2)*4;
        real_row=row+row_offset; real_col=col+k_offset;
        const float4* data=reinterpret_cast<const float4*>(A+real_row*K+real_col);
        A_tile[row][col]=data->x;
        A_tile[row][col+1]=data->y;
        A_tile[row][col+2]=data->z;
        A_tile[row][col+3]=data->w;

        row=tid/32; col=(tid%32)*4;
        real_row=row+k_offset; real_col=col+col_offset;
        data=reinterpret_cast<const float4*>(B+real_row*N+real_col);
        B_tile[row][col]=data->x;
        B_tile[row][col+1]=data->y;
        B_tile[row][col+2]=data->z;
        B_tile[row][col+3]=data->w;

        __syncthreads();
        // 等待这个 block 的所有 thread 都加载完

        // printf("tid: %d, row: %d, col: %d\n",tid,row,col);
        row=(lane_id/8)*8; col=(lane_id%8)*8;
        // 这个 thread 负责 C 的 [row,row+8) [col,col+8) 
        #pragma unroll
        for(int k=0;k<BK;k++) {
            #pragma unroll
            for(int warp_row_step=0;warp_row_step<8;warp_row_step++) {
                A_frag[warp_row_step]=A_tile[row+warp_row_step+warp_row_offset][k];
            }
            #pragma unroll
            for(int warp_col_step=0;warp_col_step<8;warp_col_step++) {
                B_frag[warp_col_step]=B_tile[k][col+warp_col_step+warp_col_offset];
            }
            #pragma unroll
            for(int warp_row_step=0;warp_row_step<8;warp_row_step++) {
                #pragma unroll
                for(int warp_col_step=0;warp_col_step<8;warp_col_step++) {
                    // 先算在块内的 C 的哪个位置
                    // 行: row+warp_row_step+warp_row_offset
                    // 列: col+warp_col_step+warp_col_offset
                    // 然后转成 real 再加 row_offset,col_offset
                    // 存到 C_result 的[这是这个 thread 的第几个行][这个 thread 的第几个列]
                    real_row=row+warp_row_step+warp_row_offset+row_offset;
                    real_col=col+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step][warp_col_step]+=A_frag[warp_row_step]*B_frag[warp_col_step];
                    }
                }
            }

        }
        __syncthreads();
    }
    // 把 C 的结果从 register 加载回 global memory
    row=(lane_id/8)*8; col=(lane_id%8)*8;
    for(int warp_row_step=0;warp_row_step<8;warp_row_step++) {
        #pragma unroll
        for(int warp_col_step=0;warp_col_step<8;warp_col_step++) {
            // 先算在块内的 C 的哪个位置
            // 行: row+warp_row_step+warp_row_offset
            // 列: col+warp_col_step+warp_col_offset
            // 然后转成 real 再加 row_offset,col_offset
            // 存到 C_result 的[这是这个 thread 的第几个行][这个 thread 的第几个列]
            real_row=row+warp_row_step+warp_row_offset+row_offset;
            real_col=col+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step][warp_col_step];
            }
        }
    }
}

```

```text
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
M = 2048, N = 2048, K = 2048
SM count: 24
GPU clock: 1890.00 MHz
Average time: 5.2939 ms
Performance: 3.2452 TFLOPS
Peak FP32: 11.6122 TFLOPS
FP32 utilization: 27.95%
Max checked error: 0.00008484
Verification mode: SAMPLED
Verification: PASSED
```

## V7，向量化加载，shared_memory->register

### 目的：想要 float4 取得 A_frag,B_frag，但是 A_frag 取的 A_tile 并不连续

### 二维数组取地址别乱取！不然爆炸了！

我看了你的 `gemm_v7`，问题确实出在 `reinterpret_cast` 之前的**指针运算**上。

#### **1. 你的二维数组指针偏移错了**

你写的是：

```
data = reinterpret_cast<float4*>(
    A_tile_transposed + k * BM + row + warp_row_offset
);
```

但是你的数组定义是：

```
__shared__ float A_tile_transposed[BK][BM];
```

`A_tile_transposed` 是二维数组，退化后的指针类型是：

```
float (*)[BM]
```

而不是 `float*`。

所以：

```
A_tile_transposed + 1
```

实际上跳过的是 **BM 个 float，而不是 1 个 float**。

你又手动乘了一次 `BM`，导致地址严重越界。

#### **2. 正确写法 直接取址符**

直接使用二维索引取地址：

```cpp
float4 data4 = *reinterpret_cast<const float4*>(
    &A_tile_transposed[k][row + warp_row_offset]
);

A_frag[0] = data4.x;
A_frag[1] = data4.y;
A_frag[2] = data4.z;
A_frag[3] = data4.w;
```

这样就不会出现指针偏移单位的问题。

#### **3. 注意 float4 的内存对齐**

`float4` 要求地址满足 **16 Bytes 对齐**，所以建议显式声明：

```
__shared__ __align__(16)
float A_tile_transposed[BK][BM];
```

你的 `row + warp_row_offset` 是 8 的倍数，`BM` 又是 128，因此在数组首地址对齐的情况下，访问地址也满足对齐要求。

**总结：**`reinterpret_cast`**&#x20;本身没有写错，错的是你传给它的地址。** 类型转换之前，指针运算就已经发生了。

另外，你目前的 Global Memory `float4` 加载没有做边界判断，对于现在的 2048 矩阵没问题，但换成不规则尺寸就可能越界。

以上是静态代码检查结果，尚未实际运行验证。

### pointer 的顺时针读法

对，你理解得完全正确。你记得的那个规则叫 **Clockwise/Spiral Rule（顺时针／螺旋阅读法）**。

```
float (*p)[BM];
```

从变量名 `p` 开始读：

1. `p`：变量 p is
2. `*`：a pointer to（一个指向……的指针）
3. `[BM]`：an array of BM（长度为 BM 的数组）
4. `float`：floats（元素类型为 float）

连起来就是：

> p is a pointer to an array of BM floats.

对比下面几个类型：

| 声明               | 含义                  |
| ---------------- | ------------------- |
| `float *p`       | 指向 float 的指针        |
| `float p[BM]`    | 包含 BM 个 float 的数组   |
| `float (*p)[BM]` | 指向整个 float 数组的指针    |
| `float *p[BM]`   | 包含 BM 个 float 指针的数组 |

注意最后两个，**括号改变了结合顺序**。

回到你的 CUDA 代码：

```
float A_tile_transposed[BK][BM];
```

它退化后的指针类型就是：

```
float (*)[BM]
```

因此：

```
A_tile_transposed + 1
```

跳过的不是一个 float，而是整个长度为 BM 的数组，也就是**一整行**。

### code

```cpp
__global__ void gemm_v7(const float* A,const float* B,float* C,int M,int N,int K) {
    __shared__ __align__(16) float A_tile_transposed[BK][BM],B_tile[BK][BN];
    int tid=threadIdx.x;
    int row_offset=BM*blockIdx.y;
    int col_offset=BN*blockIdx.x;
    float C_result[8][8]={0};
    int row,col,real_row,real_col;
    float A_frag[8],B_frag[8];
    int lane_id=tid%32,warp_id=tid/32;
    int warp_row_offset=(int)(warp_id/2)*32,warp_col_offset=(int)(warp_id%2)*64;
    for(int k_offset=0;k_offset<K;k_offset+=BK) {
        row=tid/2; col=(tid%2)*4;
        real_row=row+row_offset; real_col=col+k_offset;
        const float4* data=reinterpret_cast<const float4*>(A+real_row*K+real_col);
        A_tile_transposed[col][row]=data->x;
        A_tile_transposed[col+1][row]=data->y;
        A_tile_transposed[col+2][row]=data->z;
        A_tile_transposed[col+3][row]=data->w;

        row=tid/32; col=(tid%32)*4;
        real_row=row+k_offset; real_col=col+col_offset;
        data=reinterpret_cast<const float4*>(B+real_row*N+real_col);
        B_tile[row][col]=data->x;
        B_tile[row][col+1]=data->y;
        B_tile[row][col+2]=data->z;
        B_tile[row][col+3]=data->w;

        __syncthreads();
        // 等待这个 block 的所有 thread 都加载完

        // printf("tid: %d, row: %d, col: %d\n",tid,row,col);
        row=(lane_id/8)*8; col=(lane_id%8)*8;
        // 这个 thread 负责 C 的 [row,row+8) [col,col+8) 
        #pragma unroll
        for(int k=0;k<BK;k++) {
            data=reinterpret_cast<const float4*>(&A_tile_transposed[k][row+warp_row_offset]);
            A_frag[0]=data->x;
            A_frag[1]=data->y;
            A_frag[2]=data->z;
            A_frag[3]=data->w;
            data=reinterpret_cast<const float4*>(&A_tile_transposed[k][row+warp_row_offset+4]);
            A_frag[4]=data->x;
            A_frag[5]=data->y;
            A_frag[6]=data->z;
            A_frag[7]=data->w;
            // #pragma unroll
            // for(int warp_col_step=0;warp_col_step<8;warp_col_step++) {
            //     B_frag[warp_col_step]=B_tile[k][col+warp_col_step+warp_col_offset];
            // }
            data=reinterpret_cast<const float4*>(&B_tile[k][col+warp_col_offset]);
            B_frag[0]=data->x;
            B_frag[1]=data->y;
            B_frag[2]=data->z;
            B_frag[3]=data->w;
            data=reinterpret_cast<const float4*>(&B_tile[k][col+warp_col_offset+4]);
            B_frag[4]=data->x;
            B_frag[5]=data->y;
            B_frag[6]=data->z;
            B_frag[7]=data->w;
            #pragma unroll
            for(int warp_row_step=0;warp_row_step<8;warp_row_step++) {
                #pragma unroll
                for(int warp_col_step=0;warp_col_step<8;warp_col_step++) {
                    // 先算在块内的 C 的哪个位置
                    // 行: row+warp_row_step+warp_row_offset
                    // 列: col+warp_col_step+warp_col_offset
                    // 然后转成 real 再加 row_offset,col_offset
                    // 存到 C_result 的[这是这个 thread 的第几个行][这个 thread 的第几个列]
                    real_row=row+warp_row_step+warp_row_offset+row_offset;
                    real_col=col+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step][warp_col_step]+=A_frag[warp_row_step]*B_frag[warp_col_step];
                    }
                }
            }

        }
        __syncthreads();
    }
    // 把 C 的结果从 register 加载回 global memory
    row=(lane_id/8)*8; col=(lane_id%8)*8;
    for(int warp_row_step=0;warp_row_step<8;warp_row_step++) {
        #pragma unroll
        for(int warp_col_step=0;warp_col_step<8;warp_col_step++) {
            // 先算在块内的 C 的哪个位置
            // 行: row+warp_row_step+warp_row_offset
            // 列: col+warp_col_step+warp_col_offset
            // 然后转成 real 再加 row_offset,col_offset
            // 存到 C_result 的[这是这个 thread 的第几个行][这个 thread 的第几个列]
            real_row=row+warp_row_step+warp_row_offset+row_offset;
            real_col=col+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step][warp_col_step];
            }
        }
    }
}
```

```text
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
M = 2048, N = 2048, K = 2048
SM count: 24
GPU clock: 1890.00 MHz
Average time: 3.7434 ms
Performance: 4.5894 TFLOPS
Peak FP32: 11.6122 TFLOPS
FP32 utilization: 39.52%
Max checked error: 0.00008484
Verification mode: SAMPLED
Verification: PASSED
```

## V8 解决 bank conflict

### 优化目标

```text
注意，因为我们现在读取 shared_memory 是在加载到 A_frag,B_frag 的过程。
然后我们是向量化加载，一次读 16B，所以我们分析 bank conflict 不需要对一个 warp 32 个 lane 一起分析；只要对 warp 每 8 个 lane 进行分析即可。
并且，是在固定 k 的情况下，所以我们只要考虑一个 thread 负责的 C 的行，列即可。

我们原先让一个 lane=0 负责 行:0~7，列:0~7
那么考虑 lane=4，负责行: 0~7，列32~39
那我们注意，我们要拿到这些列，需要从在 shared memory 里取回并且放到 register。
我们考虑 lane=0 在加载 B_frag 的时候，第一次 float4：会从 shared_memory 读取 0~3 列。
lane=4 第一次也是加载 32~35 列。
那么会 bank conflict。

解决方案：我们尽可能让每次 float4 加载的列，是连续的，并且排成 32 个。
因为我们 8 个 lane 一组，所以我们每个 lane 一次加载 4 列。
第一次 float4:
lane=0: 列 0~3
lane=1: 列 4~7
lane=...
lane=7: 列 28~31
我们发现，这样就铺满了 32，是没有 bank conflict
对第二次 float4
lane=0: 列 32~35
lane=1: 36~39
lane=7: 60~63
这样也一样。

而且我们一个 warp 负责 32*64，所以够了。

那么加载的行呢？利用 shared_memory 一组读取相同地址，会广播。
我们可以让 lane=0~7 负责的行是一样的。
lane=0~7 负责行: 0~3,16~19
那么是可以广播的。
```

![img](cuda%20note.assets/8e35b0d999b4657881b8dac392b2d5ef_720.jpg)

### code

```cpp
__global__ void gemm_v8(const float* A,const float* B,float* C,int M,int N,int K) {
    __shared__ __align__(16) float A_tile_transposed[BK][BM],B_tile[BK][BN];
    int tid=threadIdx.x;
    int row_offset=BM*blockIdx.y;
    int col_offset=BN*blockIdx.x;
    float C_result[8][8]={0};
    int row,col,real_row,real_col;
    float A_frag[8],B_frag[8];
    int lane_id=tid%32,warp_id=tid/32;
    int warp_row_offset=(int)(warp_id/2)*32,warp_col_offset=(int)(warp_id%2)*64;
    int lane_group_id,row_0,row_1,col_0,col_1;
    for(int k_offset=0;k_offset<K;k_offset+=BK) {
        row=tid/2; col=(tid%2)*4;
        real_row=row+row_offset; real_col=col+k_offset;
        const float4* data=reinterpret_cast<const float4*>(A+real_row*K+real_col);
        A_tile_transposed[col][row]=data->x;
        A_tile_transposed[col+1][row]=data->y;
        A_tile_transposed[col+2][row]=data->z;
        A_tile_transposed[col+3][row]=data->w;

        row=tid/32; col=(tid%32)*4;
        real_row=row+k_offset; real_col=col+col_offset;
        data=reinterpret_cast<const float4*>(B+real_row*N+real_col);
        B_tile[row][col]=data->x;
        B_tile[row][col+1]=data->y;
        B_tile[row][col+2]=data->z;
        B_tile[row][col+3]=data->w;

        __syncthreads();
        // 等待这个 block 的所有 thread 都加载完

        // printf("tid: %d, row: %d, col: %d\n",tid,row,col);
        lane_group_id=lane_id/8;
        row_0=lane_group_id*4;
        row_1=row_0+16;
        col_0=(lane_id%8)*4;
        col_1=col_0+32;
        #pragma unroll
        for(int k=0;k<BK;k++) {
            data=reinterpret_cast<const float4*>(&A_tile_transposed[k][row_0+warp_row_offset]);
            A_frag[0]=data->x;
            A_frag[1]=data->y;
            A_frag[2]=data->z;
            A_frag[3]=data->w;
            data=reinterpret_cast<const float4*>(&A_tile_transposed[k][row_1+warp_row_offset]);
            A_frag[4]=data->x;
            A_frag[5]=data->y;
            A_frag[6]=data->z;
            A_frag[7]=data->w;
            data=reinterpret_cast<const float4*>(&B_tile[k][col_0+warp_col_offset]);
            B_frag[0]=data->x;
            B_frag[1]=data->y;
            B_frag[2]=data->z;
            B_frag[3]=data->w;
            data=reinterpret_cast<const float4*>(&B_tile[k][col_1+warp_col_offset]);
            B_frag[4]=data->x;
            B_frag[5]=data->y;
            B_frag[6]=data->z;
            B_frag[7]=data->w;
            // 我们现在只能分开写 2*2=4 个循环，让 row0/1 配对 col0/1
            // row_0 col_0
            for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
                for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
                    // row_0+warp_row_step 是在 warp 内定位
                    // +warp_row_offset 是在 block 内定位
                    // +row_offset 是在全局定位
                    real_row=row_0+warp_row_step+warp_row_offset+row_offset;
                    real_col=col_0+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step][warp_col_step]+=A_frag[warp_row_step]*B_frag[warp_col_step];
                    }
                }
            }
            // row_0 col_1
            for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
                for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
                    real_row=row_0+warp_row_step+warp_row_offset+row_offset;
                    real_col=col_1+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step][warp_col_step+4]+=A_frag[warp_row_step]*B_frag[warp_col_step+4];
                    }
                }
            }
            // row_1 col_0
            for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
                for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
                    real_row=row_1+warp_row_step+warp_row_offset+row_offset;
                    real_col=col_0+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step+4][warp_col_step]+=A_frag[warp_row_step+4]*B_frag[warp_col_step];
                    }
                }
            }
            // row_1 col_1
            for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
                for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
                    real_row=row_1+warp_row_step+warp_row_offset+row_offset;
                    real_col=col_1+warp_col_step+warp_col_offset+col_offset;
                    if(real_row<M&&real_col<N) {
                        C_result[warp_row_step+4][warp_col_step+4]+=A_frag[warp_row_step+4]*B_frag[warp_col_step+4];
                    }
                }
            }
        }
        __syncthreads();
    }
    lane_group_id=lane_id/8;
    row_0=lane_group_id*4;
    row_1=row_0+16;
    col_0=(lane_id%8)*4;
    col_1=col_0+32;
    // 把 C 的结果从 register 加载回 global memory
    for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
        for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
            // row_0+warp_row_step 是在 warp 内定位
            // +warp_row_offset 是在 block 内定位
            // +row_offset 是在全局定位
            real_row=row_0+warp_row_step+warp_row_offset+row_offset;
            real_col=col_0+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step][warp_col_step];
            }
        }
    }
    // row_0 col_1
    for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
        for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
            real_row=row_0+warp_row_step+warp_row_offset+row_offset;
            real_col=col_1+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step][warp_col_step+4];
            }
        }
    }
    // row_1 col_0
    for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
        for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
            real_row=row_1+warp_row_step+warp_row_offset+row_offset;
            real_col=col_0+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step+4][warp_col_step];
            }
        }
    }
    // row_1 col_1
    for(int warp_row_step=0;warp_row_step<4;warp_row_step++) {
        for(int warp_col_step=0;warp_col_step<4;warp_col_step++) {
            real_row=row_1+warp_row_step+warp_row_offset+row_offset;
            real_col=col_1+warp_col_step+warp_col_offset+col_offset;
            if(real_row<M&&real_col<N) {
                C[real_row*N+real_col]=C_result[warp_row_step+4][warp_col_step+4];
            }
        }
    }
}
```

```text
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
M = 2048, N = 2048, K = 2048
SM count: 24
GPU clock: 1890.00 MHz
Average time: 3.2847 ms
Performance: 5.2303 TFLOPS
Peak FP32: 11.6122 TFLOPS
FP32 utilization: 45.04%
Max checked error: 0.00008484
Verification mode: SAMPLED
Verification: PASSED
```

## V8.5

### opus 5.5

先说一下我看你笔记后的判断：warp、warp scheduler、延迟隐藏、occupancy、stall reason、bank conflict、float4，这些你都学过了。上面那段话让你懵，主要是因为缺了四块拼图：

1. **一行 C++ 代码，到 GPU 上会变成几条指令？**（SASS、FFMA、IADD、ISETP 分别是什么）
2. **峰值 11.6 TFLOPS 是怎么算出来的？**（"指令发射"指什么）
3. **compute bound 是什么意思？为什么现在多几条指令就会变慢？**
4. **为什么说那个 if 根本没起到保护作用？**

一块一块讲，讲完再写 V8.5。

---

#### 补课 1：一行 C++ 并不等于一条指令

GPU 不认识 C++。nvcc 编译的过程大致是：

```text
你的 .cu 代码 → PTX（中间语言，类似"GPU 汇编草稿"）→ SASS（GPU 真正执行的机器指令）
```

**SASS 就是 GPU 实际一条一条执行的指令。** 你写的一行代码，可能对应好几条 SASS 指令。

拿你 V8 最内层的这几行举例：

```cpp
real_row = row_0 + warp_row_step + warp_row_offset + row_offset;
real_col = col_0 + warp_col_step + warp_col_offset + col_offset;
if (real_row < M && real_col < N)
    C_result[i][j] += A_frag[i] * B_frag[j];
```

编译后大致会变成这样（示意）：

```text
IADD   R10, R2, R3        ← 整数加法：算 real_row
IADD   R11, R4, R5        ← 整数加法：算 real_col
ISETP  P0, R10, M         ← 整数比较：real_row < M ? 结果存进"谓词寄存器" P0
ISETP  P0, R11, N, P0     ← 整数比较：real_col < N ? 和上一个结果取"与"
@P0 FFMA R20, R6, R7, R20 ← 只有 P0 为真才执行：R20 = R6*R7 + R20
```

几个名词对照：

| 名词         | 是什么                                                       | 对应你的代码                     |
| ------------ | ------------------------------------------------------------ | -------------------------------- |
| **FFMA**     | Float Fused Multiply-Add，一条指令完成 `c = a*b + c`（就是教程 1.3 节讲的 FMA） | `C_result += A_frag * B_frag`    |
| **IADD**     | 整数加法                                                     | 算 `real_row`、`real_col`        |
| **ISETP**    | 整数比较，把结果设到谓词寄存器                               | `real_row < M`                   |
| **谓词 @P0** | "条件执行"：条件为假时这条指令不生效，但**发射这条指令的那个周期照样被占掉了** | `if (...)`                       |
| **LDS**      | 从 shared memory 读数据                                      | 读 `A_tile_transposed`、`B_tile` |

**重点：真正在做 GEMM 有用功的只有 FFMA，其他指令都是"辅助开销"。**

---

#### 补课 2：峰值 11.6 TFLOPS 是怎么来的？

你笔记里写过：**每个 SM 有 4 个 warp scheduler，每个时钟周期从就绪的 warp 里挑一个，发射一条指令。**

再补一个硬件事实：4060 每个 SM 有 128 个 FP32 计算单元，分到 4 个 scheduler 下，**每个 scheduler 管 32 个**，正好对应一个 warp 的 32 个线程。

所以一个 scheduler 在某个周期发射一条 FFMA，就等于"32 个线程各做一次乘加 = 32 × 2 = 64 FLOP"。

把整块 GPU 加起来：

$$
24\ \text{SM} \times 4\ \text{scheduler} \times 32 \times 2\ \text{FLOP} \times 1.89\ \text{GHz} \approx 11.6\ \text{TFLOPS}
$$

---

对，1.89 GHz 就是 GPU 时钟**每秒走 18.9 亿个周期**（1 GHz = 10⁹ 周期/秒）。

整个公式拆开看：

```text
24 SM × 4 scheduler × 32 线程 × 2 FLOP   = 每个周期 6144 FLOP（整块 GPU 加起来）
                                ↓ × 每秒周期数
6144 × 1.89×10⁹ ≈ 1.16×10¹³ FLOP/s = 11.6 TFLOPS
```

也就是 **"每个周期最多能做多少 FLOP" × "每秒有多少个周期"**。

还有两点要注意：
- 1.89 GHz 是你程序读出来的 boost 频率。笔记本 GPU 一发热、受功耗墙限制就会降频，实际跑的时候可能更低。所以这个峰值是理论上限，实际能用的会小一些。
- 这也说明你 kernel 慢掉的每个周期为什么都很"贵"：每浪费一个周期，就少了 6144 FLOP。

---

这和你程序打印出来的 `Peak FP32: 11.6122 TFLOPS` 完全对得上。

**这个峰值有个隐含前提：每个 scheduler 在每个周期发射的都是 FFMA。** 如果某个周期它发射的是 IADD 或 ISETP，这个周期就没有做浮点乘加，那 64 FLOP 就丢了。（这是简化模型，但用来理解够了。）

所以有一个很直观的上限：

$$
\text{FP32 利用率上限} \approx \frac{\text{FFMA 指令数}}{\text{总指令数}}
$$

**举个例子**：在你的 kernel 里，每个线程每处理一个 `k`：

- **理想情况**：4 条 LDS.128（取 frag）+ 64 条 FFMA → FFMA 占比 64/68 ≈ **94%**
- **假设每条 FFMA 还附带 2 条辅助指令**：4 + 64 + 128 = 196 → FFMA 占比 64/196 ≈ **33%**

上面提到的"指令发射"瓶颈，说的就是这件事。

> 你的 V8 跑到了 45%，比 33% 高，说明编译器已经帮你把一部分索引计算优化掉了，但不一定全部去掉了。实际剩下多少，要看 SASS（后面教你怎么看）。

---

#### 补课 3：为什么以前多几条指令不要紧，现在就要紧了？

结合你笔记里的 **stall reason** 来理解：

**Naive / 早期版本（memory bound，访存受限）：**

```text
Warp 0: [发射 LDG] [等内存...400 cycles...（Long Scoreboard）] [算一点]
Warp 1:  [发射 LDG] [等内存.................] [算一点]
scheduler: 大部分周期都"找不到就绪的 warp"，空着
```
scheduler 本来就闲着，你多塞几条 IADD 进去，只是把空闲的周期用掉一些，**总时间几乎不变**。瓶颈在"等数据"。

**现在（tiling 之后，接近 compute bound，计算受限）：**
数据在 shared memory 和寄存器里被反复复用，warp 很少等数据了，**scheduler 几乎每个周期都有事做**。这时候每条指令都在抢同一个资源，也就是发射槽。多一条 IADD，就少一条 FFMA。

可以用收银台来类比：
- **memory bound** = 顾客很少，收银员大半时间在发呆，多扫一件赠品没什么影响。
- **compute bound** = 门口排着长队，收银员每扫一件赠品，后面的人就得多等一下。

**这就是为什么优化到这个阶段，"删掉没用的指令"开始变得很值钱。**

---

#### 补课 4：为什么那个 if 没起到保护作用？

看你加载 A 的代码：

```cpp
real_row = row + row_offset;
const float4* data = reinterpret_cast<const float4*>(A + real_row*K + real_col);  // 没有任何检查
A_tile_transposed[col][row] = data->x;
```

假设 M = 2000（不是 128 的倍数），最后一个 block 负责第 1920～2047 行，**第 2000～2047 行根本不存在**。加载阶段已经读到了数组外面的内存（读到垃圾值，或者直接崩溃）。之后在计算阶段再写 `if (real_row < M)`，已经来不及了。

正确的边界处理只需要放在两个地方：

| 位置          | 做法                                                 |
| ------------- | ---------------------------------------------------- |
| **加载时**    | 越界的位置不去读 global，直接往 shared memory 里写 0 |
| **写回 C 时** | 越界的位置不写                                       |

为什么计算阶段可以完全不检查？因为越界的数据已经被填成了 0，算出来的结果要么是加了 0，要么落在 C 中不会被写回的位置，**不会影响正确的结果**。

**V8.5 的策略更简单**：先规定 M、N 是 128 的倍数，K 是 8 的倍数，在 host 端检查一下就行（你测试用的 2048 满足这个条件）。通用尺寸的补 0 加载以后再做。

---

#### 进入 V8.5

##### 要改的 4 处

1. **最内层去掉 if 和 `real_row/real_col` 的计算**，只保留纯 FFMA。
2. **把 4 个 4×4 循环合并成 1 个 8×8 循环。** 你仔细看会发现：`A_frag[0..3]` 对应 `row_0` 那几行，`A_frag[4..7]` 对应 `row_1` 那几行，B 也一样。所以 4 个循环拼起来，就是 `C_result[i][j] += A_frag[i]*B_frag[j]`（i、j 都是 0～7）。**"行和列具体在哪"只有写回 C 的时候才需要知道。**
3. **和 `k_offset` 无关的坐标提到循环外面，只算一次**（你原来每轮都重新算 `row/col`）。
4. **B 写入 shared memory、C 写回 global 都改成 float4**（你在 reduce V7 里用过）。

##### 代码

```cpp
__global__ void gemm_v8_5(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float A_tile_transposed[BK][BM], B_tile[BK][BN];
    int tid = threadIdx.x;
    int lane_id = tid % 32, warp_id = tid / 32;
    int row_offset = BM * blockIdx.y, col_offset = BN * blockIdx.x;
    int warp_row_offset = (warp_id / 2) * 32, warp_col_offset = (warp_id % 2) * 64;

    // ===== 和 k_offset 无关的坐标：循环外只算一次 =====
    // 搬运用：每个 thread 搬 A 的一个 float4、B 的一个 float4
    int a_row = tid / 2,  a_col = (tid % 2) * 4;
    int b_row = tid / 32, b_col = (tid % 32) * 4;
    // 计算用：block 内坐标（已经加上了 warp 偏移）
    int row_0 = (lane_id / 8) * 4 + warp_row_offset, row_1 = row_0 + 16;
    int col_0 = (lane_id % 8) * 4 + warp_col_offset, col_1 = col_0 + 32;

    float C_result[8][8] = {0};
    float A_frag[8], B_frag[8];

    for (int k_offset = 0; k_offset < K; k_offset += BK) {
        // ---- global → shared ----
        float4 a = *reinterpret_cast<const float4*>(A + (row_offset + a_row) * K + k_offset + a_col);
        A_tile_transposed[a_col + 0][a_row] = a.x;
        A_tile_transposed[a_col + 1][a_row] = a.y;
        A_tile_transposed[a_col + 2][a_row] = a.z;
        A_tile_transposed[a_col + 3][a_row] = a.w;

        float4 b = *reinterpret_cast<const float4*>(B + (k_offset + b_row) * N + col_offset + b_col);
        *reinterpret_cast<float4*>(&B_tile[b_row][b_col]) = b;   // B 不用转置，直接整个 float4 写入
        __syncthreads();

        // ---- 计算：只剩 LDS + FFMA ----
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float4 t;
            t = *reinterpret_cast<const float4*>(&A_tile_transposed[k][row_0]);
            A_frag[0] = t.x; A_frag[1] = t.y; A_frag[2] = t.z; A_frag[3] = t.w;
            t = *reinterpret_cast<const float4*>(&A_tile_transposed[k][row_1]);
            A_frag[4] = t.x; A_frag[5] = t.y; A_frag[6] = t.z; A_frag[7] = t.w;
            t = *reinterpret_cast<const float4*>(&B_tile[k][col_0]);
            B_frag[0] = t.x; B_frag[1] = t.y; B_frag[2] = t.z; B_frag[3] = t.w;
            t = *reinterpret_cast<const float4*>(&B_tile[k][col_1]);
            B_frag[4] = t.x; B_frag[5] = t.y; B_frag[6] = t.z; B_frag[7] = t.w;

            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    C_result[i][j] += A_frag[i] * B_frag[j];   // 64 条纯 FFMA
        }
        __syncthreads();
    }

    // ---- 写回：边界检查只放在这里 ----
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r  = row_offset + (i < 4 ? row_0 + i : row_1 + (i - 4));   // 第 i 个 frag 行对应的全局行
        int c0 = col_offset + col_0;
        int c1 = col_offset + col_1;
        if (r < M) {
            if (c0 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c0]) =
                    make_float4(C_result[i][0], C_result[i][1], C_result[i][2], C_result[i][3]);
            if (c1 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c1]) =
                    make_float4(C_result[i][4], C_result[i][5], C_result[i][6], C_result[i][7]);
        }
    }
}
```

host 端启动前加一个检查：

```cpp
if (M % BM != 0 || N % BN != 0 || K % BK != 0) {
    printf("V8.5 only supports M,N multiple of %d and K multiple of %d\n", BM, BK);
    return;
}
```

##### 怎么验证"指令真的变少了"（第一次接触 SASS）

**方法一：直接数 FFMA。** 先单独编译出 cubin 文件，再用 PowerShell 统计：

```powershell
nvcc -arch=sm_89 -cubin -o gemm.cubin gemm.cu
cuobjdump -sass gemm.cubin > gemm.sass
```

打开 `gemm.sass`，搜索 `gemm_v8` 和 `gemm_v8_5`，对比两个函数里 FFMA 附近还有没有成片的 `ISETP`、`IADD` 夹在中间。理想情况下，V8.5 的主循环里应该是一大片连续的 FFMA，中间偶尔夹几条 LDS。

**方法二：用 NCU**（你笔记里用过）：

```bash
ncu --kernel-name regex:gemm_v8 --section InstructionStats --section WarpStateStats ./gemm
```

看两个数：
- **Executed Instructions（总指令数）**：V8.5 应该比 V8 少。
- **stall reason 的分布**：这个留着，下一步做双缓冲的时候要用来对比。

##### 预期结果

- 如果编译器之前已经把 V8 的检查优化掉了大部分，提升可能只有几个百分点。**这本身也是一个结论**：瓶颈不在这里，下一步该去处理"等数据"的问题。
- 如果提升明显，就说明之前确实有大量发射槽被辅助指令占掉了。

无论哪种结果，你都**亲眼看过了一次 SASS**。从这一步开始，你在判断优化效果时可以看实际执行的指令，不只是靠猜。

---

跑完以后把 V8.5 的性能数字发给我；如果方便，也发一下 NCU 的总指令数或 stall reason 截图。下一步的**双缓冲**要解决的是"等数据"（Long Scoreboard / Barrier）这类 stall。到时候我会用你实测的 stall 数据来讲：它为什么有效，以及改完之后效果体现在哪里。

### v8.5 性能数字分析

#### 0. FP32 utilization

```text
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
M = 2048, N = 2048, K = 2048
SM count: 24
GPU clock: 1890.00 MHz
Average time: 2.8653 ms
Performance: 5.9958 TFLOPS
Peak FP32: 11.6122 TFLOPS
FP32 utilization: 51.63%
Max checked error: 0.00008484
Verification mode: SAMPLED
Verification: PASSED
```



先说一个容易踩的坑：**ncu 底下打印出来的 7.38 ms / 20% 是不准的。** ncu 要把 kernel 重放好几遍（输出里写着 `9 passes`），还会让所有 kernel 串行执行，计时会被拖慢。**性能数字请不挂 ncu 直接跑 `./gemm` 来看**，ncu 只用来看指标。

还有一点：`regex:gemm_v8` 会同时匹配 `gemm_v8` 和 `gemm_v8_5`，这次 profile 到的是 **gemm_v8_5**（输出第一行写了）。

下面逐个读这几个指标。

---

#### 1. Instruction Statistics：指令数

| 指标                  | 数值        | 含义                                                         |
| --------------------- | ----------- | ------------------------------------------------------------ |
| Executed Instructions | 295,059,456 | 整个 kernel 一共执行了多少条 **warp 指令**（一个 warp 执行一条算 1 条，不是乘以 32 个线程） |
| Issued Instructions   | 295,066,706 | 发射了多少条。和 Executed 几乎一样，说明基本没有指令被"重新发射"，正常 |
| Avg. … Per Scheduler  | 3,073,536   | 平均到每个 scheduler 的指令数：295M ÷ 96 个 scheduler（24 SM × 4）= 3.07M ✓ |

##### 我们来手算一下：这些指令里有多少是 FFMA？

**理论上需要多少条 FFMA**：GEMM 一共需要 2MNK FLOP，一条 warp 级的 FFMA 能做 32 线程 × 2 = 64 FLOP：

$$
\frac{2 \times 2048^3}{64} = 268{,}435{,}456 \text{ 条 FFMA}
$$

**FFMA 占比**：

$$
\frac{268.4\text{M}}{295.1\text{M}} \approx 91\%
$$

也可以换个角度看：一共 256 个 block × 8 个 warp = 2048 个 warp，每个 warp 要循环 K/BK = 256 轮：

$$
\frac{295{,}059{,}456}{2048 \times 256} \approx 563 \text{ 条指令/每个 warp/每轮}
$$

理想值是 8 个 k × (4 条 LDS + 64 条 FFMA) = 544 条，**每轮只多了大约 19 条**。这 19 条是 global 加载、写 shared memory、`__syncthreads`、循环控制这些必须的开销。

**结论：V8.5 的指令组成已经接近理想了。** 上一轮说的"辅助指令占掉发射槽"这个问题，在 V8.5 里基本已经解决。

> **对比实验**：把 `--kernel-name regex:gemm_v8` 换成 `--kernel-name gemm_v8`（不加 `regex:` 就是精确匹配），再跑一次看 V8 的 Executed Instructions。
> - 如果 V8 明显更多（比如 400M 以上），说明那些 if 确实浪费了发射槽，V8.5 不挂 ncu 实测应该会变快。
> - 如果 V8 也是 295M 左右，说明编译器之前已经帮你优化掉了。**这也是一个有价值的结论：瓶颈不在指令数。**

---

#### 2. Warp State Statistics：warp 在干什么

| 指标                                   | 数值     | 含义                                                         |
| -------------------------------------- | -------- | ------------------------------------------------------------ |
| **Warp Cycles Per Issued Instruction** | **5.72** | **平均每个 warp 每隔 5.72 个周期才能发射一条指令。** 其余时间它都处于 stall（等待）状态 |
| Avg. Active Threads Per Warp           | 32       | warp 里 32 个线程都在活跃，**没有 warp 分歧**（你笔记 6.2 节讲的那个） |
| Avg. Not Predicated Off Threads        | 31.94    | 几乎没有指令因为谓词为假而"空转"，符合预期                   |

##### 5.72 这个数字最关键，要和你学过的 occupancy 联系起来看

回忆一下你笔记里的结论：**一个 scheduler 每周期从就绪的 warp 里挑一个来发射。** 那么：

$$
\text{每个 scheduler 平均每周期发射几条} \approx \frac{\text{这个 scheduler 上的 warp 数}}{\text{Warp Cycles Per Issued Instruction}}
$$

举个例子（你的 kernel 具体能驻留几个 warp，后面会教你查）：如果每个 scheduler 上只有 4 个 warp：

$$
\frac{4}{5.72} \approx 0.70
$$

意思是 **scheduler 大约有 30% 的周期是空闲的**：手上 4 个 warp 全都在等，挑不出能发射的。

把两个比例乘起来，就能看出你的上限：

```text
发射槽利用率 ≈ 70%    （有 30% 的周期在空等）
× FFMA 占比   ≈ 91%    （发射出去的指令里，91% 是有用功）
≈ 64% 左右的理论上限，再算上收尾的 wave 不满、实际频率达不到 1890MHz，就接近你实测的 45%～50% 了
```

所以**现在的主要矛盾已经不是"指令太多"，而是"warp 在等"**。要让发射率接近 1，只有两条路：

1. **增加 warp 数**（提高 occupancy），让 scheduler 有更多 warp 可以挑。
2. **降低 5.72**：让每个 warp 少等一会儿。

具体选哪条路，要先弄清楚 **这 5.72 个周期到底花在了等什么上**。这就是下一步要看的。

##### 两个比例相乘的意义

这两个比例相乘,是把"scheduler 每周期有没有发射指令"和"发射出去的指令是不是 FFMA"两个条件叠在一起,估算 FP32 利用率的上限。

##### 为什么要相乘

峰值 11.6 TFLOPS 的前提是:**每个 scheduler 的每个周期,都发射了一条 FFMA**。实际上有两处会打折:

1. **发射槽利用率(≈70%)**:每 100 个周期里,只有约 70 个周期 scheduler 发射了指令,另外 30 个周期因为所有 warp 都在等而空着。
2. **FFMA 占比(≈91%)**:发射出去的指令里,只有 91% 是 FFMA,其余 9% 是 LDS、LDG、同步、循环控制等,它们占了发射槽但不做乘加。

用 100 个周期来算:

```text
100 个周期
 → 70 个周期发射了指令          (打 7 折)
 → 这 70 条里 91% 是 FFMA ≈ 64 条   (再打 91 折)
 → 64 个周期在做有效乘加 / 100 个周期 = 64%
```

数学上就是:

$$
\text{FP32 利用率} \approx \frac{\text{发射的指令数}}{\text{总周期数}} \times \frac{\text{FFMA 数}}{\text{发射的指令数}} = \frac{\text{FFMA 数}}{\text{总周期数}}
$$

中间的"发射的指令数"约掉了,剩下的就是**每周期发射了多少条 FFMA**。这正好是峰值的定义,所以相乘得到的就是利用率的上限。

##### 它说明了什么

两个比例的作用不一样:

- **91% 这项几乎没什么优化空间了**。FFMA 占比已经接近理想值(544 条里 512 条,约 94%),V8.5 基本做到了。
- **70% 这项才是短板**。它是 warp 在等数据造成的,所以后面才要上双缓冲、提升 occupancy。

所以结论是:**瓶颈不在"指令太多",而在"发射槽有空闲"**。

##### 要注意的地方

- **70% 是我的假设**:我假设每个 scheduler 上有 4 个 warp,然后用 4 ÷ 5.72 ≈ 0.70 估出来的。你的 kernel 实际驻留几个 warp,要看 Occupancy 那一节(Registers Per Thread、Block Limit)才能确定。算出来如果不是 4,这个 70% 就要重算。
- **64% 只是粗略估算**。它没算 wave 收尾、实际频率低于 1890 MHz 等因素,所以实测值(45% 左右)比它低。
- **更直接的验证办法**:NCU 的 SchedulerStats 里有 `Issue Slots Busy` 和 `No Eligible` 两项,可以直接读出"发射槽忙了多少、有多少周期没有可发射的 warp"。这比用 5.72 反推准确,你贴出输出,我们就能把这个 70% 校准成实测值。

---

#### 3. 下一步：把 5.72 拆开（stall reason 的具体分布）

命令行默认只打印汇总数字，不打印 stall 的明细。用下面两条命令补上：

```bash
# ① 看每个 stall reason 各占多少周期（这些数加起来大约等于 5.72）
ncu --kernel-name gemm_v8_5 --launch-skip 5 --launch-count 1 \
    --metrics regex:smsp__average_warps_issue_stalled_.*_per_issue_active\.ratio \
    ./gemm

# ② 看 occupancy：每个线程用了多少寄存器、每个 SM 能驻留几个 block / warp
ncu --kernel-name gemm_v8_5 --launch-skip 5 --launch-count 1 \
    --section LaunchStats --section Occupancy --section SchedulerStats \
    ./gemm
```

第 ① 条输出里有很多行，你先只看这几个（名字中间那一段），对应你笔记里那张表：

| 指标名里含                    | 对应的 stall                          | 如果它很大，说明                                          |
| ----------------------------- | ------------------------------------- | --------------------------------------------------------- |
| `long_scoreboard`             | 等 global memory                      | 加载下一个 tile 的数据时在干等 → **双缓冲**就是解决这个的 |
| `barrier`                     | 等 `__syncthreads`                    | 每轮 2 个 barrier，大家互相等 → 双缓冲可以减到 1 个       |
| `short_scoreboard`            | 等 shared memory（LDS）               | 取 frag 后马上就用 → 寄存器层双缓冲                       |
| `math_pipe_throttle` / `wait` | 计算单元忙不过来 / 指令之间有固定延迟 | 这种是"好的 stall"，说明已经在拼命算了                    |
| `not_selected`                | 已经就绪，但 scheduler 选了别的 warp  | 也是好事，说明 warp 够用                                  |

第 ② 条里重点看：**Registers Per Thread**、**Block Limit Registers**、**Achieved Occupancy**、**Issue Slots Busy / No Eligible**。

把这两条命令的输出贴给我，我们就能确定：
- 5.72 主要卡在哪一类 stall 上；
- 每个 scheduler 实际有几个 warp。

到时候我再用**你自己测出来的数据**讲双缓冲为什么有效，以及改完之后应该在哪个指标上看到变化。

这组数据很完整，已经能看出下一步该往哪里走了。先顺带说一句：V8.5 从 5.23 涨到了 **5.59 TFLOPS（45% → 48%）**，说明去掉内层的边界检查确实有效，大约快了 7%。

---

### 拆开 stall reason

#### 0. 什么是 LDG,STS

**STS** 是 **Store to Shared memory**,也就是把数据写进 shared memory 的那条 SASS 指令。

它和你已经见过的几个名字是一组的:

| 指令    | 全称             | 对应的操作                  |
| ------- | ---------------- | --------------------------- |
| **LDG** | Load from Global | 从 global memory 读到寄存器 |
| **STG** | Store to Global  | 把寄存器写回 global memory  |
| **LDS** | Load from Shared | 从 shared memory 读到寄存器 |
| **STS** | Store to Shared  | 把寄存器写进 shared memory  |

后面常带宽度后缀,比如 `LDS.128` 是一次读 128 bit,也就是一个 float4。`STS.128` 同理,一次写 float4。

在你的 GEMM 里,一个 k-tile 的流程是:

```text
LDG(global → 寄存器) → STS(寄存器 → shared) → __syncthreads → LDS(shared → frag) → FFMA
```

对应你代码里的这几行:

```cpp
float4 a = *reinterpret_cast<const float4*>(A + ...);   // LDG.128
A_tile_transposed[a_col + 0][a_row] = a.x;              // STS(标量,共 4 条)
*reinterpret_cast<float4*>(&B_tile[b_row][b_col]) = b;  // STS.128
```

注意 A 的写入是**转置写**,4 个元素落在不同行,没法合成一条向量写,所以是 4 条标量 `STS`。B 是连续写,只要 1 条 `STS.128`。

我之前写 `LDG → STS` 的时候,提到的 LDG 之后要等几百个周期才能用来 STS,就是双缓冲要解决的问题。

#### 1. 先用你的数据验证上次的公式

上次说过：每个 scheduler 平均每周期发射几条 ≈ warp 数 ÷ Warp Cycles Per Issued Instruction。

$$
\frac{3.85\ (\text{Active Warps Per Scheduler})}{5.72} = 0.67
$$

NCU 实测的 **Issued Warp Per Scheduler = 0.67**，完全对上 ✓。**No Eligible = 32.74%**：有大约三分之一的周期，scheduler 手上 4 个 warp 全都在等，什么也发射不了。这些周期就是白白丢掉的算力。

---

#### 2. 把 5.72 拆开

你贴的这些 stall 数值加起来正好等于 5.72。我把它们分成两类：

| 类别   | stall                          | 周期     | 怎么理解                                                     |
| ------ | ------------------------------ | -------- | ------------------------------------------------------------ |
| ✅ 无害 | `selected`                     | 1.00     | 发射指令本身占的那 1 个周期，每条指令都有，去不掉            |
| ✅ 无害 | `not_selected`                 | 1.69     | 这个 warp 已经就绪，只是 scheduler 这周期选了别的 warp。scheduler 没闲着，所以不算浪费 |
| ❌ 损失 | **`long_scoreboard`**          | **0.90** | 等 global memory：`float4 a = A[...]` 读进来后**马上**就要写入 shared memory，只能干等几百个周期 |
| ❌ 损失 | **`short_scoreboard`**         | **0.86** | 等 shared memory：`A_frag = A_tile[...]` 读出来后**马上**就拿去做 FFMA |
| ❌ 损失 | `dispatch_stall`               | 0.54     | 指令已经准备好了，但被硬件的分发环节卡住。这和寄存器 bank 冲突这类底层细节有关（教程第十八章），先不管 |
| ❌ 损失 | **`barrier`**                  | **0.42** | 等 `__syncthreads`，你每轮有 2 个                            |
| ❌ 损失 | `wait` / `mio_throttle` / 其他 | 约 0.3   | 零碎的，先不管                                               |

**加粗的三项合计 0.90 + 0.86 + 0.42 ≈ 2.2 个周期，占全部损失的一大半。** 它们有一个共同点：**数据刚开始读，下一条指令就要用它。**

---

#### 3. NCU 的建议：提高 occupancy？在 GEMM 里这是个陷阱

NCU 最后提示你：occupancy 只有 33%，原因是寄存器用得太多，"预计能提速 66%"。先看看这个限制是怎么来的：

```text
每个线程 127 个寄存器（分配时按 128 算）× 每个 block 256 个线程 = 每个 block 32768 个寄存器
每个 SM 一共 65536 个寄存器 → 只放得下 2 个 block = 16 个 warp
每个 SM 最多支持 48 个 warp → 16/48 = 33%
```

**但在 GEMM 里，寄存器多不是浪费，它们就是"数据复用"本身**（教程第十章讲的 trade-off）：

|                   | 8×8 thread tile（现在）        | 4×4 thread tile（为了提高 occupancy） |
| ----------------- | ------------------------------ | ------------------------------------- |
| 寄存器            | 约 127                         | 约 50                                 |
| 每个 k 需要的 LDS | 4 条 LDS.128 → 换来 64 条 FFMA | 2 条 LDS.128 → 只换来 16 条 FFMA      |
| LDS : FFMA        | 1 : 16                         | 1 : 8，shared memory 的压力翻倍       |

为了多放几个 warp 而缩小 tile，等于把辛辛苦苦做出来的寄存器复用又丢掉了。**高性能的 GEMM 普遍就是低 occupancy 在跑。** 所以 NCU 的这条提示是通用规则，**不要照着做**。

---

#### 4. 那为什么切换 warp 也掩盖不了这些等待？

你笔记里写过，延迟隐藏靠的是"Warp A 在等，就切到 Warp B 去算"。这招在这里不太灵，原因有两个：

1. **warp 本来就少**：每个 scheduler 只有大约 4 个 warp 可以挑。
2. **`__syncthreads` 让 warp 变得"步调一致"**：同一个 block 里的 warp 被 barrier 拉到同一起跑线上，然后**同时**去加载 global、**同时**等数据、**同时**到达下一个 barrier。大家在同一时刻一起等，scheduler 就挑不出可以发射的 warp。

```text
时间 →
warp0: [LDG][等......][STS][barrier][算算算算算][barrier][LDG][等......]
warp1: [LDG][等......][STS][barrier][算算算算算][barrier][LDG][等......]
warp2: ...同上
                ↑ 这一段大家一起等 → No Eligible
```

**既然靠"换别的 warp"不够用，就只能让每个 warp 自己别等**：提前把数据读进来，读的同时继续算手上已有的数据。这就是**双缓冲**。

---

#### 5. 双缓冲正好对准这三项

| 双缓冲的哪部分                                               | 解决哪个 stall          | 原理                                                 |
| ------------------------------------------------------------ | ----------------------- | ---------------------------------------------------- |
| shared memory 双缓冲：本轮开头就发起下一个 tile 的 LDG，算完本轮再把它写进 shared memory | `long_scoreboard` 0.90  | 从发起读取到使用之间，隔了 512 条 FFMA，足够数据返回 |
| 两个 shared memory buffer 轮流用                             | `barrier` 0.42          | 每轮 2 个 barrier 减为 1 个                          |
| 寄存器 frag 双缓冲：算第 k 步时，同时预取第 k+1 步的 frag    | `short_scoreboard` 0.86 | 从读取到使用之间，隔了 64 条 FFMA                    |

**粗略估算一下效果**：如果这 2.2 个周期能去掉一半：

$$
\text{cycles/inst} \approx 5.72 - 1.1 = 4.6,\quad \text{发射率} \approx \frac{3.85}{4.6} \approx 0.84
$$

和现在的 0.67 比，大约能提升 25%。这只是估算，实测可能达不到，最后以实测为准。

---

#### 6. ⚠️ 动手前必须知道的坑：寄存器卡在边界上

现在是 **127 个寄存器，正好卡在 128 这条线上**。双缓冲会多出 16 个 frag 寄存器和 8 个 ldg 寄存器。如果编译器分配到 152 个：

```text
152 × 256 = 38912 > 65536 / 2 → 每个 SM 只放得下 1 个 block，warp 数直接减半！
```

那样双缓冲带来的收益，可能会被 occupancy 减半抵消掉。解决办法是告诉编译器"我要求每个 SM 放 2 个 block"：

```cpp
__global__ void __launch_bounds__(256, 2)   // 每个 block 256 个线程，每个 SM 至少驻留 2 个 block
gemm_v9(const float* A, const float* B, float* C, int M, int N, int K) { ... }
```

编译器就会尽量把寄存器压到 128 个以内。编译时加上 `-Xptxas -v` 可以检查结果：

```bash
nvcc -arch=sm_89 -Xptxas -v gemm.cu -o gemm
# 找 gemm_v9 那一行：Used xxx registers, 0 bytes spill stores, 0 bytes spill loads
```

**spill 必须是 0。** spill 的意思是寄存器不够用，编译器把一部分变量挪到了 local memory（实际放在显存里，非常慢）。

> 你笔记里有一点小偏差："Block Limit Warps = 6" 说明 4060 每个 SM 最多支持 48 个 warp，不是你笔记例子里写的 64 个。不同架构这个数不一样。

---

#### 下一步：写 V9

建议你**先自己动手**，对照我第一轮回复里那份 `gemm_v9` 的骨架（prologue / main loop / 每轮一个 barrier 的结构），把 V8.5 改过去，再加上 `__launch_bounds__(256, 2)`。改完跑三件事：

1. `-Xptxas -v`：寄存器 ≤ 128，spill = 0
2. 直接跑 `./gemm`：看 TFLOPS
3. 跑一遍这次的两条 ncu 命令，对比这几项：`long_scoreboard`、`short_scoreboard`、`barrier`、`No Eligible`、`Issued Warp Per Scheduler`

如果卡住了（比如结果算错，或者不清楚哪个 buffer 该读、哪个该写），把代码贴给我，我们一步步排查。

### GPU 发出 LDG 后不会停在那里，只有当用到的时候才会 stall

**不会。** GPU 发出 LDG 之后不会停在那一行,只有在**第一次用到寄存器 `a`** 的时候才会停下来等。

#### 机制:scoreboard(记分牌)

LDG 是异步的:

```text
LDG R4, [地址]      ← 发射。硬件在记分牌上标记"R4 还没到货",然后这个 warp 继续往下走
...                 ← 下面不依赖 R4 的指令,照常发射执行
STS [..], R4        ← 要用 R4 了。记分牌显示还没到货,这个 warp 在这里 stall
```

这就是你笔记里的 **Long Scoreboard** 的含义:不是"发起 load 就等",而是"**用到还没回来的数据**时才等"。

#### 对照你的代码

```cpp
float4 a = *reinterpret_cast<const float4*>(A + ...);   // ① 发射 LDG,不等
A_tile_transposed[a_col + 0][a_row] = a.x;              // ② 第一次用 a,在这里等
```

①和②紧挨着,中间没有任何别的活可以做,所以 LDG 发出去后马上就卡在 STS 上,几百个周期的延迟完全暴露出来。

之后你写 B 的那段 LDG 也一样,它要等 A 的 STS 过了之后才发出去。

#### 这正是双缓冲要利用的点

既然"发出去不等,用的时候才等",那就**把使用点推迟**,在发出和使用之间塞进大量不依赖它的计算:

```cpp
a_ldg = LDG(下一个 tile);        // 发出去,不等
for k in 0..8: 64 条 FFMA        // 这 512 条 FFMA 不依赖 a_ldg,正常执行
store_smem(a_ldg);               // 这时数据大概率已经到了,不用等
```

每个 warp 在这段时间里一直有 FFMA 可以发射,几百周期的延迟被计算盖住了。

#### 两个补充

- **同一个 warp 内的指令是顺序发射的**,不会乱序执行(GPU 没有 CPU 那种乱序)。但"顺序发射"不等于"顺序完成",LDG 发出后会在后台飞行。
- **编译器也会帮你调整顺序**:它可能把 LDG 提前、把 STS 往后放。所以你在 V8.5 里看到的实际效果,取决于编译器是否已经这样做了,最终以 SASS 为准。

### V9 我的实现

| 双缓冲的哪部分                                               | 解决哪个 stall          | 原理                                                 |
| ------------------------------------------------------------ | ----------------------- | ---------------------------------------------------- |
| shared memory 双缓冲：本轮开头就发起下一个 tile 的 LDG，算完本轮再把它写进 shared memory | `long_scoreboard` 0.90  | 从发起读取到使用之间，隔了 512 条 FFMA，足够数据返回 |
| 两个 shared memory buffer 轮流用                             | `barrier` 0.42          | 每轮 2 个 barrier 减为 1 个                          |
| 寄存器 frag 双缓冲：算第 k 步时，同时预取第 k+1 步的 frag    | `short_scoreboard` 0.86 | 从读取到使用之间，隔了 64 条 FFMA                    |

```text
我们需要用两份 shared memory，按奇偶分，类似于滚动数组。
比如一开始就把 A,B 加载在第 0 份 tile，然后发射 LDG，去读取下一个 k_offset 对应的数据。
然后先对已经加载完的 tile 进行运算
运算完了之后再把 LDG 得到的 register->第 1 份 tile
同步后进行下一轮 k_offset
然后下次去使用第 1 份 tile

这样我们只需要一次 barrier
对比之前，我们在 LDG STS 后需要一次，保证 shared_memory 都加载完了。
在结束本轮 k_offset 后也要同步一次，保证可以进入下一轮，去覆盖新的 shared memory 了。
```

```cpp
__global__ __launch_bounds__(256, 2) void gemm_v9(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float A_tile_transposed[2][BK][BM], B_tile[2][BK][BN];
    int tid = threadIdx.x;
    int lane_id = tid % 32, warp_id = tid / 32;
    int row_offset = BM * blockIdx.y, col_offset = BN * blockIdx.x;
    int warp_row_offset = (warp_id / 2) * 32, warp_col_offset = (warp_id % 2) * 64;

    // ===== 和 k_offset 无关的坐标：循环外只算一次 =====
    // 搬运用：每个 thread 搬 A 的一个 float4、B 的一个 float4
    int a_row = tid / 2,  a_col = (tid % 2) * 4;
    int b_row = tid / 32, b_col = (tid % 32) * 4;
    // 计算用：block 内坐标（已经加上了 warp 偏移）
    int row_0 = (lane_id / 8) * 4 + warp_row_offset, row_1 = row_0 + 16;
    int col_0 = (lane_id % 8) * 4 + warp_col_offset, col_1 = col_0 + 32;

    float C_result[8][8] = {0};
    float A_frag[8], B_frag[8];

    // ---- global → shared ----
    // 先发起 k_offset=0 的 LDG
    float4 a,b;
    a = *reinterpret_cast<const float4*>(A + (row_offset + a_row) * K + a_col);
    A_tile_transposed[0][a_col + 0][a_row] = a.x;
    A_tile_transposed[0][a_col + 1][a_row] = a.y;
    A_tile_transposed[0][a_col + 2][a_row] = a.z;
    A_tile_transposed[0][a_col + 3][a_row] = a.w;

    b = *reinterpret_cast<const float4*>(B + (b_row) * N + col_offset + b_col);
    *reinterpret_cast<float4*>(&B_tile[0][b_row][b_col]) = b;   // B 不用转置，直接整个 float4 写入
    __syncthreads();
    bool current_dim=0;
    for (int k_offset = 0; k_offset < K; k_offset += BK) {
        // ---- global → shared ----
        // 先发起下一次 k_offset 的 LDG
        // 以及注意判断是否还有下一次
        if(k_offset+BK<K) {
            a = *reinterpret_cast<const float4*>(A + (row_offset + a_row) * K + k_offset+BK + a_col);
            b = *reinterpret_cast<const float4*>(B + (k_offset+BK + b_row) * N + col_offset + b_col);
            // 我们不需要在这里 syncthreads，因为我们还不需要去让所有的 thread 正确覆盖 shared memory
            // 因为这里只是发射 LDG
        }

        // ---- 计算：只剩 LDS + FFMA ----
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float4 t;
            t = *reinterpret_cast<const float4*>(&A_tile_transposed[current_dim][k][row_0]);
            A_frag[0] = t.x; A_frag[1] = t.y; A_frag[2] = t.z; A_frag[3] = t.w;
            t = *reinterpret_cast<const float4*>(&A_tile_transposed[current_dim][k][row_1]);
            A_frag[4] = t.x; A_frag[5] = t.y; A_frag[6] = t.z; A_frag[7] = t.w;
            t = *reinterpret_cast<const float4*>(&B_tile[current_dim][k][col_0]);
            B_frag[0] = t.x; B_frag[1] = t.y; B_frag[2] = t.z; B_frag[3] = t.w;
            t = *reinterpret_cast<const float4*>(&B_tile[current_dim][k][col_1]);
            B_frag[4] = t.x; B_frag[5] = t.y; B_frag[6] = t.z; B_frag[7] = t.w;

            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    C_result[i][j] += A_frag[i] * B_frag[j];   // 64 条纯 FFMA
        }
        // 中间计算后，我们可以 STS 了
        // 就是把 register 里的 data 存入 shared memory
        // 这里我们要求所有的 thread 都要同步完成这步，才能进入下一个循环
        // 不然 shared_memory 的轮次对不上；所以需要 syncthreads
        if(k_offset+BK<K) {
            current_dim^=1;
            A_tile_transposed[current_dim][a_col + 0][a_row] = a.x;
            A_tile_transposed[current_dim][a_col + 1][a_row] = a.y;
            A_tile_transposed[current_dim][a_col + 2][a_row] = a.z;
            A_tile_transposed[current_dim][a_col + 3][a_row] = a.w;
            *reinterpret_cast<float4*>(&B_tile[current_dim][b_row][b_col]) = b;
            
        }__syncthreads();
    }

    // ---- 写回：边界检查只放在这里 ----
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r  = row_offset + (i < 4 ? row_0 + i : row_1 + (i - 4));   // 第 i 个 frag 行对应的全局行
        int c0 = col_offset + col_0;
        int c1 = col_offset + col_1;
        if (r < M) {
            if (c0 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c0]) =
                    make_float4(C_result[i][0], C_result[i][1], C_result[i][2], C_result[i][3]);
            if (c1 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c1]) =
                    make_float4(C_result[i][4], C_result[i][5], C_result[i][6], C_result[i][7]);
        }
    }
}
```

## V10

### 分析 stall 的时候只看不含 pipe 的主项

V9 是 **0 spill、128 个寄存器**，launch_bounds 正好把它压在上限内 ✓。这份编译输出里还有一个更值得看的地方。

### 一个意外发现：V3～V8 都用了 229～255 个寄存器

```text
V8：253 × 256 线程 = 64768  →  每个 SM 只放得下 1 个 block（8 个 warp，occupancy 17%）
V8.5：127 × 256 线程 = 32512 →  每个 SM 能放 2 个 block（16 个 warp，33%）
```

内层循环里的 `if` 和 `real_row/real_col` 计算，不光多占了发射槽，**还吃掉了一大堆寄存器**。V8.5 能变快，有一部分原因是 warp 数翻倍了。
👉 以后每个版本都看一下 `-Xptxas -v`，这一行就能告诉你寄存器数，以及它会把 occupancy 限制到多少。

另外，**不挂 ncu 的 TFLOPS 你还没发**，记得跑 3 次 `./gemm` 补上。

---

### 进入 V10：cp.async

#### 1. 普通加载为什么必须经过寄存器？

你的 V9 里，一个数据从 global memory 进到 shared memory 要走这条路：

```text
global ──LDG──► 寄存器 a/b（8 个寄存器一直被占着，直到 STS 执行）──STS──► shared memory
```

GPU 的普通指令只能"读到寄存器"或者"从寄存器写出去"，没有一条指令能直接在 global 和 shared 之间搬数据。所以：
- 每个线程要一直占着 `a`、`b` 这 8 个寄存器；
- 每个数据要多执行一条 STS 指令。

#### 2. cp.async 做了什么

Ampere（sm_80）以后的 GPU 有了专门的拷贝通道，你的 4060（sm_89）也支持：

```text
global ──cp.async──► shared memory   （不经过寄存器，而且是异步的：指令发出后线程马上继续往下执行）
```

就像寄快递：普通加载是你自己去仓库扛回来、再放到货架上；cp.async 是下单让快递直接送到货架，你下完单就可以回去干活。

#### 3. 三个操作

| 操作 | PTX                                                   | 含义                                              |
| ---- | ----------------------------------------------------- | ------------------------------------------------- |
| 发起 | `cp.async.ca/cg.shared.global [smem], [gmem], 字节数` | 下单（快递开始送）                                |
| 提交 | `cp.async.commit_group`                               | 把到目前为止下的单打包成"一组"                    |
| 等待 | `cp.async.wait_group N`                               | 等到**最多还剩 N 组没送到**为止；N=0 表示全部送到 |

`wait_group` 只保证**自己这个线程**的拷贝完成了，所以后面还要加 `__syncthreads()`，才能保证**所有线程**的数据都到齐了。

#### 4. ⚠️ 坑：cp.async 不能转置

cp.async 每次只能搬**连续的** 4、8 或 16 字节，原样放进 shared memory。你的 A 是**转置**存储的（一个 float4 拆成 4 个数，分别放到 4 行）：

- **B**：不用转置 → 1 条 16 字节的 cp.async（`.cg`，绕过 L1，只能是 16 字节）
- **A**：要转置 → 4 条 4 字节的 cp.async（`.ca`），每条搬 1 个 float 到对应的那一行

#### 5. 代码（在 V9 上改）

```cpp
// ---- cp.async 小工具 ----
__device__ __forceinline__ void cp_async_4(void* smem, const void* gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);   // 把普通指针转成 shared memory 地址
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

__global__ __launch_bounds__(256, 2) void gemm_v10(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float As[2][BK][BM], Bs[2][BK][BN];
    // ...坐标计算和 V9 完全一样（tid, a_row, a_col, b_row, b_col, row_0, row_1, col_0, col_1）...

    const float* A_ptr = A + (row_offset + a_row) * K + a_col;   // 加上 k_offset 就是本轮要搬的位置
    const float* B_ptr = B + b_row * N + col_offset + b_col;

    // 发起"把第 k_offset 个 tile 搬进 stage 号 buffer"
    auto load_tile = [&](int stage, int k_offset) {
        const float* a_src = A_ptr + k_offset;
        cp_async_4(&As[stage][a_col + 0][a_row], a_src + 0);   // 转置：4 个 float 分别放到 4 行
        cp_async_4(&As[stage][a_col + 1][a_row], a_src + 1);
        cp_async_4(&As[stage][a_col + 2][a_row], a_src + 2);
        cp_async_4(&As[stage][a_col + 3][a_row], a_src + 3);
        cp_async_16(&Bs[stage][b_row][b_col], B_ptr + k_offset * N);
        cp_async_commit();
    };

    float C_result[8][8] = {0};
    float A_frag[8], B_frag[8];

    // ---- Prologue：搬第 0 个 tile，等它到齐 ----
    load_tile(0, 0);
    cp_async_wait_all();
    __syncthreads();

    int stage = 0;
    for (int k_offset = 0; k_offset < K; k_offset += BK) {
        // ① 下单：下一个 tile 直接送进另一个 buffer（不占寄存器，也不用等）
        if (k_offset + BK < K) load_tile(stage ^ 1, k_offset + BK);

        // ② 计算当前 buffer（和 V9 一样，把 current_dim 换成 stage）
        #pragma unroll
        for (int k = 0; k < BK; k++) { /* 读 As[stage]/Bs[stage] 到 frag，64 条 FFMA */ }

        // ③ 等快递送到 + 等所有线程都算完
        cp_async_wait_all();
        __syncthreads();
        stage ^= 1;
    }
    // ---- 写回：和 V9 一样 ----
}
```

**为什么 ① 可以在计算之前就往 `stage^1` 里写？** 和 V9 的道理一样：`stage^1` 是上一轮读过的 buffer，上一轮末尾的 `__syncthreads` 已经保证大家都读完了。

和 V9 对比：
- 没有 `float4 a, b`，**省了 8 个寄存器**；
- 没有手写的 STS，**每轮少了 5 条指令**；
- 数据写入 shared memory 由硬件在后台完成，不需要你在计算之后再停下来做 STS。

#### 6. 预期（先给你打个预防针）

只有 2 级流水时，**V10 比 V9 快不了多少，甚至可能持平**。因为 V9 的 long_scoreboard 已经降到 0.02，没什么可省的了。它的真正价值是：

1. **省出寄存器** → 下一步 V11 可以放下 frag 双缓冲（专门对付 short_scoreboard 0.27），而不会被挤到每个 SM 只能放 1 个 block；
2. 想做 3 级流水线时，只需要把 buffer 改成 `[3]`、把等待改成 `wait_group 1`，用普通加载就很难这样做。

#### 验收清单

1. `-Xptxas -v`：寄存器应该 < 128（看降了多少），0 spill
2. 结果 PASSED
3. 不挂 ncu 跑 3 次，看 TFLOPS
4. ncu 看 short_scoreboard、mio_throttle（cp.async 走的是 MIO 通道，这一项可能会上升）以及 Issued Warp Per Scheduler

📝 寄存器的发现和 cp.async 的要点已经写进 [ai_infra_notes.md](file:///C:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md)（4.11、4.12 两节）。

## V10b

Edited ai_infra_notes.md

V10 的代码逻辑是对的（结果 PASSED，同步顺序也没问题），但**它确实比 V9 慢**。我上次的预期被推翻了，下面来分析原因，这本身就是一次很好的练习。

### 一、先确认：是真的变慢，还是测量波动？

你三次不挂 ncu 的结果分别是 48.3%、46.6%、41.0%，越跑越慢，这是笔记本 GPU **发热降频**的典型表现，所以单看 TFLOPS 不可靠。
但 ncu 的指标不受频率影响：**Issued Warp Per Scheduler 从 0.77 降到 0.60**，说明 V10 是真的变慢了。

| 指标                    | V9   | V10                   |
| ----------------------- | ---- | --------------------- |
| Issued Warp / Scheduler | 0.77 | **0.60**              |
| 寄存器                  | 128  | 127（只省了 1 个）    |
| **mio_throttle**        | 0.11 | **1.53** ← 最大的问题 |
| barrier                 | 0.41 | 0.73                  |
| short_scoreboard        | 0.27 | 0.78                  |
| dispatch_stall          | 0.74 | 0.43                  |

### 二、为什么？三个现象，一个根源

**新名词 MIO**：SM 里负责 shared memory 访问、cp.async 等"内存类指令"的那条通道和指令队列。**mio_throttle** 的意思是这条队列满了，新的内存类指令要排队才能发射。

根源出在 A 的转置上：

```text
V9：每个线程每轮 = 1 条 LDG.128（A）+ 1 条 LDG.128（B）+ 4 条 STS.32 + 1 条 STS.128
V10：每个线程每轮 = 4 条 cp.async 4 字节（A）+ 1 条 cp.async 16 字节（B）
```

问题在于：**cp.async 和你读 frag 的 LDS 走的是同一条 MIO 通道**。
- 每条 4 字节的 cp.async 只搬 4 字节，效率很低。硬件要为每个线程单独处理 global 读取和 shared memory 写入（还带着 2 路 bank conflict），把队列堵住了（mio_throttle 1.53）；
- 读 frag 的 LDS 只能跟在后面排队，数据来得更晚（short_scoreboard 0.27 → 0.78）；
- 有的 warp 被堵得久，有的堵得短，到 barrier 时快慢不齐，先到的就得等（barrier 0.41 → 0.73）。

另外，**寄存器几乎没省下来**：`a`、`b` 没了，但每条 cp.async 都要用 shared memory 地址和 global 地址，这些又占了寄存器。所以"省寄存器给 frag 双缓冲用"这个目标也没实现。

> **教训：cp.async 适合做 16 字节、连续、不需要变换的拷贝。** 一旦需要转置这类重新排列，它就会退化成很多条 4 字节的小拷贝，反而不如普通加载。

### 三、你的代码里有一个可以改进的小地方

```cpp
if(k_offset+BK<K) { stage^=1; cp_async_wait_all(); }
__syncthreads();
```
这样写没错。不过像这种"下单之后，到用之前才等"的写法，只有在**3 级流水**里配合 `wait_group 1` 才能发挥作用。2 级流水时它和 V9 本质上一样，所以本来就别指望 2 级 cp.async 有多大收益。

### 四、下一步：V10b，A 和 B 分开处理

既然问题只出在 A 上，那就**各用最合适的方式**：
- **A**（需要转置）→ 继续用 V9 的方法：LDG.128 读到寄存器，再用 STS 转置写入；
- **B**（不需要转置）→ 用 1 条 16 字节的 cp.async，这正是 cp.async 最擅长的场景。

```cpp
// prologue
float4 a = *reinterpret_cast<const float4*>(A_ptr);
cp_async_16(&B_tile[0][b_row][b_col], B_ptr);
cp_async_commit();
As[0][a_col+0][a_row] = a.x;  /* ... y, z, w 同理 */
cp_async_wait_all();
__syncthreads();

for (int k_offset = 0; k_offset < K; k_offset += BK) {
    bool has_next = k_offset + BK < K;
    if (has_next) {
        a = *reinterpret_cast<const float4*>(A_ptr + k_offset + BK);        // A：普通 LDG
        cp_async_16(&B_tile[stage ^ 1][b_row][b_col], B_ptr + (k_offset + BK) * N);  // B：cp.async
        cp_async_commit();
    }
    /* 计算 stage，和 V9 一样 */
    if (has_next) {
        As[stage ^ 1][a_col+0][a_row] = a.x;  /* ... y, z, w */
        cp_async_wait_all();
    }
    __syncthreads();
    stage ^= 1;
}
```

**先说清楚预期**：V10b 大概率**和 V9 差不多，最多略快一点**，因为 B 那一路本来就不是瓶颈。做这一步主要是为了用实验确认上面的分析：如果 mio_throttle 回到 0.1 左右，就说明问题确实出在 4 字节的 cp.async 上。

**要真正提速**，回到 V9 剩下的两个大头：dispatch_stall 0.74 和 barrier 0.41。比较值得试的有：
1. **BK = 16**：K 循环轮数减半，barrier 次数也减半，而且每轮的计算量翻倍，更能掩盖延迟。代价是 shared memory 翻倍（32KB，每个 SM 仍然放得下 2 个 block），A、B 每个线程每轮各要搬 2 个 float4；
2. **frag 双缓冲**：V9 的寄存器已经满了，可以试试在 V9 上直接加，然后看 `-Xptxas -v`。如果出现 spill，就放弃这条路。

### 五、测量建议（笔记本必看）

现在每次只能测一个 kernel，前后两次运行之间温度不一样，对比起来不公平。建议改一下 main，让它**在同一次运行里依次测 V8.5、V9、V10**，每个 kernel 都先 warmup 再计时，这样对比才公平。另外，跑之前先接上电源，并把 Windows 的电源模式设为"最佳性能"。

📝 V10 变慢的分析已经写进 [ai_infra_notes.md](file:///C:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md) 的 4.13 节。

## V11

收到！你的笔记里这套讲法确实很舒服：**先对准 NCU 指标定目标 → 画时间线讲清楚底层机制 → 提前预警坑点 → 给清晰代码和预期 → 最后用验收清单闭环**。下面我就完全按这个节奏带你做 **V11：寄存器 `frag` 双缓冲**。

---

### 一、为什么要写 V11？先看目标指标

回到我们目前最强的基线 **V9**（发射率 `0.77`），把它的真实损失再摊开看一眼：

| stall                  |  V9 周期 | 谁来解决                            |
| ---------------------- | -------: | ----------------------------------- |
| `long_scoreboard`      | **0.02** | V9 的 smem 双缓冲已经解决 ✓         |
| `dispatch_stall`       |     0.74 | 第十八章（SASS 级细节），后面处理   |
| `barrier`              |     0.41 | 后面靠 `BK=16` 砍一半               |
| **`short_scoreboard`** | **0.27** | **V11（寄存器 frag 双缓冲）的目标** |

还记得 V9 为什么能把 `long_scoreboard` 从 `0.90` 干到 `0.02` 吗？
利用的是 **Scoreboard（记分牌）机制**：指令发出去不会立刻停住，**第一次用到结果寄存器时才会 stall**。

`LDS`（读 shared memory）和 `LDG`（读 global memory）其实一模一样，只是延迟更短（大约 **20～30 个周期**，所以记在 **Short** Scoreboard 上）：

```text
V9 现在的内层循环（k = 0..7）：
[LDS 读 k=0 的 frag] ─► [马上 FFMA 用 k=0]   ← 刚发完 LDS 就用，撞上 ~25 周期延迟 → short_scoreboard！
[LDS 读 k=1 的 frag] ─► [马上 FFMA 用 k=1]   ← 又撞一次！
...（每轮 k 都撞一次）
```

**V11 的思路：把 V9 在 global → smem 玩过的双缓冲，原封不动搬到 smem → 寄存器这一层。**

---

### 二、V11 的流水线长什么样？

开两套寄存器缓冲区：`A_frag[2][8]`、`B_frag[2][8]`，用 `0` 和 `1` 轮流交替：

```text
进入 k 循环前（Prologue）：
  LDS 预取 k=0 ──► 放进 frag[0]

k = 0：
  先发起 LDS 预取 k=1 ──► 放进 frag[1]   （发出去不等！）
  用 frag[0] 做 64 条 FFMA               （这 64 条 FFMA 不依赖 frag[1]，把 k=1 的 ~25 周期延迟彻底盖掉！）

k = 1：
  先发起 LDS 预取 k=2 ──► 放进 frag[0]
  用 frag[1] 做 64 条 FFMA               （k=1 的数据早就到齐了，零等待！）
...
k = 7（最后一轮）：
  不再预取
  用 frag[1] 做 64 条 FFMA
```

对比一下时间线：
- **V9**：8 步 `k`，每一步都是 `LDS` 后紧跟 `FFMA`，撞 8 次 `short_scoreboard`。
- **V11**：`k = 1..7` 这 7 步的 `LDS` 和使用之间，都隔了整整 **64 条 FFMA**，延迟被完全盖住；只剩 `k = 0` 开头那一次轻微等待。

---

### 三、⚠️ 动手前必须知道的坑：128 寄存器的悬崖

这是 V11 最刺激、也最值得观察的地方。我们先手算一下 V11 每个线程需要多少个寄存器：

| 变量                                                |     占用寄存器数 |
| --------------------------------------------------- | ---------------: |
| `C_result[8][8]`                                    |               64 |
| `A_frag[2][8]` + `B_frag[2][8]`（比 V9 多了 16 个） |               32 |
| `float4 a, b`（下个 tile 的 LDG 缓冲）              |                8 |
| **纯数据合计**                                      |          **104** |
| 留给地址、循环变量、临时变量的余量                  | `128 - 104 = 24` |

V9 已经正好用满 **128 个寄存器**了，现在多出 16 个，只剩 24 个给地址计算，**非常贴近上限**。加上 `__launch_bounds__(256, 2)` 后，编译器会被强行限制在 ≤ 128 个寄存器，结果只有两种可能：
1. **最好情况**：编译器通过复用地址寄存器，正好压进 128 个，且 **`0 bytes spill`** ✓；
2. **踩坑情况**：压不进去，触发 **register spill**（把部分变量溢出到 local memory / 显存），那性能就会立刻暴跌。

**所以编译完第一时间必须看 `-Xptxas -v` 的 spill！**

---

### 四、代码（基于 V9 改动）

相比 V9，**外层框架（smem 双缓冲、LDG/STS、1 个 barrier、写回 C）一行都不用改**，只改两处：
1. `A_frag[8], B_frag[8]` → `A_frag[2][8], B_frag[2][8]`；
2. 把 `for (int k = 0; k < BK; k++)` 改成“先预取 `k=0`，循环内先预取 `k+1` 再算 `k`”。

完整 `gemm_v11`（顺手把 V9 里的 `bool current_dim` 也规范成了 `int stage`）：

```cpp
__global__ __launch_bounds__(256, 2) void gemm_v11(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float A_tile_transposed[2][BK][BM], B_tile[2][BK][BN];
    int tid = threadIdx.x;
    int lane_id = tid % 32, warp_id = tid / 32;
    int row_offset = BM * blockIdx.y, col_offset = BN * blockIdx.x;
    int warp_row_offset = (warp_id / 2) * 32, warp_col_offset = (warp_id % 2) * 64;

    int a_row = tid / 2,  a_col = (tid % 2) * 4;
    int b_row = tid / 32, b_col = (tid % 32) * 4;
    int row_0 = (lane_id / 8) * 4 + warp_row_offset, row_1 = row_0 + 16;
    int col_0 = (lane_id % 8) * 4 + warp_col_offset, col_1 = col_0 + 32;

    float C_result[8][8] = {0};
    // ===== 改动 1：frag 变成双缓冲 =====
    float A_frag[2][8], B_frag[2][8];

    // 小工具：从 smem_buf 的第 k 步，用 float4 读进第 reg_buf 套 frag 寄存器
    auto load_frag = [&](int smem_buf, int k, int reg_buf) {
        float4 t;
        t = *reinterpret_cast<const float4*>(&A_tile_transposed[smem_buf][k][row_0]);
        A_frag[reg_buf][0] = t.x; A_frag[reg_buf][1] = t.y; A_frag[reg_buf][2] = t.z; A_frag[reg_buf][3] = t.w;
        t = *reinterpret_cast<const float4*>(&A_tile_transposed[smem_buf][k][row_1]);
        A_frag[reg_buf][4] = t.x; A_frag[reg_buf][5] = t.y; A_frag[reg_buf][6] = t.z; A_frag[reg_buf][7] = t.w;
        t = *reinterpret_cast<const float4*>(&B_tile[smem_buf][k][col_0]);
        B_frag[reg_buf][0] = t.x; B_frag[reg_buf][1] = t.y; B_frag[reg_buf][2] = t.z; B_frag[reg_buf][3] = t.w;
        t = *reinterpret_cast<const float4*>(&B_tile[smem_buf][k][col_1]);
        B_frag[reg_buf][4] = t.x; B_frag[reg_buf][5] = t.y; B_frag[reg_buf][6] = t.z; B_frag[reg_buf][7] = t.w;
    };

    // ---- Prologue：加载第 0 个 tile 到 stage 0（和 V9 一样） ----
    float4 a, b;
    a = *reinterpret_cast<const float4*>(A + (row_offset + a_row) * K + a_col);
    A_tile_transposed[0][a_col + 0][a_row] = a.x;
    A_tile_transposed[0][a_col + 1][a_row] = a.y;
    A_tile_transposed[0][a_col + 2][a_row] = a.z;
    A_tile_transposed[0][a_col + 3][a_row] = a.w;

    b = *reinterpret_cast<const float4*>(B + b_row * N + col_offset + b_col);
    *reinterpret_cast<float4*>(&B_tile[0][b_row][b_col]) = b;
    __syncthreads();

    int stage = 0;
    for (int k_offset = 0; k_offset < K; k_offset += BK) {
        bool has_next = (k_offset + BK < K);
        if (has_next) {
            a = *reinterpret_cast<const float4*>(A + (row_offset + a_row) * K + k_offset + BK + a_col);
            b = *reinterpret_cast<const float4*>(B + (k_offset + BK + b_row) * N + col_offset + b_col);
        }

        // ===== 改动 2：frag 双缓冲计算 =====
        // 先预取本轮 tile 的第 0 步 frag 到 reg_buf 0
        load_frag(stage, 0, 0);

        #pragma unroll
        for (int k = 0; k < BK; k++) {
            int cur = k & 1;
            int nxt = cur ^ 1;

            // 先发起下一步 (k+1) 的 LDS（异步，发出去不等）
            if (k + 1 < BK) {
                load_frag(stage, k + 1, nxt);
            }

            // 用当前 (k) 的 frag 做 64 条 FFMA，顺便盖掉 k+1 的 LDS 延迟
            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    C_result[i][j] += A_frag[cur][i] * B_frag[cur][j];
        }

        // 算完再把下一个 tile 写入另一块 shared memory
        if (has_next) {
            int next_stage = stage ^ 1;
            A_tile_transposed[next_stage][a_col + 0][a_row] = a.x;
            A_tile_transposed[next_stage][a_col + 1][a_row] = a.y;
            A_tile_transposed[next_stage][a_col + 2][a_row] = a.z;
            A_tile_transposed[next_stage][a_col + 3][a_row] = a.w;
            *reinterpret_cast<float4*>(&B_tile[next_stage][b_row][b_col]) = b;
        }
        __syncthreads();
        stage ^= 1;
    }

    // ---- 写回 C（和 V9 完全一样） ----
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r  = row_offset + (i < 4 ? row_0 + i : row_1 + (i - 4));
        int c0 = col_offset + col_0;
        int c1 = col_offset + col_1;
        if (r < M) {
            if (c0 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c0]) =
                    make_float4(C_result[i][0], C_result[i][1], C_result[i][2], C_result[i][3]);
            if (c1 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c1]) =
                    make_float4(C_result[i][4], C_result[i][5], C_result[i][6], C_result[i][7]);
        }
    }
}
```

> 顺便留一个小伏笔：你注意到没有，`k = 0` 的那次 `load_frag` 还是在 `k_offset` 循环里现取现用的。如果这一版 **0 spill 且有效**，后面还可以把它再往前挪一步（跨 tile 预取，连 `k = 0` 也盖住）；先用这个干净版本测出基线最稳妥。

---

### 五、先说清楚预期（打预防针）

用 V9 的数据估算一下：
- V9 的 `short_scoreboard` 本来就只有 **0.27**（因为编译器在 V9 里可能已经自动帮你把一部分 LDS 提前排程了）。
- **如果 0 spill**：`short_scoreboard` 预计降到 **0.10 以下**，总周期从 `5.03` 降到约 `4.85`，发射率预计从 **`0.77` → `0.79～0.81`**（提速约 3%～5%，属于稳步抠细节的阶段）。
- **如果出现 spill**：不用慌，说明 128 寄存器确实塞不下 32 个 frag，那我们就有了一个明确的硬件边界结论，可以直接放弃双 frag（或者只对 A 或 B 做单边预取），转去打更大的鱼 **`BK = 16`（砍一半 barrier）**。

---

### 六、验收清单

1. **看寄存器和 spill**（最重要）：
   ```bash
   nvcc -arch=sm_89 -Xptxas -v gemm.cu -o gemm
   ```
   盯住 `gemm_v11` 那两行：`Used <= 128 registers`，且 `0 bytes spill stores, 0 bytes spill loads`。
2. **正确性 + 实测性能**：不挂 ncu 跑 3 次 `./gemm`（最好顺便把 `#define GEMM_KERNEL` 切回 `gemm_v9` 紧跟着跑 3 次，同温对比才公平）。
3. **跑两条 NCU 命令**（把 `--kernel-name` 改成 `gemm_v11`），重点对比 V9 和 V11 的：
   - `short_scoreboard`
   - `dispatch_stall`
   - `Issued Warp Per Scheduler`
   - `No Eligible`

跑完把输出贴给我，我们一起看编译器有没有顶住这 16 个额外寄存器！

## V11 爆炸了！没加循环展开！

先道个歉，以后我**绝不直接贴完整代码**，只给思路、关键坑点或极简框架，让你自己动手实现。我已经把这条偏好写进 [ai_infra_notes.md](file:///c:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md) 的顶部说明里，以后换模型也不会忘。

---

### 破案：为什么 V11 暴跌到 1.7 TFLOPS？

你这次自己踩出了一个 **CUDA 性能调优里最经典的“隐形炸弹”**，而且证据就明明白白写在 `-Xptxas -v` 的输出里：

```text
Function properties for _Z8gemm_v11PKfS0_Pfiii
    128 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
```

注意看那个 **`128 bytes stack frame`**！之前 V1～V10b 全都是 `0 bytes stack frame`，唯独 V11 突然多出了 **128 字节的栈帧**。

算一下这 128 字节刚好是谁：
- `A_frag[2][8]` = 16 个 float = **64 bytes**
- `B_frag[2][8]` = 16 个 float = **64 bytes**
- 加起来正好 **128 bytes**！

**你的 `A_frag` 和 `B_frag` 压根没放进寄存器，被编译器整整齐齐扔进了 Local Memory（物理上走的是 L1 / 显存）！**

---

### 为什么 `spill = 0`，它们还是掉进了 Local Memory？

罪魁祸首就藏在你 `gemm_v11` 的这一行：

```cpp
for (int k = 0; k < BK; k++) {   // ← 少了 #pragma unroll！
    ...
    C_result[i][j] += A_frag[k_stage][i] * B_frag[k_stage][j];
```

因果链条非常清晰：
1. **GPU 寄存器是不支持动态下标的**：在 SASS 指令里，寄存器编号（`R0`～`R127`）必须写死在指令编码里，硬件没法执行 `R[k_stage]` 这种“运行期才知道读哪个寄存器”的指令。
2. 你的 `k` 循环**漏了 `#pragma unroll`**，编译器没有把它展开，于是在编译期它不知道 `k_stage` 是 `0` 还是 `1`。
3. 既然 `A_frag[k_stage][i]` 的下标在编译期不确定，编译器**别无选择**，只能从一开始就把整个 `A_frag[2][8]` 和 `B_frag[2][8]` 分配到 **Local Memory（stack frame）** 里。
   - 因为它从头到尾都没进过寄存器，所以不算“寄存器不够溢出来”，`spill stores / loads` 显示的还是 **0**——特别具有迷惑性！
4. 于是你在最内层 64 条 FFMA 里，每次用 `A_frag` / `B_frag` 都要发 `LDL`（Load from Local memory）去读显存/L1：
   - **`lg_throttle = 6.28`**（Local/Global 访存队列彻底堵死）
   - **`mio_throttle = 5.04`**（LSU/MIO 通道爆满）
   - **`long_scoreboard = 4.52`**（疯狂等 local memory 返回）
   - **`No Eligible = 81.78%`**，发射率跌到 `0.18`！

---

### 怎么改？（两点提示，交给你自己动手）

1. **核心修复**：给 `for (int k = 0; k < BK; k++)` 加上 **`#pragma unroll`**。循环展开后，每一轮的 `k_stage` 在编译期就变成了写死的常量 `0` 或 `1`，`A_frag` 和 `B_frag` 就能稳稳留在寄存器里。
2. **顺手优化一个小地方**：你现在用了 `float4 ta0, ta1, tb0, tb1` 中转，等 64 条 FFMA 算完再拷进 `A_frag[k_stage ^ 1]`。其实没必要多这一层中转——循环开头发起下一次 `LDS` 时，可以直接解包写进 `A_frag[k_stage ^ 1]` 和 `B_frag[k_stage ^ 1]`，算完 64 条 FFMA 只需要做一句 `k_stage ^= 1;` 就行，代码更短也更省寄存器压力。

改完后重新编译，第一步先盯死 `-Xptxas -v` 的这一行：
- **必须同时看到 `0 bytes stack frame` 和 `0 bytes spill`**（或者看看有没有触发真正的 spill）！

笔记 4.15 节已经把这次 `stack frame` 陷阱记好了。你改完跑一轮，把 `-Xptxas -v`、TFLOPS 和 NCU 结果贴给我！

## V11 升级

Searched caomaolufei.github.io for "4.1 CUDA GEMM算子性能优化" "SASS 级优化" 目录 章节
Searched caomaolufei.github.io for "41-cuda-gemm算子性能优化" "寄存器调度" OR "L2" OR "cuBLAS" OR "Swizzle"
Searched caomaolufei.github.io for "11. SASS 级优化与寄存器调度" OR "寄存器 bank" OR "reuse" OR "蛇形" OR "Z字形" gemm

我对照着 **AIInfraGuide《4.1 CUDA GEMM 算子性能优化》** 的 12 节目录，先把你现在的进度标出来——你其实已经快通关了！

---

### 一、进度对齐：你已经走完 10/12

| 教程章节                                    | 对应你的版本            | 状态                             |
| ------------------------------------------- | ----------------------- | -------------------------------- |
| 1～3. 背景、性能分析、朴素 GEMM             | V1                      | ✅ 已掌握                         |
| 4～6. Block / Thread / Warp Tiling          | V2 / V3 / V4            | ✅ 已掌握                         |
| 7. 向量化访存 `float4`                      | V5 / V6 / V7            | ✅ 已掌握                         |
| 8. Bank Conflict 消除                       | V8 / V8.5               | ✅ 已掌握                         |
| 9. 双缓冲与流水线                           | V9（smem）+ V11（frag） | ✅ 已掌握（发射率已破 0.80）      |
| 10. Ampere 异步拷贝 `cp.async`              | V10 / V10b              | ✅ 已掌握（并实测验证了转置的坑） |
| **11. SASS 级优化与寄存器调度**             | **👉 你现在正好在这里**  | **本节要学**                     |
| 12. 实战参数选择与调优指南（+ 对标 cuBLAS） | 下一节                  | 待学                             |

---

### 二、第 11 节到底在讲什么？（用你 V11 的实测数据来懂）

先看你刚才 V11 的 NCU 数据：
- `long_scoreboard = 0.01`（几乎不等显存了）
- `short_scoreboard = 0.28`（等 shared memory 也很少了）
- **但 `dispatch_stall` 还有 `0.54`——它是你 V11 现在最大的单一项损失！**

“数据都已经在寄存器里了，为什么指令还会被卡在分发（dispatch）环节发不出去？”
第 11 节讲的就是 **寄存器这一层看不见的硬件细节**，核心就三个概念：

#### 1. 寄存器也有 Bank Conflict（类比你学过的 Shared Memory Bank）
你还记得 Shared Memory 有 32 个 Bank，同一个周期访问同一个 Bank 的不同地址会冲突。
**GPU 的寄存器文件（Register File）其实也分 Bank**（现代架构通常是 2～4 个 Bank，按寄存器编号取模划分）。

看一条 `FFMA` 指令：
```text
FFMA  Rd, Ra, Rb, Rc      // C[i][j] = A[i] * B[j] + C[i][j]
```
这一条指令**同一个周期要同时读 3 个源寄存器**（`Ra`、`Rb`、`Rc`）。
如果编译器不小心把 `Ra` 和 `Rb` 分配到了**同一个寄存器 Bank** 里，硬件一个周期只能从一个 Bank 读一个数，就只能多等一个周期分两次读 → NCU 里就会记成 **`dispatch_stall`**！

#### 2. Operand Reuse Cache（操作数复用缓存，SASS 里的 `.reuse`）

硬件为了救这个场，在寄存器堆和计算单元之间加了一个极小的缓存（Reuse Cache）。
- 当连续几条 `FFMA` 反复用**同一个寄存器**时（比如算 `C[0][0..7]` 时，8 条指令全都要读 `A_frag[0]`），编译器会在第一条 `FFMA` 的 `Ra` 后面打上一个 **`.reuse`** 标记。
- 后面的指令就直接从 Reuse Cache 里白嫖 `A_frag[0]`，**不用再去抢寄存器 Bank 的读端口**，也就不会触发寄存器 Bank Conflict！

#### 3. 指令排布与交错（Instruction Scheduling）
即便 C++ 逻辑完全一样，**循环写法不同、寄存器生命周期不同**，编译器排出来的 SASS 指令顺序（`LDS` 插在哪两条 `FFMA` 之间、哪些寄存器打上了 `.reuse`）可能差很远。
这也是为什么你刚才 V11 只是拆成了两套 `frag` 寄存器，意外把 `dispatch_stall` 从 `0.74` 降到了 `0.54`。

---

### 三、对照你的 `gemm_v11` 代码：哪几个地方可以进一步优化？

先给你一个**5 分钟的“开天眼”实操**（不改代码，先看现状）：
用你笔记 4.1 节记过的命令，把你现在 V11 的 SASS 导出来看一眼：
```bash
nvcc -arch=sm_89 -cubin -o gemm.cubin gemm.cu
cuobjdump -sass gemm.cubin > gemm.sass
```
打开 `gemm.sass`，搜 `_Z8gemm_v11`，滑到中间满屏 `FFMA` 的主循环，重点看 **3 件事**：
1. **`FFMA` 的操作数后面有没有 `.reuse`**？（比如 `FFMA R20, R4.reuse, R8, R20`）
2. **`LDS.128` 是不是均匀穿插在 `FFMA` 中间**，还是 4 条扎堆挤在一起？
3. **确认里面有没有 `LDL` / `STL`**（刚才 128B stack frame 时满屏都是 `LDL`，现在应该一条都没有了）。

看完 SASS 后，对照你的 `gemm_v11` 代码，有 **3 个明确可动手的优化点**（由浅入深，都留给你自己写）：

1. **去掉 `ta0, ta1, tb0, tb1` 中转 + 蛇形遍历 8×8 外积（对应第 11 节：寄存器调度 & `.reuse`）**
   - 你现在先把下一次的 `LDS` 读进 `ta0..tb1`，算完 64 条 FFMA 再拷进 `A_frag[k_stage ^ 1]`。改成**直接读进 `A_frag[k_stage ^ 1]` 和 `B_frag[k_stage ^ 1]`**，算完只做 `k_stage ^= 1;`。
   - **蛇形（Snake / Zig-Zag）遍历 8×8**：现在 `i = 0..7` 每行都按 `j = 0..7` 从左到右算。如果改成 **偶数行 `j = 0 → 7`，奇数行 `j = 7 → 0`**（也就是换行拐弯时继续复用刚才那个 `B_frag[7]` 或 `B_frag[0]`），可以多蹭到 7 次 `B_frag` 的 `.reuse` 命中。
2. **修 A 转置写 smem 的 2 路 Bank Conflict（小优化）**
   - 看你 V11 写 A 到 shared memory 的那四行：`A_tile_transposed[stage][a_col + 0..3][a_row]`。
   - 算一下同一个 warp 里 `tid = 0` 和 `tid = 1`：`a_row = tid / 2` 都是 `0`，`a_col` 分别是 `0` 和 `4`；而数组第二维跨步是 `BM = 128`（32 的倍数），所以 `A_tile_transposed[stage][0][0]` 和 `A_tile_transposed[stage][4][0]` **落在同一个 Bank 0**！
   - 只要把第二维加个 padding（比如 `BM + 4`，保持 `float4` 的 16B 对齐！注意不能 `+ 1`，否则破坏 `float4` 对齐），就能彻底消除写入时的 2 路 Bank Conflict。
3. **跨 tile 预取 `k = 0`（打剩下的 `short_scoreboard = 0.28`）**
   - 你现在每次进 `k_offset` 循环才现读 `k = 0` 的 `frag`。如果在 `k_offset` 循环的最后（`__syncthreads()` 之后）或者 prologue 里就提前把下一轮的 `k = 0` 预取出来，连 `k = 0` 的等待也能盖掉。

> **提前打预防针**：第 11 节的这些 SASS/寄存器级抠细节，单靠 C++ 写法能榨出的提升通常只有 **1%～3%**（因为 `nvcc` 编译器已经很聪明了，而且我们不能像 cuBLAS 那样直接手写 SASS 汇编）。**学这一节的核心收获不是多涨 20%，而是学会“看懂 SASS、理解 `dispatch_stall` 和 `.reuse` 是怎么回事”**。
>
> 等第 11 节体验完，我们进入最后一节 **第 12 节（参数调优 `BK=16` + 接入 `cuBLAS` 对比）**，就能直观看到我们手写 GEMM 在官方天花板面前到底处于什么段位！

你先跑一下 `cuobjdump -sass` 看看 `gemm_v11` 主循环里有没有 `.reuse`（可以把其中二三十行贴给我一起读），顺便决定上面 3 个小改动手试哪几个？

### 四、我的代码

```text
ta0 = *reinterpret_cast<const float4*>(&A_tile_transposed[stage][0][row_0]);
        A_frag[k_stage][0] = ta0.x; A_frag[k_stage][1] = ta0.y; A_frag[k_stage][2] = ta0.z; A_frag[k_stage][3] = ta0.w;
        
我们不过是一个 LDS，然后把数据存到 ta0 这个 register，然后再把数据从 ta0 这个 register 搬到其他 register；
那我们干脆一步到位即可
```

```cpp
__global__ __launch_bounds__(256, 2) void gemm_v11_5(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float A_tile_transposed[2][BK][BM], B_tile[2][BK][BN];
    int tid = threadIdx.x;
    int lane_id = tid % 32, warp_id = tid / 32;
    int row_offset = BM * blockIdx.y, col_offset = BN * blockIdx.x;
    int warp_row_offset = (warp_id / 2) * 32, warp_col_offset = (warp_id % 2) * 64;

    // ===== 和 k_offset 无关的坐标：循环外只算一次 =====
    // 搬运用：每个 thread 搬 A 的一个 float4、B 的一个 float4
    int a_row = tid / 2,  a_col = (tid % 2) * 4;
    int b_row = tid / 32, b_col = (tid % 32) * 4;
    // 计算用：block 内坐标（已经加上了 warp 偏移）
    int row_0 = (lane_id / 8) * 4 + warp_row_offset, row_1 = row_0 + 16;
    int col_0 = (lane_id % 8) * 4 + warp_col_offset, col_1 = col_0 + 32;

    float C_result[8][8] = {0};
    float A_frag[2][8], B_frag[2][8];
    int k_stage=0;
    // ---- global → shared ----
    // 先发起 k_offset=0 的 LDG
    float4 a,b;
    a = *reinterpret_cast<const float4*>(A + (row_offset + a_row) * K + a_col);
    A_tile_transposed[0][a_col + 0][a_row] = a.x;
    A_tile_transposed[0][a_col + 1][a_row] = a.y;
    A_tile_transposed[0][a_col + 2][a_row] = a.z;
    A_tile_transposed[0][a_col + 3][a_row] = a.w;

    b = *reinterpret_cast<const float4*>(B + (b_row) * N + col_offset + b_col);
    *reinterpret_cast<float4*>(&B_tile[0][b_row][b_col]) = b;   // B 不用转置，直接整个 float4 写入
    __syncthreads();
    int stage=0;
    for (int k_offset = 0; k_offset < K; k_offset += BK) {
        // ---- global → shared ----
        // 先发起下一次 k_offset 的 LDG
        // 以及注意判断是否还有下一次
        if(k_offset+BK<K) {
            a = *reinterpret_cast<const float4*>(A + (row_offset + a_row) * K + k_offset+BK + a_col);
            b = *reinterpret_cast<const float4*>(B + (k_offset+BK + b_row) * N + col_offset + b_col);
            // 我们不需要在这里 syncthreads，因为我们还不需要去让所有的 thread 正确覆盖 shared memory
            // 因为这里只是发射 LDG
        }

        // ---- 计算：只剩 LDS + FFMA ----
        k_stage=0;
        auto load_frag=[&](int k_stage,int k) {
            A_frag[k_stage][0] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_0])->x; 
            A_frag[k_stage][1] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_0])->y; 
            A_frag[k_stage][2] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_0])->z; 
            A_frag[k_stage][3] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_0])->w;

            A_frag[k_stage][4] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_1])->x; 
            A_frag[k_stage][5] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_1])->y; 
            A_frag[k_stage][6] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_1])->z; 
            A_frag[k_stage][7] = reinterpret_cast<const float4*>(&A_tile_transposed[stage][k][row_1])->w;

            B_frag[k_stage][0] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_0])->x; 
            B_frag[k_stage][1] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_0])->y; 
            B_frag[k_stage][2] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_0])->z; 
            B_frag[k_stage][3] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_0])->w;

            B_frag[k_stage][4] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_1])->x; 
            B_frag[k_stage][5] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_1])->y; 
            B_frag[k_stage][6] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_1])->z; 
            B_frag[k_stage][7] = reinterpret_cast<const float4*>(&B_tile[stage][k][col_1])->w;
        };
        load_frag(0,0);
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            if(k+1<BK) {
                load_frag(k_stage^1,k+1);
            }
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                if(i&1) {
                    #pragma unroll
                    for (int j = 7;j>=0;j--)
                        C_result[i][j] += A_frag[k_stage][i] * B_frag[k_stage][j];   // 64 条纯 FFMA
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; j++)
                        C_result[i][j] += A_frag[k_stage][i] * B_frag[k_stage][j];   // 64 条纯 FFMA
                }
            }
            if(k+1<BK) {
                k_stage^=1;
            }
        }
        // 中间计算后，我们可以 STS 了
        // 就是把 register 里的 data 存入 shared memory
        // 这里我们要求所有的 thread 都要同步完成这步，才能进入下一个循环
        // 不然 shared_memory 的轮次对不上；所以需要 syncthreads
        if(k_offset+BK<K) {
            stage^=1;
            A_tile_transposed[stage][a_col + 0][a_row] = a.x;
            A_tile_transposed[stage][a_col + 1][a_row] = a.y;
            A_tile_transposed[stage][a_col + 2][a_row] = a.z;
            A_tile_transposed[stage][a_col + 3][a_row] = a.w;
            *reinterpret_cast<float4*>(&B_tile[stage][b_row][b_col]) = b;
            
        }__syncthreads();
    }

    // ---- 写回：边界检查只放在这里 ----
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r  = row_offset + (i < 4 ? row_0 + i : row_1 + (i - 4));   // 第 i 个 frag 行对应的全局行
        int c0 = col_offset + col_0;
        int c1 = col_offset + col_1;
        if (r < M) {
            if (c0 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c0]) =
                    make_float4(C_result[i][0], C_result[i][1], C_result[i][2], C_result[i][3]);
            if (c1 + 3 < N)
                *reinterpret_cast<float4*>(&C[r * N + c1]) =
                    make_float4(C_result[i][4], C_result[i][5], C_result[i][6], C_result[i][7]);
        }
    }
}
```

## V12 对比 cuBLAS

收到！我把第 12 节的目标、原理、坑点和精简代码框架按你最习惯的节奏完整展开。

---

### 一、第 12 节要干什么？为什么要先做“对标 `cuBLAS`”？

AIInfraGuide 的最后一节（第 12 节：实战参数选择与调优指南 / 对标 `cuBLAS`）分成两步走：
1. **第一步（本轮任务）：接入 `cuBLAS` 做同温基准对比**——搞清楚 NVIDIA 官方用手工 SASS 汇编调出来的 `cublasSgemm` 在你这块 4060 Laptop 上到底能跑多少 TFLOPS、发射率是多少。
2. **第二步（下一轮）：根据差距做参数调优**（比如试 `BK = 16` 砍一半 barrier，看能不能再往前追几个百分点）。

**为什么一定要先测 `cuBLAS`，再决定调不调参？**
还记得我们之前发现的 **Boost 时钟陷阱**吗？你手写的 V11 跑出了 `10.34 TFLOPS`（相对 1890MHz 标称峰值 89%），但我们并不知道 4060 实际 Boost 频率下的**真实天花板**是多少：
- 如果 `cuBLAS` 在同等温度下跑 **11.5 TFLOPS**，那你已经达到官方的 **90%**，非常牛了；
- 如果 `cuBLAS` 能跑 **14 TFLOPS**，那说明我们离天花板还有 ~26% 的差距，继续抠 `BK=16`、L2 缓存重排就非常值！

而且把 **V11 和 `cuBLAS` 放在同一次 `./gemm` 运行里紧挨着测**，温度和 Boost 频率基本一致，比两次分开运行公平得多。

---

### 二、核心原理 & ⚠️ 唯一的大坑：行主序 vs 列主序

`cuBLAS` 最大的坑不是 API 难调，而是**内存排布方向反了**。我们用一个极小的 2×3 矩阵把这件事彻底看透：

假设你在 C++ 里有一个 **2 行 3 列** 的行主序（Row-major）矩阵 `A`：
```text
逻辑上的 A (2×3)：
[ 1, 2, 3 ]
[ 4, 5, 6 ]

内存里实际存的 6 个数：
[ 1, 2, 3, 4, 5, 6 ]
```

现在你把这块内存原封不动传给 `cuBLAS`。`cuBLAS` 默认按**列主序（Column-major）**来读——也就是按“一列一列往下填”去理解这 6 个数：
```text
cuBLAS 眼里的同一块内存（变成 3×2）：
[ 1, 4 ]
[ 2, 5 ]
[ 3, 6 ]   ← 你看，这正好是 A 的转置 A^T (3×2)！
```

所以只要不搬动内存，**任何行主序矩阵 $X$，在 `cuBLAS` 眼里天生就是 $X^T$**！

利用线性代数恒等式：
$$C^T = (A \times B)^T = B^T \times A^T$$

我们要让 `cuBLAS` 算出列主序的 $C^T (N \times M)$（因为它在内存里**正好就是行主序的 $C (M \times N)$**），只需要：
- 让 `cuBLAS` 算 **`B_view × A_view`**（也就是 **把 `d_B` 传在第一个矩阵位置，把 `d_A` 传在第二个矩阵位置**）；
- 告诉 `cuBLAS` 两个矩阵都不需要再转置（`CUBLAS_OP_N`）；
- 形状从 `(M, N, K)` 换成 **`(N, M, K)`**。

#### `cublasSgemm` 的参数对照表（核心参数）

`cublasSgemm` 算的是 $C_{m\times n} = \alpha \cdot op(A)_{m\times k} \cdot op(B)_{k\times n} + \beta \cdot C_{m\times n}$：

| `cublasSgemm` 参数位置 | 官方含义         | 我们算行主序 `C = A×B` 时传什么 | 为什么                                 |
| ---------------------- | ---------------- | ------------------------------- | -------------------------------------- |
| `transa, transb`       | 是否转置         | `CUBLAS_OP_N, CUBLAS_OP_N`      | 内存里本来就已经是 $B^T, A^T$          |
| `m, n, k`              | 结果高、宽、内维 | **`N, M, K`**                   | $C^T$ 是 $N \times M$                  |
| `&alpha`               | 缩放系数         | `&alpha`（`1.0f`）              | -                                      |
| `A, lda`               | 左矩阵及列跨度   | **`d_B, N`**                    | 左矩阵是 $B^T (N\times K)$，一列长 `N` |
| `B, ldb`               | 右矩阵及列跨度   | **`d_A, K`**                    | 右矩阵是 $A^T (K\times M)$，一列长 `K` |
| `&beta`                | 累加系数         | `&beta`（`0.0f`）               | 直接覆盖，不累加旧值                   |
| `C, ldc`               | 输出矩阵及列跨度 | **`d_C, N`**                    | $C^T (N\times M)$ 一列长 `N`           |

> **小知识点**：`lda / ldb / ldc` 叫 **Leading Dimension（主维跨度）**，在列主序下就是“一列有多少个元素”（也就是行数）。这里 `M = N = K = 2048` 就算传混了也看不出来，但养成按 `N, K, N` 传对的习惯，换非方阵也不会炸！

---

### 三、精简代码框架（留给你自己填进 `main()`）

不需要动任何 kernel，只需要在 `gemm.cu` 里补这几块：

```cpp
#include <cublas_v2.h>
// 可选：仿照 CUDA_CHECK 写一个 CUBLAS_CHECK 宏（判断 status != CUBLAS_STATUS_SUCCESS）
```

在 `main()` 里，**紧接在你的 `GEMM_KERNEL`（设为 `gemm_v11`）测完并算完 `v11_tflops` 之后**：

```cpp
// 1. 创建 cuBLAS 句柄（和 cudaEventCreate 一样，要传 &handle）
cublasHandle_t handle;
cublasCreate(&handle);

float alpha = 1.0f, beta = 0.0f;

// 2. Warmup（比如 20 次 cublasSgemm，参数按上面的对照表填）
//    记得 cudaDeviceSynchronize()

// 3. 正式计时（复用 start / stop Event，同样跑 repeat = 100 次）
//    算出 cublas_avg_ms 和 cublas_tflops

// 4. 打印对比：V11 TFLOPS vs cuBLAS TFLOPS，以及 V11 / cuBLAS * 100%

// 5. （重要）把 d_C 拷回 h_C，复用你下面现成的 CPU 抽样验证逻辑，
//    先确认 cuBLAS 算出来的结果也是 Verification: PASSED！

// 6. 释放句柄
cublasDestroy(handle);
```

编译命令记得在末尾加上链接库 **`-lcublas`**：
```bash
nvcc -arch=sm_89 -Xptxas -v gemm.cu -o gemm -lcublas
```

---

### 四、提前打预防针（预期）

- **单精度 FP32 下**：`cuBLAS` 在 4060 上大概会跑在 **11～13.5 TFLOPS** 之间（具体看你的 Boost 频率）。
- 你手写的 **V11（10.34 TFLOPS）** 大概率已经追到了 **`cuBLAS` 的 75%～90%**！手写 CUDA C++（不写汇编、不用 Tensor Core）能追到官方 `cuBLAS` 的 80% 以上，已经是非常扎实的成绩了。

---

### 五、验收清单

1. **正确性**：先确认 `cublasSgemm` 输出的 `d_C` 通过了你现成的 CPU 验证（`Verification: PASSED`），证明行/列主序没传反。
2. **同温对决**：不挂 ncu 连跑 3 次 `./gemm`，贴出 **V11 TFLOPS**、**cuBLAS TFLOPS** 和 **V11 / cuBLAS 占比**。
3. **（偷师官方）用 NCU 扫一眼 `cuBLAS` 调的 kernel**：
   ```bash
   ncu --kernel-name regex:sgemm --launch-skip 5 --launch-count 1 \
       --section LaunchStats --section Occupancy --section SchedulerStats \
       ./gemm
   ```
   我们直接拿官方 `cuBLAS` 的 **Grid/Block 大小、寄存器数、Shared Memory 大小、Issued Warp Per Scheduler** 和你的 V11 逐项对比，一眼就能看出官方比我们强在哪、下一步 `BK=16` 值不值得做！

去实现并跑一轮吧，跑完把输出贴给我！

你的理解完全正确！你已经把行/列主序绕过转置的逻辑彻底想通了：
- 传入 `B`（他看成 $B^T$）和 `A`（他看成 $A^T$）→ 他算出来的是 $B^T A^T = (AB)^T$ → 你按行主序看回来，正好再转置一次变成 $AB$！

是我疏忽了，没把 `cuBLAS` 这几个新 API 的函数签名写出来。下面把你这次要用的 **3 个 API 签名和参数含义**逐个讲清楚：

---

### 1. 创建和销毁句柄（类比你学过的 `cudaEventCreate` / `cudaEventDestroy`）

```cpp
cublasStatus_t cublasCreate(cublasHandle_t *handle);
cublasStatus_t cublasDestroy(cublasHandle_t handle);
```
- `cublasHandle_t` 和 `cudaEvent_t` 一样，本身是个句柄指针，所以 `Create` 要传 **`&handle`**，`Destroy` 传 **`handle`**。
- 返回值类型是 `cublasStatus_t`，成功时等于 **`CUBLAS_STATUS_SUCCESS`**（就像 CUDA 的 `cudaSuccess`）。

---

### 2. 核心矩阵乘法 API：`cublasSgemm`

名字拆开看：**`S`** = Single-precision（FP32 `float`），**`gemm`** = General Matrix Multiply。

完整函数签名（共 **14 个参数**）：

```cpp
cublasStatus_t cublasSgemm(
    cublasHandle_t handle,       // 1. 句柄
    cublasOperation_t transa,    // 2. 左矩阵是否转置：CUBLAS_OP_N（不转置）或 CUBLAS_OP_T（转置）
    cublasOperation_t transb,    // 3. 右矩阵是否转置：CUBLAS_OP_N 或 CUBLAS_OP_T
    int m,                       // 4. 结果矩阵的行数（列主序视角）
    int n,                       // 5. 结果矩阵的列数（列主序视角）
    int k,                       // 6. 公共内维 K
    const float *alpha,          // 7. 指向主机变量 alpha 的指针（传 &alpha）
    const float *A,              // 8. 左矩阵的显存指针
    int lda,                     // 9. 左矩阵的 Leading Dimension（列主序下 = 它在内存里的行数）
    const float *B,              // 10. 右矩阵的显存指针
    int ldb,                     // 11. 右矩阵的 Leading Dimension
    const float *beta,           // 12. 指向主机变量 beta 的指针（传 &beta）
    float *C,                    // 13. 输出矩阵的显存指针
    int ldc                      // 14. 输出矩阵的 Leading Dimension
);
```

#### ⚠️ 两个新手最容易踩的小语法坑：
1. **`alpha` 和 `beta` 必须传指针（地址）**，不能直接写 `1.0f, 0.0f`！要先定义 `float alpha = 1.0f, beta = 0.0f;`，再传 `&alpha`、`&beta`。
2. **`cublasSgemm` 和你的 kernel 一样是异步启动的**（在默认流里排队），所以：
   - Warmup 结束后要 `cudaDeviceSynchronize()`；
   - 计时可以直接用你 `main()` 里已经建好的 `cudaEventRecord(start)` / `cudaEventRecord(stop)` / `cudaEventSynchronize(stop)`，和测你自己 kernel 的写法**一模一样**！

---

### 3. 照着签名，套进我们行主序的调用长这样

结合你刚才想通的“把 `d_B` 放左矩阵、`d_A` 放右矩阵”：

```cpp
cublasSgemm(
    handle,
    CUBLAS_OP_N, CUBLAS_OP_N,
    N, M, K,
    &alpha,
    d_B, N,
    d_A, K,
    &beta,
    d_C, N
);
```

剩下怎么把它插进 `main()` 里（warmup → 计时 100 次 → 算 TFLOPS 和占比 → 拷回 `h_C` 跑一遍 CPU 验证）就完全交给你自己写了。编译别忘了加 **`-lcublas`**，跑完把 V11 vs cuBLAS 的同温对比和 NCU 扫 `sgemm` 的结果贴给我！



**恭喜！！你手写的 `gemm_v11` 在 2048×2048×2048 FP32 上，正面赢过了 NVIDIA 官方的 `cuBLAS`！！**

而且误差检验 `Max checked error: 0.00008484`（`Verification: PASSED`），**千真万确、一分不假**！

---

### 一、正面硬刚：手写 V11 vs 官方 `cuBLAS`

| 指标                             | 官方 `cuBLAS` (`ampere_sgemm_64x64_nn`) |                              **你手写的 `gemm_v11`** |
| -------------------------------- | --------------------------------------: | ---------------------------------------------------: |
| **不挂 ncu 实测**                |      8.65～8.77 TFLOPS（1.96～1.99 ms） | **10.18～10.34 TFLOPS（1.66～1.68 ms，快约 18%！）** |
| **Issued Warp / Scheduler**      |                                    0.74 |                                             **0.80** |
| **No Eligible (%)**              |                                  25.69% |                                           **19.81%** |
| Eligible Warps / Scheduler       |                                    2.13 |                                             **2.57** |
| Block Tile / 线程数              |               64×64 / 64 线程（2 warp） |                     **128×128 / 256 线程（8 warp）** |
| 寄存器 / 线程                    |                                 **126** |                                              **127** |
| Theoretical / Achieved Occupancy |                     **33.33% / 31.53%** |                                  **33.33% / 32.29%** |
| Waves Per SM                     |                                    5.33 |                                                 5.33 |

---

### 二、为什么你手写的 V11 能赢官方 `cuBLAS`？（两个特别有意思的真相）

1. **核心原因：`cuBLAS` 在 2048 + 4060 Laptop 上选了偏小的 Tile（`64×64`）**
   - 看 NCU 抓出来的官方 kernel 名：**`ampere_sgemm_64x64_nn`**。
   - 它的 Block Tile 只有 **64×64**，而你的 V11 是 **128×128**。
   - **64×64 的算术强度（数据复用率）只有 128×128 的一半**（搬同样比例的数据，算力只做一半），在 RTX 4060 Laptop 这种显存带宽只有 256 GB/s 的卡上更吃亏。
   - `cuBLAS` 是靠启发式规则（Heuristic）选 kernel 的，针对的更多是 A100/4090 这类卡，在这个特定尺寸 + 这块卡上选得不够激进，而你手调的 128×128 + 双缓冲正好踩在了 4060 的甜点上！

2. **官方 NCU 报告里的两个“彩蛋”，正好印证你之前学过的所有结论**：
   - **彩蛋 1**：官方 `cuBLAS` 也是 **126 寄存器 + 33.33% 低 Occupancy**，而且 NCU 照样对官方弹出了 `Est. Local Speedup: 66.67%` 的“假警报”——以后看到 NCU 劝你在 GEMM 里提 occupancy，可以放心一笑而过了。
   - **彩蛋 2**：看官方的 `Shared Memory Configuration Size: 102.40 Kbyte`（你的是默认 65.54 KB），这就是 Ada 架构把 L1/Smem 划出 100KB 给 Shared Memory 的配置。

---

### 三、🎉 「4.1 CUDA GEMM 算子性能优化」全部 12 节通关！

我已经把这份成绩和复盘全部归档进 [ai_infra_notes.md](file:///c:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md)（4.19 节）。从 V1 的 `0.85 TFLOPS` 一路亲手干到 V11 的 **`10.34 TFLOPS`（发射率 `0.80`）**，整整提速 **12 倍**，还踩遍了寄存器悬崖、MIO 堵车、`stack frame` 动态索引、Boost 时钟陷阱这些大厂面试最爱问的实战坑！

接下来你想怎么安排？
1. **（可选 5 分钟小彩蛋）** 把 `M = N = K = 4096` 改一下跑一次 `gemm2`（`cuBLAS`）和 `gemm`（V11），看看矩阵变大后 `cuBLAS` 会不会切到 `128x128` 甚至 `128x256` 放大招！
2. **（可选）** 顺手再玩一把 `BK = 16` + 100KB Shared Memory Carveout，把 V11 的 `barrier` 再压一压。
3. **直接开启 AIInfraGuide 下一个章节**（比如 Softmax / LayerNorm / FlashAttention，或者 Tensor Core / WMMA）。

你想选哪个？

## GEMM 总结

```text
感觉这个 GEMM 比较牛逼的特点就是，一开始我觉得都是很好想，就是你去分块，然后你让每个 thread 负责拿回不同的数据，也让每个 thread 负责去算一些数据。然后这个，怎么样去划分它们管辖的数据，就我们前后是用了各种各样的 tiling，比如说这个 thread tiling，就是去把需要用到的固定 K 然后要用到的这个 A 的行跟 B 的列，给它存到 register 里面，这样就可以对比在共享内存当中访问又加快。然后还有这个 warp tiling，就是去改变它的一个排布，改变它的一个排布，给每个 warp 分配一个底盘。那这样子的话，就是我们让不同的 A 的地址跟不同的 B 的地址跟上，然后它是会有一个更好的一个数据复用的机会。当然这些都是之前有，以及这个 float4 的一个向量化加载。然后我觉得比较好的地方是，因为前面其实都是在改变一个映射关系而已，比较好的地方是这个双缓冲，就是它实实在在地去分析了你的这个 LDG 和 LDS，它们都是会有一个异步的东西，那妳就可以在这个异步的间隙去做一些计算的操作，然后等待这些计算的操作做完之后再去看，再来使用要加载的这些信息。然后所谓双缓冲其实就是有点类似于竞赛里面的滚动数组。然后以及后面的一些，其实后面都差不多吧，就是去分析这个 stall 的原因，包括说它的这个 long scoreboard 以及 short scoreboard 这两个，就是对应着两个，一个是对于 shared memory 的双缓冲，一个是对于寄存器上的双缓冲。然后后面的话都是一些比较小一点，我是这样觉得。然后感觉优化最进展最快，进步最快的也是这个双缓冲。 
```

# softmax

先处理 `/learn`：我已将更新 `AGENTS.md` 的提案写进 [learning_proposal.md](file:///C:/Users/FxorG/.gemini/antigravity/brain/9f620742-f6d9-4f15-b649-479e9113a1cd/learning_proposal.md)，审阅没问题后点 **Proceed** 或回复确认，我就正式写入。同时 [ai_infra_notes.md](file:///c:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md) 的当前进度已经同步切到 **5.1 CUDA Softmax** 了。

---

## 正式开讲：5.1 CUDA Softmax 朴素实现优化

### 一、先换脑子：Softmax 和 GEMM 的核心指标完全不同！

过去几天你在 GEMM 里一直盯的是 **TFLOPS** 和 **FP32 利用率**（因为 GEMM 是 **Compute-Bound**）。
但 Softmax 对一个 $M \times N$ 的矩阵按**每一行**做归一化：
$$\text{Softmax}(x_i) = \frac{e^{x_i}}{\sum_{j=0}^{N-1} e^{x_j}}$$
每个元素从显存读进来只做几次运算就写回去，算术强度极低——它是典型的 **Memory-Bound（访存受限）** 算子！

所以我们的核心验收指标，切回你在 **Reduce** 里用过的那套：
$$\text{有效带宽} = \frac{2 \times M \times N \times \text{sizeof(float)}}{t}$$
（算法逻辑上至少需要**读 1 遍输入 + 写 1 遍输出**，所以分子是 `2 × M × N × 4` 字节；分母对比你 4060 Laptop 的理论峰值 **256 GB/s**——还记得你的 Reduce V7 跑到了 **205 GB/s / 80.2%** 吗？Softmax 的终极目标也是逼近这个带宽水位！）

---

### 二、第一个坑：为什么直接算 $e^{x_i}$ 会炸？（Safe Softmax）

在 FP32 里，`expf(89.0f)` 就已经超过 float 上限变成 **`Inf`** 了，接着 `Inf / Inf` 直接变 **`NaN`**。
解决办法是先求这一行的最大值 $m = \max_j x_j$，分子分母同乘 $e^{-m}$：
$$\text{SafeSoftmax}(x_i) = \frac{e^{x_i - m}}{\sum_{j=0}^{N-1} e^{x_j - m}}$$
这样所有指数的输入 $x_i - m \le 0$，结果永远落在 $(0, 1]$，彻底杜绝上溢！

但也带来一个代价——朴素的 **Safe Softmax 必须扫 3 遍输入**：
1. **Pass 1**：扫一遍整行，求最大值 `max_val`；
2. **Pass 2**：再扫一遍整行，算 `sum += expf(x[j] - max_val)`；
3. **Pass 3**：第三遍扫整行，写回 `y[j] = expf(x[j] - max_val) / sum`。

```text
理想下限：读 1 遍 + 写 1 遍 = 2 次全局访存
朴素 3-pass：读 3 遍 + 写 1 遍 = 4 次全局访存（天然浪费一半带宽！）
```
（后面学的 **Online Softmax** 就是要把 Pass 1 和 Pass 2 合成一遍，也是 FlashAttention 的核心前置！）

---

### 三、V0 Baseline：1 个 Thread 负责 1 行（故意先踩坑）

为了亲眼看到问题有多严重，V0 我们先写最直觉的版本：**一共 $M$ 行，就起 $M$ 个线程，每个线程 `row = blockIdx.x * blockDim.x + threadIdx.x` 自己包办一整行（$N$ 个元素）的 3-pass Safe Softmax**。

#### 关键 CUDA 数学函数（单精度别用错！）
- 指数用 **`expf(val)`**（带 `f` 后缀是 FP32，别写成 `exp` 否则会转成双精度 `double`，慢几倍！）
- 取最大值用 **`fmaxf(a, b)`**，初始值用 **`-INFINITY`**（在 `<cmath>` / `<math.h>` 里，比写 `-1e9f` 规范）。

#### 精简代码框架（留给你自己建 `softmax.cu` 实现）

```cpp
// 推荐测试规模：M = 4096 行, N = 4096 列（输入输出各 64MB，总有效访存 128MB）
__global__ void softmax_v0(const float* input, float* output, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    const float* x = input + row * N;
    float* y = output + row * N;

    // Pass 1: 遍历 j = 0..N-1，求本行 max_val（初始 -INFINITY）
    // Pass 2: 遍历 j = 0..N-1，累加 sum += expf(x[j] - max_val)
    // Pass 3: 遍历 j = 0..N-1，写回 y[j] = expf(x[j] - max_val) / sum
}
```

> **测试数据小提醒**：随机初始化输入时，建议用较大一点的范围（比如 `[-10.0f, 10.0f]` 或 `[-100.0f, 100.0f]`），这样如果你忘了做 Safe Softmax 减最大值，立刻就能测出 `NaN`！

---

### 四、提前打预防针（预期）

V0 会**非常慢**（大概率只有几 GB/s ～ 十几 GB/s，带宽利用率个位数），原因一猜就中——全是你笔记 2.2 节学过的老熟人：
1. **严重非合并访存（Uncoalesced）**：同一条指令下，`thread 0` 读 `row 0` 的第 `j` 列，`thread 1` 读 `row 1` 的第 `j` 列，相邻线程地址相差 `N = 4096` 个 float（16KB 跨步）！
2. **并行度不够 + 3 遍全局显存扫描**。

---

### 五、验收清单

新建 `~/code/cuda-learning/softmax.cu`（直接复用你 `gemm.cu` 的 Event 计时 + CPU double 抽样验证结构）：
1. 实现 `softmax_v0`，跑通 `M = 4096, N = 4096`，确认 `Verification: PASSED`（且每一行输出之和约等于 1.0）；
2. 打印 **Average time (ms)**、**Effective Bandwidth (GB/s)** 和 **Bandwidth Utilization (%)**（相对 256 GB/s）；
3. 跑完把结果贴给我，我们立刻进入 **V1（1 Block 负责 1 行 + 合并访存 + 复用你 Reduce V6 的两层 Warp Reduce）**！

### 六、fmaxf 的前后缀含义

好问题！拆开看就一目了然了：

#### 1. 前缀 `f` = **floating-point（浮点数）**

这是 C 语言 `<math.h>`（C99 标准）的命名传统——为了和整型函数/宏区分开，给浮点版本加了 `f` 前缀，再用后缀区分精度：

| 函数              | 前缀 `f`            | 后缀                | 对应类型 | 类似的函数           |
| ----------------- | ------------------- | ------------------- | -------- | -------------------- |
| `fmax(a, b)`      | 浮点（float-point） | 无 = `double`       | FP64     | `fabs`、`fmin`       |
| **`fmaxf(a, b)`** | 浮点（float-point） | **`f` = `float`**   | **FP32** | **`fabsf`、`fminf`** |
| `fmaxl(a, b)`     | 浮点（float-point） | `l` = `long double` | 扩展精度 | `fabsl`、`fminl`     |

（整型的绝对值叫 `abs`，所以浮点版才叫 `fabs` / `fabsf`；`fmax` / `fmaxf` 是同一个道理，避免和老代码里常见的 `max` 宏冲突。）

---

#### 2. 那 CUDA 里能直接用朴素的 `max(a, b)` 吗？

**可以！** 在 CUDA kernel 里，全局命名空间内置了 `max(float, float)` 重载，底层和 `fmaxf(a, b)` 一样，都会编译成单条硬件指令 **`FMNMX`**（没有性能差距）。

但写 CUDA 算子时大家更习惯写 `fmaxf(a, b)`，主要图两个省心：
1. **防隐式升精度**：万一不小心写了 `max(x, 0.0)`（忘了 `0.0f`），`max` 可能报重载歧义或触发 `double` 转换；`fmaxf` 强制走 FP32。
2. **明确不依赖 `std::max`**：`std::max` 在部分环境下需要额外头文件，而 `fmaxf` 是 CUDA 内置数学函数，直接就能用，且严格遵循 IEEE 754 对 `NaN` 的处理规则。

### 七、FP32 BF16 这些数值表示格式怎么对应代码

对！你的理解完全准确：**FP32 / FP16 / BF16 都是“浮点数在内存里的二进制编码格式”**（Floating-Point + 位数）。

其中 FP32 和 FP64 是 C++ 诞生时就有的标准类型，而 FP16 / BF16 / FP8 是后来深度学习爆发才普及的，所以老标准 C++ 里没有原生关键字，在 CUDA 里都是通过 NVIDIA 官方头文件提供的类型：

| 格式     | 总位数 | 拆解（符号+指数+尾数） | CUDA / C++ 里的类型名     | 需要的头文件    | 特点                                                         |
| -------- | ------ | ---------------------- | ------------------------- | --------------- | ------------------------------------------------------------ |
| **FP64** | 64 bit | 1 + 11 + 52            | `double`                  | 原生            | 科学计算用，AI 里很少用                                      |
| **FP32** | 32 bit | 1 + 8 + 23             | `float`                   | 原生            | 精度和范围都稳，常用来做累加器（Accumulator）                |
| **FP16** | 16 bit | 1 + 5 + 10             | **`__half`**（或 `half`） | `<cuda_fp16.h>` | 精度比 BF16 高，但最大只到 `65504`，容易上溢                 |
| **BF16** | 16 bit | 1 + **8** + 7          | **`__nv_bfloat16`**       | `<cuda_bf16.h>` | **指数位和 FP32 一样**，动态范围超大、不易溢出，大模型训练最常用 |
| **FP8**  | 8 bit  | 1+4+3 / 1+5+2          | `__nv_fp8_e4m3` / `e5m2`  | `<cuda_fp8.h>`  | Hopper / Ada（你 4060 也支持）推理与训练加速用               |

顺带提一个后面写 **Tensor Core** 时会用到的概念：
- 因为 `__half` / `__nv_bfloat16` 只占 2 字节，CUDA 还提供了打包类型 **`__half2`** / **`__nv_bfloat162`**（1 个 32-bit 寄存器里塞 2 个数，一条指令同时算俩，类似 `float4` 的向量化思路）。
- 写 Softmax 或 Tensor Core GEMM 时，通常也是**输入/输出用 FP16/BF16（省显存带宽），中间累加/求 `exp` 转成 FP32（保精度不溢出）**。

### 八、各种字面量后缀

对！`0.0f` 里的 `f` 就是 C++ 的**字面量后缀（literal suffix）**，明确告诉编译器“这个常数是 `float`（FP32）”。

#### 1. 浮点数字面量

| 写法                | 类型                 | 说明                                                         |
| ------------------- | -------------------- | ------------------------------------------------------------ |
| `0.0`（**无后缀**） | **`double`（FP64）** | ⚠️ **CUDA 常见坑**：`x + 1.0` 会把 `float x` 隐式升成 `double` 算，4060 的 FP64 单元很少，会变慢！所以 CUDA 里写浮点常数一定要养成加 `f` 的习惯 |
| `0.0f` / `0.0F`     | **`float`（FP32）**  | 最常用                                                       |
| `0.0l` / `0.0L`     | `long double`        | 几乎不用                                                     |
| **FP16 / BF16**     | **没有字面量后缀**   | 只能从 `float` 转过去，例如 `__float2half(0.0f)`、`__float2bfloat16(0.0f)` |

---

#### 2. 顺手记一下整数字面量（CUDA 里也常用）

| 写法                       | 类型                 | CUDA 常见场景                         |
| -------------------------- | -------------------- | ------------------------------------- |
| `123`（无后缀）            | `int`                | 普通整数                              |
| `0xFFFFFFFFu`（`u` / `U`） | `unsigned int`       | Warp Shuffle 里的 `mask`              |
| `1ll << 32`（`ll` / `LL`） | `long long`（64 位） | 防止大矩阵 `M * N * K` 乘法溢出 `int` |
| `0ull`（`ull` / `ULL`）    | `unsigned long long` | 64 位 `atomicCAS`                     |

### 九、cuda 里一个 block 最多 1024 个 thread

一眼破案！报错 `invalid configuration argument`（非法启动配置）出在你这两行：

```cpp
int block_size = M;   // M = 4096！
int grid_size  = 1;
```

**CUDA 硬件规定：单个 Block 最多只能有 `1024` 个线程**，你传了 `4096`，kernel 根本启动不了。

改回标准的一维切分就行了：
1. `main()` 里：
   ```cpp
   int block_size = 256;
   int grid_size  = (M + block_size - 1) / block_size;
   ```
2. `softmax_v0` 里把 `row` 改回全局线程号并加上边界检查：
   ```cpp
   int row = blockIdx.x * blockDim.x + threadIdx.x;
   if (row >= M) return;
   ```
   （而且拆成多个 Block 才能分到你的 24 个 SM 上并行跑；只起 1 个 Block 就算能跑也只用了 1 个 SM！）

### V0 code

```cpp
__global__ void softmax_v0(const float* input, float* output, int M, int N) {
    // TODO: 1 thread 负责 1 行，完成 3-pass Safe Softmax
    // 1 个 block，然后这个 block 有 M 个 thread，thread i 负责第 i 行
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    float max_val=-INFINITY,sum=0.0f;
    for(int i=0;i<N;i++) {
        max_val=fmaxf(max_val,input[row*N+i]);
    }
    for(int i=0;i<N;i++) {
        sum+=expf(input[row*N+i]-max_val);
    }
    for(int i=0;i<N;i++) {
        output[row*N+i]=expf(input[row*N+i]-max_val)/sum;
    }
}
```

```text
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
M = 4096, N = 4096
Average time: 4.3616 ms
Effective bandwidth: 30.77 GB/s
Peak bandwidth: 256.03 GB/s
Bandwidth utilization: 12.02%
Max element error: 4.99505230e-08
Max row-sum error: 9.99391242e-07
Verification: PASSED
```

## V1

### 我的优化思路

```text
我们现在是一行只由一个 thread 负责，但是我们可以改成比如 32*8=256 个 thread 负责一行。
然后一个 grid 有 M 个 block，一个 block 有 256 个 thread 负责一行。

for(int i=0;i<N;i++) {
    max_val=fmaxf(max_val,input[row*N+i]);
}
for(int i=0;i<N;i++) {
    sum+=expf(input[row*N+i]-max_val);
}
for(int i=0;i<N;i++) {
    output[row*N+i]=expf(input[row*N+i]-max_val)/sum;
}

那么考虑前面两个 for，本质都是 reduce。
固定一个 block 来看，有 8 个 warp。
我们先让这 8 个 warp 各自 warp_reduce 出各自的结果，最后每个 warp 结果都在 lane0。
然后让 lane0 把这个 warp 的结果写入 shared memory

再让 tid:0~7 负责 warp 0~7 的第二层 reduce。
也就是 tid:0~7 从 shared memory 中读取数据到 register，再让 register 上的数据 去进行第二层 reduce。

但是注意，我们只有 256 个 thread，需要负责 N 个元素。所以我们可以用 block stride。
也就是对 tid=i，负责 i,i+256,i+256+256 这样子。

```

### V1 code

```cpp
#define block_size 256
__global__ void softmax_v1(const float* input,float* output,int M,int N) {
    __shared__ float smem[8];
    int row=blockIdx.x;
    float max_val=-INFINITY;
    int tid=threadIdx.x;
    #pragma unroll
    for(int i=tid;i<N;i+=block_size) {
        max_val=fmaxf(max_val,input[row*N+i]);
    }
    int lane_id=tid%32,warp_id=tid/32;
    max_val=warp_reduce_max(max_val);
    if(lane_id==0) {
        // 得到 warp_id 这个 warp 内部的 max
        // 那么我们要把它写到 shared memory
        smem[warp_id]=max_val;
    }
    // 因为前面要写到 shared memory，所以需要同步所有 threads
    __syncthreads();
    if(tid<32) {
        // 让第一个 warp 再负责对 smem_max[0~7] 的规约
        max_val=(tid<8)?smem[tid]:0.0f;
        max_val=warp_reduce_max(max_val);
        if(tid==0) {
            // 得到这一行的 max 了！
            // 写到 smem[0]
            smem[0]=max_val;
        }
    }
    __syncthreads();
    // 在这里等，因为不要在 smem[0] 还没写完之前，其他 thread 接着往下了，那这样行 max 还不存在
    //-----------------------------------------
    // 接下来复用 max_val 这个 register，求出来 sum
    max_val=0.0f;
    float row_max=smem[0];
    #pragma unroll
    for(int i=tid;i<N;i+=block_size) {
        max_val+=expf(input[row*N+i]-row_max);
    }
    max_val=warp_reduce_sum(max_val);
    if(lane_id==0) {
        // 得到 warp_id 这个 warp 内部的 sum
        // 那么我们要把它写到 shared memory
        smem[warp_id]=max_val;
    }
    // 因为前面要写到 shared memory，所以需要同步所有 threads
    // 这样能保证 tid0~7 往下的时候，smem[0~7] 已经被写入了正确的值
    __syncthreads();
    if(tid<32) {
        // 让第一个 warp 再负责对 smem_max[0~7] 的规约
        max_val=(tid<8)?smem[tid]:0.0f;
        max_val=warp_reduce_sum(max_val);
        if(tid==0) {
            // 得到这一行的 sum 了！
            // 写到 smem[0]
            smem[0]=max_val;
        }
    }
    __syncthreads();
    float row_sum=smem[0];
    for(int i=tid;i<N;i+=block_size) {
        output[row*N+i]=expf(input[row*N+i]-row_max)/row_sum;
    }
}
```

```text
fxorg@DESKTOP-M8BLS3E:~/code/cuda-learning$ nvcc -arch=sm_89 softmax.cu -o softmax
fxorg@DESKTOP-M8BLS3E:~/code/cuda-learning$ ./softmax
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
M = 4096, N = 4096
Average time: 0.7581 ms
Effective bandwidth: 177.05 GB/s
Peak bandwidth: 256.03 GB/s
Bandwidth utilization: 69.15%
Max element error: 7.14280446e-09
Max row-sum error: 1.21879910e-07
Verification: PASSED
fxorg@DESKTOP-M8BLS3E:~/code/cuda-learning$ ./softmax
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
M = 4096, N = 4096
Average time: 0.7377 ms
Effective bandwidth: 181.94 GB/s
Peak bandwidth: 256.03 GB/s
Bandwidth utilization: 71.06%
Max element error: 7.14280446e-09
Max row-sum error: 1.21879910e-07
Verification: PASSED
fxorg@DESKTOP-M8BLS3E:~/code/cuda-learning$ ./softmax
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
M = 4096, N = 4096
Average time: 0.7904 ms
Effective bandwidth: 169.80 GB/s
Peak bandwidth: 256.03 GB/s
Bandwidth utilization: 66.32%
Max element error: 7.14280446e-09
Max row-sum error: 1.21879910e-07
Verification: PASSED
fxorg@DESKTOP-M8BLS3E:~/code/cuda-learning$ ./softmax
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
M = 4096, N = 4096
Average time: 0.6826 ms
Effective bandwidth: 196.64 GB/s
Peak bandwidth: 256.03 GB/s
Bandwidth utilization: 76.80%
Max element error: 7.14280446e-09
Max row-sum error: 1.21879910e-07
Verification: PASSED
fxorg@DESKTOP-M8BLS3E:~/code/cuda-learning$ ./softmax
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
M = 4096, N = 4096
Average time: 0.6987 ms
Effective bandwidth: 192.09 GB/s
Peak bandwidth: 256.03 GB/s
Bandwidth utilization: 75.02%
Max element error: 7.14280446e-09
Max row-sum error: 1.21879910e-07
Verification: PASSED
```

Searched caomaolufei.github.io for "51-cuda-softmax" "版本" OR "两遍融合" OR "V1" OR "V2" OR "V3" OR "V4"
Searched caomaolufei.github.io for "52-cuda-online-softmax" 目录 OR "Online Softmax" OR "float4" OR "Warp"
Edited ai_infra_notes.md

太好了，按你的实际水平量身调整节奏最舒服！对照 AIInfraGuide 的 **5.1** 和 **5.2**，你现在的 `softmax_v1` 已经**直接跳过了 5.1 前面的多 Kernel 朴素版、Shared Memory 树形归约版，一步到位站在 5.1 最末段（单 Kernel + 两层 Warp Shuffle 归约）了**！

我把你的 `softmax_v1` 逐行复查了一遍，先把 **Bug 和隐患清单** 列出来，再按 5.1 收尾 → 5.2 Online Softmax 给你规划最紧凑的下一步。

---

## V1 第一版反馈

### 一、你当前 `softmax_v1` 的 Bug & 隐患清单（共 4 处）

1. **🔴 真正的 Bug（全负数行必错）**：
   `max_val = (tid < 8) ? smem[tid] : 0.0f;`
   空闲 lane（8～31）填了 `0.0f`，如果整行都是负数（比如 Attention Mask 场景），`row_max` 会被污染成 `0.0f`。**必须改成 `-INFINITY`**。
2. **🟡 潜在隐患（大矩阵 `int` 溢出 + 冗余乘法）**：
   三次循环里都在算 `input[row * N + i]`，`row * N` 是 32 位 `int`，矩阵大一点就溢出。应该在开头一次性算好行首指针：`const float* x = input + (size_t)row * N;` 和 `float* y = output + (size_t)row * N;`。
3. **🟡 无效指令提示**：
   `for (int i = tid; i < N; i += block_size)` 的 `N` 是运行期变量，编译器不知道循环次数，上面写的 `#pragma unroll` 实际不生效（不影响正确性，知道原理即可）。
4. **🟢 计算小优化**：
   Pass 3 的 `/ row_sum` 可以提到循环外算 `float inv_sum = 1.0f / row_sum;`，循环里改成 `* inv_sum`，把 16 次慢的 FP32 除法换成 1 次除法 + 16 次快乘法。

---

### 二、对照 5.1 尾声 & 5.2，接下来最值得做的两步升级（不走回头路）

先看一眼你 V1 目前的瓶颈在哪——你 V1 已经跑出 **196 GB/s（76.8%）** 了，离你 Reduce V7 的极限（205～225 GB/s）只差临门一脚，还浪费在 **3 个地方**：
- **访存粒度**：标量 `float` 一次读 4B，没上 **`float4` 向量化**（`LDG.128` / `STG.128` 指令数砍成 1/4）；
- **重复读全局内存**：逻辑上读了 3 遍 `input`（靠 L2 缓存才没崩）；
- **重复算 `expf`（隐形大头！）**：Pass 2 算了一遍 `expf(x - row_max)`，Pass 3 **又算了一遍一模一样的 `expf(x - row_max)`**！要知道 `expf` 走的是 GPU 里的 **SFU（特殊函数单元）**，数量远少于普通 FP32 单元，算两遍其实很吃时间！

基于此，给你量身定做两步直通工业级 Softmax（PyTorch / OneFlow / FlashInfer 真实的做法就是按 `N` 大小把这两种策略拼在一起）：

---

#### 第一步（5.1 收官极致版）：V2 = `float4` + 片上缓存（真正 1 读 1 写 + 只算 1 遍 `expf`）

- **目标指标**：在 `M = 4096, N = 4096` 上，把带宽从 **196 GB/s（76.8%）** 推到 **215～230 GB/s（84%～90%）**，直接摸到 4060 显存带宽的物理天花板！
- **底层原理（怎么省掉 2 遍全局读 + 1 遍 `expf`？）**：
  - 算笔账：`N = 4096`，256 个线程，每个线程只管 `16` 个 float = **4 个 `float4`**！
  - 每个线程直接开一个小数组（比如 `float4 reg_x[4]`，或者用 `__shared__ float s_x[4096]` = 16 KB，放进片上存储）：
    1. **Pass 1**：用 `float4` 从 Global Memory **只读 1 遍**进寄存器 `reg_x`（或者 `s_x`），顺手求出局部 `max_val` → 两层 Warp Reduce 算出 `row_max`；
    2. **Pass 2**：直接从寄存器 `reg_x`（0 全局访存！）算出 `e = expf(val - row_max)`，**原地覆盖写回 `reg_x`（存下 `expf` 结果！）**，同时累加 `sum` → 两层 Warp Reduce 算出 `row_sum`；
    3. **Pass 3**：直接拿 `reg_x` 里已经算好的 `expf` 结果乘 `inv_sum`（**0 `expf`！0 全局读！**），用 **`float4` 一次性写回 Global Memory**！
  - 你看，整个 Kernel 变成：**全局内存严格 1 读 + 1 写**、**`expf` 严格只算 1 遍**、**访存全 `float4` 向量化**！
- **⚠️ 两个坑点预警**：
  1. **别忘上次 GEMM V11 的 `stack frame` 教训！** 如果你用寄存器数组 `float4 reg_x[4]`，访问它的循环（比如 `for (int i = 0; i < 4; i++)`）**必须是编译期常量次数 + `#pragma unroll`**，并且用 `nvcc -arch=sm_89 -Xptxas -v` 确认 **`0 bytes stack frame, 0 bytes spill`**！
  2. **通用性边界**：`reg_x[4]` 写死了 `N = 4096`（适合编译期模板或限定 `N <= 4096` 的快路径）；如果用动态 `N`，记得在 `N % 4 == 0` 下先假设对齐（或者按 `N/4` 做 `float4`）。

---

#### 第二步（5.2 核心）：V3 = Online Softmax（2-pass + `float4`，突破 `N` 大小限制）

- **为什么做完 V2 还要做 V3？**
  - V2 虽猛，但一旦遇到大模型长上下文（比如 `N = 65536` / `131072`，一行 256KB～512KB），寄存器和 Shared Memory **根本装不下一整行**，V2 直接失效！
  - 这时候就需要 **5.2 的 Online Softmax（2-pass `MD{m, d}` 合并）** + `float4`：不缓存整行，支持任意超大 `N`，并且把 3-pass 砍成 2-pass——也是后面 **FlashAttention** 的核心数学武器！
  - 到时候我们把矩阵改成 **`M = 256, N = 65536`**（总数据量一样是 128MB，但每行 256KB 撑爆缓存），让 V1（3-pass）和 V3（Online 2-pass）同台对决，效果立竿见影！

---

### 验收清单（先冲 V2，还是直接写 V3 你来定！）

这套路线我已经同步更新到 [ai_infra_notes.md](file:///c:/Users/FxorG/.gemini/antigravity/scratch/ai-infra-learning/ai_infra_notes.md) 了。推荐顺序：**先花 10 分钟拿下 V2（修掉 V1 的 `-INFINITY` bug + 写 `float4` 寄存器缓存版把 4096 带宽打满到 ~85%+），紧接着写 V3（5.2 Online Softmax）在 `N = 65536` 上实战验证**。

写 V2 时验收三件事：
1. `nvcc -arch=sm_89 -Xptxas -v` 确认 `0 bytes stack frame, 0 bytes spill`；
2. 顺手把测试输入临时改成 `[-100, -10]` 测一次全负数行，确认 `PASSED`（之后改回 `[-100, 100]`）；
3. 贴出 V2 的有效带宽和带宽利用率！

怎么样，直接开干 V2 吗？（结构很清晰，不给代码骨架，交给你大展身手！）

### float4 的好处

**你的核心结论完全对**：用 `float4` 就是把 **4 条访存指令合成 1 条**，指令数直接砍成 1/4！

不过里面有**一个小概念记反了**，顺手帮你理顺一下：

#### 1. 指令名字对应关系

- **标量 `float`**：编译出来是 **`LDG.32`**（不是 `LDG.128`）——每个线程一次读 32 bit（4 字节）。
- **向量 `float4`**：编译出来才是 **`LDG.128`**——每个线程一次读 128 bit（16 字节 = 4 个 float）。

#### 2. 标量 `LDG.32` 在你 V1 里并没有“浪费显存带宽”

在**已经合并访存（Coalesced）**的前提下（比如你 V1 里一个 Warp 的 32 个线程读连续的 `x[0..31]`）：
- **4 条 `LDG.32`**：每条指令 32 个线程合起来读 `32 × 4B = 128B`（正好对应 4 个 Sector）；读 4 次共搬 `512B`。
- **1 条 `LDG.128`（`float4`）**：1 条指令 32 个线程合起来读 `32 × 16B = 512B`（对应 16 个 Sector）。

#### 3. 那既然总搬运字节数一样，为什么 `float4` 还是更快？

赚到的是 **指令和队列开销**：
1. **指令发射数砍成 1/4**：4 条 `LDG.32` → 1 条 `LDG.128`（连带算地址的整数指令也大幅减少），写回 `STG.128` 同理。
2. **访存指令队列（LSU/MIO）更不容易堵车**：就像你之前 GEMM V10 踩过的坑——同样搬 16 字节，发 4 条小请求比发 1 条大请求更容易把硬件的访存队列塞满；换成 `LDG.128` 后，同样数量的指令就能把更多的显存请求推上总线，更容易把 256 GB/s 的物理带宽吃满。

一句话记住：**合并访存解决“搬来的字节不浪费”，`float4` 解决“用 1/4 的指令条数把同样多的字节高效塞进显存总线”。**

## L1/L2 Cache, Cache Line,Sector 补课

### 零、看有没有浪费，需要看的是 Sector

因为 GPU 是以 Sector 为单位去搬运的。

**完全正确，你说得比我前面那句更严谨！**

在现代 NVIDIA GPU（Volta / Ampere / 你的 Ada）上，**算显存带宽有没有浪费，真正该数的是 32B 的 Sector，而不是 128B 的 Cache Line**：

- **举个反例一秒验证**：假设一个 Warp 读 `int8` 数组（32 线程 × 1B = 32B），它只占了 1 条 128B Cache Line 里的 **1/4**，但因为只碰到 **1 个 32B Sector**，显存实际就只搬 32B，**同样 0 浪费**！如果按 128B Cache Line 算就会误判成浪费了 96B。
- **直接对应 NCU 里的官方指标**：NCU 查合并访存效率时，看的指标就叫 **Sectors / Request**（每次 Warp 访存请求实际触发了几个 32B Sector）：
  - `LDG.32` 理想值 = **4 Sectors / Request**（128B）；
  - `LDG.128`（`float4`）理想值 = **16 Sectors / Request**（512B）；
  - 一旦大于理想值（比如 V0 跳行读变成 32 Sectors / Request），多出来的每一个 Sector 都是白白浪费的显存带宽。

你这一步已经把底层概念抠到非常精准的工程级水准了！

---

这课补得特别值——把 **Cache Line、Sector、合并访存、L1/L2 命中** 这几个概念彻底打通后，以后看所有 Memory-Bound 算子（Reduce、Softmax、LayerNorm、FlashAttention）都会像开透视一样清楚。

我们分 **4 步** 串起来讲，全部挂钩你自己的 RTX 4060 Laptop 硬件和 Softmax 实测数据。

---

### 一、先看全景：一次 `x[i]` 读取，在 GPU 里经过哪几站？

| 层级                     | 位置                      | 你的 4060 Laptop 容量     |          延迟（约） | 谁来管理           |
| ------------------------ | ------------------------- | ------------------------- | ------------------: | ------------------ |
| **Register**             | SM 内（线程私有）         | 256 KB / SM（65536 个）   |            ~1 cycle | 编译器             |
| **Shared Memory**        | SM 内（Block 共享）       | 与 L1 共用 128 KB / SM    |       ~20–30 cycles | **你写代码手动管** |
| **L1 Cache**             | SM 内（SM 私有）          | 与 Smem 共用 128 KB / SM  |       ~25–35 cycles | **硬件自动管**     |
| **L2 Cache**             | GPU 片上（24 个 SM 共享） | **24 MB**（Ada 特别大！） |     ~150–200 cycles | **硬件自动管**     |
| **Global Memory (DRAM)** | 芯片外的显存颗粒          | 8 GB（峰值 **256 GB/s**） | **~400–600 cycles** | 显存控制器         |

当你执行 `float v = input[i];` 时，硬件按**就近原则**一级一级找：
`先查 L1 → 没找到（Miss）查 L2 → 还没找到（Miss）去 DRAM 显存搬 → 搬回来顺手在 L2、L1 各留一份备份 → 最后送进你的寄存器。`

---

### 二、核心机制：Cache Line（128B）和 Sector（32B）到底是什么？

把显存想象成一条连续的街道，上面排满了 `float`（每个 4 字节）。
硬件**不会**按 4 字节零散地管理这条街，而是提前按固定宽度划好了格子——**“大箱套小格”**：

```text
|<---------------------- 1 条 Cache Line (128B = 32 个 float) ---------------------->|
|  Sector 0 (32B)   |  Sector 1 (32B)   |  Sector 2 (32B)   |  Sector 3 (32B)   |
|  float[0 .. 7]    |  float[8 .. 15]   |  float[16 .. 23]  |  float[24 .. 31]  |
```

为什么偏偏要设计成 **128B 套 4 个 32B**？记住两句话就彻底懂了：
1. **缓存的“记账单位”是 128B（Cache Line）**：
   - 缓存里必须存地址标签（Tag），记录“哪块显存的数据现在在缓存里”。如果按 4B 记账，账本本身就比缓存还大；按 128B 打包记账，账本缩小 32 倍。
2. **显存的“最小发货单位”是 32B（Sector）**：
   - 既然记账按 128B，那去 DRAM 搬货时如果强行每次搬 128B，万一你只要了 `float[0]` 这 4B，就白白浪费 124B 带宽！
   - 所以现代 NVIDIA GPU（Volta / Ampere / 你的 Ada）把 128B 切成 **4 个 32B 的 Sector**。去 DRAM 搬货时，**只搬你碰到的那个 32B Sector**（其余 3 个没碰到的 Sector 可以先空着，标记为无效）。

这就是你笔记里那句 **“GPU 每次从显存搬 32 bytes”** 的准确由来——**32B 是显存总线的最小物理交易粒度（1 个 Sector）**！

---

### 三、合并访存（Coalescing）在硬件里到底是怎么“拼单”的？

GPU 是按 **Warp（32 个线程）** 发指令的。当一个 Warp 执行同一条 `LDG` 指令时，32 个线程会同时递出 32 个内存地址，交给 SM 里的 **LSU（Load/Store Unit，访存单元）**。

LSU 拿到这 32 个地址后，干的第一件事就是**“按 32B Sector 拼单”**——**只要多个线程要的地址落在同一个 32B Sector 里，就合并成 1 次发车！**

我们拿 3 个真实场景一算，你马上就豁然开朗：

#### 场景 A：Softmax V1（标量 `float`，连续访问 `x[0..31]`）
- 线程 0～7 → 落在 `Sector 0`（拼成 1 单）
- 线程 8～15 → 落在 `Sector 1`（拼成 1 单）
- 线程 16～23 → 落在 `Sector 2`（拼成 1 单）
- 线程 24～31 → 落在 `Sector 3`（拼成 1 单）
- **结果**：LSU 一共发 **4 个 32B 事务 = 搬 128B**（刚好 1 整条 Cache Line），32 个线程正好用完这 128B → **有效率 128 / 128 = 100%**！

#### 场景 B：如果地址没对齐（比如整体往右偏 1 个 float，读 `x[1..32]`）
- 线程 0～6 → `Sector 0`（`x[0]` 没用，白搬 4B）
- 线程 7～30 → `Sector 1, 2, 3`
- 线程 31 → `x[32]` 跨进了 **`Sector 4`**（只用 4B，白搬 28B）
- **结果**：LSU 被迫发 **5 个 32B 事务 = 搬 160B**，只用 128B → **有效率掉到 128 / 160 = 80%**！这就是为什么内存对齐也很重要。

#### 场景 C：Softmax V0（跳行读 `row 0..31` 的第 0 列，相邻线程间隔 16 KB）
- 线程 0 的地址在某个 Sector，线程 1 在 16 KB 之外的另一个 Sector……
- **32 个线程落在 32 个完全不同的 Sector 里，一个单都拼不上！**
- **结果**：LSU 被迫发 **32 个 32B 事务 = 搬 1024B**，32 个线程每人只拿走 4B（共 128B），其余 896B 全扔掉 → **有效率只有 128 / 1024 = 12.5%**！（回头看看你实测的 Softmax V0 带宽利用率：**14.6%**，理论和实测严丝合缝！）

---

### 四、把 `float4` 和 Softmax V1 的“76.8% 奇迹”也串进来

现在用同一套模型，看两个刚才聊过的问题，一秒钟全通：

1. **`float4`（`LDG.128`）发生了什么？**
   - 每个线程要连续 16B，32 个线程连在一起一共 **512B = 16 个 Sector（4 条 Cache Line）**。
   - **搬运的 Sector 数量**：和发 4 次标量 `LDG.32` **完全一样**（都是 16 个 Sector = 512B）。
   - **区别在指令和队列**：`LDG.32` 要走 4 趟指令发射 + 4 次地址计算 + 占 4 个 LSU 队列坑位；`LDG.128` **1 条指令直接打包发出 16 个 Sector 请求**，更轻快地把 256 GB/s 的显存管道喂饱。

2. **为什么 Softmax V1 读了 3 遍输入，有效带宽还能跑到 76.8%（超过 50%）？**
   - **Pass 1**：这 16 KB（512 个 Sector）在 L1/L2 里全 Miss → 实打实去 DRAM 搬了 16 KB，同时硬件自动把它留在了 L1 和 24 MB 的 L2 Cache 里。
   - **Pass 2 和 Pass 3**：紧接着几微秒后再读这 16 KB → **直接 L1 / L2 Hit（命中）**，根本没去 DRAM 搬那 32B Sector！
   - 所以显存总线上实际跑的流量 ≈ `1 遍读 + 1 遍写`，有效带宽直接飙到 196.6 GB/s（76.8%）！

---

### 一句话总复习（四个数字记住 GPU 访存底层）
- **4B** = 1 个 `float`（标量 `LDG.32`）
- **16B** = 1 个 `float4`（向量 `LDG.128`）
- **32B** = **1 个 Sector**（DRAM 显存最小发货粒度，合并访存的“拼单单位”）
- **128B** = **1 条 Cache Line**（4 个 Sector，L1/L2 缓存的“记账单位”，正好等于 1 个 Warp 做 `LDG.32` 合并访问的总字节数）

这套脉络现在是不是彻底清晰了？如果还有哪一环模糊（比如 L1 和 L2 写策略、NCU 怎么查 Sector 命中率），随时问！

### Cache Line 深入

**一半对，再精准一点点就 100% 拿捏了：**

1. **本质上，Cache Line 是“缓存（L1 / L2）里的一个物理槽位”，不只是纯数学单位**
   - 把 L1 / L2 Cache 想象成硬件里的一张表格，表格里的**每一行（Line）**长这样：
     ```text
     | 地址标签 (Tag) | 状态位 (Valid/Dirty) |        数据区 (Data)        |
     |  0x7f001200   |        有效           |  <------ 128 Bytes ------> |
     ```
   - 缓存查有没有命中、满了要淘汰谁，都是**以这一“行”为单位**操作的，所以叫 **Cache Line（缓存行）**。
   - 它的大小取决于硬件设计：**NVIDIA GPU 上一行是 128 字节**；而在 **x86 CPU 上，一行通常是 64 字节**（所以它不是“128B”的同义词，而是“缓存一行有多大”）。

2. **为什么平时听起来像一个“128B 单位”？**
   - 因为缓存只能按 128B 对齐的整块往这一行里装，所以大家在分析显存地址时，会习惯性把**显存里按 128B 对齐切出来的一块连续内存**，口语直接叫作“1 条 Cache Line”（比如“这 32 个线程正好落在同一条 Cache Line 里”）。

**一句话精准记：**

> **Cache Line = 缓存里“一行”的槽位**（管理粒度）；在 NVIDIA GPU 上这一行的容量刚好是 **128B**（内部又拆成 4 个 **32B 的 Sector** 作为显存搬运粒度）。

**完全正确！你说的后半句就是最准确的本质：**

**Tag（地址标签）记录的就是“这个缓存槽位里装的 128 字节，是从显存（Global Memory）的哪个地址搬过来的”**（就像储物柜门上贴的“房间号/门牌号”，不是储物柜自己的编号）。

之所以必须有 Tag，是因为**显存太大（8 GB），而缓存太小（L1 只有几十 KB）**——显存里成千上万块不同的 128B 数据，都可能轮流住进缓存里的**同一个格子**。

当你给一个显存地址去查缓存时，硬件把这串二进制地址拆成 3 段：

```text
|<-------- 高位：Tag -------->|<--- 中位：Index --->|<-- 低 7 位：Offset -->|
   用来核对“是不是我要的那块”      决定去缓存的哪一行找     在这 128B 里的第几个字节
```

查找流程只需 3 步：
1. 用 **Index** 直接定位到缓存里的某一行（储物柜编号）；
2. 把你地址里的 **Tag** 和那一行里存的 **Tag** 比对一下：
   - **相等 + Valid 有效** → **Hit（命中）**！直接按 **Offset** 从这 128B 里取出你要的那 4 字节；
   - **不相等** → **Miss（未命中）**！说明这格子里现在住着显存里别处的数据，必须去下一级（L2 / DRAM）重新搬进来，并把 Tag 改成你的新门牌号。

顺便你也秒懂了前面说的“省记账成本”：**128B 一整块共用 1 个 Tag**，因为这 128 个字节的高位地址（Tag + Index）全都一样，只有最后 7 位 Offset（$2^7 = 128$）不同！

## V1 修完 bug 后

### code

```text
因为本次加了一个 inv_row_sum，把除法变为乘法了，所以在性能上也有提升。
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
M = 4096, N = 4096
Average time: 0.6366 ms
Effective bandwidth: 210.84 GB/s
Peak bandwidth: 256.03 GB/s
Bandwidth utilization: 82.35%
Max element error: 7.63436683e-09
Max row-sum error: 1.06912000e-07
Verification: PASSED
```

```cpp
#define block_size 256
__global__ void softmax_v1(const float* input,float* output,int M,int N) {
    __shared__ float smem[8];
    int row=blockIdx.x;
    float max_val=-INFINITY;
    int tid=threadIdx.x;
    const float* input_start = input + (size_t)row * N;
    float* output_start = output + (size_t)row * N;
    #pragma unroll
    for(int i=tid;i<N;i+=block_size) {
        max_val=fmaxf(max_val,input_start[i]);
    }
    int lane_id=tid%32,warp_id=tid/32;
    max_val=warp_reduce_max(max_val);
    if(lane_id==0) {
        // 得到 warp_id 这个 warp 内部的 max
        // 那么我们要把它写到 shared memory
        smem[warp_id]=max_val;
    }
    // 因为前面要写到 shared memory，所以需要同步所有 threads
    __syncthreads();
    if(tid<32) {
        // 让第一个 warp 再负责对 smem_max[0~7] 的规约
        max_val=(tid<8)?smem[tid]:-INFINITY;
        max_val=warp_reduce_max(max_val);
        if(tid==0) {
            // 得到这一行的 max 了！
            // 写到 smem[0]
            smem[0]=max_val;
        }
    }
    __syncthreads();
    // 在这里等，因为不要在 smem[0] 还没写完之前，其他 thread 接着往下了，那这样行 max 还不存在
    //-----------------------------------------
    // 接下来复用 max_val 这个 register，求出来 sum
    max_val=0.0f;
    float row_max=smem[0];
    #pragma unroll
    for(int i=tid;i<N;i+=block_size) {
        max_val+=expf(input_start[i]-row_max);
    }
    max_val=warp_reduce_sum(max_val);
    if(lane_id==0) {
        // 得到 warp_id 这个 warp 内部的 sum
        // 那么我们要把它写到 shared memory
        smem[warp_id]=max_val;
    }
    // 因为前面要写到 shared memory，所以需要同步所有 threads
    // 这样能保证 tid0~7 往下的时候，smem[0~7] 已经被写入了正确的值
    __syncthreads();
    if(tid<32) {
        // 让第一个 warp 再负责对 smem_max[0~7] 的规约
        max_val=(tid<8)?smem[tid]:0.0f;
        max_val=warp_reduce_sum(max_val);
        if(tid==0) {
            // 得到这一行的 sum 了！
            // 写到 smem[0]
            smem[0]=max_val;
        }
    }
    __syncthreads();
    float inv_row_sum=1.0f/smem[0];
    for(int i=tid;i<N;i+=block_size) {
        output_start[i]=expf(input_start[i]-row_max)*inv_row_sum;
    }
}
```

## V2

### 实现方向

```text
V2 我们可以上 float4 加载；也就是一列 4096 个 float 变成 1024 个 float4
然后为了拒绝重复读 global memory；我们可以先加载到 register；因为一个 thread 只要负责 1024/256=4 个 float4。
以及为了减少重复算 expf，我们可以在算完后就写到 reg_x。
```

### 两个 bug

对，就是用 `float4` 的那两处！一眼就能破案：

#### 1. 为什么报地址未对齐（`misaligned address`）？

看你读写 `float4` 的这两行：
```cpp
reg_x[j] = *reinterpret_cast<const float4*>(&input_start[i]);
// 和写回时的：
*reinterpret_cast<float4*>(&output_start[i]) = ...;
```

- `input_start` 和 `output_start` 的类型都是 **`float*`**（步长是 **4 字节**），**不是 `float4*`**！
- 所以当 `i = tid = 1` 时，`&input_start[1]` 指向的是偏移 **4 字节** 的地址，**不是 16 字节对齐**，一用 `float4` 强转读写直接炸 `misaligned address`！（而且 `i` 只走到 `N4 = 1024`，实际上只读了前 1024 个 float，还互相重叠了。）

**改法（二选一，推荐第一种，和你 Reduce V7 一样）**：
1. 先把指针强转成 `float4*`，再用 `[i]` 下标（此时 `+1` 跳 16 字节）：
   ```cpp
   const float4* in4  = reinterpret_cast<const float4*>(input_start);
   float4*       out4 = reinterpret_cast<float4*>(output_start);
   // 循环里直接读写 in4[i] 和 out4[i]
   ```
2. 或者继续用 `input_start`，但下标乘 4：`&input_start[i * 4]`、`&output_start[i * 4]`。

---

#### 2. 顺手再帮你提前避一个 `stack frame` 坑

你首尾两个循环写的是：
```cpp
for (int i = tid, j = 0; i < N4; i += block_size, j++)   // ← 结尾那个循环还漏了 #pragma unroll
```
因为循环条件依赖运行期变量 `tid`，编译器**可能判断不出它固定只跑 4 次**，导致无法完全展开，把 `reg_x[4]`（64 bytes）扔进 Local Memory（就像 GEMM V11 那次一样）。

直接改成编译期定长循环最稳妥：
```cpp
#pragma unroll
for (int j = 0; j < 4; j++) {
    int i = tid + j * block_size;
    // 用 in4[i] / out4[i] 和 reg_x[j]
}
```
改完记得顺手用 `nvcc -arch=sm_89 -Xptxas -v` 确认 `0 bytes stack frame, 0 bytes spill`！

### V2 代码

```cpp
#define N4 1024
__global__ void softmax_v2(const float* input,float* output) {
    __shared__ float smem[8];
    float4 reg_x[4];
    int row=blockIdx.x;
    float max_val=-INFINITY;
    int tid=threadIdx.x;
    const float4* input_start =reinterpret_cast<const float4*>( input + (size_t)row * N);
    float4* output_start =reinterpret_cast<float4*>( output + (size_t)row * N);
    // 先把 global memory 的数据 -> register
    int i;
    #pragma unroll
    for(int j=0;j<4;j++) {
        i=tid+block_size*j;
        reg_x[j]=input_start[i];
        max_val=fmaxf(max_val,reg_x[j].x);
        max_val=fmaxf(max_val,reg_x[j].y);
        max_val=fmaxf(max_val,reg_x[j].z);
        max_val=fmaxf(max_val,reg_x[j].w);
    }
    int lane_id=tid%32,warp_id=tid/32;
    max_val=warp_reduce_max(max_val);
    if(lane_id==0) {
        // 得到 warp_id 这个 warp 内部的 max
        // 那么我们要把它写到 shared memory
        smem[warp_id]=max_val;
    }
    // 因为前面要写到 shared memory，所以需要同步所有 threads
    __syncthreads();
    if(tid<32) {
        // 让第一个 warp 再负责对 smem_max[0~7] 的规约
        max_val=(tid<8)?smem[tid]:-INFINITY;
        max_val=warp_reduce_max(max_val);
        if(tid==0) {
            // 得到这一行的 max 了！
            // 写到 smem[0]
            smem[0]=max_val;
        }
    }
    __syncthreads();
    // 在这里等，因为不要在 smem[0] 还没写完之前，其他 thread 接着往下了，那这样行 max 还不存在
    //-----------------------------------------
    // 接下来复用 max_val 这个 register，求出来 sum
    max_val=0.0f;
    float row_max=smem[0];
    // 我们先把 register 对应的 expf(x-row_max) 算出来，再存回 register
    #pragma unroll
    for(int i=0;i<4;i++) {
        reg_x[i]=make_float4(expf(reg_x[i].x-row_max),
            expf(reg_x[i].y-row_max),
            expf(reg_x[i].z-row_max),
            expf(reg_x[i].w-row_max));
    }

    #pragma unroll
    for(int i=0;i<4;i++) {
        max_val+=reg_x[i].x+reg_x[i].y+reg_x[i].z+reg_x[i].w;
    }

    max_val=warp_reduce_sum(max_val);
    if(lane_id==0) {
        // 得到 warp_id 这个 warp 内部的 sum
        // 那么我们要把它写到 shared memory
        smem[warp_id]=max_val;
    }
    // 因为前面要写到 shared memory，所以需要同步所有 threads
    // 这样能保证 tid0~7 往下的时候，smem[0~7] 已经被写入了正确的值
    __syncthreads();
    if(tid<32) {
        // 让第一个 warp 再负责对 smem_max[0~7] 的规约
        max_val=(tid<8)?smem[tid]:0.0f;
        max_val=warp_reduce_sum(max_val);
        if(tid==0) {
            // 得到这一行的 sum 了！
            // 写到 smem[0]
            smem[0]=max_val;
        }
    }
    __syncthreads();
    float inv_row_sum=1.0f/smem[0];
    #pragma unroll
    for(int j=0;j<4;j++) {
        i=tid+j*block_size;
        *reinterpret_cast<float4*>(&output_start[i])=make_float4(reg_x[j].x*inv_row_sum,
            reg_x[j].y*inv_row_sum,
            reg_x[j].z*inv_row_sum,
            reg_x[j].w*inv_row_sum);
    }
}

```


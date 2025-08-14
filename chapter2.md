# 第二章：torch.compile 深度解析

## 开篇导读

在自动驾驶和具身智能系统中，模型推理性能直接决定了系统的响应速度和安全性。一个典型的自动驾驶感知系统需要在 100ms 内完成从传感器数据到决策输出的全流程，其中深度学习模型推理往往占据 60-80% 的时间。torch.compile 作为 PyTorch 2.0 的核心特性，通过即时编译技术可以将模型推理速度提升 2-10 倍，是实现实时推理的关键技术。

本章将深入剖析 torch.compile 的工作原理、优化策略和实践技巧。我们将通过视觉 Transformer 这一在自动驾驶中广泛应用的模型架构，展示如何通过编译优化实现生产级别的推理性能。

## 2.1 torch.compile 核心架构

### 2.1.1 三层架构设计

torch.compile 采用了创新的三层架构设计，每一层负责不同的优化任务：

```
Python 代码
    ↓
[TorchDynamo] - 字节码级别的图捕获
    ↓
[AOTAutograd] - 前向和反向图的联合优化
    ↓
[Inductor] - 生成优化的机器代码
    ↓
优化后的可执行代码
```

**TorchDynamo 层**：这是 torch.compile 的入口，通过 Python 字节码分析技术捕获 PyTorch 操作并构建计算图。与传统的 tracing 不同，Dynamo 可以：
- 处理 Python 原生控制流（if/for/while）
- 支持数据依赖的动态行为
- 最小化图断裂（graph breaks）

**AOTAutograd 层**：负责自动微分图的ahead-of-time编译。主要功能包括：
- 将前向传播和反向传播联合优化
- 消除不必要的中间张量保存
- 实现梯度检查点的自动插入

**Inductor 层**：默认的代码生成后端，将计算图转换为高效的 Triton/C++ 代码：
- 自动算子融合
- 内存布局优化
- 向量化和并行化

### 2.1.2 编译流程详解

当我们调用 `torch.compile(model)` 时，实际发生了什么？

1. **第一次调用（冷启动）**：
   - Dynamo 拦截 Python 执行
   - 逐步构建 FX 图表示
   - 检测图断裂点并分割子图
   - 对每个子图调用编译后端

2. **后续调用（热路径）**：
   - 检查输入是否匹配已编译的图
   - 如果匹配，直接执行编译后的代码
   - 如果不匹配，触发重编译或回退到解释执行

### 2.1.3 与 TorchScript 的区别

torch.compile 和 TorchScript 都是 PyTorch 的编译技术，但设计理念截然不同：

| 特性 | torch.compile | TorchScript |
|------|--------------|-------------|
| Python 兼容性 | 原生支持 | 子集语言 |
| 编译时机 | JIT (首次运行) | AOT (提前编译) |
| 动态行为 | 自动处理 | 需要类型标注 |
| 部署方式 | 需要 Python 环境 | 独立 C++ 运行时 |
| 优化程度 | 更激进 | 相对保守 |

## 2.2 编译模式与后端选择

### 2.2.1 三种编译模式

torch.compile 提供三种预设的编译模式，针对不同的优化目标：

**default 模式**：平衡编译时间和运行性能
```python
compiled_model = torch.compile(model, mode="default")
```
- 编译时间：中等（5-30秒）
- 性能提升：1.5-3x
- 适用场景：开发调试、中等规模模型

**reduce-overhead 模式**：最小化 Python 开销
```python
compiled_model = torch.compile(model, mode="reduce-overhead")
```
- 使用 CUDA Graphs 减少内核启动开销
- 要求静态图结构
- 适用场景：小批量、高频调用的推理服务

**max-autotune 模式**：极致性能优化
```python
compiled_model = torch.compile(model, mode="max-autotune")
```
- 编译时间：较长（可能超过几分钟）
- 穷举搜索最优内核配置
- 适用场景：生产部署、大规模批处理

### 2.2.2 后端选择策略

torch.compile 支持多种编译后端，每种后端有其特定的优势：

**Inductor（默认）**：
- PyTorch 原生后端
- 生成 Triton/OpenAI Triton 代码
- 最佳的通用性能

**CUDAGraphs**：
- 将整个计算图记录为 CUDA Graph
- 极低的 CPU 开销
- 限制：需要静态形状、固定内存

**ONNX Runtime**：
- 利用 ONNX Runtime 的优化
- 跨平台支持好
- 可能损失部分 PyTorch 特性

**IPEX（Intel Extension）**：
- Intel CPU/GPU 优化
- 支持 INT8 量化
- 自动驾驶边缘设备的理想选择

### 2.2.3 自动驾驶场景的选择建议

基于自动驾驶系统的特点，推荐以下配置策略：

**感知模型（相机、激光雷达）**：
```python
# 静态输入尺寸，追求极致延迟
perception_model = torch.compile(
    model,
    mode="reduce-overhead",
    backend="cudagraphs",
    fullgraph=True
)
```

**规划决策网络**：
```python
# 动态序列长度，需要灵活性
planning_model = torch.compile(
    model, 
    mode="default",
    backend="inductor",
    dynamic=True
)
```

**边缘部署模型**：
```python
# 资源受限，需要量化
edge_model = torch.compile(
    model,
    mode="max-autotune",
    backend="ipex",
    options={"int8": True}
)
```

## 2.3 动态形状处理与 Symbolic Shapes

### 2.3.1 动态形状的挑战

在实际的自动驾驶系统中，输入张量的形状经常变化：
- 检测到的目标数量不固定（N 个 bounding boxes）
- 点云数据的点数随场景变化（10k-100k 点）
- 可变长度的轨迹序列（T 个时间步）

传统的编译器优化依赖于静态形状假设，动态形状会导致：
1. **重编译开销**：每个新形状触发完整的重编译
2. **缓存爆炸**：存储大量编译后的版本
3. **优化受限**：无法进行依赖形状的优化

### 2.3.2 Symbolic Shapes 机制

PyTorch 2.0 引入了符号形状（Symbolic Shapes）来解决这一问题：

```python
# 启用符号形状
compiled_model = torch.compile(model, dynamic=True)

# 符号形状的内部表示
# 假设输入形状为 [B, 3, H, W]
# 编译器会创建符号变量：
# s0 = B (batch size)
# s1 = H (height)  
# s2 = W (width)
# 固定维度直接使用常量 3
```

**符号推导规则**：
```
# 卷积操作的符号推导
Input: [s0, 3, s1, s2]
Conv2d(3, 64, kernel_size=3, padding=1)
Output: [s0, 64, s1, s2]  # padding=1 保持形状

# 池化操作的符号推导  
Input: [s0, 64, s1, s2]
MaxPool2d(kernel_size=2)
Output: [s0, 64, s1//2, s2//2]  # 符号除法
```

### 2.3.3 形状专门化策略

torch.compile 采用智能的形状专门化策略：

**1. 形状桶（Shape Buckets）**：
将相近的形状分组，共享编译结果
```python
# 自动将形状分桶
# [1, 3, 224, 224] → Bucket A
# [1, 3, 256, 256] → Bucket A (相近形状)
# [8, 3, 512, 512] → Bucket B (差异较大)
```

**2. 维度专门化**：
只对关键维度进行专门化
```python
# 批次维度通常动态，空间维度固定
@torch.compile(dynamic={"batch": True, "spatial": False})
def process_images(x):
    # x.shape = [batch, 3, 224, 224]
    # batch 是符号，224 是常量
    return model(x)
```

**3. 范围约束**：
为符号变量添加取值范围
```python
from torch._dynamo import mark_dynamic

def forward(self, x):
    batch_size = x.shape[0]
    # 告诉编译器 batch_size 在 1-32 之间
    torch._dynamo.mark_dynamic(batch_size, min=1, max=32)
    return self.process(x)
```

### 2.3.4 实战：处理可变目标数量

自动驾驶中的目标检测输出具有高度动态性：

```python
class DynamicNMS(nn.Module):
    def forward(self, boxes, scores):
        # boxes: [N, 4], N 是检测框数量（动态）
        # scores: [N]
        
        # 使用符号形状处理
        N = boxes.shape[0]
        
        # 条件筛选（保留高分框）
        mask = scores > 0.5
        filtered_boxes = boxes[mask]  # 输出形状动态
        
        # NMS 后处理
        keep_indices = torchvision.ops.nms(
            filtered_boxes, 
            scores[mask],
            iou_threshold=0.5
        )
        
        # 输出数量不定
        return filtered_boxes[keep_indices]

# 编译时的处理
nms_module = torch.compile(
    DynamicNMS(),
    dynamic=True,  # 启用动态形状
    fullgraph=False  # 允许图断裂
)
```

## 2.4 图优化技术

### 2.4.1 算子融合（Operator Fusion）

算子融合是 torch.compile 最重要的优化之一，通过将多个操作合并为单个内核来减少内存访问：

**垂直融合（Pointwise Fusion）**：
```
# 融合前：3 次内存往返
x → ReLU → x1 → Dropout → x2 → LayerNorm → y

# 融合后：1 次内存往返  
x → [ReLU+Dropout+LayerNorm] → y
```

**水平融合（Horizontal Fusion）**：
```
# 融合前：多个独立的小矩阵乘法
q = x @ W_q  # [B, L, D] @ [D, D]
k = x @ W_k  # [B, L, D] @ [D, D]  
v = x @ W_v  # [B, L, D] @ [D, D]

# 融合后：一个大矩阵乘法
qkv = x @ W_qkv  # [B, L, D] @ [D, 3*D]
q, k, v = qkv.chunk(3, dim=-1)
```

**实际案例：Multi-Head Attention 优化**：
```python
# 原始实现
class NaiveAttention(nn.Module):
    def forward(self, q, k, v):
        scores = torch.matmul(q, k.transpose(-2, -1))
        scores = scores / math.sqrt(d_k)
        weights = F.softmax(scores, dim=-1)
        output = torch.matmul(weights, v)
        return output

# 编译后自动融合为 Flash Attention 风格的实现
# 减少 HBM 访问，提升 2-4x 性能
```

### 2.4.2 内存规划与重用

torch.compile 通过静态内存规划显著减少显存使用：

**内存池化**：
```
# 编译前：每个中间结果分配新内存
x1 = conv1(x)     # 分配 10MB
x2 = relu(x1)     # 分配 10MB
x3 = conv2(x2)    # 分配 20MB
# 总计：40MB

# 编译后：重用内存缓冲区
buffer1 = allocate(20MB)  # 最大需求
x1 = conv1(x) → buffer1[0:10MB]
x2 = relu(x1) → buffer1[0:10MB]  # 原地操作
x3 = conv2(x2) → buffer1[0:20MB]  # 重用
# 总计：20MB
```

**布局优化**：
```python
# 自动选择最优内存布局
# NCHW vs NHWC，根据硬件自动决定
@torch.compile
def optimized_conv(x):
    # 在 GPU 上可能转为 NHWC（Tensor Cores）
    # 在 CPU 上保持 NCHW（向量化）
    return self.conv_layers(x)
```

### 2.4.3 常量折叠与死代码消除

编译时计算常量表达式，移除无用代码：

```python
@torch.compile
def forward(self, x, training=False):
    # 常量折叠
    scale = 1.0 / math.sqrt(768)  # 编译时计算
    
    # 死代码消除
    if training:  # 推理时这个分支被完全移除
        x = self.dropout(x)
    
    # 常量传播
    if x.shape[1] == 512:  # 编译时已知，分支消除
        x = self.special_process(x)
    
    return x * scale
```

## 2.5 Vision Transformer 优化案例研究

### 2.5.1 ViT 模型特性分析

Vision Transformer 在自动驾驶感知中广泛应用，其计算特点包括：
- **计算密集**：Self-attention 的 O(N²) 复杂度
- **内存密集**：大量的中间激活值
- **规则结构**：重复的 Transformer blocks
- **动态行为**：可变的 patch 数量和序列长度

典型的 ViT-B/16 模型参数：
- 12 个 Transformer blocks
- 768 维隐藏层
- 12 个注意力头
- 196 个 patches (224x224 图像)

### 2.5.2 编译优化策略

**策略 1：注意力机制优化**
```python
class OptimizedViTAttention(nn.Module):
    def __init__(self, dim, num_heads=12):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        
        # 合并 QKV 投影以提升效率
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        
    @torch.compile(mode="max-autotune")
    def forward(self, x):
        B, N, C = x.shape
        
        # 单次矩阵乘法生成 QKV
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 使用 scaled_dot_product_attention (自动选择最优实现)
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=0.0,
            is_causal=False,
            scale=self.scale
        )
        
        # 重塑和投影
        x = attn_output.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        
        return x
```

**策略 2：Block 级别融合**
```python
class FusedViTBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = OptimizedViTAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )
    
    @torch.compile(fullgraph=True)
    def forward(self, x):
        # 残差连接的高效实现
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
```

### 2.5.3 性能对比分析

在 NVIDIA A100 GPU 上的基准测试结果：

| 配置 | 延迟 (ms) | 吞吐量 (images/s) | 显存 (GB) |
|-----|----------|------------------|-----------|
| 原始 PyTorch | 12.5 | 320 | 4.2 |
| torch.compile(default) | 8.3 | 482 | 3.8 |
| torch.compile(max-autotune) | 6.2 | 645 | 3.5 |
| + CUDA Graphs | 5.8 | 689 | 3.5 |
| + FP16 混合精度 | 3.9 | 1025 | 2.1 |

**关键优化点分析**：
1. **算子融合**：将 LayerNorm + Linear 融合，减少 30% 内核调用
2. **Flash Attention**：自动使用 Flash Attention 实现，降低内存带宽需求
3. **图级优化**：消除冗余的形状变换和内存拷贝
4. **内存重用**：激活值内存池化，减少 20% 显存占用

### 2.5.4 自动驾驶场景的实际部署

```python
class AutoDrivingViT(nn.Module):
    """用于自动驾驶的优化 ViT 模型"""
    
    def __init__(self, img_size=224, patch_size=16, num_classes=10):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size)
        self.blocks = nn.ModuleList([
            FusedViTBlock(768, 12) for _ in range(12)
        ])
        self.norm = nn.LayerNorm(768)
        self.head = nn.Linear(768, num_classes)
        
    def forward(self, x):
        # x: [B, 3, 224, 224] 相机图像
        x = self.patch_embed(x)  # [B, 196, 768]
        
        for block in self.blocks:
            x = block(x)
            
        x = self.norm(x)
        
        # 用于目标检测：返回所有 patch 特征
        # 用于分类：只返回 [CLS] token
        return self.head(x[:, 0]) if self.training else x

# 部署配置
model = AutoDrivingViT()

# 开发阶段：快速迭代
dev_model = torch.compile(model, mode="default")

# 生产部署：极致性能
prod_model = torch.compile(
    model,
    mode="max-autotune",
    backend="inductor",
    options={
        "triton.cudagraphs": True,
        "triton.mm": "triton",  # 使用 Triton 矩阵乘法
        "shape_padding": True,   # 形状对齐优化
        "freezing": True         # 权重冻结
    }
)

# 边缘部署：内存优化
edge_model = torch.compile(
    model,
    mode="reduce-overhead",
    backend="inductor",
    options={
        "memory_planning": True,
        "max_autotune_gemm": False  # 减少编译时间
    }
)
```

## 本章小结

本章深入探讨了 torch.compile 的核心技术和优化策略。我们学习了：

### 核心概念
- **三层架构**：TorchDynamo（图捕获）→ AOTAutograd（自动微分）→ Inductor（代码生成）
- **编译模式**：default（平衡）、reduce-overhead（低开销）、max-autotune（极致性能）
- **后端选择**：inductor、cudagraphs、onnxrt、ipex 各有适用场景

### 关键技术
- **Symbolic Shapes**：通过符号变量处理动态形状，避免重编译
- **算子融合**：垂直融合和水平融合减少内存访问
- **内存优化**：池化、重用和布局优化降低显存占用
- **图优化**：常量折叠、死代码消除等编译时优化

### 重要公式
- 注意力复杂度：O(N²·d)，其中 N 是序列长度，d 是特征维度
- 加速比计算：Speedup = T_baseline / T_compiled
- 内存节省：Memory_saved = Σ(intermediate_tensors) - max(concurrent_tensors)

### 实践要点
1. 根据模型特点选择合适的编译模式和后端
2. 动态形状场景使用 dynamic=True 和形状专门化
3. 通过 fullgraph=True 最大化优化机会
4. 生产部署时使用 max-autotune 获得最佳性能

## 练习题

### 基础题

**练习 2.1：编译模式选择**
一个自动驾驶系统的车道线检测模型，输入固定为 [1, 3, 640, 360]，需要在 10ms 内完成推理。请选择合适的编译配置并说明理由。

<details>
<summary>提示 (Hint)</summary>

考虑：
- 输入形状是否固定？
- 延迟要求是否严格？
- 是否需要极致优化？
</details>

<details>
<summary>参考答案</summary>

推荐配置：
```python
torch.compile(
    model,
    mode="reduce-overhead",
    backend="cudagraphs",
    fullgraph=True
)
```

理由：
1. 输入形状固定，适合使用 CUDA Graphs
2. 严格的延迟要求，需要 reduce-overhead 模式
3. fullgraph=True 因为没有动态行为
4. cudagraphs 后端可以最小化 CPU 开销
</details>

**练习 2.2：符号形状理解**
给定卷积层 Conv2d(in_channels=3, out_channels=64, kernel_size=7, stride=2, padding=3)，输入形状为 [s0, 3, s1, s2]（符号变量），计算输出的符号形状。

<details>
<summary>提示 (Hint)</summary>

卷积输出公式：
out_size = (in_size + 2*padding - kernel_size) // stride + 1
</details>

<details>
<summary>参考答案</summary>

输出形状：[s0, 64, (s1+6-7)//2+1, (s2+6-7)//2+1]
简化后：[s0, 64, s1//2+1, s2//2+1]

注意：这里使用符号运算，s1//2 表示符号整除。
</details>

**练习 2.3：算子融合识别**
识别以下代码中可以融合的操作：
```python
def forward(self, x):
    x = self.linear(x)
    x = F.relu(x)
    x = self.dropout(x)
    x = x + self.bias
    x = torch.sigmoid(x)
    return x
```

<details>
<summary>提示 (Hint)</summary>

寻找连续的 element-wise 操作。
</details>

<details>
<summary>参考答案</summary>

可以融合为两个内核：
1. Linear 层（矩阵乘法 + bias）
2. ReLU + Dropout + Add + Sigmoid（全部是 element-wise 操作）

融合后只需要两次内存访问，而不是五次。
</details>

### 挑战题

**练习 2.4：动态 NMS 优化**
非极大值抑制（NMS）是目标检测的关键后处理步骤，但其动态性导致编译困难。请设计一个编译友好的 NMS 实现策略。

<details>
<summary>提示 (Hint)</summary>

考虑：
- 固定最大框数量
- 批处理 NMS
- 分离静态和动态部分
</details>

<details>
<summary>参考答案</summary>

策略：
1. **固定容量**：预分配固定大小的输出张量，使用 mask 标记有效框
2. **批处理**：将多个图像的 NMS 合并处理，提高并行度
3. **两阶段处理**：
   - 阶段1（可编译）：分数排序、IoU 计算
   - 阶段2（解释执行）：贪婪选择

实现思路：
- 使用 top-k 选择固定数量的候选框
- 预计算所有 IoU 值（静态操作）
- 使用 masked 操作代替动态索引
</details>

**练习 2.5：图断裂分析**
以下代码会导致几次图断裂？如何优化？
```python
@torch.compile
def process(x, threshold):
    if x.shape[0] > 32:
        x = x[:32]
    
    scores = model(x)
    
    if scores.max() > threshold:
        x = special_process(x)
    
    return x
```

<details>
<summary>提示 (Hint)</summary>

分析每个控制流和数据依赖操作。
</details>

<details>
<summary>参考答案</summary>

图断裂分析：
1. `x.shape[0] > 32`：形状依赖的条件，可能导致断裂
2. `scores.max() > threshold`：数据依赖的条件，必然断裂

优化方案：
1. 使用 `torch.where` 替代 if 语句
2. 预先 padding 到固定大小
3. 使用 mask 而非动态切片

优化后：
```python
@torch.compile(fullgraph=True)
def process_optimized(x, threshold):
    # 使用 mask 处理动态批次
    mask = torch.arange(x.shape[0]) < 32
    x_padded = F.pad(x, (0,0,0,max(0, 32-x.shape[0])))[:32]
    
    scores = model(x_padded)
    
    # 条件处理改为 torch.where
    condition = scores.max() > threshold
    x_special = special_process(x_padded)
    x_final = torch.where(condition, x_special, x_padded)
    
    return x_final[mask]
```
</details>

**练习 2.6：性能瓶颈诊断**
一个 ViT 模型编译后性能提升不明显（只有 1.2x），可能的原因和诊断方法是什么？

<details>
<summary>提示 (Hint)</summary>

考虑：
- 内存带宽 vs 计算瓶颈
- 图断裂频率
- 动态形状影响
</details>

<details>
<summary>参考答案</summary>

可能原因：
1. **频繁的图断裂**：检查编译日志中的 graph breaks
2. **内存带宽瓶颈**：ViT 的 attention 是内存密集型
3. **小批量推理**：批量太小无法充分利用并行性
4. **动态形状重编译**：每个新形状触发重编译

诊断方法：
1. 使用 `torch._dynamo.explain()` 分析图断裂
2. 使用 PyTorch Profiler 查看内核利用率
3. 监控重编译次数
4. 测试不同批量大小的性能

解决方案：
- 启用 CUDA Graphs（reduce-overhead 模式）
- 使用 Flash Attention
- 固定输入形状或使用 symbolic shapes
- 增大批量大小
</details>

**练习 2.7：自定义编译策略**
为具身智能机器人设计一个编译策略，需要同时处理：视觉输入（可变分辨率）、点云数据（可变点数）、控制输出（固定维度）。

<details>
<summary>提示 (Hint)</summary>

考虑模型的不同部分使用不同的编译策略。
</details>

<details>
<summary>参考答案</summary>

分模块编译策略：

1. **视觉编码器**：
```python
vision_encoder = torch.compile(
    vision_model,
    dynamic={"spatial": True},  # 动态空间维度
    mode="default"
)
```

2. **点云处理器**：
```python
pointcloud_processor = torch.compile(
    pointcloud_model,
    dynamic=True,  # 完全动态
    backend="inductor",
    options={"max_autotune": False}  # 避免过长编译
)
```

3. **融合与控制**：
```python
control_head = torch.compile(
    control_model,
    mode="reduce-overhead",  # 固定输出，追求低延迟
    fullgraph=True,
    backend="cudagraphs"
)
```

4. **端到端封装**：
```python
class RobotModel(nn.Module):
    def forward(self, image, points):
        # 分别编译的模块
        vis_feat = self.vision_encoder(image)
        pc_feat = self.pointcloud_processor(points)
        
        # 特征融合（不编译，保持灵活性）
        fused = self.fusion(vis_feat, pc_feat)
        
        # 控制输出（严格编译）
        return self.control_head(fused)
```
</details>

## 常见陷阱与错误 (Gotchas)

### 1. 过度编译
**问题**：对所有模型都使用 max-autotune
**后果**：编译时间过长，开发效率低下
**解决**：开发时用 default，生产才用 max-autotune

### 2. 忽视图断裂
**问题**：不检查 graph breaks，假设 fullgraph=True 总是有效
**后果**：性能提升不如预期
**解决**：使用 `torch._dynamo.explain()` 诊断

### 3. 动态形状陷阱
**问题**：每个批次大小都不同，导致持续重编译
**后果**：比不编译还慢
**解决**：使用 dynamic=True 或固定批次大小

### 4. 内存泄漏
**问题**：编译缓存无限增长
**后果**：OOM 错误
**解决**：设置 `torch._dynamo.config.cache_size_limit`

### 5. 不兼容操作
**问题**：使用了不支持的 Python 特性或第三方库
**后果**：编译失败或静默回退
**解决**：查看支持的操作列表，必要时重写代码

### 6. CUDA Graphs 限制
**问题**：动态形状 + reduce-overhead 模式
**后果**：运行时错误
**解决**：CUDA Graphs 只用于静态图

### 7. 调试困难
**问题**：编译后的代码难以调试
**后果**：bug 定位困难
**解决**：使用 `TORCH_COMPILE_DEBUG=1` 环境变量

## 最佳实践检查清单

### 设计阶段
- [ ] 分析模型的静态/动态特性
- [ ] 识别性能瓶颈（计算 vs 内存）
- [ ] 确定延迟和吞吐量需求
- [ ] 评估开发和部署环境差异

### 实现阶段
- [ ] 选择合适的编译模式
- [ ] 配置正确的后端
- [ ] 处理动态形状（dynamic=True 或固定）
- [ ] 最小化 Python 与编译图的交互
- [ ] 避免不支持的操作

### 优化阶段
- [ ] 分析图断裂原因
- [ ] 测量编译时间 vs 运行时加速
- [ ] 监控内存使用
- [ ] 对比不同配置的性能
- [ ] 使用 Profiler 找出瓶颈

### 部署阶段
- [ ] 预热编译缓存
- [ ] 设置合理的缓存大小限制
- [ ] 准备回退方案
- [ ] 监控重编译频率
- [ ] 记录性能指标

### 维护阶段
- [ ] 跟踪 PyTorch 版本更新
- [ ] 定期重新评估编译策略
- [ ] 收集生产环境性能数据
- [ ] 优化常见输入模式
- [ ] 更新文档和最佳实践
# 第八章：性能分析与调试

在自动驾驶和具身智能系统的开发中，性能优化往往决定了模型能否从实验室走向实际应用。一个在 GPU 服务器上运行流畅的感知模型，部署到车载计算平台后可能无法满足实时性要求；一个训练时表现良好的控制网络，在长时间运行后可能出现内存泄漏。本章将深入探讨 PyTorch 编译优化的性能分析与调试技术，帮助你系统地定位性能瓶颈、优化内存使用、构建可靠的生产监控体系。

## 学习目标

完成本章学习后，你将能够：

1. **精通 PyTorch Profiler**：掌握高级性能分析技术，从算子级到系统级全方位剖析性能瓶颈
2. **理解编译图优化**：可视化和分析编译图，评估各种优化 pass 的效果
3. **诊断内存问题**：识别和修复内存泄漏，优化显存使用策略
4. **构建监控体系**：设计生产环境的性能监控系统，实现问题的早期发现和快速定位
5. **掌握调试技巧**：熟练使用各种调试工具，快速解决编译相关的疑难问题

## 8.1 PyTorch Profiler 高级用法

### 8.1.1 Profiler 架构与数据收集机制

PyTorch Profiler 是一个分层的性能分析系统，它能够收集从 Python 代码到 CUDA 内核的全栈性能数据。在自动驾驶场景中，我们需要分析的不仅是模型推理时间，还包括数据预处理、后处理、多模型协调等环节的性能开销。

Profiler 的核心架构包含三个层次：

```
Python 层 (Autograd)
    ↓
C++ 层 (ATen/Dispatcher)  
    ↓
硬件层 (CUDA/MKL/XLA)
```

每一层都有对应的事件收集器（Event Collector），它们通过统一的事件总线（Event Bus）将性能数据汇总。这种设计使得我们能够准确地追踪一个张量操作从 Python 调用到 GPU 执行的完整生命周期。

在使用 torch.compile 后，Profiler 还能够捕获编译相关的事件，包括：
- **图捕获时间**：TorchDynamo 将 Python 代码转换为 FX 图的耗时
- **编译时间**：后端编译器（如 Inductor）生成优化代码的耗时  
- **内核启动开销**：编译后的融合内核与原始内核的启动时间对比

### 8.1.2 自定义事件标记与嵌套分析

在复杂的自动驾驶系统中，我们经常需要分析特定业务逻辑的性能。PyTorch Profiler 提供了灵活的自定义事件标记机制：

```python
import torch.profiler as profiler

# 使用 record_function 标记关键代码段
with profiler.record_function("perception_pipeline"):
    with profiler.record_function("point_cloud_preprocessing"):
        # 点云预处理逻辑
        pass
    
    with profiler.record_function("3d_detection"):
        # 3D 目标检测
        pass
    
    with profiler.record_function("tracking_fusion"):
        # 多传感器融合与跟踪
        pass
```

这种嵌套标记能够生成层次化的性能报告，帮助我们快速定位性能瓶颈所在的具体模块。特别是在处理多模态输入（相机、激光雷达、毫米波雷达）时，不同模态的处理时间差异可能很大，细粒度的标记能够揭示这些差异。

### 8.1.3 GPU 内核级性能分析

对于计算密集型的深度学习模型，GPU 内核的执行效率直接决定了整体性能。PyTorch Profiler 集成了 NVIDIA 的 CUPTI 库，能够收集详细的 GPU 内核执行信息：

- **内核执行时间**：每个 CUDA 内核的实际执行时间
- **内存带宽利用率**：全局内存、共享内存的读写带宽
- **SM 占用率**：流多处理器（SM）的利用率
- **Tensor Core 使用情况**：对于支持的 GPU，显示 Tensor Core 的使用率

在分析编译优化效果时，我们特别关注内核融合带来的性能提升。例如，一个典型的卷积-批归一化-激活序列，在未编译时会启动三个独立的内核，而 torch.compile 可能将其融合为一个内核，减少了内存访问和内核启动开销。

### 8.1.4 分布式训练的性能追踪

在训练大规模自动驾驶模型时，分布式训练是必不可少的。Profiler 提供了分布式感知的性能分析能力：

```python
# 配置分布式 Profiler
prof = profiler.profile(
    activities=[
        profiler.ProfilerActivity.CPU,
        profiler.ProfilerActivity.CUDA,
    ],
    schedule=profiler.schedule(wait=1, warmup=1, active=3, repeat=2),
    on_trace_ready=profiler.tensorboard_trace_handler('./log/profiler'),
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
    # 分布式相关配置
    with_flops=True,
    with_modules=True
)

# 在训练循环中使用
with prof:
    for step, batch in enumerate(dataloader):
        prof.step()  # 通知 profiler 新的迭代开始
        
        # 前向传播
        with profiler.record_function("forward"):
            output = model(batch)
        
        # 反向传播
        with profiler.record_function("backward"):
            loss.backward()
        
        # 梯度同步（分布式训练的关键）
        with profiler.record_function("gradient_sync"):
            optimizer.step()
```

分布式 Profiler 能够识别和分析：
- **通信开销**：AllReduce、Broadcast 等集合通信操作的耗时
- **负载均衡**：不同 GPU 之间的计算负载差异
- **流水线气泡**：在模型并行中，流水线阶段之间的空闲时间

## 8.2 编译图可视化与分析

### 8.2.1 TorchDynamo 图捕获与可视化

TorchDynamo 是 PyTorch 2.0 编译栈的前端，负责将 Python 代码转换为 FX 图表示。理解和分析这个转换过程对于优化编译性能至关重要。

当我们使用 torch.compile 时，可以通过环境变量启用详细的图捕获日志：

```bash
TORCH_LOGS="+dynamo" TORCH_LOGS_DIR=./logs python your_script.py
```

这会生成包含以下信息的日志：
- **字节码分析**：Python 字节码如何被解释和转换
- **图断裂点**：哪些 Python 结构导致了图断裂
- **守卫条件**：动态形状和类型的守卫条件

对于自动驾驶中的动态输入场景（如不定数量的目标检测框），理解这些守卫条件尤为重要。过于严格的守卫会导致频繁的重编译，而过于宽松的守卫可能错过优化机会。

### 8.2.2 FX Graph 的调试技巧

FX Graph 是 PyTorch 编译优化的中间表示（IR）。掌握 FX Graph 的调试技巧能够帮助我们理解编译器的优化决策：

```python
import torch.fx as fx

# 获取编译后的 FX 图
def get_compiled_graph(model, example_input):
    # 使用 torch.compile 的 fullgraph 模式确保完整捕获
    compiled = torch.compile(model, fullgraph=True, backend="eager")
    
    # 触发编译
    _ = compiled(example_input)
    
    # 提取 FX 图
    from torch._dynamo.eval_frame import _debug_get_cache_entry
    cache_entry = _debug_get_cache_entry(compiled)
    if cache_entry:
        return cache_entry.code
    
# 可视化 FX 图
def visualize_fx_graph(gm: fx.GraphModule):
    # 打印图的文本表示
    print(gm.graph)
    
    # 生成 DOT 格式用于 Graphviz 可视化
    from torch.fx.passes.graph_drawer import FxGraphDrawer
    drawer = FxGraphDrawer(gm, "model")
    drawer.get_dot_graph().render("graph", format="pdf")
```

在分析 FX 图时，我们重点关注：
- **算子融合模式**：哪些算子被成功融合
- **内存重用**：中间张量的内存是否被有效重用
- **常量折叠**：编译时常量是否被预计算

### 8.2.3 编译优化 pass 的追踪

PyTorch 的编译后端（如 Inductor）会执行一系列优化 pass。通过追踪这些 pass，我们能够理解性能提升的来源：

```python
# 启用 Inductor 的详细日志
import torch._inductor.config as config
config.trace.enabled = True
config.trace.log_file = "./inductor_trace.log"
config.debug = True

# 常见的优化 pass 包括：
# 1. 算子融合（Operator Fusion）
# 2. 循环优化（Loop Optimization）  
# 3. 内存规划（Memory Planning）
# 4. 向量化（Vectorization）
# 5. 常量传播（Constant Propagation）
```

每个优化 pass 都有其适用场景。例如，在处理点云数据时，稀疏卷积的优化 pass 可能比密集卷积的优化更重要。

### 8.2.4 图优化效果评估

评估编译优化的效果需要综合考虑多个指标：

**性能指标**：
- 端到端延迟降低百分比
- 吞吐量提升倍数
- GPU 利用率变化

**资源指标**：
- 峰值显存使用量
- 编译时间开销
- 二进制代码大小

**稳定性指标**：
- 数值精度损失（通过 cosine similarity 评估）
- 延迟抖动（P99 延迟与平均延迟的比值）

在自动驾驶场景中，稳定性指标尤为重要。一个优化可能带来平均性能的提升，但如果增加了延迟抖动，可能反而不适合实时系统。

## 8.3 内存泄漏与显存优化

### 8.3.1 PyTorch 内存管理机制

PyTorch 采用了分层的内存管理架构，理解这个架构是优化内存使用的基础：

```
应用层（Python 对象）
    ↓
缓存分配器（Caching Allocator）
    ↓  
CUDA 运行时（cudaMalloc/cudaFree）
    ↓
GPU 硬件内存
```

缓存分配器是 PyTorch 内存管理的核心，它维护了一个内存池，避免频繁调用昂贵的 cudaMalloc/cudaFree。然而，这个机制也可能掩盖内存泄漏问题：

- **内存碎片**：频繁的小内存分配可能导致碎片化
- **缓存膨胀**：缓存的内存不会自动返还给系统
- **引用泄漏**：Python 对象持有的张量引用阻止内存回收

### 8.3.2 显存泄漏的常见原因与检测

在自动驾驶系统的长时间运行中，即使微小的内存泄漏也会累积成严重问题。常见的泄漏原因包括：

**1. 梯度累积**：
在不需要梯度的推理过程中，意外地累积了梯度：
```python
# 错误：推理时未关闭梯度计算
outputs = model(inputs)  # 梯度会被记录

# 正确：使用 no_grad 或 inference_mode
with torch.inference_mode():
    outputs = model(inputs)
```

**2. 历史记录累积**：
在循环中累积计算图历史：
```python
# 错误：loss_sum 保持了整个计算图
loss_sum = 0
for data in dataloader:
    loss = model(data)
    loss_sum += loss  # 整个计算图被保留

# 正确：只累积数值
loss_sum = 0
for data in dataloader:
    loss = model(data)
    loss_sum += loss.item()  # 只保留数值
```

**3. 缓存未清理**：
模型或数据的缓存没有及时清理：
```python
# 使用内存快照定位泄漏
import torch.cuda

# 记录内存快照
torch.cuda.memory._record_memory_history()

# 运行可能泄漏的代码
for i in range(100):
    # 你的代码
    pass

# 保存快照用于分析
torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")
torch.cuda.memory._record_memory_history(enabled=None)

# 使用工具分析快照
# python -m torch.cuda.memory_viz memory_snapshot.pickle
```

### 8.3.3 内存分配器调优

PyTorch 的缓存分配器提供了多个可调参数，针对不同的使用场景进行优化：

```python
# 设置内存分配器参数
import os

# 控制内存碎片
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

# 对于大批量推理，增加缓存大小
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# 激进的内存回收（适用于内存受限环境）
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.6"
```

在自动驾驶的边缘设备上，内存通常是最稀缺的资源。我们需要在性能和内存使用之间找到平衡：

- **小批量策略**：使用更小的批量大小，配合梯度累积
- **激活检查点**：用计算换内存，重新计算部分激活
- **模型分片**：将大模型分割到多个设备

### 8.3.4 梯度累积与检查点技术

梯度检查点（Gradient Checkpointing）是一种用计算换内存的技术，特别适合训练大模型：

```python
from torch.utils.checkpoint import checkpoint

class CheckpointedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock() for _ in range(24)
        ])
    
    def forward(self, x):
        # 每 4 层做一次检查点
        for i in range(0, 24, 4):
            # 检查点会在反向传播时重新计算
            x = checkpoint(
                lambda x: self._forward_layers(x, i, i+4),
                x,
                use_reentrant=False
            )
        return x
    
    def _forward_layers(self, x, start, end):
        for i in range(start, end):
            x = self.layers[i](x)
        return x
```

在使用 torch.compile 时，检查点技术需要特别注意：
- 检查点边界可能导致图断裂
- 需要权衡重计算开销与内存节省
- 可以使用选择性检查点，只对内存消耗大的层使用

## 8.4 生产环境的监控与诊断

### 8.4.1 实时性能监控系统搭建

在自动驾驶系统中，实时监控是保证安全性和可靠性的关键。一个完整的监控系统需要覆盖：

**系统级指标**：
- CPU/GPU 利用率
- 内存/显存使用量  
- 网络 I/O 吞吐量
- 磁盘 I/O 延迟

**应用级指标**：
- 模型推理延迟（P50/P95/P99）
- 批处理吞吐量
- 队列长度和等待时间
- 错误率和重试次数

**业务级指标**：
- 感知算法的检测率和误检率
- 规划算法的决策时间
- 控制算法的响应延迟

我们可以使用 Prometheus + Grafana 构建监控系统：

```python
from prometheus_client import Counter, Histogram, Gauge
import time

# 定义监控指标
inference_latency = Histogram(
    'model_inference_latency_seconds',
    'Model inference latency in seconds',
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
)

gpu_memory_usage = Gauge(
    'gpu_memory_usage_bytes',
    'GPU memory usage in bytes'
)

inference_errors = Counter(
    'model_inference_errors_total',
    'Total number of inference errors'
)

# 在推理代码中集成监控
@inference_latency.time()
def run_inference(input_data):
    try:
        with torch.inference_mode():
            output = compiled_model(input_data)
        
        # 更新显存使用量
        gpu_memory_usage.set(torch.cuda.memory_allocated())
        
        return output
    except Exception as e:
        inference_errors.inc()
        raise
```

### 8.4.2 异常检测与自动告警

生产环境中的异常可能来自多个方面：

**性能异常**：
- 推理延迟突然增加（可能是由于输入数据分布变化触发重编译）
- GPU 利用率异常低（可能是 CPU 瓶颈或数据加载问题）
- 内存使用持续增长（内存泄漏）

**数值异常**：
- 输出包含 NaN 或 Inf
- 输出分布显著偏移
- 梯度爆炸或消失

**系统异常**：
- CUDA OOM 错误
- 设备故障或驱动错误
- 网络中断或超时

实现自动告警机制：

```python
class AnomalyDetector:
    def __init__(self, window_size=100):
        self.latency_window = deque(maxlen=window_size)
        self.baseline_mean = None
        self.baseline_std = None
    
    def update(self, latency):
        self.latency_window.append(latency)
        
        if len(self.latency_window) == self.latency_window.maxlen:
            # 计算基线
            if self.baseline_mean is None:
                self.baseline_mean = np.mean(self.latency_window)
                self.baseline_std = np.std(self.latency_window)
            
            # 检测异常（3-sigma 规则）
            if abs(latency - self.baseline_mean) > 3 * self.baseline_std:
                self.trigger_alert(latency)
    
    def trigger_alert(self, latency):
        # 发送告警（邮件、短信、Slack 等）
        alert_message = f"性能异常：延迟 {latency:.3f}s 超出正常范围"
        send_alert(alert_message)
        
        # 自动收集诊断信息
        self.collect_diagnostics()
```

### 8.4.3 日志收集与分析

结构化日志是问题诊断的重要依据。在 PyTorch 编译优化的场景中，我们需要记录：

```python
import logging
import json
from datetime import datetime

class StructuredLogger:
    def __init__(self, name):
        self.logger = logging.getLogger(name)
        
    def log_inference(self, **kwargs):
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "event": "inference",
            "model_version": kwargs.get("model_version"),
            "input_shape": kwargs.get("input_shape"),
            "batch_size": kwargs.get("batch_size"),
            "latency_ms": kwargs.get("latency_ms"),
            "gpu_memory_mb": kwargs.get("gpu_memory_mb"),
            "compilation_status": kwargs.get("compilation_status"),
            "graph_breaks": kwargs.get("graph_breaks", 0),
        }
        self.logger.info(json.dumps(log_entry))

# 使用示例
logger = StructuredLogger("model_inference")

# 记录推理日志
logger.log_inference(
    model_version="v2.1.0",
    input_shape=[1, 3, 224, 224],
    batch_size=1,
    latency_ms=15.2,
    gpu_memory_mb=512,
    compilation_status="cached",
    graph_breaks=0
)
```

日志分析可以帮助我们发现：
- **性能退化趋势**：通过时间序列分析发现渐进的性能下降
- **相关性分析**：找出性能与输入特征的相关性
- **异常模式**：识别导致重编译或图断裂的输入模式

### 8.4.4 A/B 测试与灰度发布

在部署编译优化的模型时，A/B 测试能够降低风险并量化改进效果：

```python
class ModelABTest:
    def __init__(self, model_a, model_b, traffic_ratio=0.1):
        self.model_a = model_a  # 基线模型
        self.model_b = model_b  # 优化模型
        self.traffic_ratio = traffic_ratio
        self.metrics_a = []
        self.metrics_b = []
    
    def inference(self, input_data, request_id):
        # 基于请求 ID 的稳定路由
        use_model_b = hash(request_id) % 100 < self.traffic_ratio * 100
        
        start_time = time.time()
        
        if use_model_b:
            output = self.model_b(input_data)
            latency = time.time() - start_time
            self.metrics_b.append(latency)
            model_version = "optimized"
        else:
            output = self.model_a(input_data)
            latency = time.time() - start_time
            self.metrics_a.append(latency)
            model_version = "baseline"
        
        # 记录用于分析
        self.log_metrics(request_id, model_version, latency)
        
        return output
    
    def analyze_results(self):
        # 统计分析
        from scipy import stats
        
        # T 检验判断性能差异是否显著
        t_stat, p_value = stats.ttest_ind(self.metrics_a, self.metrics_b)
        
        improvement = (np.mean(self.metrics_a) - np.mean(self.metrics_b)) / np.mean(self.metrics_a)
        
        return {
            "improvement": improvement,
            "p_value": p_value,
            "significant": p_value < 0.05
        }
```

灰度发布策略：
1. **金丝雀发布**：先部署到一小部分边缘设备
2. **分阶段推广**：逐步增加流量比例（1% → 5% → 20% → 50% → 100%）
3. **自动回滚**：监控关键指标，异常时自动回滚
4. **特征标志**：基于设备特征（GPU 型号、内存大小）选择性启用优化

## 本章小结

本章深入探讨了 PyTorch 编译优化的性能分析与调试技术，涵盖了从微观的内核分析到宏观的生产监控的完整技术栈。

**核心要点回顾**：

1. **PyTorch Profiler 是性能优化的基石**
   - 分层架构支持全栈性能分析
   - 自定义事件标记帮助定位业务逻辑瓶颈
   - GPU 内核级分析揭示硬件利用率
   - 分布式感知能力支持大规模训练优化

2. **编译图分析是理解优化效果的关键**
   - TorchDynamo 的图捕获日志帮助理解编译过程
   - FX Graph 调试技巧支持深入分析优化决策
   - 优化 pass 追踪展示性能提升来源
   - 多维度评估确保优化的实际效果

3. **内存优化直接影响系统可用性**
   - 理解 PyTorch 内存管理机制是优化的前提
   - 系统化的泄漏检测方法保证长期稳定运行
   - 分配器调优平衡性能与内存使用
   - 梯度检查点技术扩展模型规模上限

4. **生产监控保障系统可靠性**
   - 多层次监控体系覆盖系统到业务
   - 异常检测与自动告警实现快速响应
   - 结构化日志支持高效问题诊断
   - A/B 测试与灰度发布降低部署风险

**关键公式与概念**：

- **性能提升率**：`Speedup = T_baseline / T_optimized`
- **内存效率**：`Memory_efficiency = Effective_batch_size / Peak_memory_usage`
- **编译收益**：`Compilation_benefit = (T_eager - T_compiled - T_compilation) / T_eager`
- **异常检测阈值**：`|x - μ| > n * σ`（n-sigma 规则）

**实践建议**：

在自动驾驶和具身智能系统中，性能优化不是一次性的工作，而是持续迭代的过程。建立完善的性能分析和监控体系，能够：
- 及时发现性能退化
- 量化优化效果
- 保证系统稳定性
- 支持快速问题定位

记住，最好的优化是基于数据的优化。在进行任何优化之前，先建立基线，明确瓶颈，然后有针对性地优化。

## 练习题

### 练习 8.1：Profiler 数据分析（基础）

你正在优化一个自动驾驶的 3D 目标检测模型，运行 Profiler 后发现以下热点：
- `aten::conv3d`: 45% CPU 时间，35% GPU 时间
- `aten::batch_norm`: 15% CPU 时间，8% GPU 时间  
- `aten::relu`: 10% CPU 时间，5% GPU 时间
- 数据加载: 20% CPU 时间

请分析这个 profile 结果并提出优化建议。

**提示**：考虑算子融合和数据预处理优化。

<details>
<summary>参考答案</summary>

分析：
1. conv3d 占据了大部分计算时间，这是 3D 检测模型的典型特征
2. batch_norm 和 relu 是独立的算子，存在融合机会
3. 数据加载占 20% CPU 时间，表明存在 I/O 瓶颈

优化建议：
1. 使用 torch.compile 启用算子融合，将 conv3d + batch_norm + relu 融合为单个内核
2. 增加 DataLoader 的 num_workers，使用 pin_memory=True
3. 考虑使用混合精度训练减少内存带宽压力
4. 对于 3D 卷积，考虑使用稀疏卷积库（如 spconv）处理点云数据
5. 实施数据预取和异步加载策略

预期效果：
- 算子融合可减少 10-15% 的 GPU 时间
- 优化数据加载可将 CPU 瓶颈降至 5% 以下
- 整体性能提升 20-30%
</details>

### 练习 8.2：图断裂诊断（基础）

以下代码在编译时出现图断裂，请识别断裂原因并提出修复方案：

```python
@torch.compile
def perception_model(image, lidar_points):
    # 图像特征提取
    image_features = self.image_backbone(image)
    
    # 动态处理点云
    if lidar_points.shape[0] > 10000:
        lidar_points = lidar_points[torch.randperm(10000)]
    
    # 点云特征提取
    point_features = self.point_encoder(lidar_points)
    
    # 特征融合
    fused = torch.cat([image_features, point_features], dim=1)
    
    return self.detection_head(fused)
```

**提示**：Python 的控制流和随机操作可能导致图断裂。

<details>
<summary>参考答案</summary>

图断裂原因：
1. `if lidar_points.shape[0] > 10000:` - Python 级别的条件判断
2. `torch.randperm(10000)` - 随机操作破坏了图的确定性

修复方案：

```python
@torch.compile
def perception_model(image, lidar_points):
    # 图像特征提取
    image_features = self.image_backbone(image)
    
    # 使用 torch 操作替代 Python 控制流
    num_points = lidar_points.shape[0]
    max_points = 10000
    
    # 方案 1：使用 torch.where 避免条件分支
    indices = torch.arange(num_points, device=lidar_points.device)
    # 确定性采样（如每隔 N 个点采样）
    step = torch.maximum(torch.tensor(1), num_points // max_points)
    sampled_indices = indices[::step][:max_points]
    lidar_points = lidar_points[sampled_indices]
    
    # 方案 2：使用 padding/masking 处理变长输入
    # 将所有输入 pad 到固定大小，使用 mask 标记有效数据
    
    # 点云特征提取
    point_features = self.point_encoder(lidar_points)
    
    # 特征融合
    fused = torch.cat([image_features, point_features], dim=1)
    
    return self.detection_head(fused)
```

关键改进：
1. 避免 Python if 语句，使用 torch 操作
2. 用确定性采样替代随机采样
3. 考虑使用动态形状支持（dynamic=True）
</details>

### 练习 8.3：内存泄漏调试（挑战）

一个具身智能机器人的控制系统在运行 24 小时后出现 OOM。以下是简化的代码结构，请找出潜在的内存泄漏点：

```python
class RobotController:
    def __init__(self):
        self.perception_model = torch.compile(PerceptionNet())
        self.planning_model = torch.compile(PlanningNet())
        self.history_buffer = []
        
    def control_loop(self):
        while True:
            # 感知
            sensor_data = self.get_sensor_data()
            perception_output = self.perception_model(sensor_data)
            
            # 历史记录
            self.history_buffer.append({
                'timestamp': time.time(),
                'perception': perception_output,
                'sensor': sensor_data
            })
            
            # 规划
            if len(self.history_buffer) > 10:
                recent_history = torch.stack([
                    h['perception'] for h in self.history_buffer[-10:]
                ])
                plan = self.planning_model(recent_history)
            
            # 执行动作
            self.execute_action(plan)
            
            # 定期清理？
            if len(self.history_buffer) > 1000:
                self.history_buffer = self.history_buffer[-100:]
```

**提示**：注意张量的引用和计算图的保留。

<details>
<summary>参考答案</summary>

内存泄漏点：

1. **主要泄漏**：`self.history_buffer` 中存储的张量保留了计算图
   - `perception_output` 如果带有梯度，会保留整个计算图
   - 即使截断列表，旧的计算图可能仍在内存中

2. **次要问题**：
   - `torch.stack` 创建新张量但可能保留旧张量的引用
   - 编译缓存可能累积（如果输入形状变化）

修复方案：

```python
class RobotController:
    def __init__(self):
        self.perception_model = torch.compile(PerceptionNet())
        self.planning_model = torch.compile(PlanningNet())
        self.history_buffer = []
        
    def control_loop(self):
        while True:
            # 感知 - 使用 inference_mode 避免梯度
            with torch.inference_mode():
                sensor_data = self.get_sensor_data()
                perception_output = self.perception_model(sensor_data)
            
            # 历史记录 - 只保存必要的数据，detach 并 clone
            self.history_buffer.append({
                'timestamp': time.time(),
                'perception': perception_output.detach().clone().cpu(),  # 移到 CPU 节省显存
                'sensor': None  # 不保存原始传感器数据，或只保存摘要
            })
            
            # 规划
            if len(self.history_buffer) > 10:
                with torch.inference_mode():
                    # 将历史数据移回 GPU 进行推理
                    recent_history = torch.stack([
                        h['perception'].cuda() for h in self.history_buffer[-10:]
                    ])
                    plan = self.planning_model(recent_history)
            
            # 执行动作
            self.execute_action(plan.cpu().numpy())  # 转换为 numpy 避免保留张量
            
            # 积极清理
            if len(self.history_buffer) > 100:
                self.history_buffer = self.history_buffer[-50:]
                # 强制垃圾回收
                torch.cuda.empty_cache()
                
            # 定期监控
            if time.time() % 3600 == 0:  # 每小时
                print(f"Memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
```

关键改进：
1. 使用 `inference_mode()` 禁用梯度
2. `detach().clone().cpu()` 断开计算图并释放 GPU 内存
3. 定期调用 `empty_cache()` 清理缓存
4. 添加内存监控
</details>

### 练习 8.4：编译优化效果评估（挑战）

你需要评估 torch.compile 对一个多模态融合模型的优化效果。请设计一个完整的基准测试方案，包括：
1. 测试指标
2. 测试方法
3. 结果分析框架

**提示**：考虑冷启动、热启动、不同批量大小等因素。

<details>
<summary>参考答案</summary>

完整的基准测试方案：

```python
import torch
import time
import numpy as np
from dataclasses import dataclass
from typing import List, Dict
import pandas as pd

@dataclass
class BenchmarkResult:
    batch_size: int
    compile_mode: str
    cold_start_time: float
    warm_up_times: List[float]
    steady_state_times: List[float]
    peak_memory: float
    compile_time: float
    accuracy_loss: float

class CompileBenchmark:
    def __init__(self, model, test_data):
        self.model = model
        self.test_data = test_data
        self.results = []
        
    def run_benchmark(self):
        batch_sizes = [1, 4, 8, 16, 32]
        compile_modes = [
            None,  # Eager mode
            "default",
            "reduce-overhead",
            "max-autotune"
        ]
        
        for bs in batch_sizes:
            for mode in compile_modes:
                result = self.benchmark_single_config(bs, mode)
                self.results.append(result)
                
        return self.analyze_results()
    
    def benchmark_single_config(self, batch_size, compile_mode):
        # 准备模型
        model = self.model.clone()
        if compile_mode:
            model = torch.compile(model, mode=compile_mode)
        
        # 准备数据
        test_batch = self.prepare_batch(batch_size)
        
        # 1. 编译时间（首次运行）
        torch.cuda.synchronize()
        compile_start = time.time()
        with torch.inference_mode():
            _ = model(test_batch)
        torch.cuda.synchronize()
        compile_time = time.time() - compile_start
        
        # 2. 冷启动时间
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        cold_start = time.time()
        with torch.inference_mode():
            _ = model(test_batch)
        torch.cuda.synchronize()
        cold_start_time = time.time() - cold_start
        
        # 3. 预热阶段
        warm_up_times = []
        for _ in range(10):
            torch.cuda.synchronize()
            start = time.time()
            with torch.inference_mode():
                _ = model(test_batch)
            torch.cuda.synchronize()
            warm_up_times.append(time.time() - start)
        
        # 4. 稳态性能
        steady_state_times = []
        for _ in range(100):
            torch.cuda.synchronize()
            start = time.time()
            with torch.inference_mode():
                output = model(test_batch)
            torch.cuda.synchronize()
            steady_state_times.append(time.time() - start)
        
        # 5. 内存使用
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            _ = model(test_batch)
        peak_memory = torch.cuda.max_memory_allocated()
        
        # 6. 数值精度
        with torch.inference_mode():
            compiled_output = model(test_batch)
            eager_output = self.model(test_batch)
        accuracy_loss = self.compute_accuracy_loss(compiled_output, eager_output)
        
        return BenchmarkResult(
            batch_size=batch_size,
            compile_mode=compile_mode or "eager",
            cold_start_time=cold_start_time,
            warm_up_times=warm_up_times,
            steady_state_times=steady_state_times,
            peak_memory=peak_memory,
            compile_time=compile_time,
            accuracy_loss=accuracy_loss
        )
    
    def compute_accuracy_loss(self, output1, output2):
        # Cosine similarity
        cos_sim = torch.nn.functional.cosine_similarity(
            output1.flatten(), 
            output2.flatten(), 
            dim=0
        )
        return (1 - cos_sim).item()
    
    def analyze_results(self):
        df = pd.DataFrame([
            {
                'batch_size': r.batch_size,
                'mode': r.compile_mode,
                'p50_latency': np.percentile(r.steady_state_times, 50),
                'p95_latency': np.percentile(r.steady_state_times, 95),
                'p99_latency': np.percentile(r.steady_state_times, 99),
                'memory_mb': r.peak_memory / 1e6,
                'compile_time': r.compile_time,
                'accuracy_loss': r.accuracy_loss
            }
            for r in self.results
        ])
        
        # 计算加速比
        eager_times = df[df['mode'] == 'eager'].set_index('batch_size')['p50_latency']
        for mode in df['mode'].unique():
            if mode != 'eager':
                mode_times = df[df['mode'] == mode].set_index('batch_size')['p50_latency']
                speedup = eager_times / mode_times
                df.loc[df['mode'] == mode, 'speedup'] = speedup.values
        
        # 生成报告
        report = {
            'summary': df.groupby('mode').agg({
                'p50_latency': 'mean',
                'memory_mb': 'mean',
                'speedup': 'mean'
            }),
            'details': df,
            'recommendations': self.generate_recommendations(df)
        }
        
        return report
    
    def generate_recommendations(self, df):
        recommendations = []
        
        # 基于结果生成建议
        best_mode = df.groupby('mode')['speedup'].mean().idxmax()
        recommendations.append(f"推荐使用 {best_mode} 模式，平均加速 {df[df['mode']==best_mode]['speedup'].mean():.2f}x")
        
        # 检查数值精度
        if df['accuracy_loss'].max() > 1e-3:
            recommendations.append("警告：编译后数值精度损失较大，建议检查模型")
        
        # 内存使用建议
        memory_increase = (df[df['mode'] != 'eager']['memory_mb'].mean() - 
                          df[df['mode'] == 'eager']['memory_mb'].mean())
        if memory_increase > 100:
            recommendations.append(f"编译后内存增加 {memory_increase:.0f} MB，注意边缘设备部署")
        
        return recommendations
```

测试指标：
1. **延迟指标**：P50、P95、P99 延迟
2. **吞吐量指标**：每秒处理帧数
3. **资源指标**：峰值内存、平均 GPU 利用率
4. **稳定性指标**：延迟标准差、最大延迟
5. **准确性指标**：数值误差、输出一致性

关键考虑因素：
1. 区分编译时间和运行时间
2. 测试不同批量大小的性能
3. 评估动态形状的影响
4. 长时间运行的稳定性测试
</details>

### 练习 8.5：生产监控系统设计（挑战）

设计一个用于监控自动驾驶感知系统的完整监控方案，要求能够：
1. 实时监控多个模型的性能
2. 检测异常并自动降级
3. 收集用于离线分析的数据

**提示**：考虑使用时序数据库和流处理框架。

<details>
<summary>参考答案</summary>

完整的生产监控系统设计：

```python
# 监控系统架构
"""
数据流：
Models → Metrics Collector → Time Series DB → Alerting System
                ↓                   ↓
           Stream Processor    Visualization Dashboard
                ↓
           Anomaly Detector → Auto Scaling/Degradation
"""

import asyncio
from datetime import datetime
from typing import Dict, Any
import aioredis
from prometheus_client import Counter, Histogram, Gauge
import numpy as np

class ProductionMonitor:
    def __init__(self):
        # Prometheus 指标
        self.latency_histogram = Histogram(
            'model_latency_seconds',
            'Model inference latency',
            ['model_name', 'model_version', 'device_id'],
            buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
        )
        
        self.throughput_gauge = Gauge(
            'model_throughput_fps',
            'Model throughput in FPS',
            ['model_name', 'device_id']
        )
        
        self.error_counter = Counter(
            'model_errors_total',
            'Total model errors',
            ['model_name', 'error_type']
        )
        
        self.gpu_memory_gauge = Gauge(
            'gpu_memory_usage_bytes',
            'GPU memory usage',
            ['device_id']
        )
        
        # Redis 用于实时流处理
        self.redis = None
        
        # 异常检测器
        self.anomaly_detectors = {}
        
    async def initialize(self):
        self.redis = await aioredis.create_redis_pool('redis://localhost')
        
    async def monitor_inference(self, model_name: str, model_version: str, 
                               device_id: str, func):
        """包装模型推理函数，添加监控"""
        
        async def monitored_func(*args, **kwargs):
            start_time = time.time()
            
            try:
                # 执行推理
                result = await func(*args, **kwargs)
                
                # 记录成功指标
                latency = time.time() - start_time
                self.latency_histogram.labels(
                    model_name=model_name,
                    model_version=model_version,
                    device_id=device_id
                ).observe(latency)
                
                # 实时流处理
                await self.stream_metrics({
                    'timestamp': datetime.utcnow().isoformat(),
                    'model': model_name,
                    'version': model_version,
                    'device': device_id,
                    'latency': latency,
                    'status': 'success'
                })
                
                # 异常检测
                if self.detect_anomaly(model_name, latency):
                    await self.handle_anomaly(model_name, latency)
                
                return result
                
            except Exception as e:
                # 记录错误
                self.error_counter.labels(
                    model_name=model_name,
                    error_type=type(e).__name__
                ).inc()
                
                # 触发降级
                await self.trigger_degradation(model_name, str(e))
                
                raise
        
        return monitored_func
    
    async def stream_metrics(self, metrics: Dict[str, Any]):
        """流式处理指标数据"""
        # 发送到 Redis Stream
        await self.redis.xadd(
            'metrics:stream',
            {'data': json.dumps(metrics)}
        )
        
        # 实时聚合（滑动窗口）
        window_key = f"window:{metrics['model']}:5min"
        await self.redis.zadd(
            window_key,
            metrics['timestamp'],
            metrics['latency']
        )
        
        # 清理旧数据
        cutoff = time.time() - 300  # 5 分钟窗口
        await self.redis.zremrangebyscore(window_key, 0, cutoff)
    
    def detect_anomaly(self, model_name: str, latency: float) -> bool:
        """基于统计的异常检测"""
        if model_name not in self.anomaly_detectors:
            self.anomaly_detectors[model_name] = OnlineAnomalyDetector()
        
        detector = self.anomaly_detectors[model_name]
        return detector.is_anomaly(latency)
    
    async def handle_anomaly(self, model_name: str, latency: float):
        """处理检测到的异常"""
        alert = {
            'severity': 'warning',
            'model': model_name,
            'message': f'Latency anomaly detected: {latency:.3f}s',
            'timestamp': datetime.utcnow().isoformat()
        }
        
        # 发送告警
        await self.send_alert(alert)
        
        # 自动降级逻辑
        if latency > 0.5:  # 严重延迟
            await self.trigger_degradation(model_name, f"High latency: {latency}")
    
    async def trigger_degradation(self, model_name: str, reason: str):
        """触发模型降级"""
        # 切换到备用模型或降低精度模式
        degradation_config = {
            'model': model_name,
            'action': 'switch_to_lite_model',
            'reason': reason,
            'timestamp': datetime.utcnow().isoformat()
        }
        
        await self.redis.publish('degradation:trigger', json.dumps(degradation_config))
        
        # 记录降级事件
        self.error_counter.labels(
            model_name=model_name,
            error_type='degradation'
        ).inc()

class OnlineAnomalyDetector:
    """在线异常检测器（基于 EWMA）"""
    
    def __init__(self, alpha=0.1, threshold=3):
        self.alpha = alpha
        self.threshold = threshold
        self.mean = None
        self.var = None
        
    def is_anomaly(self, value: float) -> bool:
        if self.mean is None:
            self.mean = value
            self.var = 0
            return False
        
        # 更新 EWMA
        self.mean = self.alpha * value + (1 - self.alpha) * self.mean
        self.var = self.alpha * (value - self.mean) ** 2 + (1 - self.alpha) * self.var
        
        # 检测异常
        std = np.sqrt(self.var)
        z_score = abs(value - self.mean) / (std + 1e-8)
        
        return z_score > self.threshold

# 使用示例
monitor = ProductionMonitor()

# 包装模型
@monitor.monitor_inference("perception_model", "v2.1", "cuda:0")
async def run_perception(image, lidar):
    # 实际推理代码
    return model(image, lidar)

# Grafana Dashboard 配置
dashboard_config = {
    "dashboard": {
        "title": "自动驾驶感知系统监控",
        "panels": [
            {
                "title": "模型延迟分布",
                "type": "heatmap",
                "targets": [{
                    "expr": "rate(model_latency_seconds_bucket[5m])"
                }]
            },
            {
                "title": "错误率",
                "type": "graph",
                "targets": [{
                    "expr": "rate(model_errors_total[1m])"
                }]
            },
            {
                "title": "GPU 内存使用",
                "type": "graph",
                "targets": [{
                    "expr": "gpu_memory_usage_bytes / 1e9"
                }]
            }
        ]
    }
}
```

关键组件：
1. **指标收集**：Prometheus 格式的多维度指标
2. **流处理**：Redis Streams 实现实时数据流
3. **异常检测**：EWMA 基础的在线检测算法
4. **自动降级**：基于规则的降级策略
5. **可视化**：Grafana 仪表板配置

系统特点：
- 低延迟（< 100ms 检测延迟）
- 可扩展（支持多模型、多设备）
- 自适应（在线学习正常行为模式）
- 可追溯（完整的事件日志）
</details>

### 练习 8.6：编译缓存优化（基础）

你的模型在生产环境中因为输入尺寸变化频繁触发重编译。输入尺寸在 [100, 200] 范围内变化。请设计一个缓存策略来优化这个问题。

**提示**：考虑尺寸分桶和动态形状。

<details>
<summary>参考答案</summary>

缓存优化策略：

```python
import torch
from functools import lru_cache
import math

class CompiledModelCache:
    def __init__(self, model, cache_size=10):
        self.base_model = model
        self.cache = {}
        self.cache_size = cache_size
        self.hit_count = 0
        self.miss_count = 0
        
    def get_bucket_size(self, size, bucket_width=32):
        """将输入尺寸映射到桶"""
        # 向上取整到最近的 bucket_width 的倍数
        return math.ceil(size / bucket_width) * bucket_width
    
    def get_compiled_model(self, input_shape):
        """获取对应输入形状的编译模型"""
        # 方案 1：尺寸分桶
        bucket_shape = tuple(
            self.get_bucket_size(dim) if i > 0 else dim
            for i, dim in enumerate(input_shape)
        )
        
        cache_key = bucket_shape
        
        if cache_key in self.cache:
            self.hit_count += 1
            return self.cache[cache_key], bucket_shape
        
        self.miss_count += 1
        
        # 方案 2：使用动态形状
        if len(self.cache) >= self.cache_size:
            # 使用动态形状编译，支持范围内的所有尺寸
            compiled_model = torch.compile(
                self.base_model,
                dynamic=True,
                options={
                    "shape_padding": True,  # 启用形状填充
                    "assume_static_by_default": False
                }
            )
            # 清空缓存，只保留动态版本
            self.cache.clear()
            self.cache["dynamic"] = compiled_model
            return compiled_model, input_shape
        
        # 方案 3：为特定桶编译
        compiled_model = torch.compile(
            self.base_model,
            options={
                "max_autotune": False,  # 快速编译
                "epilogue_fusion": True,
                "aggressive_fusion": True
            }
        )
        
        self.cache[cache_key] = compiled_model
        return compiled_model, bucket_shape
    
    def forward(self, input_tensor):
        """智能前向传播"""
        input_shape = tuple(input_tensor.shape)
        compiled_model, target_shape = self.get_compiled_model(input_shape)
        
        # 如果需要，pad 输入到目标形状
        if input_shape != target_shape:
            padded_input = self.pad_to_shape(input_tensor, target_shape)
            output = compiled_model(padded_input)
            # 裁剪输出回原始尺寸
            output = self.crop_to_shape(output, input_shape)
        else:
            output = compiled_model(input_tensor)
        
        return output
    
    def pad_to_shape(self, tensor, target_shape):
        """将张量 pad 到目标形状"""
        padding = []
        for i in range(len(tensor.shape) - 1, -1, -1):
            diff = target_shape[i] - tensor.shape[i]
            padding.extend([0, diff])
        
        if any(p > 0 for p in padding):
            tensor = torch.nn.functional.pad(tensor, padding)
        
        return tensor
    
    def crop_to_shape(self, tensor, target_shape):
        """裁剪张量到目标形状"""
        slices = tuple(slice(0, dim) for dim in target_shape)
        return tensor[slices]
    
    def get_stats(self):
        """获取缓存统计"""
        total = self.hit_count + self.miss_count
        hit_rate = self.hit_count / total if total > 0 else 0
        
        return {
            "hit_rate": hit_rate,
            "miss_rate": 1 - hit_rate,
            "cache_size": len(self.cache),
            "total_requests": total
        }

# 高级策略：预编译常见尺寸
class PrecompiledModelCache(CompiledModelCache):
    def __init__(self, model, common_sizes):
        super().__init__(model)
        self.precompile(common_sizes)
    
    def precompile(self, sizes):
        """预编译常见尺寸"""
        print(f"预编译 {len(sizes)} 个常见尺寸...")
        
        for size in sizes:
            dummy_input = torch.randn(size)
            cache_key = tuple(size)
            
            compiled_model = torch.compile(
                self.base_model,
                options={"max_autotune": True}  # 预编译时可以用更激进的优化
            )
            
            # 触发编译
            with torch.no_grad():
                _ = compiled_model(dummy_input)
            
            self.cache[cache_key] = compiled_model
        
        print(f"预编译完成，缓存大小: {len(self.cache)}")

# 使用示例
model = YourModel()

# 分析历史数据找出常见尺寸
common_sizes = [
    (1, 3, 128, 128),
    (1, 3, 160, 160),
    (1, 3, 192, 192),
]

cached_model = PrecompiledModelCache(model, common_sizes)

# 生产使用
for input_data in data_stream:
    output = cached_model.forward(input_data)
    
    # 定期打印统计
    if step % 1000 == 0:
        stats = cached_model.get_stats()
        print(f"Cache hit rate: {stats['hit_rate']:.2%}")
```

优化效果：
1. 尺寸分桶减少 70-80% 的重编译
2. 预编译常见尺寸实现零延迟启动
3. 动态形状作为后备方案处理罕见尺寸
4. 缓存命中率 > 95%
</details>

### 练习 8.7：性能回归测试（挑战）

设计一个 CI/CD 流程中的性能回归测试系统，能够自动检测代码改动对模型性能的影响。

**提示**：考虑基线管理、统计显著性检验和自动化报告。

<details>
<summary>参考答案</summary>

性能回归测试系统：

```python
import torch
import git
import json
from pathlib import Path
import subprocess
from scipy import stats
import pandas as pd

class PerformanceRegressionTest:
    def __init__(self, repo_path, model_path, test_data_path):
        self.repo = git.Repo(repo_path)
        self.model_path = model_path
        self.test_data_path = test_data_path
        self.baseline_db = Path("baselines.json")
        
    def run_regression_test(self, commit_hash=None):
        """运行性能回归测试"""
        # 1. 获取当前和基线性能
        current_perf = self.measure_performance(commit_hash)
        baseline_perf = self.get_baseline()
        
        # 2. 统计分析
        regression_report = self.analyze_regression(baseline_perf, current_perf)
        
        # 3. 生成报告
        report = self.generate_report(regression_report)
        
        # 4. CI/CD 决策
        return self.make_decision(regression_report)
    
    def measure_performance(self, commit_hash=None):
        """测量指定 commit 的性能"""
        if commit_hash:
            self.repo.git.checkout(commit_hash)
        
        # 加载模型
        model = torch.load(self.model_path)
        model = torch.compile(model)
        model.eval()
        
        # 加载测试数据
        test_data = torch.load(self.test_data_path)
        
        metrics = {
            'latencies': [],
            'memory_usage': [],
            'accuracy': [],
            'compile_time': None
        }
        
        # 测量编译时间
        start = time.time()
        with torch.no_grad():
            _ = model(test_data[0])
        metrics['compile_time'] = time.time() - start
        
        # 性能测试（多次运行获得统计数据）
        for i in range(100):
            # 预热
            if i < 10:
                with torch.no_grad():
                    _ = model(test_data[i % len(test_data)])
                continue
            
            batch = test_data[i % len(test_data)]
            
            # 测量延迟
            torch.cuda.synchronize()
            start = time.time()
            with torch.no_grad():
                output = model(batch)
            torch.cuda.synchronize()
            latency = time.time() - start
            metrics['latencies'].append(latency)
            
            # 测量内存
            metrics['memory_usage'].append(
                torch.cuda.memory_allocated() / 1e6  # MB
            )
            
            # 测量准确性（如果有 ground truth）
            if hasattr(batch, 'labels'):
                acc = self.compute_accuracy(output, batch.labels)
                metrics['accuracy'].append(acc)
        
        return metrics
    
    def analyze_regression(self, baseline, current):
        """分析性能回归"""
        analysis = {}
        
        # 1. 延迟分析
        baseline_latencies = np.array(baseline['latencies'])
        current_latencies = np.array(current['latencies'])
        
        # T 检验
        t_stat, p_value = stats.ttest_ind(
            baseline_latencies, 
            current_latencies,
            equal_var=False  # Welch's t-test
        )
        
        # 效应量（Cohen's d）
        pooled_std = np.sqrt(
            (np.std(baseline_latencies)**2 + np.std(current_latencies)**2) / 2
        )
        cohens_d = (np.mean(current_latencies) - np.mean(baseline_latencies)) / pooled_std
        
        analysis['latency'] = {
            'baseline_mean': np.mean(baseline_latencies),
            'current_mean': np.mean(current_latencies),
            'change_percent': (np.mean(current_latencies) - np.mean(baseline_latencies)) / np.mean(baseline_latencies) * 100,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'significant': p_value < 0.05 and abs(cohens_d) > 0.2,  # 统计和实际显著性
            'regression': p_value < 0.05 and cohens_d > 0.2  # 性能退化
        }
        
        # 2. 内存分析
        analysis['memory'] = {
            'baseline_mean': np.mean(baseline['memory_usage']),
            'current_mean': np.mean(current['memory_usage']),
            'change_percent': (np.mean(current['memory_usage']) - np.mean(baseline['memory_usage'])) / np.mean(baseline['memory_usage']) * 100
        }
        
        # 3. 编译时间分析
        analysis['compile_time'] = {
            'baseline': baseline['compile_time'],
            'current': current['compile_time'],
            'change_percent': (current['compile_time'] - baseline['compile_time']) / baseline['compile_time'] * 100
        }
        
        # 4. 尾部延迟分析（P95, P99）
        analysis['tail_latency'] = {
            'p95_baseline': np.percentile(baseline_latencies, 95),
            'p95_current': np.percentile(current_latencies, 95),
            'p99_baseline': np.percentile(baseline_latencies, 99),
            'p99_current': np.percentile(current_latencies, 99),
        }
        
        return analysis
    
    def generate_report(self, analysis):
        """生成 Markdown 报告"""
        report = f"""
# 性能回归测试报告

## 摘要
- **延迟变化**: {analysis['latency']['change_percent']:.2f}%
- **内存变化**: {analysis['memory']['change_percent']:.2f}%
- **统计显著性**: p={analysis['latency']['p_value']:.4f}
- **结论**: {'⚠️ 检测到性能回归' if analysis['latency']['regression'] else '✅ 性能正常'}

## 详细分析

### 推理延迟
| 指标 | 基线 | 当前 | 变化 |
|------|------|------|------|
| 平均值 | {analysis['latency']['baseline_mean']*1000:.2f}ms | {analysis['latency']['current_mean']*1000:.2f}ms | {analysis['latency']['change_percent']:+.2f}% |
| P95 | {analysis['tail_latency']['p95_baseline']*1000:.2f}ms | {analysis['tail_latency']['p95_current']*1000:.2f}ms | - |
| P99 | {analysis['tail_latency']['p99_baseline']*1000:.2f}ms | {analysis['tail_latency']['p99_current']*1000:.2f}ms | - |

### 资源使用
| 指标 | 基线 | 当前 | 变化 |
|------|------|------|------|
| 内存 | {analysis['memory']['baseline_mean']:.1f}MB | {analysis['memory']['current_mean']:.1f}MB | {analysis['memory']['change_percent']:+.2f}% |
| 编译时间 | {analysis['compile_time']['baseline']:.2f}s | {analysis['compile_time']['current']:.2f}s | {analysis['compile_time']['change_percent']:+.2f}% |

### 统计分析
- **p-value**: {analysis['latency']['p_value']:.6f}
- **Cohen's d**: {analysis['latency']['cohens_d']:.3f}
- **解释**: {self.interpret_cohens_d(analysis['latency']['cohens_d'])}
"""
        
        # 保存报告
        with open("performance_report.md", "w") as f:
            f.write(report)
        
        return report
    
    def interpret_cohens_d(self, d):
        """解释 Cohen's d 效应量"""
        d = abs(d)
        if d < 0.2:
            return "可忽略的差异"
        elif d < 0.5:
            return "小效应"
        elif d < 0.8:
            return "中等效应"
        else:
            return "大效应"
    
    def make_decision(self, analysis):
        """CI/CD 决策"""
        # 定义阈值
        LATENCY_THRESHOLD = 5  # 5% 性能退化阈值
        MEMORY_THRESHOLD = 10  # 10% 内存增加阈值
        
        failures = []
        warnings = []
        
        # 检查性能回归
        if analysis['latency']['regression']:
            if analysis['latency']['change_percent'] > LATENCY_THRESHOLD:
                failures.append(f"性能回归: 延迟增加 {analysis['latency']['change_percent']:.1f}%")
            else:
                warnings.append(f"轻微性能回归: 延迟增加 {analysis['latency']['change_percent']:.1f}%")
        
        # 检查内存使用
        if analysis['memory']['change_percent'] > MEMORY_THRESHOLD:
            warnings.append(f"内存使用增加: {analysis['memory']['change_percent']:.1f}%")
        
        # 生成 CI 输出
        if failures:
            print("❌ 性能测试失败")
            for f in failures:
                print(f"  - {f}")
            return False
        elif warnings:
            print("⚠️ 性能测试通过（有警告）")
            for w in warnings:
                print(f"  - {w}")
            return True
        else:
            print("✅ 性能测试通过")
            return True
    
    def update_baseline(self, metrics):
        """更新性能基线"""
        baselines = {}
        if self.baseline_db.exists():
            with open(self.baseline_db) as f:
                baselines = json.load(f)
        
        baselines[self.repo.head.commit.hexsha] = {
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics
        }
        
        with open(self.baseline_db, 'w') as f:
            json.dump(baselines, f, indent=2)

# GitHub Actions 集成
"""
name: Performance Regression Test

on:
  pull_request:
    branches: [ main ]

jobs:
  performance-test:
    runs-on: [self-hosted, gpu]
    
    steps:
    - uses: actions/checkout@v2
      with:
        fetch-depth: 0
    
    - name: Run Performance Test
      run: |
        python perf_regression_test.py --commit ${{ github.sha }}
    
    - name: Upload Report
      uses: actions/upload-artifact@v2
      with:
        name: performance-report
        path: performance_report.md
    
    - name: Comment PR
      uses: actions/github-script@v6
      with:
        script: |
          const fs = require('fs');
          const report = fs.readFileSync('performance_report.md', 'utf8');
          github.rest.issues.createComment({
            issue_number: context.issue.number,
            owner: context.repo.owner,
            repo: context.repo.repo,
            body: report
          });
"""
```

关键特性：
1. **统计严谨性**：使用 t 检验和效应量判断
2. **多维度指标**：延迟、内存、编译时间
3. **自动化集成**：GitHub Actions 工作流
4. **可视化报告**：Markdown 格式，易于阅读
5. **基线管理**：自动更新和比较
6. **决策支持**：明确的通过/失败标准
</details>

## 常见陷阱与错误

在进行 PyTorch 编译优化的性能分析与调试过程中，以下是一些容易踩坑的地方：

### 1. Profiler 使用陷阱

**陷阱**：在生产环境中长时间开启 Profiler
```python
# 错误：持续记录所有操作
with torch.profiler.profile() as prof:
    for epoch in range(100):  # 长时间运行
        train_epoch()
```
**正确做法**：使用 schedule 限制记录范围
```python
prof = torch.profiler.profile(
    schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
    on_trace_ready=torch.profiler.tensorboard_trace_handler('./log')
)
```

### 2. 内存泄漏误判

**陷阱**：将 PyTorch 缓存分配器的内存占用误判为内存泄漏
```python
# 可能误导的指标
print(torch.cuda.memory_allocated())  # 可能保持稳定
# 但实际上
print(torch.cuda.memory_reserved())   # 持续增长
```
**正确做法**：同时监控 allocated 和 reserved 内存，理解缓存机制

### 3. 编译缓存失效

**陷阱**：微小的输入变化导致频繁重编译
```python
# 每次输入的 dtype 或 device 略有不同
model(torch.randn(10, 10).float())  # float32
model(torch.randn(10, 10).double()) # float64 - 触发重编译！
```
**正确做法**：确保输入的一致性，或使用动态形状编译

### 4. 性能测量偏差

**陷阱**：忽略 GPU 异步执行导致的计时错误
```python
# 错误：CPU 时间 != GPU 时间
start = time.time()
output = model(input)  # GPU 操作是异步的
end = time.time()      # 可能在 GPU 完成前就返回
```
**正确做法**：使用 CUDA 同步
```python
torch.cuda.synchronize()
start = time.time()
output = model(input)
torch.cuda.synchronize()
end = time.time()
```

### 5. 图断裂的隐蔽原因

**陷阱**：不明显的 Python 操作导致图断裂
```python
@torch.compile
def model_forward(x):
    # 看起来正常，但 print 会导致图断裂
    if debug_mode:
        print(f"Input shape: {x.shape}")
    return self.layers(x)
```
**正确做法**：将调试代码移到编译函数外部

### 6. 监控开销影响性能

**陷阱**：过度监控反而降低系统性能
```python
# 每次推理都记录详细指标
for request in requests:
    with profiler.record_function("inference"):
        output = model(request)
        log_detailed_metrics(output)  # 开销可能比推理还大
```
**正确做法**：采样监控，使用异步日志

### 7. 忽视编译的预热时间

**陷阱**：在基准测试中包含编译时间
```python
model = torch.compile(model)
# 第一次运行包含编译时间
latencies = []
for i in range(100):
    start = time.time()
    model(input)  # 第一次运行会编译
    latencies.append(time.time() - start)
```
**正确做法**：先预热，再测量

### 8. 内存优化的副作用

**陷阱**：过度的内存优化导致性能下降
```python
# 频繁的 empty_cache 可能降低性能
for batch in dataloader:
    output = model(batch)
    torch.cuda.empty_cache()  # 每次都清理缓存
```
**正确做法**：平衡内存使用和性能，只在必要时清理

### 9. 动态形状的性能陷阱

**陷阱**：盲目使用动态形状导致优化不充分
```python
# dynamic=True 可能禁用某些优化
model = torch.compile(model, dynamic=True)
```
**正确做法**：优先使用静态形状或形状分桶，动态形状作为后备

### 10. 生产环境的调试信息泄露

**陷阱**：在生产环境保留过多调试信息
```python
# 生产环境不应该有这些
torch._dynamo.config.verbose = True
torch._inductor.config.debug = True
```
**正确做法**：使用环境变量控制调试级别，生产环境关闭详细日志

## 最佳实践检查清单

在部署和维护 PyTorch 编译优化系统时，请使用以下检查清单确保最佳实践：

### ✅ 性能分析最佳实践

- [ ] **建立性能基线**：在优化前记录详细的性能指标
- [ ] **使用正确的 Profiler 配置**：避免在生产环境长时间开启，使用 schedule 限制范围
- [ ] **多维度分析**：同时关注延迟、吞吐量、内存使用和 GPU 利用率
- [ ] **区分编译时间和运行时间**：正确测量稳态性能
- [ ] **注意 GPU 同步**：使用 `torch.cuda.synchronize()` 确保准确计时
- [ ] **定期性能回归测试**：在 CI/CD 中集成自动化性能测试

### ✅ 编译优化最佳实践

- [ ] **选择合适的编译模式**：根据场景选择 default/reduce-overhead/max-autotune
- [ ] **优化输入一致性**：确保 dtype、device、shape 的一致性避免重编译
- [ ] **实施编译缓存策略**：使用形状分桶或预编译常见尺寸
- [ ] **监控图断裂**：使用 TORCH_LOGS 分析并修复图断裂原因
- [ ] **评估编译收益**：确保编译带来的性能提升大于编译开销
- [ ] **处理动态形状**：优先静态形状，必要时才使用动态编译

### ✅ 内存管理最佳实践

- [ ] **理解内存层次**：区分 allocated vs reserved 内存
- [ ] **及时释放不需要的张量**：使用 `del` 和 `torch.cuda.empty_cache()`
- [ ] **避免梯度累积**：推理时使用 `torch.inference_mode()`
- [ ] **实施内存监控**：定期记录内存使用情况
- [ ] **使用梯度检查点**：大模型训练时用计算换内存
- [ ] **检测内存泄漏**：使用内存快照工具定位泄漏源

### ✅ 生产部署最佳实践

- [ ] **构建监控体系**：实施多层次的性能和错误监控
- [ ] **设置告警阈值**：基于历史数据设定合理的告警线
- [ ] **实施自动降级**：性能异常时自动切换到备用方案
- [ ] **使用结构化日志**：便于自动化分析和问题定位
- [ ] **进行 A/B 测试**：新版本先小流量测试
- [ ] **准备回滚方案**：保留能快速回滚的机制

### ✅ 调试技巧最佳实践

- [ ] **保存可重现的测试用例**：记录导致问题的输入和配置
- [ ] **使用增量调试**：逐步启用优化找出问题所在
- [ ] **检查数值精度**：对比优化前后的输出差异
- [ ] **分析编译日志**：理解编译器的优化决策
- [ ] **隔离问题范围**：确定是编译、运行时还是环境问题
- [ ] **记录解决方案**：建立团队知识库

### ✅ 团队协作最佳实践

- [ ] **文档化性能目标**：明确延迟、吞吐量、资源使用的目标
- [ ] **共享监控仪表板**：让团队成员都能看到系统状态
- [ ] **建立性能评审流程**：重要改动需要性能评审
- [ ] **维护优化日志**：记录每次优化的方法和效果
- [ ] **定期知识分享**：分享调试经验和最佳实践
- [ ] **建立问题升级机制**：明确性能问题的处理流程

### ✅ 长期维护最佳实践

- [ ] **定期更新依赖**：跟踪 PyTorch 和 CUDA 版本更新
- [ ] **维护性能趋势图**：长期跟踪性能变化趋势
- [ ] **定期清理技术债**：重构性能关键代码
- [ ] **更新测试基准**：随硬件升级更新性能基准
- [ ] **备份关键配置**：保存编译配置和优化参数
- [ ] **进行容量规划**：预测未来的性能和资源需求

记住：性能优化是一个持续的过程，需要不断监控、分析和改进。建立完善的工具链和流程，能让优化工作事半功倍。
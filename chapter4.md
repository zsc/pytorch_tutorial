# 第四章：图断裂与重编译策略

## 章节大纲

1. **开篇段落**
2. **理解 graph breaks 的成因**
   - 图断裂的本质
   - 常见触发条件
   - 性能影响分析
3. **动态控制流的优化技巧**
   - 条件分支处理
   - 循环结构优化
   - 动态形状推理
4. **部分图编译与混合执行**
   - 编译区域划分
   - eager 与 compiled 模式切换
   - 性能权衡策略
5. **决策规划网络的编译挑战**
   - 自动驾驶场景分析
   - 实时约束处理
   - 案例研究
6. **本章小结**
7. **练习题**
8. **常见陷阱与错误**
9. **最佳实践检查清单**

---

## 开篇段落

在生产环境中部署深度学习模型时，图断裂（graph breaks）是影响编译优化效果的关键因素。本章深入探讨 PyTorch 编译过程中图断裂的成因、影响及应对策略。我们将学习如何识别和处理动态控制流，掌握部分图编译技术，并通过自动驾驶决策规划网络的实际案例，理解如何在保持模型灵活性的同时最大化编译优化的收益。这些技术对于构建高性能、低延迟的实时推理系统至关重要。

## 理解 graph breaks 的成因

### 图断裂的本质

图断裂是指 PyTorch 编译器无法将整个计算图编译为单一优化图的情况。当遇到无法静态分析或优化的操作时，编译器必须中断当前图的构建，回退到 eager 模式执行，然后可能重新开始新的编译区域。

```
编译流程示意图：
[Python Code] 
     ↓
[TorchDynamo Capture]
     ↓
[Graph IR] ← 图断裂点
     ↓        ↓
[Compiled]  [Eager]
     ↓        ↓
[Optimized] [原始执行]
```

图断裂的核心原因在于 Python 的动态特性与静态编译优化之间的矛盾。编译器需要在编译时确定计算图的结构，但某些 Python 操作本质上是动态的，无法在编译时完全确定其行为。

### 常见触发条件

#### 1. Python 内置操作
当模型中使用 Python 原生的数据结构操作时，常常导致图断裂：

```python
# 触发图断裂的操作
def problematic_forward(x):
    # Python list 操作
    results = []
    for i in range(x.size(0)):
        results.append(x[i] * 2)  # 图断裂
    
    # Python 字典操作
    cache = {}
    cache['feature'] = x  # 图断裂
    
    # 打印语句
    print(f"Shape: {x.shape}")  # 图断裂
    
    return torch.stack(results)
```

#### 2. 动态控制流
条件分支和循环结构，特别是依赖于张量值的控制流：

```python
def dynamic_control_flow(x, threshold):
    # 依赖张量值的条件判断
    if x.mean() > threshold:  # 图断裂
        return x * 2
    else:
        return x + 1
    
    # 动态循环次数
    for _ in range(int(x.sum())):  # 图断裂
        x = x * 0.9
```

#### 3. 数据依赖的形状操作
当张量的形状依赖于运行时数据时：

```python
def data_dependent_shape(x, indices):
    # 动态索引
    selected = x[indices]  # 可能导致图断裂
    
    # 数据依赖的 reshape
    n = int(x[0, 0])  # 图断裂
    reshaped = x.reshape(n, -1)
    
    return selected, reshaped
```

#### 4. 外部函数调用
调用非 PyTorch 的外部库或自定义 Python 函数：

```python
import numpy as np

def external_calls(x):
    # NumPy 操作
    np_array = x.cpu().numpy()  # 图断裂
    processed = np.special.softmax(np_array)
    
    # 自定义 Python 函数
    def custom_process(tensor):
        return tensor ** 2 + 1
    
    result = custom_process(x)  # 可能导致图断裂
    return torch.from_numpy(processed)
```

### 性能影响分析

图断裂对性能的影响是多方面的：

#### 1. 优化机会损失
```
完整图编译的优化：
[Conv] → [BN] → [ReLU] → [Conv] → [Add]
    ↓ 算子融合
[FusedConvBNReLU] → [Conv] → [Add]
    ↓ 内存优化
[单次内存分配，原地操作]

图断裂后的执行：
[Conv] → [BN] → |断裂| → [ReLU] → [Conv] → |断裂| → [Add]
    ↓              ↓         ↓         ↓         ↓        ↓
[部分优化]    [Eager]   [部分优化]  [部分优化]  [Eager]  [无优化]
```

#### 2. 重编译开销
每次遇到新的输入模式时，可能触发重编译：

```python
# 监控重编译
import torch._dynamo as dynamo

def monitor_recompiles(model, inputs):
    compile_times = []
    
    @dynamo.optimize("inductor")
    def compiled_model(x):
        return model(x)
    
    # 记录编译统计
    with dynamo.config.patch(verbose=True):
        for inp in inputs:
            start = time.time()
            _ = compiled_model(inp)
            compile_times.append(time.time() - start)
    
    return compile_times
```

#### 3. 内存开销
图断裂导致的内存碎片化：

```
理想情况（完整图编译）：
|----------连续内存块----------|
[输入][中间1][中间2][中间3][输出]

图断裂情况：
|--块1--|  |--块2--|  |--块3--|
[输入][中间1] [中间2] [中间3][输出]
     ↑         ↑         ↑
   碎片化    碎片化    碎片化
```

### 图断裂检测工具

PyTorch 提供了多种工具来检测和分析图断裂：

```python
# 1. 编译日志分析
torch._dynamo.config.verbose = True
torch._dynamo.config.log_level = logging.INFO

# 2. 图断裂报告
def analyze_graph_breaks(model, example_input):
    import torch._dynamo as dynamo
    
    # 收集图断裂信息
    dynamo.reset()
    explanation = dynamo.explain(model)(example_input)
    
    print(f"图断裂次数: {explanation.graph_break_count}")
    print(f"生成的图数量: {len(explanation.graphs)}")
    
    # 详细分析每个断裂点
    for i, graph in enumerate(explanation.graphs):
        print(f"\n图 {i}:")
        print(f"  操作数: {len(graph.nodes)}")
        print(f"  输入: {graph.placeholder_nodes}")
    
    return explanation

# 3. 性能剖析
def profile_with_breaks(model, input_data):
    from torch.profiler import profile, ProfilerActivity
    
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        with_stack=True,
        record_shapes=True
    ) as prof:
        with torch.no_grad():
            for _ in range(100):
                model(input_data)
    
    # 分析 eager 与 compiled 的时间比例
    prof.export_chrome_trace("trace_with_breaks.json")
    return prof
```

## 动态控制流的优化技巧

动态控制流是导致图断裂的主要原因之一，但在许多实际应用中又不可避免。本节介绍如何优化包含动态控制流的模型，在保持功能的同时最小化性能损失。

### 条件分支处理

#### 1. 使用 torch.where 替代 if-else

将 Python 条件语句转换为张量操作：

```python
# 原始代码（导致图断裂）
def conditional_v1(x, threshold):
    if x.mean() > threshold:
        return x * 2
    else:
        return x + 1

# 优化版本（避免图断裂）
def conditional_v2(x, threshold):
    condition = x.mean() > threshold
    return torch.where(condition, x * 2, x + 1)

# 批处理条件分支
def batch_conditional(x, thresholds):
    # x: [batch, features]
    # thresholds: [batch]
    conditions = x.mean(dim=1) > thresholds
    conditions = conditions.unsqueeze(1)  # [batch, 1]
    return torch.where(conditions, x * 2, x + 1)
```

#### 2. 静态分支预测

当条件分支的概率分布已知时，可以使用静态预测：

```python
class ConditionalModule(nn.Module):
    def __init__(self, branch_probability=0.7):
        super().__init__()
        self.main_branch = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 256)
        )
        self.alt_branch = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 256)
        )
        self.branch_prob = branch_probability
    
    def forward(self, x, use_main_branch=None):
        if use_main_branch is None:
            # 运行时决策
            use_main_branch = torch.rand(1) < self.branch_prob
        
        # 静态化处理
        if self.training:
            # 训练时执行两个分支并加权
            main_out = self.main_branch(x)
            alt_out = self.alt_branch(x)
            return self.branch_prob * main_out + (1 - self.branch_prob) * alt_out
        else:
            # 推理时使用预测分支
            if self.branch_prob > 0.5:
                return self.main_branch(x)
            else:
                return self.alt_branch(x)
```

#### 3. 掩码操作优化

使用掩码替代条件执行：

```python
def masked_operation(x, mask):
    # 原始条件执行（可能导致图断裂）
    # output = []
    # for i in range(len(x)):
    #     if mask[i]:
    #         output.append(process(x[i]))
    #     else:
    #         output.append(x[i])
    
    # 掩码优化版本
    processed = process_batch(x)  # 批处理所有元素
    mask = mask.unsqueeze(-1).expand_as(x)
    return torch.where(mask, processed, x)

def sparse_attention_mask(queries, keys, threshold):
    # 动态稀疏注意力
    scores = torch.matmul(queries, keys.transpose(-2, -1))
    
    # 创建动态掩码
    mask = scores > threshold
    
    # 应用掩码而非条件分支
    scores = scores.masked_fill(~mask, float('-inf'))
    attention = torch.softmax(scores, dim=-1)
    
    # 稀疏化处理
    attention = attention * mask.float()
    return attention
```

### 循环结构优化

#### 1. 循环展开

将动态循环转换为静态展开：

```python
class RecurrentModule(nn.Module):
    def __init__(self, max_steps=10):
        super().__init__()
        self.max_steps = max_steps
        self.cell = nn.GRUCell(256, 256)
    
    def forward_dynamic(self, x, steps):
        # 动态循环（导致图断裂）
        h = torch.zeros_like(x)
        for _ in range(steps):
            h = self.cell(x, h)
        return h
    
    def forward_static(self, x, steps):
        # 静态展开
        h = torch.zeros_like(x)
        
        # 预定义的循环次数
        for i in range(self.max_steps):
            # 使用掩码控制执行
            mask = (i < steps).float()
            h_new = self.cell(x, h)
            h = mask * h_new + (1 - mask) * h
        
        return h
    
    def forward_vectorized(self, x, steps):
        # 向量化循环
        batch_size = x.size(0)
        h = torch.zeros_like(x)
        
        # 创建时间步掩码
        time_mask = torch.arange(self.max_steps).unsqueeze(0) < steps.unsqueeze(1)
        
        # 批处理所有时间步
        h_states = []
        for t in range(self.max_steps):
            h = self.cell(x, h)
            h_states.append(h)
        
        # 堆叠并应用掩码
        h_all = torch.stack(h_states, dim=1)  # [batch, time, hidden]
        
        # 选择最后有效时间步
        last_indices = (steps - 1).clamp(min=0)
        h_final = h_all[torch.arange(batch_size), last_indices]
        
        return h_final
```

#### 2. 扫描操作优化

使用高效的扫描算法替代循环：

```python
def cumulative_sum_loop(x):
    # 原始循环版本
    result = []
    acc = 0
    for val in x:
        acc = acc + val
        result.append(acc)
    return torch.stack(result)

def cumulative_sum_scan(x):
    # 使用内置扫描操作
    return torch.cumsum(x, dim=0)

# 自定义扫描操作
class CustomScan(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.combine = nn.Linear(hidden_size * 2, hidden_size)
    
    def forward(self, x):
        # x: [seq_len, batch, hidden]
        seq_len = x.size(0)
        
        # 并行前缀和算法
        # 第一阶段：上扫描
        levels = int(torch.ceil(torch.log2(torch.tensor(seq_len))))
        padded_len = 2 ** levels
        
        # 填充到2的幂
        if seq_len < padded_len:
            padding = torch.zeros(padded_len - seq_len, *x.shape[1:])
            x = torch.cat([x, padding], dim=0)
        
        # 执行并行扫描
        for level in range(levels):
            stride = 2 ** (level + 1)
            for i in range(stride - 1, padded_len, stride):
                left_idx = i - (stride // 2)
                combined = self.combine(
                    torch.cat([x[left_idx], x[i]], dim=-1)
                )
                x[i] = combined
        
        return x[:seq_len]
```

### 动态形状推理

#### 1. 符号形状（Symbolic Shapes）

使用符号形状处理动态维度：

```python
import torch._dynamo as dynamo
from torch.fx import symbolic_trace

class DynamicShapeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 10)
    
    def forward(self, x):
        # 动态批大小和空间维度
        batch_size = x.size(0)
        h, w = x.size(2), x.size(3)
        
        x = self.conv(x)
        x = torch.relu(x)
        
        # 动态池化
        if h > 32 and w > 32:
            x = nn.functional.avg_pool2d(x, 2)
        
        x = self.pool(x)
        x = x.view(batch_size, -1)
        x = self.fc(x)
        
        return x

# 配置动态形状
def compile_with_dynamic_shapes(model):
    # 指定动态维度
    dynamic_shapes = {
        "x": {
            0: torch.export.Dim("batch"),
            2: torch.export.Dim("height", min=16, max=256),
            3: torch.export.Dim("width", min=16, max=256)
        }
    }
    
    # 编译时考虑动态形状
    compiled_model = torch.compile(
        model,
        backend="inductor",
        dynamic=True
    )
    
    return compiled_model
```

#### 2. 形状特化（Shape Specialization）

针对常见形状进行特化优化：

```python
class ShapeSpecializedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3)
        )
        
        # 为不同输入尺寸准备特化版本
        self.fc_224 = nn.Linear(128 * 220 * 220, 1000)
        self.fc_112 = nn.Linear(128 * 108 * 108, 1000)
        self.fc_dynamic = None
    
    def forward(self, x):
        batch_size = x.size(0)
        h, w = x.size(2), x.size(3)
        
        x = self.backbone(x)
        x = x.view(batch_size, -1)
        
        # 形状特化分支
        if h == 224 and w == 224:
            return self.fc_224(x)
        elif h == 112 and w == 112:
            return self.fc_112(x)
        else:
            # 动态处理
            if self.fc_dynamic is None or self.fc_dynamic.in_features != x.size(1):
                self.fc_dynamic = nn.Linear(x.size(1), 1000).to(x.device)
            return self.fc_dynamic(x)

# 缓存编译结果
class CompiledModelCache:
    def __init__(self, model):
        self.model = model
        self.cache = {}
    
    def __call__(self, x):
        shape_key = tuple(x.shape)
        
        if shape_key not in self.cache:
            # 为新形状编译
            print(f"编译新形状: {shape_key}")
            self.cache[shape_key] = torch.compile(
                self.model,
                backend="inductor",
                mode="reduce-overhead"
            )
        
        return self.cache[shape_key](x)
```

### 控制流图优化策略

#### 1. 图模式重写

将控制流转换为数据流：

```python
def control_to_data_flow(x, conditions):
    """将控制流转换为数据流操作"""
    # 原始控制流
    # if condition1:
    #     x = op1(x)
    # if condition2:
    #     x = op2(x)
    # if condition3:
    #     x = op3(x)
    
    # 数据流版本
    x1 = op1(x)
    x2 = op2(x)
    x3 = op3(x)
    
    # 使用选择操作
    x = torch.where(conditions[0], x1, x)
    x = torch.where(conditions[1], x2, x)
    x = torch.where(conditions[2], x3, x)
    
    return x

class DataFlowNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Linear(256, 256),
            nn.Linear(256, 256),
            nn.Linear(256, 256)
        ])
    
    def forward(self, x, route):
        # 执行所有分支
        outputs = [branch(x) for branch in self.branches]
        
        # 使用 einsum 进行加权组合
        # route: [batch, num_branches]
        # outputs: list of [batch, hidden]
        stacked = torch.stack(outputs, dim=1)  # [batch, branches, hidden]
        result = torch.einsum('bi,bih->bh', route, stacked)
        
        return result
```

## 部分图编译与混合执行

在实际应用中，完全避免图断裂往往是不现实的。部分图编译策略允许我们在保持模型灵活性的同时，最大化可编译部分的性能优化。

### 编译区域划分

#### 1. 自动区域识别

PyTorch 编译器自动识别可编译区域：

```python
def analyze_compilation_regions(model, example_input):
    """分析模型的编译区域"""
    import torch._dynamo as dynamo
    
    # 重置编译状态
    dynamo.reset()
    
    # 获取编译解释
    explanation = dynamo.explain(model, example_input)
    
    # 分析每个图区域
    regions = []
    for i, graph in enumerate(explanation.graphs):
        region_info = {
            'id': i,
            'ops_count': len(graph.nodes),
            'has_control_flow': any(
                node.op == 'call_function' and 
                'control' in str(node.target)
                for node in graph.nodes
            ),
            'memory_ops': sum(
                1 for node in graph.nodes
                if node.op in ['placeholder', 'output']
            )
        }
        regions.append(region_info)
    
    return regions, explanation.graph_break_count

# 可视化编译区域
def visualize_compilation_regions(model, example_input):
    import torch.fx as fx
    
    # 追踪模型
    traced = fx.symbolic_trace(model)
    
    # 标记编译边界
    compiled_subgraphs = []
    current_subgraph = []
    
    for node in traced.graph.nodes:
        # 检查是否为断裂点
        if is_break_point(node):
            if current_subgraph:
                compiled_subgraphs.append(current_subgraph)
                current_subgraph = []
        else:
            current_subgraph.append(node)
    
    if current_subgraph:
        compiled_subgraphs.append(current_subgraph)
    
    print(f"识别到 {len(compiled_subgraphs)} 个编译区域")
    for i, subgraph in enumerate(compiled_subgraphs):
        print(f"区域 {i}: {len(subgraph)} 个操作")
    
    return compiled_subgraphs

def is_break_point(node):
    """判断节点是否为图断裂点"""
    # Python 内置函数
    if node.op == 'call_function':
        target_str = str(node.target)
        if any(builtin in target_str for builtin in ['print', 'input', 'eval']):
            return True
    
    # 数据依赖的控制流
    if node.op == 'call_method' and node.target in ['item', 'numpy']:
        return True
    
    # 外部库调用
    if node.op == 'call_module' and not hasattr(torch.nn, node.target.__class__.__name__):
        return True
    
    return False
```

#### 2. 手动区域控制

显式控制编译区域边界：

```python
class PartiallyCompiledModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 可编译部分
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3),
            nn.ReLU()
        )
        
        # 动态部分
        self.dynamic_processor = DynamicModule()
        
        # 可编译部分
        self.decoder = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )
        
        # 编译特定部分
        self.encoder = torch.compile(self.encoder, backend="inductor")
        self.decoder = torch.compile(self.decoder, backend="inductor")
    
    def forward(self, x):
        # 编译区域 1
        features = self.encoder(x)
        
        # 非编译区域（包含动态逻辑）
        with torch._dynamo.disable():
            processed = self.dynamic_processor(features)
        
        # 编译区域 2
        output = self.decoder(processed)
        
        return output

# 使用装饰器控制编译
class SelectiveCompilation(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(256, 256) for _ in range(10)
        ])
    
    @torch.compile(backend="inductor")
    def compiled_forward(self, x):
        """编译此部分"""
        for i in range(5):
            x = self.layers[i](x)
            x = torch.relu(x)
        return x
    
    def dynamic_forward(self, x, mask):
        """不编译此部分"""
        for i in range(5, 10):
            if mask[i-5]:
                x = self.layers[i](x)
            x = torch.relu(x)
        return x
    
    def forward(self, x, mask=None):
        x = self.compiled_forward(x)
        if mask is not None:
            x = self.dynamic_forward(x, mask)
        return x
```

### Eager 与 Compiled 模式切换

#### 1. 动态切换策略

根据运行时条件选择执行模式：

```python
class AdaptiveExecutionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = BaseModel()
        self.compiled_model = torch.compile(self.model, mode="reduce-overhead")
        self.use_compiled = True
        self.fallback_count = 0
        self.max_fallbacks = 3
    
    def forward(self, x):
        if self.use_compiled:
            try:
                return self.compiled_model(x)
            except Exception as e:
                print(f"编译执行失败: {e}")
                self.fallback_count += 1
                
                # 多次失败后禁用编译
                if self.fallback_count >= self.max_fallbacks:
                    self.use_compiled = False
                    print("切换到 eager 模式")
                
                # 回退到 eager 模式
                return self.model(x)
        else:
            return self.model(x)

# 基于输入特征的模式选择
class InputAwareExecution(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ComplexModel()
        self.compiled_model = torch.compile(self.model)
        self.shape_cache = {}
    
    def should_compile(self, x):
        """判断是否应该使用编译模式"""
        batch_size = x.size(0)
        
        # 小批量使用 eager 模式
        if batch_size < 4:
            return False
        
        # 检查形状是否在缓存中
        shape_key = tuple(x.shape)
        if shape_key in self.shape_cache:
            return self.shape_cache[shape_key]
        
        # 新形状，评估编译收益
        compile_benefit = self.estimate_compile_benefit(x)
        use_compiled = compile_benefit > 0.2  # 20% 性能提升阈值
        
        self.shape_cache[shape_key] = use_compiled
        return use_compiled
    
    def estimate_compile_benefit(self, x):
        """估算编译带来的性能提升"""
        # 简化的性能模型
        flops = x.numel() * 1000  # 假设的 FLOPs
        compile_overhead = 0.1  # 编译开销（秒）
        eager_time = flops / 1e9  # 估算 eager 执行时间
        compiled_time = eager_time * 0.5  # 假设编译后快 2 倍
        
        benefit = (eager_time - compiled_time - compile_overhead) / eager_time
        return max(0, benefit)
    
    def forward(self, x):
        if self.should_compile(x):
            return self.compiled_model(x)
        else:
            return self.model(x)
```

#### 2. 混合执行管道

构建混合执行的处理管道：

```python
class HybridPipeline(nn.Module):
    def __init__(self):
        super().__init__()
        # 编译友好的阶段
        self.stage1 = torch.compile(
            nn.Sequential(
                nn.Conv2d(3, 64, 3),
                nn.ReLU(),
                nn.MaxPool2d(2)
            ),
            backend="inductor"
        )
        
        # 动态阶段
        self.stage2_dynamic = DynamicAttention()
        
        # 编译友好的阶段
        self.stage3 = torch.compile(
            nn.Sequential(
                nn.Linear(64 * 28 * 28, 256),
                nn.ReLU(),
                nn.Linear(256, 10)
            ),
            backend="inductor"
        )
    
    def forward(self, x, attention_mask=None):
        # 阶段 1：编译执行
        x = self.stage1(x)
        
        # 阶段 2：eager 执行
        if attention_mask is not None:
            x = self.stage2_dynamic(x, attention_mask)
        
        # 展平
        x = x.view(x.size(0), -1)
        
        # 阶段 3：编译执行
        x = self.stage3(x)
        
        return x

# 异步混合执行
class AsyncHybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.compiled_path = torch.compile(MainPath())
        self.dynamic_path = DynamicPath()
        
    def forward(self, x):
        # 创建 CUDA 流
        compiled_stream = torch.cuda.Stream()
        dynamic_stream = torch.cuda.Stream()
        
        # 并行执行两个路径
        with torch.cuda.stream(compiled_stream):
            compiled_result = self.compiled_path(x)
        
        with torch.cuda.stream(dynamic_stream):
            dynamic_result = self.dynamic_path(x)
        
        # 同步并合并结果
        torch.cuda.synchronize()
        
        # 加权组合
        alpha = 0.7  # 可学习的权重
        result = alpha * compiled_result + (1 - alpha) * dynamic_result
        
        return result
```

### 性能权衡策略

#### 1. 编译开销分析

评估编译开销与收益：

```python
class CompilationCostAnalyzer:
    def __init__(self, model):
        self.model = model
        self.compilation_times = {}
        self.execution_times = {}
    
    def analyze(self, inputs_list):
        """分析不同输入的编译和执行成本"""
        results = []
        
        for i, input_tensor in enumerate(inputs_list):
            shape_key = tuple(input_tensor.shape)
            
            # 测量编译时间
            if shape_key not in self.compilation_times:
                start = time.time()
                compiled_model = torch.compile(self.model)
                _ = compiled_model(input_tensor)
                self.compilation_times[shape_key] = time.time() - start
            
            # 测量执行时间
            compiled_model = torch.compile(self.model)
            
            # Eager 执行时间
            start = time.time()
            for _ in range(100):
                _ = self.model(input_tensor)
            eager_time = (time.time() - start) / 100
            
            # Compiled 执行时间
            start = time.time()
            for _ in range(100):
                _ = compiled_model(input_tensor)
            compiled_time = (time.time() - start) / 100
            
            results.append({
                'shape': shape_key,
                'compilation_time': self.compilation_times[shape_key],
                'eager_time': eager_time,
                'compiled_time': compiled_time,
                'speedup': eager_time / compiled_time,
                'break_even_iterations': self.compilation_times[shape_key] / (eager_time - compiled_time)
            })
        
        return results

# 自适应编译策略
class AdaptiveCompilationStrategy:
    def __init__(self, threshold_iterations=100):
        self.threshold = threshold_iterations
        self.execution_count = defaultdict(int)
        self.compiled_models = {}
    
    def get_model(self, model, input_shape):
        """根据使用频率决定是否编译"""
        shape_key = tuple(input_shape)
        self.execution_count[shape_key] += 1
        
        if self.execution_count[shape_key] >= self.threshold:
            # 达到阈值，使用编译版本
            if shape_key not in self.compiled_models:
                print(f"编译形状 {shape_key} 的模型")
                self.compiled_models[shape_key] = torch.compile(
                    model,
                    dynamic=True
                )
            return self.compiled_models[shape_key]
        else:
            # 未达阈值，使用 eager 模式
            return model
```

#### 2. 内存权衡

平衡编译优化与内存使用：

```python
class MemoryAwareCompilation(nn.Module):
    def __init__(self, model, memory_limit_gb=4):
        super().__init__()
        self.model = model
        self.memory_limit = memory_limit_gb * 1024 * 1024 * 1024  # 转换为字节
        self.compiled_model = None
    
    def check_memory_usage(self):
        """检查当前内存使用"""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated()
            reserved = torch.cuda.memory_reserved()
            return allocated, reserved
        return 0, 0
    
    def forward(self, x):
        allocated, reserved = self.check_memory_usage()
        
        # 内存充足时使用编译
        if reserved < self.memory_limit * 0.7:  # 70% 阈值
            if self.compiled_model is None:
                self.compiled_model = torch.compile(
                    self.model,
                    mode="reduce-overhead"
                )
            return self.compiled_model(x)
        else:
            # 内存紧张时使用 eager 模式
            print("内存不足，使用 eager 模式")
            return self.model(x)

# 分块编译策略
class ChunkedCompilation(nn.Module):
    def __init__(self, model, chunk_size=4):
        super().__init__()
        self.model = model
        self.chunk_size = chunk_size
        self.compiled_chunk_model = torch.compile(model)
    
    def forward(self, x):
        batch_size = x.size(0)
        
        if batch_size <= self.chunk_size:
            # 小批量直接编译执行
            return self.compiled_chunk_model(x)
        else:
            # 大批量分块处理
            outputs = []
            for i in range(0, batch_size, self.chunk_size):
                chunk = x[i:i + self.chunk_size]
                output = self.compiled_chunk_model(chunk)
                outputs.append(output)
            
            return torch.cat(outputs, dim=0)
```

## 决策规划网络的编译挑战

自动驾驶和具身智能系统中的决策规划网络具有独特的挑战：需要处理动态环境、实时约束和复杂的条件逻辑。本节通过实际案例探讨如何优化这类网络的编译性能。

### 自动驾驶场景分析

#### 1. 感知-决策-控制管道

自动驾驶系统的典型架构：

```python
class AutonomousDrivingPipeline(nn.Module):
    def __init__(self):
        super().__init__()
        # 感知模块（可编译）
        self.perception = torch.compile(
            PerceptionNetwork(),
            backend="inductor",
            mode="reduce-overhead"
        )
        
        # 决策模块（部分编译）
        self.decision = DecisionNetwork()
        
        # 控制模块（可编译）
        self.control = torch.compile(
            ControlNetwork(),
            backend="inductor"
        )
        
        # 安全检查器（不编译）
        self.safety_checker = SafetyModule()
    
    def forward(self, sensor_data, vehicle_state, traffic_rules):
        # 阶段 1：感知（编译执行）
        # 处理相机、激光雷达、雷达数据
        perception_output = self.perception(sensor_data)
        
        # 阶段 2：决策（混合执行）
        with torch.no_grad():
            # 提取感知结果
            objects = perception_output['objects']
            lanes = perception_output['lanes']
            traffic_signs = perception_output['traffic_signs']
            
            # 动态决策逻辑
            decision = self.make_decision(
                objects, lanes, traffic_signs,
                vehicle_state, traffic_rules
            )
        
        # 阶段 3：控制（编译执行）
        control_commands = self.control(decision, vehicle_state)
        
        # 阶段 4：安全验证（eager 执行）
        safe_commands = self.safety_checker(
            control_commands, vehicle_state, objects
        )
        
        return safe_commands
    
    def make_decision(self, objects, lanes, signs, state, rules):
        """包含复杂条件逻辑的决策函数"""
        # 紧急情况处理
        if self.detect_emergency(objects):
            return self.emergency_stop()
        
        # 规则基决策
        if signs['stop_sign']:
            if state['speed'] > 0:
                return self.decelerate()
            elif self.is_intersection_clear(objects):
                return self.proceed()
        
        # 神经网络决策
        decision_input = self.prepare_decision_input(
            objects, lanes, signs, state
        )
        
        # 部分编译的决策网络
        with torch.compile(self.decision, dynamic=True):
            decision = self.decision(decision_input)
        
        # 后处理和约束应用
        decision = self.apply_constraints(decision, rules)
        
        return decision

class PerceptionNetwork(nn.Module):
    """高度优化的感知网络"""
    def __init__(self):
        super().__init__()
        self.backbone = ResNet50()
        self.fpn = FeaturePyramidNetwork()
        self.detection_head = DetectionHead()
        self.segmentation_head = SegmentationHead()
    
    def forward(self, sensor_data):
        # 多模态融合
        camera_features = self.backbone(sensor_data['camera'])
        lidar_features = self.process_lidar(sensor_data['lidar'])
        
        # 特征金字塔
        multi_scale_features = self.fpn(
            torch.cat([camera_features, lidar_features], dim=1)
        )
        
        # 并行检测和分割
        detections = self.detection_head(multi_scale_features)
        segmentation = self.segmentation_head(multi_scale_features)
        
        return {
            'objects': detections,
            'lanes': segmentation['lanes'],
            'traffic_signs': segmentation['signs']
        }
```

#### 2. 时序决策网络

处理时序依赖的决策：

```python
class TemporalDecisionNetwork(nn.Module):
    def __init__(self, history_len=10):
        super().__init__()
        self.history_len = history_len
        self.history_buffer = []
        
        # LSTM 用于时序建模
        self.lstm = nn.LSTM(512, 256, num_layers=2, batch_first=True)
        
        # Transformer 用于注意力机制
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(256, nhead=8),
            num_layers=3
        )
        
        # 决策头
        self.decision_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3)  # 加速、减速、转向
        )
    
    def forward(self, current_state):
        # 更新历史缓冲
        self.history_buffer.append(current_state)
        if len(self.history_buffer) > self.history_len:
            self.history_buffer.pop(0)
        
        # 处理可变长度序列
        if len(self.history_buffer) < self.history_len:
            # 填充到固定长度（避免动态形状）
            padded = self.pad_sequence(self.history_buffer)
            mask = self.create_padding_mask(len(self.history_buffer))
        else:
            padded = torch.stack(self.history_buffer)
            mask = None
        
        # LSTM 编码
        lstm_out, (h_n, c_n) = self.lstm(padded)
        
        # Transformer 增强
        if mask is not None:
            transformer_out = self.transformer(lstm_out, src_key_padding_mask=mask)
        else:
            transformer_out = self.transformer(lstm_out)
        
        # 聚合时序信息
        aggregated = transformer_out.mean(dim=1)
        
        # 决策
        decision = self.decision_head(aggregated)
        
        return decision
    
    def pad_sequence(self, sequence):
        """填充序列到固定长度"""
        batch_size = sequence[0].size(0)
        feature_dim = sequence[0].size(1)
        
        padded = torch.zeros(
            batch_size, self.history_len, feature_dim,
            device=sequence[0].device
        )
        
        for i, state in enumerate(sequence):
            padded[:, i, :] = state
        
        return padded
```

### 实时约束处理

#### 1. 延迟保证机制

确保满足实时性要求：

```python
class RealTimeDecisionModule(nn.Module):
    def __init__(self, max_latency_ms=50):
        super().__init__()
        self.max_latency = max_latency_ms / 1000.0  # 转换为秒
        
        # 多个复杂度级别的模型
        self.fast_model = torch.compile(
            FastDecisionNet(),  # 10ms
            backend="inductor",
            mode="max-autotune"
        )
        
        self.medium_model = torch.compile(
            MediumDecisionNet(),  # 30ms
            backend="inductor"
        )
        
        self.full_model = FullDecisionNet()  # 50-100ms
        
        # 性能监控
        self.latency_history = []
        self.model_selection_stats = {'fast': 0, 'medium': 0, 'full': 0}
    
    def forward(self, x, deadline=None):
        if deadline is None:
            deadline = self.max_latency
        
        start_time = time.time()
        
        # 根据剩余时间选择模型
        if deadline < 0.015:  # 15ms
            result = self.fast_model(x)
            self.model_selection_stats['fast'] += 1
        elif deadline < 0.035:  # 35ms
            result = self.medium_model(x)
            self.model_selection_stats['medium'] += 1
        else:
            # 尝试运行完整模型
            result = self.run_with_timeout(self.full_model, x, deadline)
            self.model_selection_stats['full'] += 1
        
        # 记录延迟
        latency = time.time() - start_time
        self.latency_history.append(latency)
        
        return result
    
    def run_with_timeout(self, model, x, timeout):
        """带超时的模型执行"""
        import concurrent.futures
        
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(model, x)
            try:
                result = future.result(timeout=timeout)
                return result
            except concurrent.futures.TimeoutError:
                # 超时，返回快速模型结果
                print(f"Full model timeout, falling back to fast model")
                return self.fast_model(x)

class AdaptiveLatencyControl(nn.Module):
    """自适应延迟控制"""
    def __init__(self):
        super().__init__()
        self.models = {
            'ultra_fast': (UltraFastNet(), 5),    # 5ms
            'fast': (FastNet(), 10),              # 10ms
            'normal': (NormalNet(), 20),          # 20ms
            'accurate': (AccurateNet(), 50)       # 50ms
        }
        
        # 编译所有模型
        for name, (model, _) in self.models.items():
            self.models[name] = (
                torch.compile(model, mode="reduce-overhead"),
                self.models[name][1]
            )
    
    def forward(self, x, latency_budget_ms):
        """根据延迟预算选择模型"""
        # 选择满足延迟要求的最准确模型
        selected_model = None
        for name in ['accurate', 'normal', 'fast', 'ultra_fast']:
            model, expected_latency = self.models[name]
            if expected_latency <= latency_budget_ms:
                selected_model = model
                break
        
        if selected_model is None:
            selected_model = self.models['ultra_fast'][0]
        
        return selected_model(x)
```

#### 2. 优先级调度

处理不同优先级的决策任务：

```python
class PriorityBasedDecision(nn.Module):
    def __init__(self):
        super().__init__()
        self.emergency_detector = torch.compile(
            EmergencyDetector(),
            backend="inductor",
            mode="max-autotune"
        )
        
        self.high_priority_planner = torch.compile(
            HighPriorityPlanner(),
            backend="inductor"
        )
        
        self.normal_planner = NormalPlanner()
        
        # 任务队列
        self.task_queue = PriorityQueue()
    
    def forward(self, sensor_data, context):
        # 步骤 1：紧急检测（最高优先级）
        emergency = self.emergency_detector(sensor_data)
        
        if emergency['detected']:
            # 立即返回紧急响应
            return self.emergency_response(emergency)
        
        # 步骤 2：高优先级规划
        high_priority_tasks = self.identify_high_priority(context)
        
        if high_priority_tasks:
            plan = self.high_priority_planner(
                sensor_data, 
                high_priority_tasks
            )
            return plan
        
        # 步骤 3：正常规划（可能被中断）
        return self.interruptible_planning(sensor_data, context)
    
    def interruptible_planning(self, sensor_data, context):
        """可中断的规划过程"""
        checkpoints = []
        partial_result = None
        
        for step in range(self.planning_steps):
            # 检查是否有更高优先级任务
            if self.has_higher_priority_task():
                # 返回部分结果
                return partial_result if partial_result else self.default_plan()
            
            # 执行规划步骤
            partial_result = self.planning_step(
                sensor_data, context, step, partial_result
            )
            
            # 保存检查点
            if step % 5 == 0:
                checkpoints.append(partial_result.clone())
        
        return partial_result
```

### 案例研究：路口决策优化

#### 完整的路口决策系统

```python
class IntersectionDecisionSystem(nn.Module):
    """路口决策系统的编译优化实现"""
    def __init__(self):
        super().__init__()
        
        # 静态规则检查（编译）
        self.static_rules = torch.compile(
            StaticRulesChecker(),
            backend="inductor",
            fullgraph=True
        )
        
        # 动态场景理解（部分编译）
        self.scene_understanding = SceneUnderstanding()
        
        # 轨迹预测（编译）
        self.trajectory_predictor = torch.compile(
            TrajectoryPredictor(),
            backend="inductor",
            dynamic=True
        )
        
        # 决策网络（混合执行）
        self.decision_network = IntersectionDecisionNet()
        
        # 编译统计
        self.compile_stats = {
            'static_hits': 0,
            'dynamic_recompiles': 0,
            'fallbacks': 0
        }
    
    def forward(self, observations, traffic_light, map_info):
        batch_size = observations.size(0)
        
        # 1. 静态规则检查（完全编译）
        static_feasible = self.static_rules(
            traffic_light, map_info
        )
        
        # 2. 场景理解（混合执行）
        scene_features = self.understand_scene(
            observations, map_info
        )
        
        # 3. 轨迹预测（动态编译）
        predicted_trajectories = self.trajectory_predictor(
            scene_features
        )
        
        # 4. 决策生成
        decisions = []
        for i in range(batch_size):
            # 检查是否可以使用缓存的编译结果
            cache_key = self.get_cache_key(scene_features[i])
            
            if cache_key in self.compiled_decision_cache:
                decision = self.compiled_decision_cache[cache_key](
                    scene_features[i:i+1],
                    predicted_trajectories[i:i+1],
                    static_feasible[i:i+1]
                )
                self.compile_stats['static_hits'] += 1
            else:
                # 新场景，需要编译或使用 eager 模式
                try:
                    compiled_decision = torch.compile(
                        self.decision_network,
                        backend="inductor"
                    )
                    decision = compiled_decision(
                        scene_features[i:i+1],
                        predicted_trajectories[i:i+1],
                        static_feasible[i:i+1]
                    )
                    self.compiled_decision_cache[cache_key] = compiled_decision
                    self.compile_stats['dynamic_recompiles'] += 1
                except:
                    # 编译失败，回退到 eager
                    decision = self.decision_network(
                        scene_features[i:i+1],
                        predicted_trajectories[i:i+1],
                        static_feasible[i:i+1]
                    )
                    self.compile_stats['fallbacks'] += 1
            
            decisions.append(decision)
        
        return torch.cat(decisions, dim=0)
    
    def understand_scene(self, observations, map_info):
        """混合执行的场景理解"""
        # 可编译部分：特征提取
        with torch.compile(self.scene_understanding.feature_extractor):
            features = self.scene_understanding.feature_extractor(observations)
        
        # 动态部分：关系推理
        with torch._dynamo.disable():
            relations = self.scene_understanding.relation_reasoning(
                features, map_info
            )
        
        # 可编译部分：特征聚合
        with torch.compile(self.scene_understanding.aggregator):
            aggregated = self.scene_understanding.aggregator(features, relations)
        
        return aggregated

# 轨迹预测器
class TrajectoryPredictor(nn.Module):
    def __init__(self, prediction_horizon=30):
        super().__init__()
        self.horizon = prediction_horizon
        
        # GRU 编码器
        self.encoder = nn.GRU(64, 128, batch_first=True)
        
        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, prediction_horizon * 2)  # x, y 坐标
        )
    
    def forward(self, scene_features):
        # 编码场景
        encoded, hidden = self.encoder(scene_features)
        
        # 预测轨迹
        trajectories = self.decoder(hidden.squeeze(0))
        
        # 重塑为 [batch, horizon, 2]
        batch_size = scene_features.size(0)
        trajectories = trajectories.view(batch_size, self.horizon, 2)
        
        return trajectories
```

## 本章小结

本章深入探讨了 PyTorch 编译过程中的图断裂现象及其优化策略。我们学习了：

### 核心概念回顾

1. **图断裂的本质**：编译器无法将整个计算图编译为单一优化图时产生的现象，主要由 Python 动态特性与静态编译之间的矛盾引起。

2. **常见触发条件**：
   - Python 内置操作（列表、字典、打印等）
   - 数据依赖的控制流
   - 动态形状操作
   - 外部函数调用

3. **性能影响**：
   - 优化机会损失（算子融合、内存优化失效）
   - 重编译开销
   - 内存碎片化

### 关键优化技术

1. **动态控制流优化**：
   - 使用 `torch.where` 替代 if-else
   - 静态分支预测和掩码操作
   - 循环展开和向量化
   - 符号形状和形状特化

2. **部分图编译策略**：
   - 自动和手动区域划分
   - Eager 与 Compiled 模式动态切换
   - 混合执行管道设计
   - 编译开销与收益权衡

3. **实时系统优化**：
   - 延迟保证机制
   - 优先级调度
   - 自适应模型选择
   - 内存感知编译

### 重要公式与模式

1. **编译收益评估**：
   ```
   收益 = (Eager执行时间 - Compiled执行时间 - 编译开销) / Eager执行时间
   盈亏平衡点 = 编译开销 / (Eager执行时间 - Compiled执行时间)
   ```

2. **混合执行决策**：
   ```
   if 批大小 < 阈值 or 首次执行:
       使用 Eager 模式
   elif 形状已缓存:
       使用缓存的编译版本
   else:
       编译并缓存
   ```

3. **实时约束处理**：
   ```
   模型选择 = argmax{准确度 | 延迟 ≤ 时间预算}
   ```

### 实践要点

1. **识别和分析**：使用 `torch._dynamo.explain()` 分析图断裂，理解性能瓶颈。

2. **渐进式优化**：先识别关键路径，优先优化高频执行的代码段。

3. **混合策略**：接受部分图断裂，通过混合执行最大化整体性能。

4. **场景适配**：根据具体应用场景（批处理 vs 实时，离线 vs 在线）选择合适的编译策略。

通过本章的学习，您应该能够识别导致图断裂的代码模式，并运用适当的优化技术来提升模型的编译效率和运行性能。在自动驾驶和具身智能等实时系统中，这些技术对于满足严格的延迟要求和资源约束至关重要。

## 练习题

### 基础题

**练习 4.1：图断裂识别**
给定以下代码，识别所有可能导致图断裂的位置，并说明原因：
```python
def process(x, threshold):
    # 位置 A
    if x.mean().item() > threshold:
        x = x * 2
    
    # 位置 B
    print(f"Processing tensor of shape {x.shape}")
    
    # 位置 C
    for i in range(x.size(0)):
        x[i] = torch.relu(x[i])
    
    # 位置 D
    indices = torch.where(x > 0)[0]
    selected = x[indices]
    
    return selected
```

<details>
<summary>提示（点击展开）</summary>

考虑以下方面：
- `.item()` 调用会发生什么？
- `print` 语句的影响
- 循环是否可以向量化？
- 动态索引的影响

</details>

<details>
<summary>参考答案（点击展开）</summary>

图断裂位置：
- **位置 A**: `.item()` 将张量值转换为 Python 标量，导致图断裂
- **位置 B**: `print` 语句是 Python 内置函数，导致图断裂
- **位置 C**: 使用 Python 循环逐元素处理，导致多次图断裂
- **位置 D**: 动态索引可能导致图断裂，取决于编译器版本

优化建议：
- A: 使用 `torch.where` 替代条件判断
- B: 移除或条件化打印语句
- C: 使用向量化操作 `torch.relu(x)`
- D: 考虑使用掩码操作替代动态索引

</details>

**练习 4.2：控制流优化**
将以下包含条件分支的函数改写为避免图断裂的版本：
```python
def conditional_norm(x, use_batch_norm, use_layer_norm):
    if use_batch_norm:
        return F.batch_norm(x, running_mean, running_var)
    elif use_layer_norm:
        return F.layer_norm(x, normalized_shape)
    else:
        return x
```

<details>
<summary>提示（点击展开）</summary>

考虑：
- 如何使用加权组合替代条件分支？
- 是否可以预计算所有分支？

</details>

<details>
<summary>参考答案（点击展开）</summary>

```python
def conditional_norm_optimized(x, use_batch_norm, use_layer_norm):
    # 方案 1：加权组合
    bn_weight = use_batch_norm.float()
    ln_weight = use_layer_norm.float() * (1 - bn_weight)
    identity_weight = (1 - bn_weight) * (1 - ln_weight)
    
    bn_result = F.batch_norm(x, running_mean, running_var)
    ln_result = F.layer_norm(x, normalized_shape)
    
    return (bn_weight * bn_result + 
            ln_weight * ln_result + 
            identity_weight * x)
    
    # 方案 2：使用 torch.where
    result = x
    result = torch.where(use_layer_norm, F.layer_norm(x, normalized_shape), result)
    result = torch.where(use_batch_norm, F.batch_norm(x, running_mean, running_var), result)
    return result
```

</details>

**练习 4.3：循环展开**
给定一个递归神经网络的简化版本，将其改写为静态展开版本：
```python
def rnn_cell(x, h, steps):
    for t in range(steps):
        h = torch.tanh(W_hh @ h + W_xh @ x[t])
    return h
```

<details>
<summary>提示（点击展开）</summary>

- 如何处理可变的步数？
- 是否可以使用掩码来控制执行？

</details>

<details>
<summary>参考答案（点击展开）</summary>

```python
def rnn_cell_unrolled(x, h, steps, max_steps=10):
    # 静态展开到最大步数
    for t in range(max_steps):
        # 使用掩码控制执行
        mask = (t < steps).float()
        h_new = torch.tanh(W_hh @ h + W_xh @ x[min(t, x.size(0)-1)])
        h = mask * h_new + (1 - mask) * h
    return h

# 或者使用扫描模式
def rnn_cell_scan(x, h, steps):
    # 预计算所有时间步
    h_states = []
    for t in range(x.size(0)):
        h = torch.tanh(W_hh @ h + W_xh @ x[t])
        h_states.append(h)
    
    # 选择正确的输出
    h_all = torch.stack(h_states)
    return h_all[steps - 1]
```

</details>

### 挑战题

**练习 4.4：混合执行策略设计**
设计一个自适应编译策略，根据输入特征和历史性能数据决定是否使用编译模式。要求：
1. 跟踪不同输入形状的性能
2. 自动识别编译收益低的场景
3. 实现预热机制

<details>
<summary>提示（点击展开）</summary>

考虑：
- 如何定义性能指标？
- 如何处理冷启动问题？
- 如何平衡探索与利用？

</details>

<details>
<summary>参考答案（点击展开）</summary>

```python
class AdaptiveCompiler:
    def __init__(self, model, warmup_iters=10, min_speedup=1.2):
        self.model = model
        self.compiled_models = {}
        self.performance_stats = {}
        self.warmup_iters = warmup_iters
        self.min_speedup = min_speedup
        
    def should_compile(self, input_shape):
        key = tuple(input_shape)
        
        # 冷启动：收集数据
        if key not in self.performance_stats:
            return False
            
        stats = self.performance_stats[key]
        
        # 预热阶段：使用 eager
        if stats['count'] < self.warmup_iters:
            return False
            
        # 基于历史性能决策
        if stats['count'] == self.warmup_iters:
            # 首次编译决策
            avg_eager_time = stats['eager_time'] / stats['count']
            expected_speedup = self.estimate_speedup(input_shape)
            compile_overhead = self.estimate_compile_time(input_shape)
            
            # 计算盈亏平衡点
            break_even = compile_overhead / (avg_eager_time * (expected_speedup - 1))
            
            # 预期在未来 N 次调用内回收成本
            if break_even < 100:
                return True
                
        # 已编译：检查实际性能
        if key in self.compiled_models:
            actual_speedup = stats['eager_time'] / stats['compiled_time']
            return actual_speedup >= self.min_speedup
            
        return False
    
    def __call__(self, x):
        shape_key = tuple(x.shape)
        
        # 更新统计
        if shape_key not in self.performance_stats:
            self.performance_stats[shape_key] = {
                'count': 0, 'eager_time': 0, 'compiled_time': 0
            }
        
        stats = self.performance_stats[shape_key]
        stats['count'] += 1
        
        # 选择执行模式
        if self.should_compile(shape_key):
            if shape_key not in self.compiled_models:
                # 编译模型
                self.compiled_models[shape_key] = torch.compile(
                    self.model, dynamic=True
                )
            
            # 编译执行
            start = time.time()
            result = self.compiled_models[shape_key](x)
            stats['compiled_time'] += time.time() - start
        else:
            # Eager 执行
            start = time.time()
            result = self.model(x)
            stats['eager_time'] += time.time() - start
            
        return result
```

</details>

**练习 4.5：实时系统优化**
实现一个满足严格延迟约束的决策系统，要求：
- 硬实时约束：50ms
- 支持优雅降级
- 提供延迟保证

<details>
<summary>提示（点击展开）</summary>

- 如何实现抢占式执行？
- 如何处理超时？
- 如何在准确性和延迟之间权衡？

</details>

<details>
<summary>参考答案（点击展开）</summary>

```python
class RealTimeSystem:
    def __init__(self, deadline_ms=50):
        self.deadline = deadline_ms / 1000
        
        # 多级模型
        self.models = [
            ('fast', FastModel(), 10),      # 10ms
            ('medium', MediumModel(), 25),  # 25ms  
            ('full', FullModel(), 60)       # 60ms
        ]
        
        # 编译快速路径
        for name, model, _ in self.models[:2]:
            setattr(self, f'{name}_compiled', 
                   torch.compile(model, mode="reduce-overhead"))
    
    def execute_with_deadline(self, x):
        start = time.time()
        remaining = self.deadline
        
        # 尝试最准确的可行模型
        for name, model, expected_time in reversed(self.models):
            if expected_time / 1000 < remaining * 0.9:  # 10% 安全边际
                if name in ['fast', 'medium']:
                    model = getattr(self, f'{name}_compiled')
                
                # 执行with超时保护
                result = self.run_with_timeout(model, x, remaining)
                
                if result is not None:
                    actual_time = time.time() - start
                    return result, name, actual_time
                    
            remaining = self.deadline - (time.time() - start)
            
        # 降级到最快模型
        return self.fast_compiled(x), 'fast_fallback', time.time() - start
    
    def run_with_timeout(self, model, x, timeout):
        # 使用线程池实现超时
        import concurrent.futures
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(model, x)
            try:
                return future.result(timeout=timeout)
            except concurrent.futures.TimeoutError:
                return None
```

</details>

**练习 4.6：图断裂分析工具**
实现一个工具来自动分析模型中的图断裂点，并提供优化建议。

<details>
<summary>提示（点击展开）</summary>

- 如何遍历计算图？
- 如何识别问题模式？
- 如何生成可操作的建议？

</details>

<details>
<summary>参考答案（点击展开）</summary>

```python
class GraphBreakAnalyzer:
    def __init__(self):
        self.break_patterns = {
            'item_call': (lambda n: '.item()' in str(n), 
                         "避免使用 .item()，考虑使用张量操作"),
            'python_loop': (lambda n: 'for' in str(n) and 'range' in str(n),
                           "将 Python 循环改为向量化操作"),
            'print_statement': (lambda n: 'print' in str(n),
                              "移除或条件化打印语句"),
            'dynamic_shape': (lambda n: 'size()' in str(n) or 'shape' in str(n),
                            "使用符号形状或形状特化"),
        }
    
    def analyze(self, model, example_input):
        import torch._dynamo as dynamo
        
        # 获取图断裂信息
        dynamo.reset()
        explanation = dynamo.explain(model)(example_input)
        
        # 分析每个图
        report = {
            'total_breaks': explanation.graph_break_count,
            'graphs': [],
            'suggestions': []
        }
        
        for i, graph in enumerate(explanation.graphs):
            graph_info = self.analyze_graph(graph)
            report['graphs'].append(graph_info)
            
        # 生成优化建议
        report['suggestions'] = self.generate_suggestions(report)
        
        return report
    
    def analyze_graph(self, graph):
        info = {
            'node_count': len(graph.nodes),
            'break_causes': [],
            'optimization_potential': 'low'
        }
        
        for node in graph.nodes:
            node_str = str(node)
            
            # 检查断裂模式
            for pattern_name, (checker, suggestion) in self.break_patterns.items():
                if checker(node_str):
                    info['break_causes'].append({
                        'pattern': pattern_name,
                        'node': node_str[:100],
                        'suggestion': suggestion
                    })
        
        # 评估优化潜力
        if len(info['break_causes']) > 2:
            info['optimization_potential'] = 'high'
        elif len(info['break_causes']) > 0:
            info['optimization_potential'] = 'medium'
            
        return info
    
    def generate_suggestions(self, report):
        suggestions = []
        
        # 统计最常见的问题
        cause_counts = {}
        for graph in report['graphs']:
            for cause in graph['break_causes']:
                pattern = cause['pattern']
                cause_counts[pattern] = cause_counts.get(pattern, 0) + 1
        
        # 按优先级排序建议
        for pattern, count in sorted(cause_counts.items(), 
                                    key=lambda x: x[1], reverse=True):
            _, suggestion = self.break_patterns[pattern]
            suggestions.append({
                'priority': 'high' if count > 3 else 'medium',
                'pattern': pattern,
                'occurrences': count,
                'recommendation': suggestion
            })
            
        return suggestions
```

</details>

**练习 4.7：决策网络编译优化**
优化一个包含复杂决策逻辑的自动驾驶网络，使其满足 30ms 的实时约束。

<details>
<summary>提示（点击展开）</summary>

- 如何分离静态和动态部分？
- 如何使用缓存避免重复编译？
- 如何处理安全关键路径？

</details>

<details>
<summary>参考答案（点击展开）</summary>

```python
class OptimizedDrivingDecision(nn.Module):
    def __init__(self):
        super().__init__()
        
        # 分离静态和动态组件
        self.static_perception = torch.compile(
            StaticPerception(),
            fullgraph=True,
            mode="max-autotune"
        )
        
        self.dynamic_planner = DynamicPlanner()
        
        # 缓存编译的决策分支
        self.compiled_branches = {}
        
        # 安全检查器（从不编译）
        self.safety = SafetyChecker()
        
    def forward(self, sensors, context):
        # 阶段 1：静态感知（10ms）
        features = self.static_perception(sensors)
        
        # 阶段 2：动态规划（15ms）
        scenario = self.identify_scenario(features, context)
        
        # 使用缓存的编译分支
        if scenario not in self.compiled_branches:
            branch = self.create_scenario_branch(scenario)
            self.compiled_branches[scenario] = torch.compile(
                branch, 
                dynamic=True
            )
        
        decision = self.compiled_branches[scenario](features)
        
        # 阶段 3：安全验证（5ms）
        with torch.no_grad():
            safe_decision = self.safety.verify(decision, context)
            
        return safe_decision
    
    def identify_scenario(self, features, context):
        # 快速场景分类
        scenarios = ['highway', 'intersection', 'parking', 'emergency']
        
        # 简化的分类逻辑（应该是神经网络）
        if context.get('emergency', False):
            return 'emergency'
        elif context.get('at_intersection', False):
            return 'intersection'
        elif context.get('speed', 0) > 50:
            return 'highway'
        else:
            return 'parking'
    
    def create_scenario_branch(self, scenario):
        # 为每个场景创建特化的网络分支
        if scenario == 'emergency':
            return EmergencyBranch()
        elif scenario == 'intersection':
            return IntersectionBranch()
        elif scenario == 'highway':
            return HighwayBranch()
        else:
            return ParkingBranch()
```

</details>

**练习 4.8：性能诊断与调优**
实现一个全面的性能诊断系统，能够识别编译瓶颈并自动调优。

<details>
<summary>提示（点击展开）</summary>

- 如何收集运行时指标？
- 如何识别性能模式？
- 如何自动调整编译策略？

</details>

<details>
<summary>参考答案（点击展开）</summary>

```python
class PerformanceTuner:
    def __init__(self, model):
        self.model = model
        self.metrics = {
            'compile_times': {},
            'execution_times': {},
            'memory_usage': {},
            'graph_breaks': {}
        }
        self.optimal_configs = {}
        
    def profile_configuration(self, config, test_inputs):
        """测试特定编译配置"""
        import torch._dynamo as dynamo
        
        # 重置并应用配置
        dynamo.reset()
        for key, value in config.items():
            setattr(dynamo.config, key, value)
        
        # 编译模型
        start = time.time()
        compiled = torch.compile(
            self.model,
            backend=config.get('backend', 'inductor'),
            mode=config.get('mode', 'default'),
            dynamic=config.get('dynamic', False)
        )
        compile_time = time.time() - start
        
        # 测试执行
        exec_times = []
        for input_tensor in test_inputs:
            start = time.time()
            _ = compiled(input_tensor)
            exec_times.append(time.time() - start)
        
        # 分析图断裂
        explanation = dynamo.explain(self.model)(test_inputs[0])
        
        return {
            'compile_time': compile_time,
            'avg_exec_time': sum(exec_times) / len(exec_times),
            'graph_breaks': explanation.graph_break_count,
            'memory_peak': self.measure_memory_peak(compiled, test_inputs[0])
        }
    
    def auto_tune(self, test_inputs, constraints=None):
        """自动寻找最佳编译配置"""
        configurations = [
            {'backend': 'inductor', 'mode': 'default', 'dynamic': False},
            {'backend': 'inductor', 'mode': 'reduce-overhead', 'dynamic': False},
            {'backend': 'inductor', 'mode': 'max-autotune', 'dynamic': False},
            {'backend': 'inductor', 'mode': 'default', 'dynamic': True},
        ]
        
        best_config = None
        best_score = float('inf')
        
        for config in configurations:
            metrics = self.profile_configuration(config, test_inputs)
            
            # 计算综合评分
            score = self.calculate_score(metrics, constraints)
            
            if score < best_score:
                best_score = score
                best_config = config
                
        return best_config, best_score
    
    def calculate_score(self, metrics, constraints):
        """计算配置的综合评分"""
        score = 0
        
        # 执行时间权重最高
        score += metrics['avg_exec_time'] * 1000
        
        # 图断裂惩罚
        score += metrics['graph_breaks'] * 10
        
        # 编译时间惩罚（如果编译频繁）
        if constraints and constraints.get('frequent_recompile', False):
            score += metrics['compile_time'] * 100
        
        # 内存约束
        if constraints and 'max_memory' in constraints:
            if metrics['memory_peak'] > constraints['max_memory']:
                score += 10000  # 重惩罚
                
        return score
    
    def measure_memory_peak(self, model, input_tensor):
        """测量峰值内存使用"""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            _ = model(input_tensor)
            return torch.cuda.max_memory_allocated()
        return 0
```

</details>

## 常见陷阱与错误

### 1. 过度优化图断裂

**问题**：试图消除所有图断裂，导致代码可读性下降且维护困难。

**示例**：
```python
# 错误：过度优化
def over_optimized(x, conditions):
    # 将所有逻辑转换为张量操作
    c1, c2, c3 = conditions
    x1 = operation1(x)
    x2 = operation2(x)
    x3 = operation3(x)
    
    # 复杂的嵌套 where 操作
    result = torch.where(c1, 
                        torch.where(c2, x1, x2),
                        torch.where(c3, x2, x3))
    return result
```

**解决方案**：平衡性能与可维护性，接受合理的图断裂。

### 2. 忽视编译开销

**问题**：对所有代码路径都使用编译，忽视编译时间成本。

**示例**：
```python
# 错误：总是编译
for shape in different_shapes:
    model = torch.compile(base_model)  # 每次都重新编译
    result = model(data[shape])
```

**解决方案**：缓存编译结果，评估编译收益。

### 3. 动态形状陷阱

**问题**：不当处理动态形状导致频繁重编译。

**示例**：
```python
# 错误：每个批次大小都触发重编译
def process_batches(data_loader):
    model = torch.compile(model, dynamic=False)  # 静态形状
    for batch in data_loader:  # 批次大小可能变化
        output = model(batch)  # 重编译！
```

**解决方案**：使用 `dynamic=True` 或填充到固定大小。

### 4. 内存泄漏

**问题**：缓存过多编译版本导致内存耗尽。

**解决方案**：实现 LRU 缓存或定期清理。

### 5. 错误的性能假设

**问题**：假设编译总是更快。

**解决方案**：始终进行基准测试，特别是对小模型和小批量。

## 最佳实践检查清单

### 设计阶段
- [ ] 识别计算密集型路径
- [ ] 分离静态和动态组件
- [ ] 设计清晰的编译边界
- [ ] 考虑批处理 vs 流处理需求

### 实现阶段
- [ ] 使用向量化操作替代 Python 循环
- [ ] 避免在热路径上使用 `.item()` 和 `print`
- [ ] 实现编译结果缓存
- [ ] 为不同场景准备多个模型变体

### 优化阶段
- [ ] 使用 `torch._dynamo.explain()` 分析图断裂
- [ ] 测量编译开销 vs 执行加速
- [ ] 实施渐进式优化策略
- [ ] 监控内存使用和编译缓存大小

### 部署阶段
- [ ] 实现优雅降级机制
- [ ] 设置合理的超时和重试策略
- [ ] 监控生产环境的重编译频率
- [ ] 准备回滚到 eager 模式的方案

### 调试技巧
- [ ] 启用详细的编译日志
- [ ] 使用性能分析工具定位瓶颈
- [ ] 对比 eager 和 compiled 模式的输出
- [ ] 记录和分析图断裂模式

### 性能监控
- [ ] 跟踪 P50/P90/P99 延迟
- [ ] 监控编译缓存命中率
- [ ] 记录图断裂频率和原因
- [ ] 评估内存使用趋势

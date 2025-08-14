# 第六章：模型量化与混合精度

在自动驾驶和具身智能系统中，模型必须在有限的计算资源下实现实时推理。一辆自动驾驶汽车的感知系统需要在 30-50ms 内完成目标检测、语义分割和轨迹预测，而车载计算平台的功耗通常限制在 30-60W。本章将深入探讨如何通过量化和混合精度技术，在保持模型精度的同时大幅提升推理效率。

## 6.1 INT8 量化与 QAT 训练

### 6.1.1 量化基础理论

量化是将浮点数权重和激活值映射到低比特整数的过程。对于 INT8 量化，我们将 FP32（32位）数值映射到 INT8（8位），理论上可以实现 4 倍的模型压缩和 2-4 倍的推理加速。

量化的数学表达式为：

```
x_int8 = round(x_fp32 / scale + zero_point)
x_fp32 = (x_int8 - zero_point) * scale
```

其中：
- `scale` 是缩放因子，决定量化的精度
- `zero_point` 是零点偏移，用于处理非对称分布

**对称量化 vs 非对称量化**

对称量化假设数据分布关于零点对称：
```
scale = max(|x_max|, |x_min|) / 127
zero_point = 0
```

非对称量化可以更好地利用 INT8 的表示范围：
```
scale = (x_max - x_min) / 255
zero_point = round(-x_min / scale)
```

```
对称量化示例：
FP32 范围: [-1.0, 1.0]
INT8 范围: [-128, 127]

    -1.0    -0.5     0      0.5     1.0   (FP32)
      |       |      |       |       |
    -128    -64      0      64      127   (INT8)

非对称量化示例：
FP32 范围: [0.0, 2.0]
INT8 范围: [-128, 127]

     0.0     0.5     1.0     1.5     2.0   (FP32)
      |       |       |       |       |
    -128    -64       0      64      127   (INT8)
```

### 6.1.2 静态量化 vs 动态量化

**动态量化**在运行时计算每个激活值的量化参数：

```python
import torch
import torch.nn as nn

# 创建一个简单的模型
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 10)
)

# 动态量化
quantized_model = torch.quantization.quantize_dynamic(
    model, 
    {nn.Linear},  # 要量化的层类型
    dtype=torch.qint8
)

# 模型大小对比
def print_model_size(model):
    torch.save(model.state_dict(), "temp.p")
    size_mb = os.path.getsize("temp.p") / 1e6
    print(f"模型大小: {size_mb:.2f} MB")
    
print_model_size(model)         # ~3.2 MB
print_model_size(quantized_model)  # ~0.8 MB
```

**静态量化**需要先通过校准数据集确定量化参数：

```python
# 静态量化流程
model.eval()

# 1. 准备模型
model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
model_prepared = torch.quantization.prepare(model)

# 2. 校准：使用代表性数据运行模型
with torch.no_grad():
    for data in calibration_loader:
        model_prepared(data)

# 3. 转换为量化模型
model_quantized = torch.quantization.convert(model_prepared)
```

### 6.1.3 量化感知训练（QAT）

QAT 在训练过程中模拟量化效果，让模型学习适应量化误差：

```python
class QATExample:
    def __init__(self, model):
        self.model = model
        
    def prepare_qat(self):
        # 设置 QAT 配置
        self.model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
        
        # 准备 QAT
        self.model.train()
        self.model = torch.quantization.prepare_qat(self.model)
        
    def train_epoch(self, dataloader, optimizer):
        for batch_idx, (data, target) in enumerate(dataloader):
            optimizer.zero_grad()
            
            # 前向传播（包含伪量化）
            output = self.model(data)
            loss = F.cross_entropy(output, target)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            # 定期更新量化参数统计
            if batch_idx % 100 == 0:
                self.model.apply(torch.quantization.disable_observer)
                self.model.apply(torch.quantization.enable_observer)
    
    def convert_to_quantized(self):
        self.model.eval()
        self.model = torch.quantization.convert(self.model)
        return self.model
```

### 6.1.4 PyTorch 量化 API 详解

PyTorch 提供了丰富的量化 API，支持不同粒度的量化控制：

```python
# 自定义量化配置
from torch.quantization import QConfig, MinMaxObserver, PerChannelMinMaxObserver

# 针对不同层使用不同的量化策略
custom_qconfig = QConfig(
    activation=MinMaxObserver.with_args(dtype=torch.quint8),
    weight=PerChannelMinMaxObserver.with_args(
        dtype=torch.qint8,
        qscheme=torch.per_channel_symmetric
    )
)

# 为特定层设置量化配置
class CustomModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3)
        self.conv2 = nn.Conv2d(64, 128, 3)
        self.fc = nn.Linear(128, 10)
        
        # 为不同层设置不同的量化配置
        self.conv1.qconfig = custom_qconfig
        self.conv2.qconfig = torch.quantization.default_qconfig
        self.fc.qconfig = None  # 不量化全连接层
```

**量化算子支持**

并非所有算子都支持量化。PyTorch 提供了量化算子的等价实现：

```python
# 量化友好的模块
torch.nn.quantized.Linear
torch.nn.quantized.Conv2d
torch.nn.quantized.functional.relu

# 检查算子是否支持量化
def check_quantizable_ops(model):
    quantizable_ops = []
    non_quantizable_ops = []
    
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d, nn.Conv1d)):
            quantizable_ops.append(name)
        elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
            # 这些层通常会被融合或跳过量化
            non_quantizable_ops.append(name)
    
    return quantizable_ops, non_quantizable_ops
```

## 6.2 FP16/BF16 混合精度策略

### 6.2.1 半精度浮点数特性对比

FP16 和 BF16 都是 16 位浮点格式，但有不同的精度-范围权衡：

```
FP32: [符号位:1] [指数:8] [尾数:23]
FP16: [符号位:1] [指数:5] [尾数:10]  
BF16: [符号位:1] [指数:8] [尾数:7]

数值范围对比：
格式   最大值        最小正规数      精度
FP32   3.4e38       1.2e-38        7位有效数字
FP16   65504        6.1e-5         3-4位有效数字  
BF16   3.4e38       1.2e-38        2-3位有效数字
```

BF16 保持了与 FP32 相同的指数范围，避免了溢出问题，但牺牲了精度。这使得 BF16 在深度学习训练中更加稳定：

```python
import torch

# 比较不同精度的数值表示
x = torch.tensor([1e-8, 1.0, 1e5], dtype=torch.float32)

x_fp16 = x.to(torch.float16)
x_bf16 = x.to(torch.bfloat16)

print(f"FP32: {x}")
print(f"FP16: {x_fp16}")  # 1e-8 会下溢为 0
print(f"BF16: {x_bf16}")  # 保持数值范围但精度降低

# 梯度累积示例
grad = torch.tensor(1e-5, dtype=torch.float32)
weight = torch.tensor(1.0, dtype=torch.float32)

# FP16 可能导致小梯度丢失
weight_fp16 = weight.half()
weight_fp16 -= grad.half()  # 梯度可能被舍入为 0

# BF16 更好地保留小梯度
weight_bf16 = weight.bfloat16()
weight_bf16 -= grad.bfloat16()  # 梯度不会下溢
```

### 6.2.2 自动混合精度（AMP）

PyTorch 的 AMP 自动管理不同算子的精度选择：

```python
from torch.cuda.amp import autocast, GradScaler

class AMPTrainer:
    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer
        self.scaler = GradScaler()
        
    def train_step(self, data, target):
        self.optimizer.zero_grad()
        
        # 自动混合精度区域
        with autocast(dtype=torch.float16):
            output = self.model(data)
            loss = F.cross_entropy(output, target)
        
        # 梯度缩放
        self.scaler.scale(loss).backward()
        
        # 梯度裁剪（在缩放空间中）
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        
        # 优化器步骤
        self.scaler.step(self.optimizer)
        self.scaler.update()
        
        return loss.item()
```

**AMP 的精度策略**

不同算子使用不同精度以平衡性能和数值稳定性：

```python
# AMP 自动选择的精度策略
precision_rules = {
    # 始终使用 FP32（数值敏感）
    'FP32_ops': [
        'softmax', 'log_softmax', 'cross_entropy',
        'layer_norm', 'batch_norm'
    ],
    
    # 可以使用 FP16（计算密集）
    'FP16_ops': [
        'conv2d', 'linear', 'bmm', 'matmul'
    ],
    
    # 根据输入动态决定
    'Dynamic_ops': [
        'add', 'mul', 'relu'
    ]
}

# 自定义 autocast 行为
@torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)
def custom_forward(x, weight):
    # 强制在 FP32 下执行
    return torch.matmul(x, weight)

@torch.cuda.amp.custom_bwd
def custom_backward(ctx, grad_output):
    # 自定义反向传播精度
    return grad_output, None
```

### 6.2.3 梯度缩放与损失缩放

FP16 的有限范围容易导致梯度下溢，需要损失缩放技术：

```python
class ManualGradScaling:
    def __init__(self, init_scale=2**16):
        self.scale = init_scale
        self.growth_interval = 2000
        self.growth_factor = 2.0
        self.backoff_factor = 0.5
        self._iter_count = 0
        self._last_overflow = 0
        
    def scale_loss(self, loss):
        return loss * self.scale
    
    def unscale_gradients(self, optimizer):
        for group in optimizer.param_groups:
            for param in group['params']:
                if param.grad is not None:
                    param.grad.data.mul_(1.0 / self.scale)
    
    def update(self, overflow):
        if overflow:
            # 检测到溢出，减小缩放因子
            self.scale *= self.backoff_factor
            self._last_overflow = self._iter_count
        elif (self._iter_count - self._last_overflow) % self.growth_interval == 0:
            # 长时间无溢出，增大缩放因子
            self.scale *= self.growth_factor
        
        self._iter_count += 1
```

### 6.2.4 混合精度最佳实践

1. **模型架构适配**：

```python
class MixedPrecisionModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 使用 FP32 权重初始化
        self.conv = nn.Conv2d(3, 64, 3)
        
        # BatchNorm 建议保持 FP32
        self.bn = nn.BatchNorm2d(64, dtype=torch.float32)
        
        # 大矩阵运算适合 FP16
        self.fc = nn.Linear(64 * 28 * 28, 1000)
        
    def forward(self, x):
        # 卷积运算在 autocast 中自动转为 FP16
        x = self.conv(x)
        
        # BatchNorm 强制 FP32
        with autocast(enabled=False):
            x = x.float()
            x = self.bn(x)
            x = x.half()
        
        x = x.flatten(1)
        x = self.fc(x)
        return x
```

2. **数值稳定性技巧**：

```python
# 避免数值不稳定的操作
def stable_softmax(x):
    # 减去最大值避免溢出
    x_max = x.max(dim=-1, keepdim=True)[0]
    x_exp = torch.exp(x - x_max)
    return x_exp / x_exp.sum(dim=-1, keepdim=True)

# 使用 fused 操作减少精度损失
def fused_operations(x, weight, bias):
    # 不推荐：多次类型转换
    # x = x.half()
    # result = torch.matmul(x, weight.half())
    # result = result + bias.half()
    
    # 推荐：fused 操作
    with autocast():
        result = F.linear(x, weight, bias)
    return result
```

## 6.3 量化感知的图优化

量化不仅改变数值精度，还为图级优化创造了新机会。通过算子融合、内存布局优化和与编译器的协同，可以进一步提升量化模型的性能。

### 6.3.1 量化后的算子融合

量化模型中的算子融合比 FP32 模型更加激进，因为整数运算的融合开销更小：

```python
# 量化算子融合模式
class QuantizedFusion:
    @staticmethod
    def fuse_conv_bn_relu(model):
        """融合 Conv-BN-ReLU 为单个量化算子"""
        torch.quantization.fuse_modules(model, 
            [['conv', 'bn', 'relu']], 
            inplace=True)
        return model
    
    @staticmethod  
    def fuse_linear_relu(model):
        """融合 Linear-ReLU"""
        torch.quantization.fuse_modules(model,
            [['fc', 'relu']],
            inplace=True)
        return model

# 融合前后的计算图对比
"""
融合前：
Input (INT8) -> Dequant -> Conv (FP32) -> Quant -> 
    -> Dequant -> BN (FP32) -> Quant ->
    -> Dequant -> ReLU (FP32) -> Quant -> Output (INT8)

融合后：
Input (INT8) -> ConvBNReLU (INT8) -> Output (INT8)
"""

# 实现自定义融合算子
class FusedConvBNReLU(nn.Module):
    def __init__(self, conv, bn, relu):
        super().__init__()
        # 预计算 BN 参数并合并到 Conv
        self.weight, self.bias = self._fuse_conv_bn(conv, bn)
        self.scale = conv.scale * bn.scale
        self.zero_point = conv.zero_point
        
    def _fuse_conv_bn(self, conv, bn):
        # BN 参数融合公式
        gamma = bn.weight
        beta = bn.bias
        mean = bn.running_mean
        var = bn.running_var
        eps = bn.eps
        
        # 计算融合后的权重和偏置
        std = torch.sqrt(var + eps)
        scale = gamma / std
        
        # 融合权重: W_fused = W_conv * scale
        weight = conv.weight * scale.reshape(-1, 1, 1, 1)
        
        # 融合偏置: b_fused = (b_conv - mean) * scale + beta
        bias = (conv.bias - mean) * scale + beta
        
        return weight, bias
    
    def forward(self, x):
        # 直接在 INT8 域执行
        x = F.conv2d(x, self.weight, self.bias)
        x = F.relu(x)
        return x
```

### 6.3.2 量化推理的内存优化

量化显著减少内存占用，但需要优化内存布局以充分利用硬件：

```python
class QuantizedMemoryOptimizer:
    def __init__(self):
        self.channel_last = True  # NHWC 布局对量化更友好
        
    def optimize_tensor_layout(self, model):
        """优化张量内存布局"""
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                # 转换为 channels_last 格式
                module.weight = module.weight.to(memory_format=torch.channels_last)
                
    def pack_int8_weights(self, weight):
        """将 INT8 权重打包以提高缓存利用率"""
        # 每 4 个 INT8 值打包为一个 INT32
        # 这样可以利用 SIMD 指令
        batch_size = 4
        packed = []
        
        flat_weight = weight.flatten()
        for i in range(0, len(flat_weight), batch_size):
            batch = flat_weight[i:i+batch_size]
            # 打包为 INT32
            packed_val = 0
            for j, val in enumerate(batch):
                packed_val |= (int(val) & 0xFF) << (j * 8)
            packed.append(packed_val)
            
        return torch.tensor(packed, dtype=torch.int32)
    
    def optimize_activation_memory(self, model):
        """优化激活值内存使用"""
        # 使用原地操作减少内存分配
        for module in model.modules():
            if isinstance(module, nn.ReLU):
                module.inplace = True
            elif isinstance(module, nn.BatchNorm2d):
                # BatchNorm 在推理时可以原地执行
                module.track_running_stats = False
```

### 6.3.3 与 torch.compile 的协同

torch.compile 可以进一步优化量化模型：

```python
import torch._dynamo as dynamo
from torch._inductor import config

class CompiledQuantization:
    def __init__(self):
        # 配置编译器以优化量化操作
        config.cpp.enable_kernel_fusion = True
        config.aggressive_fusion = True
        
    def compile_quantized_model(self, model):
        # 先量化，后编译
        model.eval()
        
        # 应用量化
        model = torch.quantization.quantize_dynamic(
            model, {nn.Linear, nn.Conv2d}, dtype=torch.qint8
        )
        
        # 编译量化模型
        compiled_model = torch.compile(
            model,
            mode="max-autotune",  # 最激进的优化
            backend="inductor",
            options={
                "triton.cudagraphs": True,  # 启用 CUDA Graphs
                "shape_padding": True,  # 形状对齐优化
                "epilogue_fusion": True,  # 尾部融合
            }
        )
        
        return compiled_model
    
    def profile_compiled_performance(self, model, input_data):
        """性能分析对比"""
        import time
        
        # 预热
        for _ in range(10):
            _ = model(input_data)
        
        # 测量延迟
        torch.cuda.synchronize()
        start = time.time()
        
        for _ in range(100):
            _ = model(input_data)
            
        torch.cuda.synchronize()
        end = time.time()
        
        avg_latency = (end - start) / 100 * 1000  # ms
        return avg_latency
```

### 6.3.4 图优化实例分析

让我们看一个完整的量化图优化示例：

```python
class VisionTransformerQuantOpt:
    """Vision Transformer 的量化优化"""
    
    def __init__(self, model):
        self.model = model
        
    def analyze_graph(self):
        """分析计算图找出优化机会"""
        # 追踪模型执行
        example_input = torch.randn(1, 3, 224, 224)
        traced = torch.jit.trace(self.model, example_input)
        
        # 分析图结构
        graph = traced.graph
        
        # 统计量化/反量化操作
        quant_ops = 0
        dequant_ops = 0
        
        for node in graph.nodes():
            if node.kind() == "aten::quantize_per_tensor":
                quant_ops += 1
            elif node.kind() == "aten::dequantize":
                dequant_ops += 1
                
        print(f"量化操作: {quant_ops}, 反量化操作: {dequant_ops}")
        
        # 识别可以消除的量化/反量化对
        self._identify_redundant_quant_dequant()
        
    def _identify_redundant_quant_dequant(self):
        """识别冗余的量化/反量化操作"""
        # 模式：Quant -> Dequant -> Op -> Quant -> Dequant
        # 可以优化为：Quant -> Op -> Dequant
        pass
    
    def optimize_attention(self):
        """优化 Attention 机制的量化"""
        class QuantizedAttention(nn.Module):
            def __init__(self, dim, num_heads):
                super().__init__()
                self.num_heads = num_heads
                self.scale = (dim // num_heads) ** -0.5
                
                # 使用 INT8 量化的线性层
                self.qkv = nn.Linear(dim, dim * 3)
                self.proj = nn.Linear(dim, dim)
                
            def forward(self, x):
                B, N, C = x.shape
                
                # QKV 投影（量化执行）
                qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
                q, k, v = qkv.unbind(2)
                
                # 注意力计算（混合精度）
                # Softmax 保持 FP32 以维持精度
                with torch.autocast(enabled=False):
                    attn = (q @ k.transpose(-2, -1)) * self.scale
                    attn = attn.float().softmax(dim=-1)
                
                # 值聚合（回到量化）
                x = (attn @ v).transpose(1, 2).reshape(B, N, C)
                x = self.proj(x)
                
                return x
        
        return QuantizedAttention
```

## 6.4 边缘设备上的轻量化部署

在自动驾驶和具身智能的边缘计算场景中，需要针对特定硬件平台优化量化策略。

### 6.4.1 目标硬件的量化策略

不同硬件平台有不同的量化支持：

```python
class HardwareAwareQuantization:
    """硬件感知的量化策略"""
    
    HARDWARE_CONFIGS = {
        'nvidia_xavier': {
            'int8_compute': True,
            'int4_compute': False,
            'tensor_cores': True,
            'preferred_layout': 'NHWC',
            'batch_size': 8,  # 最优批次大小
        },
        'qualcomm_snapdragon': {
            'int8_compute': True,
            'int4_compute': True,
            'tensor_cores': False,
            'preferred_layout': 'NCHW',
            'batch_size': 1,
        },
        'intel_movidius': {
            'int8_compute': True,
            'int4_compute': False,
            'tensor_cores': False,
            'preferred_layout': 'NCHW',
            'batch_size': 1,
        }
    }
    
    def __init__(self, hardware='nvidia_xavier'):
        self.config = self.HARDWARE_CONFIGS[hardware]
        
    def optimize_for_hardware(self, model):
        """针对特定硬件优化模型"""
        if self.config['tensor_cores']:
            # 使用 Tensor Core 友好的量化
            return self._optimize_for_tensor_cores(model)
        elif self.config['int4_compute']:
            # 使用 INT4 量化
            return self._apply_int4_quantization(model)
        else:
            # 标准 INT8 量化
            return self._apply_int8_quantization(model)
    
    def _optimize_for_tensor_cores(self, model):
        """Tensor Core 优化"""
        # Tensor Core 要求特定的矩阵维度（8 的倍数）
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                # 调整维度为 8 的倍数
                in_features = module.in_features
                out_features = module.out_features
                
                # Padding to multiple of 8
                new_in = ((in_features + 7) // 8) * 8
                new_out = ((out_features + 7) // 8) * 8
                
                if new_in != in_features or new_out != out_features:
                    # 创建新的填充层
                    new_module = nn.Linear(new_in, new_out)
                    # 复制原始权重
                    new_module.weight.data[:out_features, :in_features] = module.weight.data
                    # 替换模块
                    setattr(model, name, new_module)
        
        return model
```

### 6.4.2 模型压缩技术结合

量化可以与其他压缩技术结合使用：

```python
class CompressionPipeline:
    """组合压缩技术管道"""
    
    def __init__(self):
        self.compression_ratio = 0
        
    def apply_structured_pruning(self, model, sparsity=0.5):
        """结构化剪枝"""
        import torch.nn.utils.prune as prune
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                # 通道级剪枝
                prune.ln_structured(
                    module, 
                    name='weight',
                    amount=sparsity,
                    n=2,
                    dim=0  # 输出通道维度
                )
        
        return model
    
    def apply_knowledge_distillation(self, student, teacher, dataloader):
        """知识蒸馏"""
        criterion_kd = nn.KLDivLoss(reduction='batchmean')
        criterion_ce = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
        
        teacher.eval()
        student.train()
        
        for data, target in dataloader:
            # 教师模型预测
            with torch.no_grad():
                teacher_output = teacher(data)
            
            # 学生模型预测
            student_output = student(data)
            
            # 组合损失
            loss_ce = criterion_ce(student_output, target)
            loss_kd = criterion_kd(
                F.log_softmax(student_output / 4, dim=1),
                F.softmax(teacher_output / 4, dim=1)
            ) * 4 * 4
            
            loss = 0.1 * loss_ce + 0.9 * loss_kd
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
    def compress_pipeline(self, model, dataloader):
        """完整压缩流程"""
        original_size = self._get_model_size(model)
        
        # 1. 剪枝
        model = self.apply_structured_pruning(model, sparsity=0.3)
        
        # 2. 量化感知训练
        model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
        model = torch.quantization.prepare_qat(model)
        
        # 3. 知识蒸馏（使用原始模型作为教师）
        teacher = copy.deepcopy(model)
        self.apply_knowledge_distillation(model, teacher, dataloader)
        
        # 4. 转换为量化模型
        model = torch.quantization.convert(model)
        
        compressed_size = self._get_model_size(model)
        self.compression_ratio = original_size / compressed_size
        
        return model
```

### 6.4.3 实时性能优化

边缘设备的实时性要求极高的优化：

```python
class RealTimeOptimizer:
    """实时推理优化器"""
    
    def __init__(self, target_latency_ms=10):
        self.target_latency = target_latency_ms
        self.profiler_data = []
        
    def optimize_batch_size(self, model, test_input):
        """找出最优批次大小"""
        best_throughput = 0
        best_batch_size = 1
        
        for batch_size in [1, 2, 4, 8, 16]:
            test_batch = test_input.repeat(batch_size, 1, 1, 1)
            
            # 测量吞吐量
            torch.cuda.synchronize()
            start = time.time()
            
            with torch.no_grad():
                for _ in range(100):
                    _ = model(test_batch)
            
            torch.cuda.synchronize()
            elapsed = time.time() - start
            
            throughput = (100 * batch_size) / elapsed
            
            if throughput > best_throughput:
                best_throughput = throughput
                best_batch_size = batch_size
        
        return best_batch_size
    
    def apply_dynamic_quantization(self, model, calibration_data):
        """动态量化范围调整"""
        class AdaptiveQuantizer:
            def __init__(self):
                self.min_vals = {}
                self.max_vals = {}
                self.momentum = 0.99
                
            def update_range(self, name, tensor):
                """动态更新量化范围"""
                min_val = tensor.min().item()
                max_val = tensor.max().item()
                
                if name in self.min_vals:
                    # 指数移动平均
                    self.min_vals[name] = self.momentum * self.min_vals[name] + \
                                          (1 - self.momentum) * min_val
                    self.max_vals[name] = self.momentum * self.max_vals[name] + \
                                          (1 - self.momentum) * max_val
                else:
                    self.min_vals[name] = min_val
                    self.max_vals[name] = max_val
                    
            def get_scale_zp(self, name):
                """计算量化参数"""
                min_val = self.min_vals[name]
                max_val = self.max_vals[name]
                
                scale = (max_val - min_val) / 255
                zero_point = round(-min_val / scale)
                
                return scale, zero_point
        
        return AdaptiveQuantizer()
```

### 6.4.4 案例：自动驾驶边缘计算盒

让我们看一个完整的自动驾驶感知模型部署案例：

```python
class AutonomousDrivingEdgeDeployment:
    """自动驾驶边缘部署优化"""
    
    def __init__(self, model_config):
        self.model_config = model_config
        self.target_fps = 30  # 目标帧率
        self.max_latency_ms = 33  # 最大延迟
        
    def optimize_perception_model(self, model):
        """优化感知模型"""
        # 1. 模型分析
        self._analyze_model_complexity(model)
        
        # 2. 选择量化策略
        if self.model_config['backbone'] == 'resnet50':
            # ResNet 适合 INT8 量化
            quantized_model = self._apply_int8_quantization(model)
        elif self.model_config['backbone'] == 'efficientnet':
            # EfficientNet 使用混合量化
            quantized_model = self._apply_mixed_quantization(model)
        else:
            # Vision Transformer 使用动态量化
            quantized_model = self._apply_dynamic_quantization(model)
        
        # 3. 优化后处理
        quantized_model = self._optimize_post_processing(quantized_model)
        
        return quantized_model
    
    def _apply_mixed_quantization(self, model):
        """混合量化策略"""
        # 不同层使用不同精度
        for name, module in model.named_modules():
            if 'backbone' in name:
                # 骨干网络使用 INT8
                module.qconfig = torch.quantization.get_default_qconfig('fbgemm')
            elif 'neck' in name:
                # FPN 使用 FP16
                module.half()
            elif 'head' in name:
                # 检测头保持 FP32
                pass
        
        return model
    
    def deploy_pipeline(self):
        """完整部署流程"""
        pipeline = {
            'image_preprocessing': self._create_preprocessing(),
            'object_detection': self._create_detector(),
            'lane_detection': self._create_lane_detector(),
            'fusion': self._create_fusion_module()
        }
        
        # 为每个模块设置不同的优化策略
        optimized_pipeline = {}
        
        for name, module in pipeline.items():
            if name == 'image_preprocessing':
                # 预处理使用 INT8
                optimized_pipeline[name] = torch.quantization.quantize_dynamic(
                    module, {nn.Conv2d}, dtype=torch.qint8
                )
            elif name in ['object_detection', 'lane_detection']:
                # 检测模块使用混合精度
                with torch.cuda.amp.autocast():
                    optimized_pipeline[name] = module
            else:
                # 融合模块保持 FP32
                optimized_pipeline[name] = module
        
        return optimized_pipeline
    
    def benchmark_deployment(self, pipeline, test_data):
        """基准测试"""
        results = {
            'latency': [],
            'memory': [],
            'accuracy': []
        }
        
        for frame in test_data:
            start_time = time.time()
            
            # 执行推理管道
            preprocessed = pipeline['image_preprocessing'](frame)
            objects = pipeline['object_detection'](preprocessed)
            lanes = pipeline['lane_detection'](preprocessed)
            output = pipeline['fusion']({'objects': objects, 'lanes': lanes})
            
            latency = (time.time() - start_time) * 1000
            results['latency'].append(latency)
            
            # 监控内存使用
            if torch.cuda.is_available():
                results['memory'].append(torch.cuda.memory_allocated() / 1e9)
        
        # 统计结果
        avg_latency = np.mean(results['latency'])
        p99_latency = np.percentile(results['latency'], 99)
        max_memory = np.max(results['memory'])
        
        print(f"平均延迟: {avg_latency:.2f}ms")
        print(f"P99 延迟: {p99_latency:.2f}ms")
        print(f"峰值内存: {max_memory:.2f}GB")
        
        # 检查是否满足实时要求
        if avg_latency <= self.max_latency_ms:
            print("✓ 满足实时性要求")
        else:
            print(f"✗ 需要进一步优化 (目标: {self.max_latency_ms}ms)")
        
        return results
```

## 本章小结

本章深入探讨了 PyTorch 中的模型量化和混合精度技术，这是实现高效边缘部署的关键。我们学习了：

1. **INT8 量化基础**：理解了对称/非对称量化的原理，掌握了静态量化、动态量化和量化感知训练（QAT）的使用场景和实现方法。

2. **混合精度策略**：对比了 FP16 和 BF16 的特性，学习了自动混合精度（AMP）的使用，理解了梯度缩放的必要性。

3. **图级优化**：探索了量化后的算子融合机会，内存布局优化技巧，以及与 torch.compile 的协同优化。

4. **边缘部署实践**：针对不同硬件平台制定量化策略，结合剪枝、蒸馏等压缩技术，实现满足实时性要求的部署。

**关键公式回顾**：

- 量化映射：`x_int8 = round(x_fp32 / scale + zero_point)`
- 对称量化缩放：`scale = max(|x_max|, |x_min|) / 127`
- 非对称量化缩放：`scale = (x_max - x_min) / 255`
- BN-Conv 融合：`W_fused = W_conv * (γ/√(σ² + ε))`

## 练习题

### 基础题

**练习 6.1**：实现一个简单的量化函数，支持对称和非对称量化。

<details>
<summary>提示</summary>

考虑以下步骤：
1. 计算输入张量的最小值和最大值
2. 根据量化类型计算 scale 和 zero_point
3. 应用量化公式并裁剪到 INT8 范围

</details>

<details>
<summary>参考答案</summary>

对称量化时，zero_point 为 0，scale 基于绝对值最大值计算。非对称量化需要计算合适的 zero_point 来充分利用 INT8 的表示范围。关键是正确处理边界情况和舍入误差。

</details>

**练习 6.2**：给定一个包含 Conv-BN-ReLU 序列的模型，编写代码将其融合为单个操作。

<details>
<summary>提示</summary>

使用 torch.quantization.fuse_modules API，注意：
1. 指定正确的模块名称列表
2. 考虑 inplace 参数的影响
3. 融合后需要重新设置量化配置

</details>

<details>
<summary>参考答案</summary>

融合需要按照正确的顺序指定模块名，如 [['conv1', 'bn1', 'relu1']]。融合后的模块会替换原始序列，减少内存访问和量化/反量化开销。注意融合只能在 eval 模式下进行。

</details>

**练习 6.3**：比较 FP16 和 BF16 在处理极小梯度（如 1e-8）时的表现差异。

<details>
<summary>提示</summary>

创建包含不同数量级数值的张量，转换为不同精度后比较：
1. 数值是否保留
2. 相对误差大小
3. 梯度累积的稳定性

</details>

<details>
<summary>参考答案</summary>

FP16 的有限指数范围导致 1e-8 这样的极小值会下溢为 0，而 BF16 保持了与 FP32 相同的指数范围，可以表示这些极小值。但 BF16 的尾数位数较少，精度较低。在梯度累积场景中，BF16 通常更稳定。

</details>

### 挑战题

**练习 6.4**：设计一个自适应量化策略，根据每层激活值的分布动态调整量化参数。

<details>
<summary>提示</summary>

考虑以下设计要点：
1. 使用滑动窗口或 EMA 跟踪激活值统计
2. 基于分布特征（如峰度、偏度）选择量化方案
3. 实现在线更新机制，避免重新校准

</details>

<details>
<summary>参考答案</summary>

自适应量化需要平衡精度和效率。可以使用指数移动平均跟踪每层的最小值和最大值，根据分布的对称性动态选择对称或非对称量化。对于长尾分布，可以使用百分位数而非极值来确定量化范围，减少异常值的影响。

</details>

**练习 6.5**：实现一个量化感知的 Vision Transformer，优化 Multi-Head Attention 的量化策略。

<details>
<summary>提示</summary>

注意力机制的特殊性：
1. Softmax 对数值精度敏感，建议保持 FP32
2. QK^T 的数值范围较大，需要特殊处理
3. 考虑使用混合精度策略

</details>

<details>
<summary>参考答案</summary>

关键优化点：(1) Q、K、V 投影可以使用 INT8 量化；(2) 注意力分数计算（QK^T）保持较高精度；(3) Softmax 必须在 FP32 下计算；(4) 值聚合可以回到量化域。通过精心设计的混合精度策略，可以在保持精度的同时获得 2-3 倍加速。

</details>

**练习 6.6**：给定一个目标延迟限制（如 10ms），设计一个自动化流程来找出最优的量化配置。

<details>
<summary>提示</summary>

构建搜索空间：
1. 不同层的量化位宽（INT4/INT8/FP16）
2. 量化粒度（per-tensor/per-channel）
3. 使用性能预测模型或实际测量
4. 考虑精度-延迟的帕累托前沿

</details>

<details>
<summary>参考答案</summary>

可以使用强化学习或进化算法搜索最优配置。建立一个性能预测模型，基于层类型、输入尺寸和量化配置预测延迟。使用多目标优化找出精度-延迟的帕累托最优解。关键是快速评估候选配置，可以使用代理模型或查找表加速。

</details>

**练习 6.7**：分析并优化一个已量化模型的内存访问模式，减少缓存未命中。

<details>
<summary>提示</summary>

内存优化技巧：
1. 分析不同 layout（NCHW vs NHWC）的缓存友好性
2. 权重重排以改善空间局部性
3. 激活值复用策略
4. 使用性能分析工具验证优化效果

</details>

<details>
<summary>参考答案</summary>

量化模型的内存访问优化重点：(1) 使用 NHWC 布局提高 SIMD 利用率；(2) 将频繁访问的权重打包对齐；(3) 实现激活值的原地更新减少内存分配；(4) 通过算子融合减少中间结果的内存读写。使用 profiler 验证 L1/L2 缓存命中率的提升。

</details>

**练习 6.8**：设计一个面向自动驾驶场景的端到端量化部署方案，包括感知、规划和控制模块。

<details>
<summary>提示</summary>

系统级设计考虑：
1. 不同模块的延迟预算分配
2. 级联误差的影响分析
3. 安全关键组件的精度保证
4. 硬件资源的合理调度

</details>

<details>
<summary>参考答案</summary>

端到端优化策略：(1) 感知模块（目标检测、语义分割）使用 INT8 量化，预算 15ms；(2) 规划模块保持 FP16 确保轨迹精度，预算 10ms；(3) 控制模块保持 FP32 确保安全，预算 5ms。使用 CUDA Stream 实现模块间的流水线并行。关键是建立端到端的精度验证流程，确保量化不影响系统安全性。

</details>

## 常见陷阱与错误 (Gotchas)

### 1. 量化精度损失
- **问题**：模型量化后精度大幅下降
- **原因**：某些层对量化敏感（如深度可分离卷积）
- **解决**：使用 QAT 训练，或对敏感层跳过量化

### 2. 动态形状导致重复量化
- **问题**：动态输入尺寸导致量化参数不断重新计算
- **原因**：校准数据未覆盖所有输入尺寸
- **解决**：使用代表性的校准集，或固定输入尺寸

### 3. 混合精度训练不收敛
- **问题**：启用 AMP 后损失变为 NaN
- **原因**：梯度下溢或损失缩放不当
- **解决**：调整 GradScaler 的初始缩放值，检查是否有不稳定操作

### 4. 量化模型推理变慢
- **问题**：量化后推理速度反而下降
- **原因**：频繁的量化/反量化操作，或硬件不支持 INT8
- **解决**：分析计算图，减少不必要的精度转换，确认硬件支持

### 5. BatchNorm 融合失败
- **问题**：Conv-BN 融合后结果不一致
- **原因**：BN 在训练模式或统计量未更新
- **解决**：确保模型在 eval() 模式，且 BN 统计量已固定

### 6. 量化感知训练过拟合
- **问题**：QAT 训练精度高但量化后精度低
- **原因**：伪量化与真实量化的差异
- **解决**：在训练后期禁用观察器更新，增加校准数据量

## 最佳实践检查清单

### 量化前准备
- [ ] 分析模型各层的数值范围和分布
- [ ] 识别量化敏感层（如 Squeeze-and-Excitation）
- [ ] 准备有代表性的校准数据集
- [ ] 建立精度评估基准

### 量化策略选择
- [ ] 根据部署硬件选择量化类型（INT8/INT4）
- [ ] 确定量化粒度（per-tensor/per-channel）
- [ ] 设计混合精度策略（哪些层保持高精度）
- [ ] 选择量化方法（PTQ/QAT/动态量化）

### 实现优化
- [ ] 应用算子融合减少量化/反量化
- [ ] 优化内存布局（NCHW vs NHWC）
- [ ] 使用 torch.compile 进一步优化
- [ ] 实现批处理优化

### 部署验证
- [ ] 测试不同输入尺寸的兼容性
- [ ] 验证数值精度（与 FP32 基准对比）
- [ ] 测量实际推理延迟和吞吐量
- [ ] 监控内存使用和功耗

### 生产环境
- [ ] 实现量化参数的版本管理
- [ ] 建立 A/B 测试框架
- [ ] 设置性能监控和报警
- [ ] 准备回滚方案

### 持续优化
- [ ] 收集生产环境数据用于重新校准
- [ ] 定期评估新硬件的量化支持
- [ ] 跟踪 PyTorch 量化 API 的更新
- [ ] 探索新的压缩技术组合
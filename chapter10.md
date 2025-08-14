# 第十章：综合项目实战

本章将通过三个完整的工业级项目，综合运用前九章所学的 PyTorch 编译和优化技术。我们将深入分析自动驾驶感知系统、具身智能实时控制和多模态大模型部署中的实际挑战，展示如何将理论知识转化为生产级解决方案。每个项目都包含完整的优化流程、性能基准测试和部署策略。

## 学习目标

完成本章学习后，您将能够：
- 设计和实施端到端的模型优化流水线
- 处理复杂系统中的多模型协同优化
- 解决实际部署中的延迟、吞吐量和资源约束问题
- 建立系统化的性能调优方法论
- 掌握从实验到生产的完整优化路径

## 10.1 端到端自动驾驶感知系统优化

自动驾驶感知系统是深度学习在安全关键领域的典型应用。一个完整的感知栈需要在 100ms 内完成目标检测、语义分割、深度估计、运动预测等多个任务，同时保证 99.99% 的可靠性。本节将以一个真实的自动驾驶感知系统为例，展示如何通过 PyTorch 编译技术实现 5 倍的推理加速。

### 10.1.1 系统架构与挑战

现代自动驾驶感知系统通常采用多传感器融合架构：

```
Camera Images (6-8 cameras) ─┐
                              ├─> Backbone ─> Neck ─> Multi-Task Heads
LiDAR Point Cloud ───────────┘                         │
                                                       ├─> Detection
Radar Data ──────────────────> Feature Fusion ────────├─> Segmentation
                                                       ├─> Depth
IMU/GPS ─────────────────────> Temporal Fusion ───────└─> Prediction
```

**性能挑战：**
1. **延迟要求严格**：端到端延迟 < 100ms，单帧处理 < 30ms
2. **吞吐量需求**：30 FPS 实时处理，批处理优化受限
3. **动态输入**：点云密度变化（1k-100k points），目标数量不定（0-200 objects）
4. **资源受限**：车载计算平台功耗 < 100W，内存 < 16GB

**编译优化机会：**
- 多分支网络的图融合
- 动态形状的静态化
- 算子级并行优化
- 内存池化与重用

### 10.1.2 多任务网络的联合优化

多任务学习网络共享特征提取器，但各任务头有不同的计算特性：

```python
class MultiTaskPerception(nn.Module):
    def __init__(self):
        self.backbone = ResNet50()  # 共享主干
        self.fpn = FPN()            # 特征金字塔
        
        # 任务特定头
        self.det_head = DetectionHead()     # 计算密集
        self.seg_head = SegmentationHead()  # 内存密集
        self.depth_head = DepthHead()       # 带宽密集
        
    def forward(self, images, lidar=None):
        # 特征提取
        features = self.backbone(images)
        multi_scale = self.fpn(features)
        
        # 条件执行
        outputs = {}
        if self.training or self.enable_detection:
            outputs['detection'] = self.det_head(multi_scale)
        if self.training or self.enable_segmentation:
            outputs['segmentation'] = self.seg_head(multi_scale)
        if self.training or self.enable_depth:
            outputs['depth'] = self.depth_head(multi_scale)
            
        return outputs
```

**优化策略：**

1. **选择性编译**：
```python
# 分别编译不同部分
model.backbone = torch.compile(model.backbone, mode="reduce-overhead")
model.fpn = torch.compile(model.fpn, mode="max-autotune")

# 任务头使用不同策略
model.det_head = torch.compile(
    model.det_head, 
    backend="inductor",
    options={"triton.cudagraphs": True}
)
```

2. **图分区优化**：
```python
# 自定义分区策略
def partition_fn(gm: torch.fx.GraphModule):
    # 将计算密集部分分配到 GPU
    # 将内存密集部分优化内存访问
    # 将带宽密集部分使用算子融合
    pass

compiled_model = torch.compile(
    model,
    options={"partition_fn": partition_fn}
)
```

### 10.1.3 感知融合的编译策略

多模态融合涉及不同数据类型和处理流程：

```python
class CrossModalFusion(nn.Module):
    def forward(self, image_features, lidar_features):
        # 投影变换（几何运算密集）
        lidar_bev = self.lidar_to_bev(lidar_features)
        image_bev = self.image_to_bev(image_features)
        
        # 特征对齐（内存访问密集）
        aligned = self.align_features(image_bev, lidar_bev)
        
        # 注意力融合（计算密集）
        fused = self.cross_attention(aligned)
        
        return fused
```

**动态形状处理：**
```python
# 使用 dynamic=True 处理变长输入
@torch.compile(dynamic=True)
def process_point_cloud(points: torch.Tensor):
    # points shape: [N, 4] where N is dynamic
    # 使用 symbolic shapes
    N = points.shape[0]
    
    # 避免动态分配
    if N > MAX_POINTS:
        points = points[:MAX_POINTS]
    elif N < MIN_POINTS:
        points = F.pad(points, (0, 0, 0, MIN_POINTS - N))
    
    return voxelize(points)
```

**算子融合示例：**
```python
# 手动融合投影和归一化
@torch.jit.script
def fused_projection_norm(points, intrinsics, extrinsics):
    # 融合矩阵乘法和归一化
    projected = torch.matmul(points, extrinsics.T)
    projected = torch.matmul(projected, intrinsics.T)
    
    # 融合除法和 clamp
    z = projected[:, 2:3].clamp(min=1e-6)
    uv = projected[:, :2] / z
    
    return torch.cat([uv, z], dim=-1)
```

### 10.1.4 实时性保证与延迟优化

实现稳定的低延迟需要系统级优化：

**1. 流水线并行：**
```python
class PipelinedInference:
    def __init__(self, model):
        self.stages = [
            torch.compile(model.backbone),
            torch.compile(model.neck),
            torch.compile(model.heads)
        ]
        self.streams = [torch.cuda.Stream() for _ in self.stages]
        
    def forward(self, batch):
        futures = []
        
        for stage, stream in zip(self.stages, self.streams):
            with torch.cuda.stream(stream):
                result = stage(batch)
                futures.append(result)
                batch = result
                
        torch.cuda.synchronize()
        return futures[-1]
```

**2. 内存预分配：**
```python
class MemoryPool:
    def __init__(self, shapes, dtype=torch.float32):
        self.buffers = {
            name: torch.empty(shape, dtype=dtype, device='cuda')
            for name, shape in shapes.items()
        }
    
    def allocate(self, name, shape):
        buffer = self.buffers[name]
        if buffer.numel() < shape.numel():
            # 扩展 buffer
            self.buffers[name] = torch.empty(
                shape, dtype=buffer.dtype, device=buffer.device
            )
        return self.buffers[name][:shape.numel()].view(shape)
```

**3. CUDA Graph 优化：**
```python
# 捕获静态图
model = torch.compile(model, options={"triton.cudagraphs": True})

# 预热和图捕获
warmup_input = torch.randn(1, 3, 640, 640, device='cuda')
g = torch.cuda.CUDAGraph()

with torch.cuda.graph(g):
    static_output = model(warmup_input)

# 执行
def infer_with_graph(input_tensor):
    warmup_input.copy_(input_tensor)
    g.replay()
    return static_output.clone()
```

**性能监控与调试：**
```python
class LatencyMonitor:
    def __init__(self, target_fps=30):
        self.target_latency = 1000 / target_fps  # ms
        self.history = deque(maxlen=100)
        
    @contextmanager
    def measure(self, name):
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        yield
        
        torch.cuda.synchronize()
        latency = (time.perf_counter() - start) * 1000
        self.history.append(latency)
        
        if latency > self.target_latency:
            logger.warning(f"{name} latency {latency:.2f}ms exceeds target")
            
        # P99 延迟
        p99 = np.percentile(list(self.history), 99)
        if p99 > self.target_latency * 1.5:
            logger.error(f"P99 latency {p99:.2f}ms critically high")
```

## 10.2 具身智能机器人的实时控制

具身智能系统需要在物理世界中实时感知、决策和行动。与纯视觉任务不同，机器人控制对延迟的容忍度极低（< 10ms），同时需要处理高维连续动作空间和复杂的物理约束。本节将展示如何优化强化学习策略网络和模型预测控制器，实现 1kHz 的控制频率。

### 10.2.1 控制网络的特殊要求

机器人控制系统的独特挑战：

**系统架构：**
```
Sensors ─> Perception ─> State Estimation ─> Policy ─> Action
   ↑                                            ↓
   └────────── Physical Robot ←─── Motor Cmd ──┘
                                   (< 1ms)
```

**关键性能指标：**
- **控制频率**：1kHz（四足机器人）、500Hz（机械臂）、100Hz（移动机器人）
- **延迟抖动**：< 0.1ms，避免控制不稳定
- **确定性执行**：无内存分配，无垃圾回收
- **功耗限制**：边缘设备 < 30W

**策略网络特点：**
```python
class RobotPolicy(nn.Module):
    def __init__(self, obs_dim=256, action_dim=12):
        super().__init__()
        # 轻量级网络，深度 < 5
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU()
        )
        
        # 策略头和值函数头
        self.policy_head = nn.Linear(256, action_dim)
        self.value_head = nn.Linear(256, 1)
        
        # 历史状态（RNN/Transformer）
        self.history_encoder = nn.LSTM(256, 128, batch_first=True)
        
    def forward(self, obs, history=None):
        # 必须在 1ms 内完成
        features = self.encoder(obs)
        
        if history is not None:
            h_feat, _ = self.history_encoder(history)
            features = features + h_feat[:, -1]
            
        actions = self.policy_head(features)
        value = self.value_head(features)
        
        return actions, value
```

### 10.2.2 策略网络的编译优化

针对实时控制的编译策略：

**1. 静态图编译：**
```python
# 使用 TorchScript 避免 Python 开销
policy_scripted = torch.jit.script(policy)

# 进一步优化
policy_scripted = torch.jit.optimize_for_inference(policy_scripted)

# 冻结和常量折叠
policy_frozen = torch.jit.freeze(policy_scripted)
```

**2. 算子融合优化：**
```python
# 自定义融合层
class FusedLinearActivation(nn.Module):
    def __init__(self, in_features, out_features, activation='relu'):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.activation = activation
        
    @torch.jit.script_method
    def forward(self, x):
        # 融合 GEMM + Bias + Activation
        out = F.linear(x, self.weight, self.bias)
        
        if self.activation == 'relu':
            return F.relu(out, inplace=True)
        elif self.activation == 'tanh':
            return torch.tanh(out)
        return out
```

**3. 批处理优化：**
```python
# 多机器人并行控制
class BatchedController:
    def __init__(self, policies, batch_size=8):
        # 编译批处理版本
        self.batch_policy = torch.compile(
            policies[0],
            mode="reduce-overhead",
            options={"shape_padding": True}  # 填充到 2 的幂
        )
        
        # 预分配缓冲区
        self.obs_buffer = torch.zeros(batch_size, 256, device='cuda')
        self.action_buffer = torch.zeros(batch_size, 12, device='cuda')
        
    def control_step(self, observations):
        # 零拷贝更新
        self.obs_buffer[:len(observations)] = observations
        
        with torch.no_grad():
            actions = self.batch_policy(self.obs_buffer)
            
        return actions[:len(observations)]
```

**4. 量化部署：**
```python
# INT8 量化减少延迟
def quantize_policy(model):
    # 准备量化
    model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    model_prepared = torch.quantization.prepare(model)
    
    # 校准
    for _ in range(100):
        dummy_input = torch.randn(1, 256)
        model_prepared(dummy_input)
    
    # 转换
    model_int8 = torch.quantization.convert(model_prepared)
    
    return model_int8

# 动态量化（更简单但稍慢）
model_dynamic = torch.quantization.quantize_dynamic(
    model, {nn.Linear, nn.LSTM}, dtype=torch.qint8
)
```

### 10.2.3 感知-决策-控制闭环优化

整个控制回路的端到端优化：

**1. 零拷贝数据流：**
```python
class ZeroCopyPipeline:
    def __init__(self):
        # 共享内存缓冲区
        self.sensor_buffer = torch.zeros(
            (2, 640, 480, 3), dtype=torch.uint8, device='cuda'
        )
        self.buffer_idx = 0
        
    def sensor_callback(self, raw_data):
        # 直接写入 GPU 内存
        next_idx = 1 - self.buffer_idx
        self.sensor_buffer[next_idx].copy_(
            torch.from_numpy(raw_data).cuda(non_blocking=True)
        )
        self.buffer_idx = next_idx
        
    def get_observation(self):
        # 返回当前帧的视图，无拷贝
        return self.sensor_buffer[self.buffer_idx]
```

**2. 异步执行：**
```python
class AsyncController:
    def __init__(self, perception, policy, control):
        self.perception = torch.compile(perception)
        self.policy = torch.compile(policy)
        self.control = control
        
        # CUDA 流
        self.perception_stream = torch.cuda.Stream()
        self.policy_stream = torch.cuda.Stream()
        
    async def control_loop(self):
        while True:
            # 感知（异步）
            with torch.cuda.stream(self.perception_stream):
                features = self.perception(self.get_sensor_data())
                
            # 决策（异步）
            with torch.cuda.stream(self.policy_stream):
                self.perception_stream.wait_stream(self.policy_stream)
                actions = self.policy(features)
                
            # 控制（同步）
            torch.cuda.current_stream().wait_stream(self.policy_stream)
            self.control.execute(actions)
            
            await asyncio.sleep(0.001)  # 1kHz
```

**3. 预测补偿：**
```python
@torch.jit.script
def motion_compensate(state, action, latency: float):
    """补偿系统延迟"""
    # 简单的线性预测
    dt = latency
    
    # 预测未来状态
    predicted_pos = state[:3] + state[3:6] * dt
    predicted_vel = state[3:6] + action[:3] * dt
    
    # 修正动作
    compensated_action = action.clone()
    compensated_action[:3] += 0.5 * (predicted_vel - state[3:6])
    
    return compensated_action
```

### 10.2.4 边缘设备部署实践

在资源受限的边缘设备上部署：

**1. 模型分割：**
```python
class EdgeDeployment:
    def __init__(self, model):
        # 将模型分为边缘和云端部分
        self.edge_model = nn.Sequential(
            model.encoder[:2],  # 轻量级层
        ).eval()
        
        self.cloud_model = nn.Sequential(
            model.encoder[2:],  # 计算密集层
            model.policy_head
        ).eval()
        
        # 边缘编译
        self.edge_compiled = torch.compile(
            self.edge_model,
            backend="inductor",
            options={"max_autotune": False}  # 快速编译
        )
        
    def hybrid_inference(self, obs):
        # 边缘快速处理
        edge_features = self.edge_compiled(obs)
        
        # 决定是否需要云端
        if self.needs_cloud_processing(edge_features):
            return self.cloud_inference(edge_features)
        else:
            return self.local_fallback(edge_features)
```

**2. TensorRT 集成：**
```python
# 导出 ONNX
torch.onnx.export(
    model,
    dummy_input,
    "policy.onnx",
    input_names=['observation'],
    output_names=['action'],
    dynamic_axes={'observation': {0: 'batch_size'}},
    opset_version=13
)

# TensorRT 优化
import tensorrt as trt

def build_engine(onnx_path, fp16=True):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    
    # 设置优化选项
    config.max_workspace_size = 1 << 30  # 1GB
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    
    # 构建引擎
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    with open(onnx_path, 'rb') as f:
        parser.parse(f.read())
    
    engine = builder.build_engine(network, config)
    return engine
```

**3. 实时调度：**
```python
import sched
import time

class RealtimeScheduler:
    def __init__(self, frequency=1000):  # Hz
        self.period = 1.0 / frequency
        self.scheduler = sched.scheduler(time.perf_counter, time.sleep)
        
    def run_periodic(self, func):
        """确保固定频率执行"""
        next_time = time.perf_counter()
        
        def scheduled_func():
            nonlocal next_time
            
            # 执行控制
            func()
            
            # 计算下次执行时间
            next_time += self.period
            delay = next_time - time.perf_counter()
            
            if delay > 0:
                self.scheduler.enter(delay, 1, scheduled_func)
            else:
                # 错过 deadline
                print(f"Missed deadline by {-delay*1000:.2f}ms")
                scheduled_func()  # 立即执行
        
        scheduled_func()
        self.scheduler.run()
```

**性能验证：**
```python
def benchmark_realtime_performance(model, iterations=10000):
    latencies = []
    
    for _ in range(iterations):
        input_data = torch.randn(1, 256, device='cuda')
        
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        
        start.record()
        with torch.no_grad():
            output = model(input_data)
        end.record()
        
        torch.cuda.synchronize()
        latency = start.elapsed_time(end)
        latencies.append(latency)
    
    latencies = np.array(latencies)
    
    print(f"Mean: {np.mean(latencies):.3f}ms")
    print(f"Std: {np.std(latencies):.3f}ms")
    print(f"P50: {np.percentile(latencies, 50):.3f}ms")
    print(f"P99: {np.percentile(latencies, 99):.3f}ms")
    print(f"P99.9: {np.percentile(latencies, 99.9):.3f}ms")
    
    # 检查实时性
    deadline_miss_rate = np.sum(latencies > 1.0) / len(latencies)
    print(f"Deadline miss rate: {deadline_miss_rate*100:.2f}%")
```

## 10.3 多模态大模型的部署优化

### 10.3.1 模型结构分析与瓶颈定位

### 10.3.2 注意力机制的优化技术

### 10.3.3 动态批处理与序列并行

### 10.3.4 分布式推理架构设计

## 10.4 性能调优最佳实践总结

### 10.4.1 优化流程方法论

### 10.4.2 性能指标体系

### 10.4.3 调优工具链

### 10.4.4 案例对比分析

## 本章小结

## 练习题

## 常见陷阱与错误

## 最佳实践检查清单
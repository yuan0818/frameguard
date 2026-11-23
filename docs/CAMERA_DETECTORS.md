# Camera 独立图像检测器

本模块实现噪声、紫斑／颜色不均匀、暗角、异常条纹四类检测。不依赖 CNN 权重，不修改原有七分类模型。第一阶段面向受控的均匀测试场景，使用相机实际保存的照片；也可分析调用者提取的单帧。

## 独立运行

```sh
.venv/bin/python -m src.camera_detectors \
  --input /path/to/photo.jpg \
  --config config/camera.yaml \
  --uniform-field \
  --output /path/to/camera-report.json
```

不需要 `--checkpoint`，不会导入 PyTorch。`--roi X0 Y0 X1 Y1` 指定左闭右开的像素区域，坐标按 CLI 处理 EXIF 方向后的图像计算。未提供 ROI 时使用整张图。各检测器按原始分辨率分析，不经过 CNN 的缩小、裁剪或补边。

`--uniform-field` 是调用者对均匀测试场景的确认，不是算法自动验证了光源、场景或校准合格。未确认时仍返回测量值，但结论为 `inconclusive`。不要为了得到结论对任意自然照片开启它。

配置示例见 `config/camera.yaml`。可只保留需要运行的 detector，或使用 `enabled: false` 禁用单项。未知配置项、非有限阈值、非法 ROI 会报错，避免错误配置悄悄失效。CLI 配置结构错误或输入不可读返回退出码 2；诊断结果无论是否异常均返回 0，调用者应读取 JSON。

## Python API

```python
from PIL import Image, ImageOps
from src.camera_detectors import analyze_camera_quality, detect_noise

with Image.open("photo.jpg") as source:
    image = ImageOps.exif_transpose(source)
    one = detect_noise(image, uniform_field=True, sigma_threshold=6.0)
    report = analyze_camera_quality(image, {
        "uniform_field": True,
        "detectors": {
            "noise": {"sigma_threshold": 6.0},
            "color_uniformity": {"delta_ab_threshold": 6.0},
            "vignetting": {"falloff_threshold": 0.20},
            "stripes": {"amplitude_threshold": 0.08},
        },
    })
```

独立函数为 `detect_noise`、`detect_color_uniformity`、`detect_vignetting`、`detect_stripes`。每个函数返回 `CameraResult`，用 `.to_dict()` 得到 JSON 可序列化字典。

原有 `analyze_cv_quality()` / `src.predict --cv-analysis` 也可以显式开启：在现有预测配置的 `detectors.camera` 下放入以下配置。这里 `camera.yaml` 是独立配置，不是 CNN 训练／预测配置，不能直接替代后者。

```yaml
detectors:
  camera:
    enabled: true
    uniform_field: true
    detectors:
      noise:
        sigma_threshold: 6.0
      color_uniformity: {}
      vignetting: {}
      stripes: {}
```

结果位于 `cv_analysis.camera_analysis`。默认不运行，也不计入原有 UI 综合分数，避免相机均匀灰场被旧 UI 模糊／空白规则的分数干扰。

## 方法与输出

| 检测器 | 方法 | 主要输出 | 边界 |
|---|---|---|---|
| noise | 约 64×64 原尺寸分块，单位能量对角高通 + MAD 稳健估计 | RGB／亮度噪声估计、峰值分块、异常面积、区域坐标 | 单位是 8 位码值；不是电子噪声、物理 SNR。真实纹理、相关噪声、压缩与 ISP 降噪会影响结果 |
| color_uniformity | 8×8 分块中值，计算相对全场稳健中值的 Lab a/b 偏差；正 delta-a 且负 delta-b 为紫斑候选 | 色差网格、紫斑／其他偏色区域、面积 | 假定 sRGB；测量是色度平面欧氏距离，不是 Delta-E 2000。无参考图不能判断整幅偏色；小于分块的细斑可能漏检 |
| vignetting | 比较中心与四角各 25%×25% 区域，至少三个角超过衰减阈值 | 四角亮度、衰减比例、对称性、角落区域 | 编码亮度相对衰减，不是线性光照或 EV。单侧照明／阴影差异过大时无法判定；ROI 中心需对应测试光学中心 |
| stripes | 行／列亮度中值曲线，去除二次缓变趋势，分析幅度与频谱 | 水平／垂直条带、强度、周期候选及像素周期 | 支持轴向条纹和至少 2 像素宽孤立条带；不覆盖斜条纹或单像素交替条纹。不区分光源频闪与 sensor／ISP 原因 |

`algorithm_version` 固定记录算法版本；`thresholds` 记录实际使用的阈值。`regions[].bbox` 为原图像素坐标 `[x0,y0,x1,y1]`，覆盖区域是分块／条带的定位结果，不是精确像素分割。每项最多返回 64 个区域，按测量值排序，超出时 `regions_truncated=true`；汇总指标仍使用全部被分析区域。

本阶段不输出模型“置信度”：这些是测量量和规则阈值，不是统计校准后的概率。

## 判定语义

- `suspected` / `is_anomaly=true`：满足已声明场景条件，测量超过实验阈值，值得复核。
- `not_detected` / `is_anomaly=false`：当前方法和范围内未检出，不等于产品质量 PASS。
- `inconclusive` / `is_anomaly=null`：场景未确认、图像过暗、通道严重截断，或暗角测量明显不对称。原因见 `reasons`。

输入限不透明的 8 位 RGB／灰度图像或 uint8 RGB 数组，ROI 至少 64×64，整图最多 4000 万像素。RAW、16 位、HDR、带透明通道的图像明确拒绝；其他色域需由调用者先进行色彩管理转换。Python API 使用调用者提供的像素方向；只有 CLI 自动处理 EXIF 方向。

默认阈值只是算法调试起点，不是按机型校准的验收标准。`policy=diagnostic_only` 明确表明其为辅助诊断。

## 本轮范围与后续工作

本轮包含独立算法、配置、命令行、原有 CV 推理入口的可选接入和自动化测试。没有新增光照／机型配置管理、参考图注册、平台报告组件或执行引擎 Tool 协议字段；现有平台七分类 Tool 不会自动获得这些新检测类别。

真实 Camera 验收前，需要用不同设备、镜头、光照的真实正负样本确定适用范围与阈值；合成样本不能证明真实世界准确率，也不能定位到具体硬件故障。

运行测试：

```sh
.venv/bin/python -m pytest -q
```

测试覆盖合成已知噪声强度、紫斑／其他偏色、对称暗角／单侧照明、水平／垂直周期条纹及孤立条带、ROI 定位、阈值生效、无效输入和证据不足。原有模型、训练与推理回归测试保持运行。

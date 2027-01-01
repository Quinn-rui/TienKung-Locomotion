# 离线复现

## 输入
- 匹配的 MuJoCo 场景 XML（含模型资源、关节和传感器定义）
- walk_amp.yaml（关节顺序、默认角度、PD增益）
- 官方参考 ONNX（SHA-256: 316f05036b92a3d05ebee79394028db6198af4c7992d0ff8574ea98ec3ad96fc）
- 同一配置对应的本地 02、12000 ONNX（不随仓库分发）

脚本通过 uv 的 PEP 723 内联依赖声明使用 Python >=3.10,<3.14、MuJoCo 3.17.0、ONNX Runtime 1.23.2、PyYAML、NumPy、ONNX。

```bash
uv run --no-project --script src/compare.py --xml PATH_TO_SCENE.xml --config PATH_TO_WALK_AMP.yaml --official PATH_TO_OFFICIAL.onnx --local-02 PATH_TO_LOCAL_02.onnx --local-12000 PATH_TO_LOCAL_12000.onnx --out recomputed_results
```

原始结果参见 results。仿真步长1ms，策略周期10ms，目标关节位置由策略动作、默认角度和尺度得到，按关节限位约束；PD关节力矩驱动物理仿真。测试速度0与0.5 m/s，各最多20秒。记录首帧越界目标、骨盆高度和位移；结果不代表真机迁移或统计性泛化能力。

2027-01-01 复验：使用本地归档的原始模型及统一配置运行新CLI成功，汇总、轨迹、首帧、权重相关性四份CSV均逐字节一致。导出脚本仅语法检查，未重跑训练或导出。

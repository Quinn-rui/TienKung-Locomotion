"""Offline MuJoCo comparison of one reference and two archived ONNX policies.
See README for required assets; no physical robot interface.
"""
# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["mujoco==3.17.0","onnxruntime==1.23.2","pyyaml","numpy","onnx"]
# ///
from pathlib import Path
import argparse
import csv
import hashlib
import os

import mujoco as mj
import numpy as np
import onnx
import onnxruntime as ort
import yaml

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--xml", type=Path, required=True, help="Compatible MuJoCo scene XML")
parser.add_argument("--config", type=Path, required=True, help="Matching walk_amp.yaml")
parser.add_argument("--official", type=Path, required=True, help="Archived official ONNX reference")
parser.add_argument("--local-02", type=Path, required=True)
parser.add_argument("--local-12000", type=Path, required=True)
parser.add_argument("--out", type=Path, default=Path("recomputed_results"))
args = parser.parse_args()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
xml = args.xml.resolve()
files = {
    "GitHub_3.0": args.official.resolve(),
    "local_02": args.local_02.resolve(),
    "local_12000": args.local_12000.resolve(),
}
cfg = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
os.chdir(xml.parent)  # MuJoCo 在 Windows 上对非 ASCII 路径兼容性有限
m = mj.MjModel.from_xml_path(xml.name)
os.chdir(out)
assert m.opt.timestep == .001
names = cfg["joint_names"]
jids = [m.joint(n).id for n in names]
q = m.jnt_qposadr[jids]
v = m.jnt_dofadr[jids]
mot = np.array([m.actuator("motor_" + n).id for n in names])
lo, hi = m.jnt_range[jids].T
base = np.array(cfg["init_state"]["default_joint_angles"])
kp, kd = map(np.array, (cfg["gains"]["kp"], cfg["gains"]["kd"]))
opts = ort.SessionOptions()
opts.intra_op_num_threads = opts.inter_op_num_threads = 1

def save(name, rows):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)

def run(label, s, speed, seconds=20):
    d = mj.MjData(m)
    d.qpos[q] = base
    mj.mj_forward(m, d)
    ground = m.geom("ground").id
    feet = [i for i in range(m.ngeom) if "ankle_roll" in m.body(m.geom_bodyid[i]).name
            and (m.geom_contype[i] or m.geom_conaffinity[i])]
    gap = min(mj.mj_geomDistance(m, d, ground, i, 1, None) for i in feet)
    d.qpos[2] -= gap - .001
    mj.mj_forward(m, d)
    hist = np.zeros((10, 84), np.float32)
    act = np.zeros(23)
    low = d.qpos[2]
    status = "完成"
    for i in range(seconds * 100):
        phase = 2 * np.pi * (i * .01 / .85 + np.array([.38, .88]))
        mat = np.zeros(9)
        mj.mju_quat2Mat(mat, d.sensor("orientation").data)
        obs = np.concatenate([d.sensor("angular-velocity").data, -mat[6:9],
                              [speed, 0, 0], d.qpos[q] - base, d.qvel[v], act,
                              np.sin(phase), np.cos(phase), [.38, .38]])
        hist[:-1] = hist[1:]
        hist[-1] = obs
        if i == 0:
            hist[:] = obs
        x = np.clip(hist.reshape(1, -1), -100, 100)
        act = s.run(None, {s.get_inputs()[0].name: x})[0][0].clip(-100, 100)
        raw = base + .25 * act
        bad = (raw < lo) | (raw > hi)
        if i == 0:
            first = int(bad.sum())
            initial.extend([[label, speed, n, base[j], raw[j], lo[j], hi[j], int(bad[j])]
                            for j, n in enumerate(names)])
        target = np.clip(raw, lo, hi)
        for _ in range(10):
            d.ctrl[mot] = kp * (target - d.qpos[q]) - kd * d.qvel[v]
            mj.mj_step(m, d)
        low = min(low, d.qpos[2])
        trace.append([label, speed, round(d.time, 3), *d.qpos[:3], int(bad.sum())])
        if not np.isfinite(d.qpos).all() or d.qpos[2] < .5:
            status = "失稳"
            break
    row = [label, speed, status, round(d.time, 3), round(float(low), 4),
           round(float(d.qpos[0]), 4), first]
    print(row, flush=True)
    summary.append(row)

summary = [["模型", "指令m/s", "状态", "持续时间s", "最低骨盆高度m", "X位移m", "首帧越界目标数"]]
trace = [["模型", "指令m/s", "时间s", "X/m", "Y/m", "骨盆高度m", "该步限幅前越界目标数"]]
initial = [["模型", "指令m/s", "关节", "初始角rad", "首帧目标rad", "下限rad", "上限rad", "越界"]]
weights = {}
for label, path in files.items():
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    print(label, digest, flush=True)
    if label == "GitHub_3.0":
        assert digest == "316f05036b92a3d05ebee79394028db6198af4c7992d0ff8574ea98ec3ad96fc"
    graph = onnx.load_model_from_string(data).graph
    weights[label] = [onnx.numpy_helper.to_array(a) for a in graph.initializer if len(a.dims) == 2]
    session = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
    for speed in [0., .5]:
        run(label, session, speed)
corr = [["模型A", "模型B", "权重层1", "权重层2", "权重层3", "输出层"]]
for i, a in enumerate(weights):
    for b in list(weights)[i+1:]:
        corr.append([a, b] + [np.corrcoef(x.ravel(), y.ravel())[0, 1]
                              for x, y in zip(weights[a], weights[b])])
save("汇总.csv", summary)
save("轨迹.csv", trace)
save("首帧.csv", initial)
save("权重相关性.csv", corr)


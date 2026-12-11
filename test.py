import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

wp.init()  # Tự nhận GTX 1650 qua CUDA

mj_model = mujoco.MjModel.from_xml_path(r"E:\Dog Robot\sim\spotmicro_esp32_mujoco.xml")
mj_data = mujoco.MjData(mj_model)

nworld = 512  # Vừa sức GTX 1650 4GB VRAM
model = mjw.put_model(mj_model)
data = mjw.put_data(mj_model, mj_data, nworld=nworld)

# Tạo CUDA Graph để tăng tốc vòng lặp step
with wp.ScopedCapture() as capture:
    mjw.step(model, data)
step_graph = capture.graph

# Zero-copy sang PyTorch Tensor ngay trên GPU (không tốn copy về RAM)
qpos_t = wp.to_torch(data.qpos)  # shape: (512, 19)
qvel_t = wp.to_torch(data.qvel)  # shape: (512, 18)
ctrl_t = wp.to_torch(data.ctrl)  # shape: (512, 12)
print("Device:", qpos_t.device, "Shape:", qpos_t.shape)

for _ in range(100):
    ctrl_t.zero_()
    wp.capture_launch(step_graph)
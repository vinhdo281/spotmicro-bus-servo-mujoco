# SpotMicro ROS 2 (`spotmicro_ros2`)

Gói ROS 2 hoàn chỉnh cho robot chó SpotMicro 12-DOF (STM32H523 + ESP32 Wi-Fi + PPO RL & VMC), hỗ trợ chạy **native trên Windows (RoboStack ROS 2 Jazzy)** lẫn **Ubuntu Linux / Jetson / Raspberry Pi (ROS 2 Humble / Jazzy)**.

## Tính năng chính
1. **Mô phỏng vật lý MuJoCo + RL/VMC trực tiếp trong ROS 2 (`spotmicro_sim_node`):**
   - Chạy 50 Hz bằng pure-NumPy (không cần PyTorch nặng): tích hợp cả policy đi 4 chân đa hướng `walk_natural_v4` (tiến/lùi/đi ngang giữ yaw/xoay/leo dốc/bậc thang), đứng/đi 2 chân `facet12_smooth_s11`, `StandVmc`, `WalkVmc` 2 trục, tự lật đứng dậy khi ngã và chế độ xem góc lắp calib `mount90`.
   - Xuất chuẩn ROS 2: `/joint_states`, `/imu/data`, `/odom`, `/tf` (`odom -> base_link`), `/spotmicro/path`, `/spotmicro/status`.
   - Nhận chuẩn ROS 2: `/cmd_vel` (`geometry_msgs/Twist`), `/spotmicro/mode`, `/spotmicro/calib_cmd`, `/spotmicro/push`.
2. **Cầu nối Robot thật không dây (`spotmicro_hw_node`):**
   - Kết nối Wi-Fi tới ESP32 (`http://192.168.4.1`) ↔ STM32H523.
   - Cho phép dùng mọi công cụ ROS 2 (teleop, joystick, Nav2, RViz2 Digital Twin) để điều khiển & giám sát robot thật theo thời gian thực.
3. **RViz2 + URDF 3D chính xác (`spotmicro.urdf` + 30 file STL gồm 2 chân sau vát phẳng).**
4. **Điều khiển bàn phím đa nền tảng (`spotmicro_teleop`).**

---

## Cách chạy trên Windows (Conda `ros2` — ROS 2 Jazzy)

### Bước 1: Kích hoạt môi trường & source workspace
```powershell
conda activate ros2
cd "E:\Dog Robot\ros2_ws"
.\install\local_setup.ps1
```
*(Nếu chỉnh sửa code Python và muốn build lại: `colcon build --packages-select spotmicro_ros2`)*

### Bước 2A: Chạy Mô phỏng MuJoCo + RViz2
```powershell
# RViz2 3D (mặc định đi 4 chân omni-walk)
ros2 launch spotmicro_ros2 sim.launch.py

# Kèm cửa sổ MuJoCo 3D + bản đồ địa hình gồ ghề 6 làn
ros2 launch spotmicro_ros2 sim.launch.py mujoco_viewer:=true terrain_map:=true
```

### Bước 2B: Kết nối Robot thật qua ESP32 Wi-Fi + RViz2 Digital Twin
1. Kết nối Wi-Fi **`SpotMicro-Robot`** (pass `12345678`).
2. Chạy:
```powershell
ros2 launch spotmicro_ros2 real_robot.launch.py esp32_url:=http://192.168.4.1
```

### Bước 3: Mở terminal thứ 2 để điều khiển bàn phím (Teleop)
```powershell
conda activate ros2
.\install\local_setup.ps1
ros2 run spotmicro_ros2 spotmicro_teleop
```
- `W / S`: Tiến / Lùi (`linear.x`)
- `A / D`: **Đi ngang Trái / Phải giữ góc yaw** (`linear.y`)
- `Q / E`: Xoay Trái / Phải (`angular.z`)
- `1`: Đi 4 chân (`quad`) | `2`: Đứng 2 chân (`biped`) | `3`: Ngồi (`sit`) | `4`: Nằm (`lie`) | `5`: Đứng 4 chân VMC (`stand4`) | `9`: Calib góc lắp 90° | `0`: **E-STOP** | `R`: Reset

### Ví dụ ra lệnh nhanh bằng CLI ROS 2
```powershell
# Ra lệnh đi ngang sang trái 0.15 m/s (giữ nguyên yaw)
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.0, y: 0.15, z: 0.0}, angular: {z: 0.0}}"

# Chuyển sang chế độ đứng 2 chân
ros2 topic pub --once /spotmicro/mode std_msgs/msg/String "{data: 'biped'}"

# Bắn lực đẩy ngang 10 N trong 200 ms để test giữ thăng bằng
ros2 topic pub --once /spotmicro/push geometry_msgs/msg/Vector3 "{x: 0.0, y: 10.0, z: 200.0}"

# Xem telemetry trực tiếp
ros2 topic echo /spotmicro/status
```

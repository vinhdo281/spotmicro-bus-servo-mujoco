<#
.SYNOPSIS
  Quick 1-command launcher for SpotMicro ROS 2 Jazzy on Windows.
.EXAMPLES
  .\run_ros2.ps1 sim                 # MuJoCo + ROS 2 + RViz2
  .\run_ros2.ps1 sim_terrain         # MuJoCo 3D + Rough Terrain Map + ROS 2 + RViz2
  .\run_ros2.ps1 real                # Real Robot via ESP32 Wi-Fi (192.168.4.1) + RViz2 Digital Twin
  .\run_ros2.ps1 teleop              # Keyboard teleop (W/S/A/D/Q/E + modes 1..5, 9, 0)
  .\run_ros2.ps1 display             # Quick URDF preview in RViz2
  .\run_ros2.ps1 build               # Rebuild spotmicro_ros2 with colcon
#>
param(
  [ValidateSet("sim", "sim_rviz", "sim_terrain", "real", "teleop", "display", "build")]
  [string]$Mode = "sim",
  [string]$Esp32Url = "http://192.168.4.1"
)

(& C:\Users\Administrator\miniconda3\Scripts\conda.exe "shell.powershell" "hook") | Out-String | Invoke-Expression
conda activate ros2 2>$null
# Ensure OGRE & Qt6 DLLs for RViz2 are on PATH in PowerShell (RoboStack ships local_setup.bat, not .ps1)
$env:PATH = "$env:CONDA_PREFIX\Library\opt\rviz_ogre_vendor\bin;$env:CONDA_PREFIX\Library\lib\qt6\bin;$env:PATH"
$env:QT_PLUGIN_PATH = "$env:CONDA_PREFIX\Library\lib\qt6\plugins"
Set-Location $PSScriptRoot

if ($Mode -eq "build") {
  colcon build --packages-select spotmicro_ros2
  exit $LASTEXITCODE
}

. "$PSScriptRoot\install\local_setup.ps1"

switch ($Mode) {
  "sim"         { ros2 launch spotmicro_ros2 sim.launch.py rviz:=true mujoco_viewer:=true }
  "sim_rviz"    { ros2 launch spotmicro_ros2 sim.launch.py rviz:=true mujoco_viewer:=false }
  "sim_terrain" { ros2 launch spotmicro_ros2 sim.launch.py rviz:=true mujoco_viewer:=true terrain_map:=true }
  "real"        { ros2 launch spotmicro_ros2 real_robot.launch.py esp32_url:=$Esp32Url rviz:=true }
  "teleop"      { ros2 run spotmicro_ros2 spotmicro_teleop }
  "display"     { ros2 launch spotmicro_ros2 display.launch.py }
}

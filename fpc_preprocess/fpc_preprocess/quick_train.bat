@echo off
REM FlexChip RL Training Quick Start Script
REM 用途：快速启动 PPO 训练

echo ========================================
echo FlexChip RL Training - Quick Start
echo ========================================
echo.

REM 检查必要文件
if not exist fpc_env.py (
    echo [ERROR] fpc_env.py not found!
    exit /b 1
)

if not exist components_features.json (
    echo [ERROR] components_features.json not found!
    exit /b 1
)

REM 创建目录
if not exist logs mkdir logs
if not exist models mkdir models

echo [INFO] Starting quick training (10K steps for testing)...
echo.

REM 运行训练（快速测试版：10K步）
python train_fpc_rl.py ^
    --mode train ^
    --total-timesteps 10000 ^
    --grid-size 40 ^
    --n-envs 2 ^
    --learning-rate 3e-4 ^
    --seed 42 ^
    --log-dir ./logs/ ^
    --save-dir ./models/

echo.
echo ========================================
echo Training completed!
echo ========================================
echo.
echo Check results:
echo   - Logs: ./logs/
echo   - Models: ./models/
echo.
echo To run full training:
echo   python train_fpc_rl.py --mode train --total-timesteps 1000000
echo.

pause

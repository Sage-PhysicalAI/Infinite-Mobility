from __future__ import annotations

import random
from typing import List, Sequence, Tuple


def _sample_range(value_range: Sequence[float]) -> float:
    """
    从区间采样。
    - 支持长度为 2: [min, max] 均匀采样
    - 支持长度为 1: [v] 返回常数 v
    """
    if value_range is None:
        raise ValueError("value_range is None")
    if not isinstance(value_range, (list, tuple)):
        raise TypeError(f"value_range must be list/tuple, got {type(value_range)}")
    if len(value_range) == 1:
        return float(value_range[0])
    if len(value_range) < 2:
        raise ValueError(f"value_range must have at least 1 element, got {len(value_range)}")

    a = float(value_range[0])
    b = float(value_range[1])
    if a <= b:
        return random.uniform(a, b)
    # 兼容输入写反的情况
    return random.uniform(b, a)


def compute_Damping_D_prismatic(
    x: float,
    force_range: Sequence[float],
    time_range: Sequence[float],
) -> Tuple[float, float, float]:
    """
    计算 prismatic joint 的阻尼参数 Damping_D。

    输入:
      - x: 位移（标量，单位与仿真一致）
      - force_range: 力的范围，用一个 list 表示区间，如 [Fmin, Fmax]
      - time_range: 时间范围，用一个 list 表示区间，如 [tmin, tmax]

    采样规则:
      - 从 force_range 中随机采样 F
      - 从 time_range 中随机采样 t
      - v = x / t
      - Damping_D = F / v

    输出:
      - Damping_D
      - 最终选取的力 Force (F)
      - 最终选取的时间 time (t)
    """
    x = float(x)
    if abs(x) < 1e-12:
        raise ValueError("x is too close to 0; cannot compute v = x/t")

    F = _sample_range(force_range)
    # 为避免采样到 0 时间导致除零，若 time_range 包含 0 则做保护
    t = _sample_range(time_range)
    if abs(t) < 1e-12:
        raise ValueError("Sampled time is too close to 0; cannot compute v = x/t")

    v = x / t
    if abs(v) < 1e-12:
        raise ValueError("Computed velocity is too close to 0; cannot compute Damping_D = F/v")

    Damping_D = F / v
    return float(Damping_D), float(F), float(t)


def compute_Damping_D_revolute(
    theta: float,
    force_range: Sequence[float],
    time_range: Sequence[float],
    lever_arm_y: float,
) -> Tuple[float, float, float]:
    """
    计算 revolute joint 的阻尼参数 Damping_D。

    输入:
      - theta: 角位移（标量）
      - force_range: 力区间，如 [Fmin, Fmax]
      - time_range: 时间区间，如 [tmin, tmax]
      - lever_arm_y: 力臂（力矩臂长度 y）

    计算:
      - 力矩 tau = F * y
      - 角速度 omega = theta / t
      - Damping_D = tau / omega

    输出:
      - Damping_D
      - 最终选取的力 Force (F)
      - 最终选取的时间 time (t)
    """
    theta = float(theta)
    lever_arm_y = float(lever_arm_y)

    if abs(theta) < 1e-12:
        raise ValueError("theta is too close to 0; cannot compute omega = theta/t")

    F = _sample_range(force_range)
    t = _sample_range(time_range)
    if abs(t) < 1e-12:
        raise ValueError("Sampled time is too close to 0; cannot compute omega = theta/t")

    omega = theta / t
    if abs(omega) < 1e-12:
        raise ValueError("Computed omega is too close to 0; cannot compute Damping_D = tau/omega")

    tau = F * lever_arm_y
    Damping_D = tau / omega
    return float(Damping_D), float(F), float(t)


def compute_Damping_D_w_Stiffness_K_prismatic(
    x: float,
    force_range: Sequence[float],
    mass: float,
    damping_ratio: float | None = None,
) -> Tuple[float, float, float, float]:
    """
    计算 prismatic joint 的阻尼参数 Damping_D（由 stiffness K + damping_ratio 给定）。

    输入:
      - x: 位移（标量）
      - force_range: 力范围，如 [Fmin, Fmax]
      - mass: 质量（标量）
      - damping_ratio: 若不为 None，则直接采用该值；否则在固定区间 [1.0, 1.2] 随机采样

    过程:
      - 从 force_range 随机采样 F
      - Stiffness_K = F / x
      - damping_ratio: 若未指定则在固定区间 [1.0, 1.2] 随机采样
      - Damping_D = damping_ratio * 2 * sqrt(Stiffness_K * mass)

    返回:
      - Damping_D
      - Stiffness_K
      - Force (F)
      - damping_ratio
    """
    import math

    x = float(x)
    mass = float(mass)
    if abs(x) < 1e-12:
        raise ValueError("x is too close to 0; cannot compute Stiffness_K = F/x")
    if mass <= 0.0:
        raise ValueError("mass must be > 0")

    F = _sample_range(force_range)
    stiffness_k = F / x
    if stiffness_k <= 0.0:
        raise ValueError(f"Stiffness_K must be > 0, got {stiffness_k} (from F={F}, x={x})")

    if damping_ratio is None:
        damping_ratio_range = (1.0, 1.2)
        damping_ratio = _sample_range(damping_ratio_range)
    else:
        damping_ratio = float(damping_ratio)

    damping_d = damping_ratio * 2.0 * math.sqrt(stiffness_k * mass)
    return float(damping_d), float(stiffness_k), float(F), float(damping_ratio)


def compute_Damping_D_w_Stiffness_K_revolute(
    theta: float,
    arm_y: float,
    force_range: Sequence[float],
    mass: float,
    damping_ratio: float | None = None,
) -> Tuple[float, float, float, float]:
    """
    计算 revolute joint 的 Stiffness_K 与 Damping_D（由力矩刚度 + 阻尼比给定）。

    输入:
      - theta: 角位移（标量）
      - arm_y: 力臂（力矩臂长度，与 compute_Damping_D_revolute 中 lever_arm_y 一致）
      - force_range: 力范围，如 [Fmin, Fmax]，从中采样 F
      - mass: 质量（标量）
      - damping_ratio: 若不为 None 则直接采用；否则在 [1.0, 1.2] 随机采样

    过程:
      - 从 force_range 随机采样 F
      - Stiffness_K = F * arm_y / theta  （力矩 / 角位移）
      - Damping_D = damping_ratio * 2 * sqrt(Stiffness_K * mass)

    返回:
      - Damping_D
      - Stiffness_K
      - Force (F)
      - damping_ratio
    """
    import math

    theta = float(theta)
    arm_y = float(arm_y)
    mass = float(mass)

    if abs(theta) < 1e-12:
        raise ValueError("theta is too close to 0; cannot compute Stiffness_K = F*arm_y/theta")
    if mass <= 0.0:
        raise ValueError("mass must be > 0")

    F = _sample_range(force_range)
    stiffness_k = F * arm_y / theta
    if stiffness_k <= 0.0:
        raise ValueError(
            f"Stiffness_K must be > 0, got {stiffness_k} (from F={F}, arm_y={arm_y}, theta={theta})"
        )

    if damping_ratio is None:
        damping_ratio_range = (1.0, 1.2)
        damping_ratio = _sample_range(damping_ratio_range)
    else:
        damping_ratio = float(damping_ratio)

    damping_d = damping_ratio * 2.0 * math.sqrt(stiffness_k * mass)
    return float(damping_d), float(stiffness_k), float(F), float(damping_ratio)

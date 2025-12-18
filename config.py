import torch
import math
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class Config:
    """
    Configuration class for the Duncan-Chang Non-linear Elasticity PINN model.
    """
    # --- Geometry and Load Parameters ---
    H: float = 10.0
    q_applied: float = 100.0
    gamma_sat: float = 19.0
    gamma_w: float = 9.8
    Pa: float = 101.3
    K0: float = 0.5

    # --- Duncan-Chang Model Parameters ---
    K: float = 100.0
    n: float = 0.5
    Rf: float = 0.8
    Kb: float = 90.0
    m: float = 0.2

    # --- Strength Parameters ---
    phi_deg: float = 30.0
    cohesion: float = 5.0
    k_v: float = 1e-9

    # --- Training Hyperparameters ---
    TOTAL_TIME_DAYS: float = 5000.0
    EPOCHS: int = 500  # <--- 【关键修改】改回 5000 轮，确保模型收敛
    BATCH_SIZE: int = 512
    LEARNING_RATE: float = 1e-3

    # Loss weights dictionary
    LOSS_WEIGHTS: Dict[str, float] = field(default_factory=lambda: {
        'pde': 1.0,
        'bc_top': 10.0,
        'bc_bottom': 10.0,
        'ic': 100.0,
        'stress_positive': 1.0
    })

    def __post_init__(self):
        phi_rad = math.radians(self.phi_deg)
        self.sin_phi = math.sin(phi_rad)
        self.cos_phi = math.cos(phi_rad)

        self.sigma_ref = self.q_applied
        self.L_ref = self.H
        self.u_ref = self.q_applied

        sigma_v0_eff_mid = (self.gamma_sat - self.gamma_w) * self.H / 2.0
        sigma_h0_eff_mid = self.K0 * sigma_v0_eff_mid
        E_ref = self.Pa * self.K * (sigma_h0_eff_mid / self.Pa) ** self.n
        m_v_ref = 1.0 / E_ref
        c_v_ref = self.k_v / (self.gamma_w * m_v_ref)

        self.t_ref = self.H ** 2 / c_v_ref if c_v_ref > 0 else 1.0
import torch
import torch.nn as nn
from typing import Dict
from config import Config


class SmoothKANLayer(nn.Module):
    """
    A Smooth Kolmogorov-Arnold Network Layer using Gaussian RBFs.
    """

    def __init__(self, input_dim: int, output_dim: int, grid_size: int = 8, sigma: float = 0.5, device='cpu'):
        super().__init__()
        self.device = device
        self.sigma = sigma

        # Grid for RBF centers
        self.register_buffer('grid', torch.linspace(-2, 2, grid_size).to(device))

        # Learnable parameters
        self.coeffs = nn.Parameter(torch.randn(input_dim, output_dim, grid_size).to(device) * 0.1)
        self.scale = nn.Parameter(torch.ones(input_dim, output_dim).to(device))
        self.bias = nn.Parameter(torch.zeros(output_dim).to(device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch, input_dim]
        # Expand dimensions for broadcasting
        x_scaled = x.unsqueeze(2) * self.scale.unsqueeze(0)
        x_scaled = torch.clamp(x_scaled, self.grid[0].item(), self.grid[-1].item())

        # Calculate RBF values
        grid_expanded = self.grid.view(1, 1, 1, -1)
        x_scaled_expanded = x_scaled.unsqueeze(-1)
        distances = (x_scaled_expanded - grid_expanded) ** 2

        rbf_values = torch.exp(-distances / (2 * self.sigma ** 2))
        # Normalize RBFs (Partition of Unity approximation)
        rbf_values = rbf_values / (rbf_values.sum(dim=-1, keepdim=True) + 1e-8)

        # Weighted sum
        weighted_coeffs = rbf_values * self.coeffs.unsqueeze(0)
        output = weighted_coeffs.sum(dim=-1).sum(dim=1)

        return output + self.bias


class KANPINNModel(nn.Module):
    """
    Hybrid Architecture: KAN feature extractor + MLP Backbone.
    """

    def __init__(self, config: Config, hidden_dim: int = 128, num_layers: int = 4, device='cpu'):
        super().__init__()
        self.config = config

        # Define normalization bounds
        total_time_nd = config.TOTAL_TIME_DAYS * 86400 / config.t_ref
        self.register_buffer('lb', torch.tensor([0.0, 0.0], dtype=torch.float32).to(device))
        self.register_buffer('ub', torch.tensor([1.0, total_time_nd], dtype=torch.float32).to(device))

        # Architecture
        self.kan_layer = SmoothKANLayer(2, hidden_dim, device=device)

        layers = []
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        self.backbone = nn.Sequential(*layers)

        # Output head (Sigmoid to constrain normalized pore pressure between 0 and 1)
        self.u_head = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Normalize inputs to [-1, 1] for KAN layer
        x_nd = torch.cat([z, t], dim=1)
        x_normalized = 2.0 * (x_nd - self.lb) / (self.ub - self.lb) - 1.0

        # Forward pass
        h = self.kan_layer(x_normalized)
        features = self.backbone(h)
        u_e_normalized = self.u_head(features)

        # Recover physical quantities
        cfg = self.config
        u_e_nd = u_e_normalized * (cfg.q_applied / cfg.u_ref)

        # Calculate effective stress for constitutive model
        sigma_v_total_nd = ((cfg.gamma_sat * z * cfg.L_ref) + cfg.q_applied) / cfg.sigma_ref
        u_hydro_nd = (cfg.gamma_w * z * cfg.L_ref) / cfg.u_ref
        u_total_nd = u_hydro_nd + u_e_nd
        sigma_prime_v_nd = sigma_v_total_nd - u_total_nd

        return {
            'u': u_e_nd,
            'sigma_prime_v_nd': torch.clamp(sigma_prime_v_nd, min=1e-6)
        }
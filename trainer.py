import torch
from torch.autograd import grad as torch_grad
from tqdm import tqdm
from typing import Dict


class DataGenerator:
    """Generates collocation points for PINN training."""

    def __init__(self, config, device):
        self.config = config
        self.device = device

    def create_batch(self, batch_size=None) -> Dict[str, torch.Tensor]:
        cfg = self.config
        bs = batch_size or cfg.BATCH_SIZE
        H_nd = 1.0
        T_nd = cfg.TOTAL_TIME_DAYS * 86400 / cfg.t_ref

        # Domain points (PDE)
        z_pde = torch.rand(bs, 1, requires_grad=True, device=self.device) * H_nd
        t_pde = torch.rand(bs, 1, requires_grad=True, device=self.device) * T_nd

        # Boundary Conditions (Top: Drained, u=0)
        z_bc_top = torch.zeros(bs // 4, 1, requires_grad=True, device=self.device)
        t_bc_top = torch.rand(bs // 4, 1, requires_grad=True, device=self.device) * T_nd

        # Boundary Conditions (Bottom: Impermeable, du/dz=0)
        z_bc_bottom = torch.ones(bs // 4, 1, requires_grad=True, device=self.device) * H_nd
        t_bc_bottom = torch.rand(bs // 4, 1, requires_grad=True, device=self.device) * T_nd

        # Initial Conditions (t=0)
        z_ic = torch.rand(bs // 2, 1, requires_grad=True, device=self.device) * H_nd
        t_ic = torch.zeros(bs // 2, 1, requires_grad=True, device=self.device)

        return {
            'z_pde': z_pde, 't_pde': t_pde,
            'z_bc_top': z_bc_top, 't_bc_top': t_bc_top,
            'z_bc_bottom': z_bc_bottom, 't_bc_bottom': t_bc_bottom,
            'z_ic': z_ic, 't_ic': t_ic
        }


class Trainer:
    """Manages the training process."""

    def __init__(self, model, physics, data_gen, config, device):
        self.model = model.to(device)
        self.physics = physics
        self.data_gen = data_gen
        self.config = config
        self.device = device

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.LEARNING_RATE)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 'min', factor=0.8, patience=100)

        # Initialize history tracking
        self.loss_history = {'total': []}

    def compute_derivatives(self, u, z, t):
        """Computes gradients using autograd."""
        grads = torch.ones_like(u)
        u_z = torch_grad(u, z, grad_outputs=grads, create_graph=True)[0]
        u_t = torch_grad(u, t, grad_outputs=grads, create_graph=True)[0]
        u_zz = torch_grad(u_z, z, grad_outputs=grads, create_graph=True)[0]
        return u_t, u_zz, u_z

    def train(self):
        print("=" * 40)
        print("Starting Training Loop")
        print("=" * 40)

        pbar = tqdm(range(self.config.EPOCHS), desc="Training")

        for epoch in pbar:
            batch = self.data_gen.create_batch()

            # --- 1. PDE Residual Loss ---
            pred_pde = self.model(batch['z_pde'], batch['t_pde'])
            u_t, u_zz, _ = self.compute_derivatives(pred_pde['u'], batch['z_pde'], batch['t_pde'])
            res_pde = self.physics.compute_pde_residual(u_t, u_zz, pred_pde['sigma_prime_v_nd'])
            loss_pde = torch.mean(res_pde ** 2)

            # --- 2. Boundary Condition Loss ---
            # Top (u=0)
            pred_top = self.model(batch['z_bc_top'], batch['t_bc_top'])
            # Bottom (du/dz=0)
            pred_bottom = self.model(batch['z_bc_bottom'], batch['t_bc_bottom'])
            _, _, u_z_bottom = self.compute_derivatives(pred_bottom['u'], batch['z_bc_bottom'], batch['t_bc_bottom'])

            loss_bc = torch.mean(pred_top['u'] ** 2) + torch.mean(u_z_bottom ** 2)

            # --- 3. Initial Condition Loss ---
            pred_ic = self.model(batch['z_ic'], batch['t_ic'])
            target_ic = self.physics.get_initial_conditions(batch['z_ic'])
            loss_ic = torch.mean((pred_ic['u'] - target_ic) ** 2)

            # --- 4. Physical Constraint (Positive Stress) ---
            loss_stress = torch.mean(torch.nn.functional.relu(-pred_pde['sigma_prime_v_nd'] + 1e-6) ** 2)

            # --- Total Loss ---
            weights = self.config.LOSS_WEIGHTS
            total_loss = (weights['pde'] * loss_pde +
                          weights['bc_top'] * loss_bc +
                          weights['ic'] * loss_ic +
                          weights['stress_positive'] * loss_stress)

            # Optimization step
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            self.scheduler.step(total_loss)

            # Logging
            self.loss_history['total'].append(total_loss.item())
            if epoch % 100 == 0:
                pbar.set_postfix({'Loss': f"{total_loss.item():.2e}"})

        return self.loss_history
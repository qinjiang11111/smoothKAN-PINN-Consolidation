import torch
import torch.nn.functional as F
from config import Config


class DuncanChangPhysics:
    """
    Handles the physics calculations for the Duncan-Chang constitutive model
    and the consolidation PDE.
    """

    def __init__(self, config: Config):
        self.config = config
        self.eps = 1e-8  # Epsilon for numerical stability

    def compute_tangent_modulus(self, sigma_prime_v_nd: torch.Tensor) -> torch.Tensor:
        """
        Computes the tangent constrained modulus (M) based on normalized vertical effective stress.
        """
        cfg = self.config

        # Restore physical units
        sigma_prime_v = sigma_prime_v_nd * cfg.sigma_ref
        sigma_prime_h = cfg.K0 * sigma_prime_v

        # Mohr-Coulomb failure criterion
        q_f = (2 * cfg.cohesion * cfg.cos_phi + 2 * sigma_prime_h * cfg.sin_phi) / (1 - cfg.sin_phi + self.eps)
        q = F.relu(sigma_prime_v - sigma_prime_h)
        SL = torch.clamp(q / (q_f + self.eps), max=(1.0 - self.eps))

        # Tangent Elastic Modulus (Et)
        sigma_prime_3 = torch.clamp(sigma_prime_h, min=self.eps)
        E_i = cfg.K * cfg.Pa * (sigma_prime_3 / cfg.Pa) ** cfg.n
        E_t = E_i * (1 - cfg.Rf * SL) ** 2
        E_t = torch.clamp(E_t, min=1.0)

        # Tangent Bulk Modulus (Bt)
        B_t = cfg.Kb * cfg.Pa * (sigma_prime_3 / cfg.Pa) ** cfg.m
        B_t = torch.clamp(B_t, min=1.0)

        # Tangent Poisson's Ratio (nu_t)
        nu_t = (3 * B_t - E_t) / (6 * B_t)
        nu_t = torch.clamp(nu_t, min=0.0, max=0.499)

        # Constrained Modulus (M)
        M = E_t * (1 - nu_t) / ((1 + nu_t) * (1 - 2 * nu_t) + self.eps)
        return torch.clamp(M, min=1.0)

    def compute_pde_residual(self, u_t, u_zz, sigma_prime_v_nd):
        """
        Computes the residual of the Terzaghi consolidation equation with variable Cv.
        """
        cfg = self.config
        M = self.compute_tangent_modulus(sigma_prime_v_nd)
        m_v = 1.0 / (M + self.eps)

        # Coefficient of consolidation (Cv)
        c_v = cfg.k_v / (cfg.gamma_w * m_v + self.eps)

        # Non-dimensionalize Cv
        c_v_nd = c_v * (cfg.t_ref / cfg.L_ref ** 2)

        # PDE: du/dt - Cv * d^2u/dz^2 = 0
        pde_residual = u_t - c_v_nd * u_zz
        return pde_residual

    def get_initial_conditions(self, z_nd: torch.Tensor) -> torch.Tensor:
        """
        Returns the initial excess pore pressure (uniform distribution).
        """
        cfg = self.config
        # Instantaneous loading: u0 = q_applied
        u_0_nd = torch.ones_like(z_nd) * (cfg.q_applied / cfg.u_ref)
        return u_0_nd
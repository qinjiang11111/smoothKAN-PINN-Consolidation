import numpy as np
import matplotlib.pyplot as plt
import torch
import pandas as pd
from scipy.integrate import cumulative_trapezoid


def load_plaxis_data():
    """Loads REAL benchmark data from Plaxis string."""
    print("Loading Plaxis benchmark data...")
    plaxis_raw_data = """
    0.00000000000000E+000 0.00000000000000E+000
    1.00000000000000E-001 -5.39748155482033E-007
    3.00000000000000E-001 -1.89175937657782E-006
    7.00000000000000E-001 -5.47044911307402E-006
    1.50000000000000E+000 -1.51668447476760E-005
    3.10000000000000E+001 -4.21958862560111E-005
    6.30000000000000E+000 -1.19842450013113E-004
    1.27000000000000E+001 -3.58685875433153E-004
    2.55000000000000E+001 -1.00674499695995E-003
    5.11000000000000E+001 -2.75841786751024E-003
    1.02300000000000E+002 -7.42579037573932E-002
    1.53500000000000E+002 -1.28448355116144E-002
    2.55900000000000E+002 -2.59367268902194E-002
    3.58300000000000E+002 -4.03477620898484E-002
    4.60700000000000E+002 -5.56612766864398E-002
    5.00000000000000E+002 -6.15140678060897E-002
    6.02300000000000E+002 -7.19784137834206E-002
    7.04700000000000E+002 -7.92866842965302E-002
    9.09500000000000E+002 -8.88978459209346E-002
    1.00000000000000E+003 -9.23071608995963E-002
    1.00020000000000E+003 -9.23148936768494E-002
    1.20460000000000E+003 -9.79751673698278E-002
    1.40940000000000E+003 -1.01116859732407E-001
    1.81900000000000E+003 -1.03997970553114E-001
    2.00000000000000E+003 -1.04806090058732E-001
    2.40940000000000E+003 -1.05835064462599E-001
    2.81900000000000E+003 -1.06211188403767E-001
    3.00000000000000E+003 -1.06274842737624E-001
    """
    lines = [line.strip() for line in plaxis_raw_data.strip().split('\n')]
    data_points = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 2:
            try:
                time_val = float(parts[-2])
                settlement_val = float(parts[-1])
                data_points.append([time_val, settlement_val])
            except:
                continue
    data = np.array(data_points)
    return data[:, 0], -data[:, 1]


def smooth_curve(points, factor=10):
    if factor <= 0: return points
    return pd.Series(points).rolling(window=factor, min_periods=1).mean()


def post_process_results(model, physics, config, device):
    model.eval()
    z_eval_nd = torch.linspace(0, 1, 101, device=device)
    t_eval_days = np.unique(np.concatenate([
        [0.0], np.logspace(-1, np.log10(config.TOTAL_TIME_DAYS), 100),
        [1, 100, 1000, 3000, 5000]
    ]))
    t_eval_nd = torch.tensor(t_eval_days * 86400 / config.t_ref, dtype=torch.float32, device=device)

    with torch.no_grad():
        t_grid, z_grid = torch.meshgrid(t_eval_nd, z_eval_nd, indexing='ij')
        preds = model(z_grid.flatten().unsqueeze(1), t_grid.flatten().unsqueeze(1))
        n_t, n_z = len(t_eval_nd), len(z_eval_nd)
        u_grid_kPa = (preds['u'].reshape(n_t, n_z) * config.u_ref).cpu().numpy()
        sigma_prime_v_grid_nd = preds['sigma_prime_v_nd'].reshape(n_t, n_z)
        initial_sigma_v_eff = (config.gamma_sat - config.gamma_w) * (z_eval_nd.cpu() * config.L_ref)
        total_strain_grid = torch.zeros_like(sigma_prime_v_grid_nd)
        for i in range(n_z):
            sigma_path = sigma_prime_v_grid_nd[:, i] * config.sigma_ref
            full_sigma_path = np.insert(sigma_path.cpu().numpy(), 0, initial_sigma_v_eff[i].item())
            full_sigma_tensor = torch.from_numpy(full_sigma_path).float().to(device) / config.sigma_ref
            E_oed_path = physics.compute_tangent_modulus(full_sigma_tensor).cpu().numpy()
            strain_path = cumulative_trapezoid(1.0 / E_oed_path, x=full_sigma_path, initial=0)
            total_strain_grid[:, i] = torch.from_numpy(strain_path[1:])
        dz_physical = (z_eval_nd[1] - z_eval_nd[0]).item() * config.L_ref
        total_settlement = torch.trapezoid(total_strain_grid.cpu(), dx=dz_physical, dim=1).numpy()
        total_settlement[0] = 0.0

    return {
        't_days': t_eval_days,
        'z_m': z_eval_nd.cpu().numpy() * config.H,
        'u_kPa': u_grid_kPa,
        'settlement': total_settlement
    }


def plot_results(history, results, plaxis_data=None):
    """Plots results with professional formatting."""
    # 所有的 import 都在文件顶部，函数内不再 import

    fig = plt.figure(figsize=(15, 12))
    gs = fig.add_gridspec(2, 2)

    # 1. Loss History
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(smooth_curve(history['total']), label='Total Loss', color='crimson')
    ax1.set_yscale('log')
    ax1.set_title('Training Convergence', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss (Log Scale)')
    ax1.grid(True, linestyle='--', alpha=0.6)

    # 2. Pore Water Pressure (PWP) Profiles
    ax2 = fig.add_subplot(gs[0, 1])
    z_m = results['z_m']
    t_days = results['t_days']
    target_days = [1, 100, 1000, 3000, 5000]
    colors = plt.cm.viridis(np.linspace(0, 1, len(target_days)))

    for i, target_t in enumerate(target_days):
        if target_t <= t_days.max():
            idx = (np.abs(t_days - target_t)).argmin()
            ax2.plot(results['u_kPa'][idx, :], z_m,
                     label=f't={t_days[idx]:.0f}d', color=colors[i], linewidth=2)

    ax2.invert_yaxis()
    ax2.set_title('Pore Pressure Profiles', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Excess Pore Pressure (kPa)')
    ax2.set_ylabel('Depth (m)')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.6)

    # 3. Settlement Curve (Linear scale, Inverted Y)
    ax3 = fig.add_subplot(gs[1, :])
    ax3.plot(results['t_days'], results['settlement'], 'b-', linewidth=2.5, label='KAN-PINN Prediction')

    if plaxis_data is not None:
        p_t, p_s = plaxis_data
        ax3.scatter(p_t, p_s, color='red', marker='o', facecolors='none', s=50, linewidth=1.5, label='Plaxis Benchmark')

    ax3.invert_yaxis()  # 纵坐标反转，显示沉降向下
    ax3.set_title('Surface Settlement vs Time', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Time (Days)')
    ax3.set_ylabel('Settlement (m)')
    ax3.legend()
    ax3.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig('results_summary.png', dpi=150)
    print("Results plot saved to 'results_summary.png'")
    plt.show()
import torch
import numpy as np
import os

from config import Config
from physics import DuncanChangPhysics
from model import KANPINNModel
from trainer import DataGenerator, Trainer
from utils import load_plaxis_data, post_process_results, plot_results


def main():
    # 1. Setup Environment
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on device: {device}")

    # 2. Initialize Configuration
    config = Config()

    # 3. Initialize Components
    physics = DuncanChangPhysics(config)
    data_gen = DataGenerator(config, device)
    model = KANPINNModel(config, device=device)

    # 4. Initialize Trainer
    trainer = Trainer(model, physics, data_gen, config, device)

    # 5. Start Training
    history = trainer.train()

    # 6. Post-processing and Visualization
    print("\nProcessing results...")
    results = post_process_results(model, physics, config, device)

    # Load benchmark data (Simulated for this demo)
    plaxis_data = load_plaxis_data()

    # Plot
    plot_results(history, results, plaxis_data)

    print("\nDone! Check 'results_summary.png' for output.")


if __name__ == "__main__":
    main()
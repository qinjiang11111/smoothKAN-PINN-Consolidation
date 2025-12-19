# smoothKAN-PINN-Consolidation
### Overview
This repository contains the source code for the paper:  
**"An Interpretable Physics-Informed Kolmogorov-Arnold Network for State-Dependent Consolidation Analysis of Soft Soil based on the Duncan-Chang Model"**  

Authors: Haishan Qin¹, Fei Peng¹, Zihao Hu¹, Yu Zhang¹, Ningjun Jiang¹*  
(¹ Institute of Geotechnical Engineering, Southeast University, Nanjing, Jiangsu Province 211189, China  
*Corresponding author: Email: jiangn@seu.edu.cn)  

The code implements a novel interpretable Physics-Informed Kolmogorov-Arnold Network (KAN) framework governed by the Duncan-Chang constitutive model. It addresses the challenges in predicting soft soil settlement due to complex stress-dependent stiffness evolution. Traditional methods struggle with idealized models and sparse data, while standard deep learning lacks transparency and suffers from spectral bias. The architecture uses a SmoothKAN layer with Radial Basis Functions (RBFs) to mitigate spectral bias and extract spatiotemporal features. Benchmarking against the elastoplastic Hardening Soil model validates high-fidelity forward predictions (R² > 0.91) and robust parameter identification (K, Kb) from sparse, noisy data. Interpretability via Principal Component Analysis (PCA) and SHAP confirms the network learns physically consistent representations, including a spatial mode aligning with the power-law stress-stiffness relationship and a temporal mode capturing sigmoidal pore pressure dissipation (R² > 0.98).  

This is a demo implementation in PyTorch for training and evaluating the model on a 1D consolidation problem.

### Requirements
- Python 3.8+
- PyTorch (>=2.0)
- NumPy
- Matplotlib
- Pandas
- SciPy
- tqdm

Install dependencies:  
```bash
pip install torch numpy matplotlib pandas scipy tqdm
```

### Setup and Usage
1. Clone the repository:  
   ```bash
   git clone https://github.com/qinjiang11111/smoothKAN-PINN-Consolidation.git
   cd smoothKAN-PINN-Consolidation
   ```

2. Run the main script to train the model and generate results:  
   ```bash
   python main.py
   ```  
   - This will train the KAN-PINN model for 500 epochs (configurable in `config.py`).  
   - It generates pore pressure profiles, settlement curves, and training loss plots.  
   - Output: Saves `results_summary.png` with visualizations (training convergence, pore pressure profiles, and surface settlement vs. time, compared to Plaxis benchmark).  
   - Note: The Plaxis data is hardcoded in `utils.py` for demo purposes; replace with real data if needed.

3. Customize:  
   - Edit `config.py` for hyperparameters (e.g., EPOCHS=5000 for better convergence, learning rate, loss weights).  
   - Modify `physics.py` for Duncan-Chang parameters or PDE formulations.

### File Structure
- `main.py`: Entry point for training, post-processing, and plotting.  
- `model.py`: Defines the SmoothKANLayer and KANPINNModel architecture.  
- `physics.py`: Implements the Duncan-Chang constitutive model and consolidation PDE residuals.  
- `trainer.py`: Handles data generation (collocation points) and training loop.  
- `config.py`: Configuration for geometry, material parameters, and training hyperparameters.  
- `utils.py`: Utilities for loading benchmark data, post-processing, and plotting results.  
- `LICENSE`: MIT License.  
- `README.md`: This file.

### Results Reproduction
- Running `main.py` reproduces the key figures: training loss, pore pressure dissipation at selected times (e.g., 1d, 100d, 1000d), and settlement curve vs. Plaxis benchmark.  
- For full paper results (e.g., interpretability analyses with PCA/SHAP), refer to the supplementary code in the paper (if available post-publication).

### Citation
If you use this code or model in your research, please cite our paper:  

```bibtex
@article{qin2025kanpinn,
  title = {An Interpretable Physics-Informed Kolmogorov-Arnold Network for State-Dependent Consolidation Analysis of Soft Soil based on the Duncan-Chang Model},
  author = {Qin, Haishan and Peng, Fei and Hu, Zihao and Zhang, Yu and Jiang, Ningjun},
  journal = {Computers and Geosciences},
  year = {2025},
  note = {Submitted},
  doi = {TBD}
}
```

### License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

import torch
import torch.nn as nn
import numpy as np
from scipy import fft
import matplotlib.pyplot as plt
import pandas as pd
from scipy.interpolate import griddata
import torch.optim as optim
import os

from adaptive import AdaptiveLossWeighter, SpectralAnalyzer


class TurbulentCombustionDataLoader:
    """Data loader for Sandia Flame D dataset (CSV-first)."""

    def __init__(self, data_path="Data_csv", target_cols=None):
        self.data_path = data_path
        # Inputs: spatial coordinates + T (F moved to outputs)
        self.input_names = ['x', 'r', 'T']
        # Outputs: mixture fraction F + species mass fractions
        self.output_names = ['F', 'Y_CH4', 'Y_O2', 'Y_CO2', 'Y_H2O', 'Y_CO', 'Y_OH', 'Y_H2']

        if target_cols is None:
            self.target_cols = list(self.output_names)
        else:
            self.target_cols = list(target_cols)

    def load_flame_d_data(self, target_cols=None):
        """Load Flame D scalar and velocity data"""
        data_dict = {}
        if target_cols is not None:
            self.target_cols = list(target_cols)

        scalar_data = self._load_scalar_data()
        velocity_data = self._load_velocity_data()

        combined_data = self._combine_data(scalar_data, velocity_data)
        data_dict = self._prepare_training_data(combined_data)

        return data_dict

    def _load_scalar_data(self):
        """Load scalar measurement data"""
        scalar_data = []

        try:
            csv_dir = os.path.join(self.data_path, 'pmCDEFarchives', 'pmD.stat')

            for x_d in [1, 2, 3, 5, 10, 15, 20, 30, 45, 60, 75]:
                df = None
                fname1 = f"D{x_d:02d}.Yave.csv"
                fname2 = f"D{x_d}.Yave.csv"
                for fname in (fname1, fname2):
                    file_path = os.path.join(csv_dir, fname)
                    if os.path.isfile(file_path):
                        try:
                            df = pd.read_csv(file_path)
                            break
                        except Exception:
                            df = None
                if df is not None:
                    df['x_d'] = x_d
                    scalar_data.append(df)

        except Exception as e:
            print(f"Error loading scalar data: {e}")
            scalar_data = self._create_synthetic_data()

        return scalar_data

    def _load_velocity_data(self):
        """Load velocity measurement data"""
        velocity_data = {}

        try:
            vel_dir = os.path.join(self.data_path, 'TUD_LDV_DEF')
            candidate_files = [
                'TUD_LDV_D.axial.csv',
                'TUD_LDV_D.d01.csv', 'TUD_LDV_D.d02.csv', 'TUD_LDV_D.d03.csv', 'TUD_LDV_D.d15.csv',
                'TUD_LDV_D.d30.csv', 'TUD_LDV_D.d45.csv', 'TUD_LDV_D.exit.csv'
            ]
            for fname in candidate_files:
                file_path = os.path.join(vel_dir, fname)
                if not os.path.isfile(file_path):
                    continue
                try:
                    df = pd.read_csv(file_path)
                    velocity_data[fname] = df
                except Exception:
                    continue

        except Exception as e:
            print(f"Error loading velocity data: {e}")

        return velocity_data

    def _create_synthetic_data(self):
        """Create synthetic flame data for development"""
        print("Creating synthetic flame data for development...")

        synthetic_data = []
        x_positions = [1, 5, 10, 15, 30, 45, 60]
        r_positions = np.linspace(0, 3, 20)

        for x_d in x_positions:
            for r_d in r_positions:
                # Synthetic flame profile
                F = np.exp(-(r_d)**2) * (1.0 - x_d/75.0)
                T = 300 + 1500 * F * np.exp(-10*(F-0.35)**2)
                Y_CH4 = np.maximum(0, 0.25 * (1-F) - 0.05)
                Y_O2 = 0.23 * (1 - F * 1.5)
                Y_CO2 = 0.1 * F * np.exp(-5*(F-0.4)**2)
                Y_H2O = 0.15 * F * np.exp(-5*(F-0.4)**2)
                Y_CO = 0.02 * F * np.exp(-20*(F-0.35)**2)
                Y_OH = 0.005 * np.exp(-50*(F-0.35)**2)
                Y_H2 = 0.001 * F * np.exp(-30*(F-0.3)**2)

                data_point = {
                    'x_d': x_d, 'r_d': r_d, 'F': F, 'T': T,
                    'Y_CH4': Y_CH4, 'Y_O2': Y_O2, 'Y_CO2': Y_CO2, 
                    'Y_H2O': Y_H2O, 'Y_CO': Y_CO, 'Y_OH': Y_OH, 'Y_H2': Y_H2
                }
                synthetic_data.append(data_point)

        return [pd.DataFrame(synthetic_data)]

    def _combine_data(self, scalar_data, velocity_data):
        """Combine scalar and velocity data"""
        combined_points = []

        for df in scalar_data:
            for _, row in df.iterrows():
                point = {
                    'x': row.get('x_d', 0),
                    'r': row.get('r_d', 0),
                    'T': row.get('T', 300),
                    'F': row.get('F', 0),
                    'Y_CH4': row.get('Y_CH4', row.get('ych4', 0)),
                    'Y_O2': row.get('Y_O2', row.get('yo2', 0.23)),
                    'Y_CO2': row.get('Y_CO2', row.get('yco2', 0)),
                    'Y_H2O': row.get('Y_H2O', row.get('yh2o', 0)),
                    'Y_CO': row.get('Y_CO', row.get('yco', 0)),
                    'Y_OH': row.get('Y_OH', row.get('yoh', 0)),
                    'Y_H2': row.get('Y_H2', row.get('yh2', 0))
                }
                combined_points.append(point)

        return pd.DataFrame(combined_points)

    def _prepare_training_data(self, data_df):
        """Prepare data for PINN training with T as input and F as optional output"""
        # Normalize coordinates and physical variables
        data_df['x_norm'] = data_df['x'] / 75.0
        data_df['r_norm'] = data_df['r'] / 3.0
        data_df['T_norm'] = (data_df['T'] - 300) / 1700  # Normalize T: 300-2000K
        data_df['F_norm'] = data_df['F']  # F is already 0-1

        # Input tensor: [x_norm, r_norm, T_norm] (F moved to outputs)
        input_points = torch.tensor(data_df[['x_norm', 'r_norm', 'T_norm']].values, dtype=torch.float32)

        # Output tensor: ordered according to self.target_cols (likely includes 'F' as first)
        measurement_values = torch.tensor(data_df[self.target_cols].values, dtype=torch.float32)

        # Store statistics for normalization
        target_means = data_df[self.target_cols].mean().to_numpy(dtype=float)
        target_stds = data_df[self.target_cols].std().to_numpy(dtype=float)
        target_means_t = torch.tensor(target_means, dtype=torch.float32)
        target_stds_t = torch.tensor(target_stds, dtype=torch.float32)

        # Boundary conditions (inlet)
        inlet_mask = data_df['x'] <= 1.0
        # Boundary inputs are the model inputs (x_norm, r_norm, T_norm)
        boundary_inputs = torch.tensor(data_df[inlet_mask][['x_norm', 'r_norm', 'T_norm']].values, dtype=torch.float32)
        boundary_values = torch.tensor(data_df[inlet_mask][self.target_cols].values, dtype=torch.float32)

        # Track output indices
        tracked_indices = [self.output_names.index(c) for c in self.target_cols]

        return {
            'inputs': input_points,
            'measurement_values': measurement_values,
            'boundary_inputs': boundary_inputs,
            'boundary_values': boundary_values,
            'raw_data': data_df,
            'target_means': target_means_t,
            'target_stds': target_stds_t,
            'tracked_target_names': self.target_cols,
            'tracked_target_indices': tracked_indices,
            'input_names': self.input_names,
            'output_names': self.output_names
        }


class ChemistryPINN(nn.Module):
    """PINN that predicts mixture fraction F and species mass fractions.

    Architecture: separate sub-networks:
        - F_net: (x,r,T) -> F_pred
        - species_net: (x,r,T,F_in) -> species (7 outputs)

    During training we can optionally condition species_net on measured F (from data)
    by setting `use_measured_F_during_training=True` in the model. During inference
    species_net will take F_pred produced by F_net.
    """

    def __init__(self, layers=None, domain_bounds=[[0, 1], [0, 1]],
                 loss_scale_pde=5.0, loss_scale_bc=2.0, loss_scale_data=1.0):
        super(ChemistryPINN, self).__init__()

        # Default architectures
        # layers_f: for F predictor (3 -> 1), layers_s: for species predictor (4 -> 7)
        if layers is None:
            layers_f = [3, 64, 64, 1]
            layers_s = [4, 128, 128, 128, 7]
        else:
            # if user supplied a single list, try to split heuristically
            if len(layers) >= 5 and layers[0] == 3 and layers[-1] == 8:
                # old-style combined list: [3,...,8] -> split 3->1 and 4->7
                layers_f = [3] + layers[1:-2] + [1]
                layers_s = [4] + layers[1:-1] + [7]
            else:
                # fallback
                layers_f = [3, 64, 64, 1]
                layers_s = [4, 128, 128, 128, 7]

        # Build F_net
        self.F_layers = nn.ModuleList()
        for i in range(len(layers_f)-1):
            self.F_layers.append(nn.Linear(layers_f[i], layers_f[i+1]))

        # Build species_net
        self.species_layers = nn.ModuleList()
        for i in range(len(layers_s)-1):
            self.species_layers.append(nn.Linear(layers_s[i], layers_s[i+1]))

        # Physical parameters
        self.rho = 1.0
        self.D = 0.1
        self.cp = 1000.0
        self.k = 0.1

        # Analysis tools
        self.spectral_analyzer = SpectralAnalyzer(domain_bounds, n_bands=12)
        self.loss_weighter = AdaptiveLossWeighter(
            initial_weights={'pde': 1.0, 'bc': 1.0, 'data': 1.0},
            adaptation_rate=0.05,
            max_weight=3.0,
            hf_threshold=0.01,
            time_scale=2000
        )

        # Ensemble reweighting disabled
        self.ensemble_analyzer = None
        self.ensemble_loss_coeff = 0.0

        # Training history
        self.history = {
            'total_loss': [], 'pde_loss': [], 'bc_loss': [], 'data_loss': [],
            'weights': [], 'spectral_errors': [], 'high_freq_ratios': [], 
            'per_var_sigmas': [], 'element_conservation_loss': []
        }

        # Output parameters: for F (1) + species (7)
        self.num_outputs = 8
        # log_vars sized to species+F ordering
        self.log_vars = nn.Parameter(torch.zeros(self.num_outputs))
        self.output_scales = nn.Parameter(torch.ones(self.num_outputs))
        self.output_biases = nn.Parameter(torch.zeros(self.num_outputs))
            
        # Use fixed component weights
        self.use_fixed_component_weights = True
        self.hard_weight_c = 1e-3

        # Loss scaling
        self.loss_scale_pde = float(loss_scale_pde)
        self.loss_scale_bc = float(loss_scale_bc)
        self.loss_scale_data = float(loss_scale_data)

        # Element conservation
        self.use_element_conservation = True

        # Behavior toggle: use ground-truth F during training when available
        self.use_measured_F_during_training = True

    def forward(self, x, measured_F=None, inference=False):
        """Forward pass.

        Args:
            x: tensor (N,3) with [x_norm, r_norm, T_norm]
            measured_F: optional tensor (N,1) containing ground-truth F to condition species_net
            inference: if True, species_net will use predicted F even if measured_F provided

        Returns: concatenated tensor (N,8) = [F_pred, species_pred]
        """
        # F predictor
        h_f = x
        for layer in self.F_layers[:-1]:
            h_f = torch.tanh(layer(h_f))
        F_raw = self.F_layers[-1](h_f)
        F_pred = torch.sigmoid(F_raw)  # (N,1)

        # Decide which F to feed to species_net
        if (measured_F is not None) and (not inference) and self.use_measured_F_during_training:
            F_in = measured_F
        else:
            F_in = F_pred

        # species input: concat x and F_in
        species_in = torch.cat([x, F_in], dim=1)
        h_s = species_in
        for layer in self.species_layers[:-1]:
            h_s = torch.tanh(layer(h_s))
        species_raw = self.species_layers[-1](h_s)
        # apply non-negativity on species
        species_activated = torch.relu(species_raw)

        # Combine outputs into canonical ordering [F, species...]
        out = torch.cat([F_pred, species_activated], dim=1)
        # apply output scaling/bias (global) if desired
        out = out * self.output_scales.unsqueeze(0) + self.output_biases.unsqueeze(0)
        return out

    def compute_chemistry_residuals(self, x, predictions):
        """Compute residuals for mixture fraction and species transport equations"""
        # Extract inputs
        spatial_coords = x[:, 0:2]  # x, r
        T = x[:, 2:3] * 1700 + 300  # Denormalize T

        # Predictions now include F_pred as first column, then species
        F_pred = predictions[:, 0:1]
        Y_CH4 = predictions[:, 1:2]
        Y_O2 = predictions[:, 2:3]
        Y_CO2 = predictions[:, 3:4]
        Y_H2O = predictions[:, 4:5]
        Y_CO = predictions[:, 5:6]
        Y_OH = predictions[:, 6:7]
        Y_H2 = predictions[:, 7:8]

        # Ensure gradients exist for the input tensor (x should be a leaf with requires_grad=True)
        x.requires_grad_(True)

        # Enhanced velocity field (use x slice directly for velocity components)
        u = 2.0 * (1.0 - x[:, 1:2]**2)  # Parabolic profile
        v = 0.1 * x[:, 1:2] * torch.sin(2 * np.pi * x[:, 0:1])

        # Compute F transport residual first (mixture fraction is passive scalar, no source)
        residuals_list = []

        grad_F = torch.autograd.grad(F_pred.sum(), x, create_graph=True, retain_graph=True)[0]
        F_x, F_r = grad_F[:, 0:1], grad_F[:, 1:2]
        grad_F_x = torch.autograd.grad(F_x.sum(), x, create_graph=True, retain_graph=True)[0]
        F_xx = grad_F_x[:, 0:1]
        grad_F_r = torch.autograd.grad(F_r.sum(), x, create_graph=True, retain_graph=True)[0]
        F_rr = grad_F_r[:, 1:2]

        residual_F = (self.rho * (u * F_x + v * F_r) - self.rho * self.D * (F_xx + F_rr))
        residuals_list.append(residual_F)

        # Species transport equations
        species_sources = self.compute_chemical_sources(T, F_pred, Y_CH4, Y_O2, Y_CO2, Y_H2O, Y_CO, Y_OH, Y_H2)

        for i, (Y, omega) in enumerate(zip([Y_CH4, Y_O2, Y_CO2, Y_H2O, Y_CO, Y_OH, Y_H2], species_sources)):
            # Compute gradients with respect to the full input tensor x, then extract spatial components
            grad_Y = torch.autograd.grad(Y.sum(), x, create_graph=True, retain_graph=True)[0]
            Y_x, Y_r = grad_Y[:, 0:1], grad_Y[:, 1:2]

            # Second derivatives (again differentiate w.r.t. the full input tensor)
            grad_Y_x = torch.autograd.grad(Y_x.sum(), x, create_graph=True, retain_graph=True)[0]
            Y_xx = grad_Y_x[:, 0:1]
            grad_Y_r = torch.autograd.grad(Y_r.sum(), x, create_graph=True, retain_graph=True)[0]
            Y_rr = grad_Y_r[:, 1:2]

            # Species transport equation
            residual = (self.rho * (u * Y_x + v * Y_r) - 
                      self.rho * self.D * (Y_xx + Y_rr) - omega)
            residuals_list.append(residual)

        # Combine all residuals (F first, then species)
        all_residuals = torch.cat(residuals_list, dim=1)
        return all_residuals

    def compute_chemical_sources(self, T, F, Y_CH4, Y_O2, Y_CO2, Y_H2O, Y_CO, Y_OH, Y_H2):
        """Compute chemical source terms using simplified methane combustion chemistry"""
        # Simplified one-step methane combustion: CH4 + 2O2 -> CO2 + 2H2O
        # Arrhenius rate with activation energy
        R = 8.314  # J/mol-K
        A = 1e11    # Pre-exponential factor
        Ea = 150000 # Activation energy (J/mol)
        
        # Reaction rate
        rate = A * torch.exp(-Ea / (R * T)) * Y_CH4 * Y_O2
        
        # Stoichiometric coefficients
        nu_CH4 = -1.0
        nu_O2 = -2.0
        nu_CO2 = 1.0
        nu_H2O = 2.0
        
        # Intermediate species production (simplified)
        Y_CO_source = 0.1 * rate * torch.exp(-2000.0/T)  # CO formation
        Y_OH_source = 0.05 * rate * torch.exp(-2500.0/T)  # OH formation
        Y_H2_source = 0.02 * rate * torch.exp(-3000.0/T)  # H2 formation
        
        sources = [
            nu_CH4 * rate,                    # CH4 consumption
            nu_O2 * rate,                     # O2 consumption  
            nu_CO2 * rate,                    # CO2 production
            nu_H2O * rate,                    # H2O production
            Y_CO_source - 0.5 * Y_CO * rate,  # CO production and consumption
            Y_OH_source - 0.3 * Y_OH * rate,  # OH production and consumption
            Y_H2_source - 0.2 * Y_H2 * rate   # H2 production and consumption
        ]
        
        return sources

    def compute_element_conservation(self, predictions):
        """Element conservation constraints"""
        # predictions expected to include F as first column
        Y_CH4 = predictions[:, 1:2]
        Y_O2 = predictions[:, 2:3]
        Y_CO2 = predictions[:, 3:4]
        Y_H2O = predictions[:, 4:5]
        Y_CO = predictions[:, 5:6]
        Y_OH = predictions[:, 6:7]
        Y_H2 = predictions[:, 7:8]
        
        # Carbon balance: CH4 -> CO2 + CO
        carbon_balance = Y_CH4 - (Y_CO2 + Y_CO) * (16/44)
        
        # Hydrogen balance: CH4 -> H2O + H2 + OH
        hydrogen_balance = Y_CH4 * (4/16) - (Y_H2O * (2/18) + Y_H2 * (2/2) + Y_OH * (1/17))
        
        # Oxygen balance
        oxygen_balance = Y_O2 - (Y_CO2 * (32/44) + Y_H2O * (16/18) + Y_CO * (16/28) + Y_OH * (16/17))
        
        conservation_residuals = torch.cat([carbon_balance, hydrogen_balance, oxygen_balance], dim=1)
        return torch.mean(conservation_residuals**2)

    def compute_adaptive_loss(self, data_dict, epoch):
        """Compute adaptive loss"""
        # Input points (include T as input; F will be predicted)
        x_input = data_dict['inputs'].clone().detach().requires_grad_(True)
        preds = self.forward(x_input)
        residuals = self.compute_chemistry_residuals(x_input, preds)
        pde_loss = torch.mean(residuals**2)

        # Boundary condition loss
        x_bc = data_dict['boundary_inputs']
        bc_pred = self.forward(x_bc)
        species_bc_pred = bc_pred
        species_bc_true = data_dict['boundary_values']
        
        tracked_idx = data_dict.get('tracked_target_indices', None)
        if tracked_idx is not None and len(tracked_idx) != self.num_outputs:
            species_bc_pred = species_bc_pred[:, tracked_idx]
        bc_loss = torch.mean((species_bc_pred - species_bc_true)**2)

        # Data loss
        x_data = data_dict['inputs']
        species_data_pred_full = self.forward(x_data)
        species_data_true = data_dict['measurement_values']

        tracked_idx = data_dict.get('tracked_target_indices', None)
        if tracked_idx is not None and len(tracked_idx) != self.num_outputs:
            species_data_pred = species_data_pred_full[:, tracked_idx]
        else:
            species_data_pred = species_data_pred_full

        # Compute per-variable MSE
        mse_per_var = torch.mean((species_data_pred - species_data_true)**2, dim=0)

        # Normalize by variance
        target_stds = data_dict.get('target_stds', None)
        if target_stds is None:
            var_norm = torch.ones_like(mse_per_var)
        else:
            var_norm = (target_stds.to(mse_per_var.device) ** 2)
            var_norm = torch.clamp(var_norm, min=1e-6)

        # Fixed component weights for species (note: include F in measurement ordering if present)
        if self.use_fixed_component_weights:
            c = float(self.hard_weight_c)
            # The full ordering for outputs is [F, Y_CH4, Y_O2, Y_CO2, Y_H2O, Y_CO, Y_OH, Y_H2]
            # We set a small weight for F (first entry) and higher for species
            fixed_weights_full = torch.tensor([
                c * 1.0,    # F (mixture fraction)
                c * 100.0,  # Y_CH4
                c * 50.0,   # Y_O2 
                c * 100.0,  # Y_CO2
                c * 100.0,  # Y_H2O
                c * 500.0,  # Y_CO
                c * 1000.0, # Y_OH
                c * 1000.0  # Y_H2
            ], dtype=torch.float32, device=mse_per_var.device)

            if tracked_idx is not None and len(tracked_idx) != self.num_outputs:
                fixed_weights = fixed_weights_full[tracked_idx]
            else:
                fixed_weights = fixed_weights_full

            data_loss = torch.sum(fixed_weights * (mse_per_var / var_norm))
        else:
            s_full = self.log_vars
            if tracked_idx is not None and len(tracked_idx) != s_full.shape[0]:
                s = s_full[tracked_idx]
            else:
                s = s_full
            data_loss = torch.sum(0.5 * torch.exp(-s) * (mse_per_var / var_norm) + 0.5 * s)

        # Scale losses
        scaled_pde = pde_loss * float(self.loss_scale_pde)
        scaled_bc = bc_loss * float(self.loss_scale_bc)
        scaled_data = data_loss * float(self.loss_scale_data)

        # Element conservation loss
        # ensure this zero-tensor is on the same device as preds to avoid device mismatch (CPU vs MPS)
        element_loss = torch.tensor(0.0, device=preds.device)
        if self.use_element_conservation and epoch > 100:
            element_loss = self.compute_element_conservation(preds)
            scaled_element = element_loss * 0.5

        # Adaptive weighting
        if epoch % 20 == 0:
            with torch.no_grad():
                # Use first species residual for spectral analysis (skip F residual)
                first_species_residual = residuals[:, 1:2]
                spectral_errors = self.spectral_analyzer.compute_spectral_errors(first_species_residual, x_input[:, 0:2])
                current_losses = {'pde': scaled_pde.item(), 'bc': scaled_bc.item(), 'data': scaled_data.item()}

                self.history['spectral_errors'].append(spectral_errors)
                total_energy = sum(spectral_errors.values()) if spectral_errors else 0.0
                high_freq_energy = sum([spectral_errors.get(f'band_{i}', 0.0) for i in range(8, 12)])
                high_freq_ratio = high_freq_energy / (total_energy + 1e-8)
                self.history['high_freq_ratios'].append(high_freq_ratio)

                self.loss_weighter.update_weights(spectral_errors, current_losses, epoch)

        # Ensemble reweighting disabled: no ensemble_boost or auxiliary loss

        # Apply weighting
        weights = self.loss_weighter.weights
        # ensure ensemble_aux_loss is on the same device as other losses
        ensemble_aux_loss = torch.tensor(0.0, dtype=scaled_pde.dtype, device=preds.device)

        # Total loss (no ensemble auxiliary term)
        total_loss = (weights['pde'] * scaled_pde + 
                      weights['bc'] * scaled_bc + 
                      weights['data'] * scaled_data)
        
        # Add element conservation
        if self.use_element_conservation and epoch > 100:
            total_loss = total_loss + scaled_element
            self.history['element_conservation_loss'].append(element_loss.item())

        # Logging
        self.history['total_loss'].append(total_loss.item())
        self.history['pde_loss'].append(scaled_pde.item())
        self.history['bc_loss'].append(scaled_bc.item())
        self.history['data_loss'].append(scaled_data.item())
        
        wcopy = weights.copy()
        self.history['weights'].append(wcopy)

        return total_loss


def train_chemistry_pinn(data_dict, n_epochs=10000, lr=0.001, model=None,
                        monitor_species=True, monitor_interval=100, 
                        phase_name='phase'):
    """Train the chemistry PINN"""
    if model is None:
        model = ChemistryPINN()
    
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"Training Chemistry PINN ({phase_name})...")
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        total_loss = model.compute_adaptive_loss(data_dict, epoch)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Monitoring
        if monitor_species and (epoch % monitor_interval == 0):
            try:
                with torch.no_grad():
                    x_all = data_dict['inputs']
                    preds = model(x_all).detach().cpu().numpy()
                    
                    output_names = data_dict.get('output_names', [])
                    if output_names:
                        print(f"  [Monitor] Epoch {epoch}:")
                        for var_name in ['Y_CH4', 'Y_O2', 'Y_CO2', 'Y_CO']:
                            if var_name in output_names:
                                var_idx = output_names.index(var_name)
                                y_pred = preds[:, var_idx]
                                # Get true values if available
                                tracked_names = data_dict.get('tracked_target_names', [])
                                if var_name in tracked_names:
                                    track_idx = tracked_names.index(var_name)
                                    y_true = data_dict['measurement_values'][:, track_idx].numpy()
                                    rmse = np.sqrt(np.mean((y_pred - y_true)**2))
                                    print(f"    RMSE({var_name}) = {rmse:.6g}")
                                else:
                                    mean_val = np.mean(y_pred)
                                    std_val = np.std(y_pred)
                                    print(f"    {var_name}: mean={mean_val:.4g}, std={std_val:.4g}")
            except Exception as e:
                print(f"Monitoring error: {e}")

        if epoch % 500 == 0:
            current_weights = model.loss_weighter.weights
            high_freq_ratio = model.history['high_freq_ratios'][-1] if model.history['high_freq_ratios'] else 0.0
            
            pde_val = model.history['pde_loss'][-1] if model.history['pde_loss'] else float('nan')
            bc_val = model.history['bc_loss'][-1] if model.history['bc_loss'] else float('nan')
            data_val = model.history['data_loss'][-1] if model.history['data_loss'] else float('nan')
            
            pde_contrib = current_weights['pde'] * pde_val
            bc_contrib = current_weights['bc'] * bc_val
            data_contrib = current_weights['data'] * data_val

            print(f"Epoch {epoch}: Total Loss = {total_loss.item():.6f}")
            print(f"  Components - PDE: {pde_val:.6g}, BC: {bc_val:.6g}, Data: {data_val:.6g}")
            print(f"  Weights - PDE: {current_weights['pde']:.3f}, BC: {current_weights['bc']:.3f}, Data: {current_weights['data']:.3f}")
            print(f"  High-freq ratio: {high_freq_ratio:.4f}")

        # Record per-epoch prediction statistics (mse per tracked var, pred mean/std)
        # Make this robust: ensure tensors live on the same device, avoid numpy ops on CUDA/MPS tensors
        try:
            with torch.no_grad():
                device = next(model.parameters()).device

                inputs = data_dict.get('inputs')
                meas = data_dict.get('measurement_values')
                # ensure tensors exist
                if inputs is None or meas is None:
                    raise RuntimeError('Missing inputs or measurement_values in data_dict')

                # move copies to model device if needed (don't mutate original dict)
                if isinstance(inputs, torch.Tensor) and inputs.device != device:
                    inputs_dev = inputs.to(device)
                else:
                    inputs_dev = inputs
                if isinstance(meas, torch.Tensor) and meas.device != device:
                    meas_dev = meas.to(device)
                else:
                    meas_dev = meas

                preds_all = model(inputs_dev)

                tracked_idx = data_dict.get('tracked_target_indices', None)
                # Align predictions to tracked targets
                if tracked_idx is not None and len(tracked_idx) != model.num_outputs:
                    preds_tracked = preds_all[:, tracked_idx]
                else:
                    preds_tracked = preds_all

                # ensure history keys exist
                model.history.setdefault('mse_per_var_list', [])
                model.history.setdefault('pred_mean', [])
                model.history.setdefault('pred_std', [])

                # compute mse per variable (over tracked targets) on-device then move to cpu
                mse_per_var = torch.mean((preds_tracked - meas_dev)**2, dim=0)
                model.history['mse_per_var_list'].append([float(x) for x in mse_per_var.cpu().numpy().tolist()])

                # mean and std of predictions per tracked var
                model.history['pred_mean'].append([float(x) for x in preds_tracked.mean(dim=0).cpu().numpy().tolist()])
                model.history['pred_std'].append([float(x) for x in preds_tracked.std(dim=0).cpu().numpy().tolist()])

                # also record specific MSEs for Y_CO2, Y_CH4, Y_H2O, Y_CO if present in tracked names
                tracked_names = data_dict.get('tracked_target_names', []) or []
                model.history.setdefault('mse_Y_CO2', [])
                model.history.setdefault('mse_Y_CH4', [])
                model.history.setdefault('mse_Y_H2O', [])
                model.history.setdefault('mse_Y_CO', [])
                for var, key in [('Y_CO2', 'mse_Y_CO2'), ('Y_CH4', 'mse_Y_CH4'), ('Y_H2O', 'mse_Y_H2O'), ('Y_CO', 'mse_Y_CO')]:
                    if var in tracked_names:
                        i = tracked_names.index(var)
                        mse_val_t = torch.mean((preds_tracked[:, i] - meas_dev[:, i])**2)
                        mse_val = float(mse_val_t.cpu().numpy())
                    else:
                        mse_val = float('nan')
                    model.history[key].append(mse_val)
        except Exception as e:
            # Non-fatal; log the diagnostic exception for debugging but continue training
            try:
                print(f"[Warning] per-epoch diagnostics failed: {e}")
            except Exception:
                pass

    return model


def plot_chemistry_results(model, data_dict):
    """Plot chemistry results"""
    with torch.no_grad():
        x_input = data_dict['inputs']
        predictions = model(x_input).numpy()
        measurements = data_dict['measurement_values'].numpy()
        
        output_names = data_dict.get('output_names', [])
        tracked_names = data_dict.get('tracked_target_names', [])

        def get_pred(var_name):
            if output_names and var_name in output_names:
                return predictions[:, output_names.index(var_name)]
            return np.zeros(predictions.shape[0])

        # Plot results
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Species predictions vs measurements
        plot_vars = tracked_names[:3] if len(tracked_names) >= 3 else ['Y_CH4', 'Y_O2', 'Y_CO2']
        for i, var in enumerate(plot_vars):
            ax = axes[0, i]
            measured = None
            if var in tracked_names:
                measured = measurements[:, tracked_names.index(var)]
                
            if measured is not None:
                pred = get_pred(var)
                ax.scatter(measured, pred, alpha=0.6, s=10)
                lo = min(float(measured.min()), float(pred.min()))
                hi = max(float(measured.max()), float(pred.max()))
                ax.plot([lo, hi], [lo, hi], 'r--')
                rmse = np.sqrt(np.mean((pred - measured)**2))
                ax.set_title(f'{var} (RMSE: {rmse:.4f})')
            ax.set_xlabel('Measured')
            ax.set_ylabel('Predicted')
        
        # Training history
        ax = axes[1, 0]
        ax.plot(model.history['total_loss'], label='Total Loss')
        ax.plot(model.history['pde_loss'], label='PDE Loss')
        ax.plot(model.history['data_loss'], label='Data Loss')
        ax.set_yscale('log')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()
        
        # Weight evolution
        ax = axes[1, 1]
        weights_history = model.history['weights']
        epochs = range(len(weights_history))
        pde_weights = [w['pde'] for w in weights_history]
        bc_weights = [w['bc'] for w in weights_history]
        data_weights = [w['data'] for w in weights_history]
        ax.plot(epochs, pde_weights, label='PDE Weight')
        ax.plot(epochs, bc_weights, label='BC Weight')
        ax.plot(epochs, data_weights, label='Data Weight')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Weight')
        ax.legend()
        
        # Species distributions
        ax = axes[1, 2]
        for var in ['Y_CH4', 'Y_CO2', 'Y_CO']:
            if var in output_names:
                pred = get_pred(var)
                ax.hist(pred, bins=30, alpha=0.6, label=var)
        ax.set_xlabel('Mass Fraction')
        ax.set_ylabel('Frequency')
        ax.legend()
        
    plt.tight_layout()
    plt.show()


def main_chemistry():
    """Main function for chemistry PINN"""
    print("="*60)
    print("CHEMISTRY PINN - T as INPUT, F+Species as OUTPUTS")
    print("="*60)
    
    data_loader = TurbulentCombustionDataLoader("Data_csv")

    # Phase 1: Train on major species (and F if desired)
    print("\n=== PHASE 1: Training on major species ===")
    data_phase1 = data_loader.load_flame_d_data(target_cols=['F', 'Y_CH4', 'Y_O2', 'Y_CO2', 'Y_H2O'])
    print(f"Loaded {len(data_phase1['inputs'])} data points")
    print(f"Targets: {data_phase1['tracked_target_names']}")
    
    model = ChemistryPINN(
        loss_scale_pde=3.0,
        loss_scale_bc=2.0,
        loss_scale_data=1.0
    )
    
    model = train_chemistry_pinn(
        data_phase1, n_epochs=2000, lr=1e-3, 
        model=model, monitor_species=True, monitor_interval=200,
        phase_name='phase1_major_species'
    )

    # Phase 2: Add minor species
    print("\n=== PHASE 2: Adding minor species ===")
    data_phase2 = data_loader.load_flame_d_data(target_cols=['F', 'Y_CH4', 'Y_O2', 'Y_CO2', 'Y_H2O', 'Y_CO', 'Y_OH', 'Y_H2'])
    print(f"Loaded {len(data_phase2['inputs'])} data points")
    print(f"Targets: {data_phase2['tracked_target_names']}")
    
    model = train_chemistry_pinn(
        data_phase2, n_epochs=3000, lr=5e-5,
        model=model, monitor_species=True, monitor_interval=200,
        phase_name='phase2_all_species'
    )

    # Plot results
    plot_chemistry_results(model, data_phase2)

    # Analyze results
    analyze_chemistry_results(model, data_phase2)


def analyze_chemistry_results(model, data_dict):
    """Analyze chemistry results"""
    print("\n" + "="*50)
    print("CHEMISTRY RESULTS ANALYSIS")
    print("="*50)
    
    with torch.no_grad():
        x_input = data_dict['inputs']
        predictions = model(x_input).numpy()
        
        output_names = data_dict.get('output_names', [])

        def get_pred(var_name):
            if output_names and var_name in output_names:
                return predictions[:, output_names.index(var_name)]
            return None

        print("Species Statistics:")
        for var in output_names:
            pred = get_pred(var)
            if pred is not None:
                print(f"  {var}: min={pred.min():.6f}, max={pred.max():.6f}, mean={pred.mean():.6f}")

        # Check element conservation
        Y_CH4 = get_pred('Y_CH4')
        Y_O2 = get_pred('Y_O2')
        Y_CO2 = get_pred('Y_CO2')
        Y_H2O = get_pred('Y_H2O')
        Y_CO = get_pred('Y_CO')
        Y_OH = get_pred('Y_OH')
        Y_H2 = get_pred('Y_H2')
        
        if all(p is not None for p in [Y_CH4, Y_O2, Y_CO2, Y_H2O, Y_CO, Y_OH, Y_H2]):
            # Carbon balance
            carbon_balance = Y_CH4 - (Y_CO2 + Y_CO) * (16/44)
            print(f"Carbon balance error: {np.mean(np.abs(carbon_balance)):.6f}")
            
            # Check physical bounds
            for var in output_names:
                pred = get_pred(var)
                if pred is not None:
                    negative_frac = np.mean(pred < 0)
                    if negative_frac > 0.01:
                        print(f"Warning: {var} has {negative_frac*100:.1f}% negative values")


if __name__ == '__main__':
    main_chemistry()
 
import xarray as xr
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import gc
import json
import os
import matplotlib.pyplot as plt
import logging
import time
import psutil
import sys
import pandas as pd
from IPython.display import Image, display
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
except ImportError:
    print("Cartopy not installed. Map background will not be added.")
    ccrs = None
    cfeature = None

# ===============================
# Logging Setup
# ===============================
logging.getLogger().handlers = []
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("compare_with_velocity_metrics.log")
    ],
    force=True
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.debug("Debug: Logging initialized")
logger.info("Info: Logging setup complete")
logger.warning("Warning: This is a test warning")

# ===============================
# Config
# ===============================
FEATURES = ['surf_el', 'salinity', 'water_temp', 'water_u', 'water_v', 'tp', 'u10', 'v10']
TARGET = ['water_u', 'water_v']
TIME_WINDOW = 20
FORECAST_STEP = 1
BATCH_SIZE = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = "lstm"
DATASET_PATH = "dataset/merged/"  # Path ke data .nc Anda
MODEL_PATH = "./"                 # Path tempat Anda menyimpan final_model_3months.pth
OUTPUT_PATH = "output_lptm/"      # Folder untuk menyimpan hasil LPTM
DT = 3 * 60 * 60  # Time step in seconds (3 hours)
N_PARTICLES = 1  # Number of particles per river mouth
N_STEPS = 227  # Number of time steps (based on dataset)
DATASET = ["2019-03"]

# River mouth locations
RIVERS = [
    {"Nama Sungai": "Sungai Jeneberang", "Lat": -5.199999809265137, "Lon": 119.3599853515625},
    {"Nama Sungai": "Sungai Tallo", "Lat": -5.099504, "Lon": 119.448477},
    {"Nama Sungai": "Sungai Saddang", "Lat": -3.5999999046325684, "Lon": 119.43994140625},
    {"Nama Sungai": "Sungai Walanae", "Lat": -4.344609, "Lon": 120.391243},
    {"Nama Sungai": "Sungai Maros", "Lat": -5.193137, "Lon": 119.380449},
    {"Nama Sungai": "Sungai Pangkajene", "Lat": -4.849074, "Lon": 119.499888},
    {"Nama Sungai": "Sungai Tangka", "Lat": -5.112850, "Lon": 120.287914},
    {"Nama Sungai": "Sungai Cenrana", "Lat": -4.514706, "Lon": 120.376756},
    {"Nama Sungai": "Sungai Kelara", "Lat": -5.699992, "Lon": 119.751017},
    {"Nama Sungai": "Sungai Sangkara", "Lat": -4.881730, "Lon": 119.516950},
]

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ===============================
# Dataset Loader (GANTI DENGAN VERSI FINAL INI)
# ===============================
class OceanDataset(Dataset):
    def __init__(self, ds, mean, std, forecast_step):
        # Gunakan 'surf_el' (variabel HYCOM) sebagai template acuan
        target_template = ds['surf_el']
        
        # Ekstrak koordinat target dari template untuk digunakan dalam interpolasi
        target_coords = {
            'time': target_template.coords['time'],
            'lat': target_template.coords['lat'],
            'lon': target_template.coords['lon']
        }
        
        processed_features = []
        
        logger.info("Processing features using unified interpolation for all dimensions...")
        for var in FEATURES:
            data_array = ds[var]
            
            # 1. Standarisasi nama koordinat agar konsisten
            rename_map = {}
            if 'latitude' in data_array.coords: rename_map['latitude'] = 'lat'
            if 'longitude' in data_array.coords: rename_map['longitude'] = 'lon'
            if 'valid_time' in data_array.dims: rename_map['valid_time'] = 'time'
            
            if rename_map:
                logger.info(f"   - Standardizing coordinate names for '{var}'")
                data_array = data_array.rename(rename_map)

            # 2. Pastikan kita bekerja dengan data permukaan
            if 'depth' in data_array.coords:
                logger.info(f"   - Selecting surface level for '{var}'")
                data_array = data_array.isel(depth=0)
            
            # 3. Interpolasi SEMUA variabel ke grid acuan.
            logger.info(f"   - Interpolating '{var}' to target grid...")
            aligned_da = data_array.interp(
                coords=target_coords,
                method='linear',
                kwargs={"fill_value": "extrapolate"}
            )

            # Tambahkan array NumPy yang sudah selaras ke list
            final_numpy_array = np.nan_to_num(aligned_da.values, nan=0.0)
            logger.info(f"     -> Final aligned shape for '{var}': {final_numpy_array.shape}")
            processed_features.append(final_numpy_array)

        # Sekarang semua array dijamin punya shape yang sama
        x = np.stack(processed_features, axis=-1)

        # Proses data target (y), pastikan juga dari lapisan permukaan
        y_features = []
        for var in TARGET:
            target_array = ds[var]
            if 'depth' in target_array.coords:
                target_array = target_array.isel(depth=0)
            y_features.append(np.nan_to_num(target_array.values, nan=0.0))
        y = np.stack(y_features, axis=-1)

        # Normalize
        x = (x - mean) / std

        self.X = []
        self.Y = []

        time_len = x.shape[0]
        for t in range(TIME_WINDOW, time_len - forecast_step):
            self.X.append(x[t - TIME_WINDOW:t])
            self.Y.append(y[t + forecast_step])

        self.X = np.array(self.X)
        self.Y = np.array(self.Y)

        # Dapatkan valid_mask dari template
        if 'surf_el' in ds.variables:
            surf_el_vals = target_template.values
            self.valid_mask = np.any(~np.isnan(surf_el_vals), axis=0) & np.any(surf_el_vals != 0, axis=0)
        else:
            self.valid_mask = np.ones_like(target_template.isel(time=0), dtype=bool)


    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = np.transpose(self.X[idx], (0, 3, 1, 2))
        y = np.transpose(self.Y[idx], (2, 0, 1))
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


# ===============================
# Model Definition
# ===============================
class LSTMForecast(nn.Module):
    def __init__(self, input_channels, height, width, hidden_size, lstm_layers, dropout_rate=0.3):
        super().__init__()
        # Input size: flattened spatial dimensions (H*W) * number of feature channels
        self.input_size = input_channels * height * width
        self.height = height
        self.width = width
        
        # LSTM
        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout_rate if lstm_layers > 1 else 0
        )
        # Fully connected layer for output
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size // 2, 2 * height * width)  # Predict water_u and water_v for each spatial point
        )

    def forward(self, x):  # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        # Flatten spatial and channel dimensions
        x = x.reshape(B, T, C * H * W)  # (B, T, C*H*W)
        # LSTM processing
        out, _ = self.lstm(x)  # (B, T, hidden_size)
        # Use last timestep
        x = self.fc(out[:, -1])  # (B, 2*H*W)
        # Reshape to output format
        return x.reshape(B, 2, H, W)  # (B, 2, H, W)

# ===============================
# Helper Function to Find Nearest Ocean Point
# ===============================
def find_nearest_ocean_point(lat, lon, lat_grid, lon_grid, valid_mask):
    """Find the nearest ocean grid point to the given lat/lon."""
    lat_idx = np.argmin(np.abs(lat_grid - lat))
    lon_idx = np.argmin(np.abs(lon_grid - lon))

    if valid_mask[lat_idx, lon_idx]:
        return lat_grid[lat_idx], lon_grid[lon_idx]

    lat_indices, lon_indices = np.indices(valid_mask.shape)
    ocean_points = (valid_mask == True)
    if not np.any(ocean_points):
        logger.error("No ocean cells found in valid_mask; cannot adjust position")
        return lat_grid[lat_idx], lon_grid[lon_idx]

    lat_diff = lat_grid[lat_indices[ocean_points]] - lat
    lon_diff = lon_grid[lon_indices[ocean_points]] - lon
    distances = np.sqrt(lat_diff**2 + lon_diff**2)
    
    min_dist_idx = np.argmin(distances)
    nearest_lat_idx = lat_indices[ocean_points][min_dist_idx]
    nearest_lon_idx = lon_indices[ocean_points][min_dist_idx]
    
    return lat_grid[nearest_lat_idx], lon_grid[nearest_lon_idx]

# Helper Function to Find Nearest Grid Point
# ===============================
def find_nearest_grid_point(lat, lon, lat_grid, lon_grid):
    """Find the nearest grid point to the given lat/lon and return its indices."""
    lat_idx = np.argmin(np.abs(lat_grid - lat))
    lon_idx = np.argmin(np.abs(lon_grid - lon))
    # Ensure indices are within bounds
    lat_idx = np.clip(lat_idx, 0, len(lat_grid) - 1)
    lon_idx = np.clip(lon_idx, 0, len(lon_grid) - 1)
    return lat_idx, lon_idx

# ===============================
# LPTM Implementation
# ===============================
def run_lptm(positions, u, v, dt, n_steps, lat_grid, lon_grid, valid_mask):
    """Simulate particle trajectories using Lagrangian advection, stopping at boundaries, land, or if stuck for 3 steps."""
    logger.info(f"Running LPTM for {len(positions)} particles over {n_steps} time steps")
    start_time = time.time()
    trajectories = np.zeros((n_steps, len(positions), 3))  # [n_steps, n_particles, (lat, lon, depth)]
    trajectories[0, :, 0] = [pos[0] for pos in positions]  # latitudes
    trajectories[0, :, 1] = [pos[1] for pos in positions]  # longitudes
    trajectories[0, :, 2] = 0  # depth

    # Create 2D meshgrid for interpolation
    lat_grid_2d, lon_grid_2d = np.meshgrid(lat_grid, lon_grid, indexing='ij')
    
    lat_min, lat_max = lat_grid.min(), lat_grid.max()
    lon_min, lon_max = lon_grid.min(), lon_grid.max()
    dlat = lat_grid[1] - lat_grid[0] if len(lat_grid) > 1 else 1.0
    dlon = lon_grid[1] - lon_grid[0] if len(lon_grid) > 1 else 1.0

    # Track whether each particle is still active
    active_particles = np.ones(len(positions), dtype=bool)
    
    # Track consecutive steps with no movement for each particle
    no_movement_counts = np.zeros(len(positions), dtype=int)
    STUCK_THRESHOLD = 1e-6  # Small threshold for movement (in degrees) to account for numerical precision
    
    for step in range(1, n_steps):
        current_time = step
        for i in range(len(positions)):
            if not active_particles[i]:
                # If particle is inactive, copy last position
                trajectories[step, i, :] = trajectories[step - 1, i, :]
                continue

            lat, lon, depth = trajectories[step - 1, i]

            # Calculate grid indices
            i_lat = (lat - lat_grid.min()) / dlat
            i_lon = (lon - lon_grid.min()) / dlon
            i_lat = np.clip(i_lat, 0, lat_grid_2d.shape[0] - 2)
            i_lon = np.clip(i_lon, 0, lat_grid_2d.shape[1] - 2)

            i_lat_floor = int(np.floor(i_lat))
            i_lon_floor = int(np.floor(i_lon))
            f_lat = i_lat - i_lat_floor
            f_lon = i_lon - i_lon_floor

            # Interpolate velocities
            u_t = u[current_time]
            v_t = v[current_time]
            u_current = (1 - f_lat) * (1 - f_lon) * u_t[i_lat_floor, i_lon_floor] + \
                        f_lat * (1 - f_lon) * u_t[i_lat_floor + 1, i_lon_floor] + \
                        (1 - f_lat) * f_lon * u_t[i_lat_floor, i_lon_floor + 1] + \
                        f_lat * f_lon * u_t[i_lat_floor + 1, i_lon_floor + 1]
            v_current = (1 - f_lat) * (1 - f_lon) * v_t[i_lat_floor, i_lon_floor] + \
                        f_lat * (1 - f_lon) * v_t[i_lat_floor + 1, i_lon_floor] + \
                        (1 - f_lat) * f_lon * v_t[i_lat_floor, i_lon_floor + 1] + \
                        f_lat * f_lon * v_t[i_lat_floor + 1, i_lon_floor + 1]

            # Calculate new position
            new_lat = lat + (v_current * dt / 111320)
            new_lon = lon + (u_current * dt / (111320 * np.cos(np.radians(new_lat))))

            # Check if new position is at boundary or on land
            lat_idx, lon_idx = find_nearest_grid_point(new_lat, new_lon, lat_grid, lon_grid)
            if (new_lat < lat_min or new_lat > lat_max or 
                new_lon < lon_min or new_lon > lon_max or 
                not valid_mask[lat_idx, lon_idx]):
                # Deactivate particle and keep last position
                active_particles[i] = False
                no_movement_counts[i] = 0  # Reset no movement count
                trajectories[step, i, :] = trajectories[step - 1, i, :]
                logger.info(f"Particle {i} stopped at step {step} (lat={new_lat:.4f}, lon={new_lon:.4f}) due to boundary or land")
                continue

            # Check for no movement
            movement = np.sqrt((new_lat - lat)**2 + (new_lon - lon)**2)
            if movement < STUCK_THRESHOLD:
                no_movement_counts[i] += 1
                logger.info(f"Particle {i} no movement at step {step} (lat={new_lat:.4f}, lon={new_lon:.4f}), limit {no_movement_counts[i]}/3 steps")
            else:
                no_movement_counts[i] = 0  # Reset if particle moves

            if no_movement_counts[i] >= 3:
                # Deactivate particle if stuck for 3 consecutive steps
                active_particles[i] = False
                trajectories[step, i, :] = trajectories[step - 1, i, :]
                logger.info(f"Particle {i} stopped at step {step} (lat={new_lat:.4f}, lon={new_lon:.4f}) due to being stuck for 3 steps")
                continue

            # Update position
            trajectories[step, i, 0] = new_lat
            trajectories[step, i, 1] = new_lon
            trajectories[step, i, 2] = 0

    logger.info(f"LPTM completed in {time.time() - start_time:.2f} seconds")
    return trajectories

# ===============================
# Comparison Function
# ===============================
def compare_pred_real(pred_vel, real_vel, positions, valid_mask, output_path, lat_grid, lon_grid, river_names, month):
    """Compare movement distances and velocities at grid locations visited by real trajectories with enhanced metrics including DTW."""
    logger.info("Comparing predicted and real data")
    start_time = time.time()

    # Dataset bounds for plotting
    DATASET_LON_MIN, DATASET_LON_MAX = 118.4, 124.7
    DATASET_LAT_MIN, DATASET_LAT_MAX = -7.5, -2.4

    # Create 2D grid for lat/lon lookup
    lat_grid_2d, lon_grid_2d = np.meshgrid(lat_grid, lon_grid, indexing='ij')

    # --- Dynamic Time Warping Implementation ---
    def dynamic_time_warping(traj1, traj2):
        """Compute Dynamic Time Warping distance between two trajectories."""
        n, m = len(traj1), len(traj2)
        # Initialize cost matrix
        cost = np.full((n + 1, m + 1), np.inf)
        cost[0, 0] = 0.0
        
        # Fill cost matrix
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                # Euclidean distance between points
                dist = np.sqrt((traj1[i-1, 0] - traj2[j-1, 0])**2 + (traj1[i-1, 1] - traj2[j-1, 1])**2)
                # Cost is minimum of three possible moves
                cost[i, j] = dist + min(
                    cost[i-1, j],    # Insertion
                    cost[i, j-1],    # Deletion
                    cost[i-1, j-1]   # Match
                )
        
        # Return the DTW distance
        return cost[n, m]

    # --- Custom Fréchet Distance Implementation ---
    def frechet_distance(P, Q):
        """Compute discrete Fréchet Distance between two trajectories P and Q."""
        n, m = len(P), len(Q)
        ca = np.full((n, m), np.inf)
        
        # Initialize first cell
        ca[0, 0] = np.sqrt(np.sum((P[0] - Q[0])**2))
        
        # Fill first row and column
        for i in range(1, n):
            ca[i, 0] = max(ca[i-1, 0], np.sqrt(np.sum((P[i] - Q[0])**2)))
        for j in range(1, m):
            ca[0, j] = max(ca[0, j-1], np.sqrt(np.sum((P[0] - Q[j])**2)))
        
        # Fill rest of the matrix
        for i in range(1, n):
            for j in range(1, m):
                dist = np.sqrt(np.sum((P[i] - Q[j])**2))
                ca[i, j] = max(min(ca[i-1, j], ca[i, j-1], ca[i-1, j-1]), dist)
        
        return ca[n-1, m-1]

    # --- Velocity Comparison (Overall) ---
    # Calculate velocity magnitudes
    real_vel_magnitude = np.sqrt(real_vel[:, 0]**2 + real_vel[:, 1]**2)
    pred_vel_magnitude = np.sqrt(pred_vel[:, 0]**2 + pred_vel[:, 1]**2)

    # Compute mean and std of velocity magnitudes over ocean cells
    mean_vel_real = []
    std_vel_real = []
    mean_vel_pred = []
    std_vel_pred = []
    
    vel_diff = np.sqrt((pred_vel[:, 0] - real_vel[:, 0]) ** 2 + (pred_vel[:, 1] - real_vel[:, 1]) ** 2)
    mean_vel_diff = []
    for t in range(vel_diff.shape[0]):
        valid_diff = vel_diff[t][valid_mask]
        valid_real_mag = real_vel_magnitude[t][valid_mask]

        valid_pred_mag = pred_vel_magnitude[t][valid_mask]
        
        if valid_diff.size > 0:
            mean_diff = np.mean(valid_diff)
        else:
            mean_diff = 0.0
        mean_vel_diff.append(mean_diff)

        if valid_real_mag.size > 0:
            mean_real = np.mean(valid_real_mag)
            std_real = np.std(valid_real_mag)
        else:
            mean_real = 0.0
            std_real = 0.0
        mean_vel_real.append(mean_real)
        std_vel_real.append(std_real)

        if valid_pred_mag.size > 0:
            mean_pred = np.mean(valid_pred_mag)
            std_pred = np.std(valid_pred_mag)
        else:
            mean_pred = 0.0
            std_pred = 0.0

        mean_vel_pred.append(mean_pred)
        std_vel_pred.append(std_pred)
    
    mean_vel_diff = np.array(mean_vel_diff)
    mean_vel_real = np.array(mean_vel_real)
    std_vel_real = np.array(std_vel_real)
    mean_vel_pred = np.array(mean_vel_pred)
    std_vel_pred = np.array(std_vel_pred)
    
    overall_mean_vel_diff = np.mean(mean_vel_diff)
    overall_mean_vel_real = np.mean(mean_vel_real)
    overall_std_vel_real = np.mean(std_vel_real)
    overall_mean_vel_pred = np.mean(mean_vel_pred)
    overall_std_vel_pred = np.mean(std_vel_pred)
    
    logger.info(f"Overall mean velocity difference: {overall_mean_vel_diff:.4f} m/s")
    logger.info(f"Overall mean velocity (real): {overall_mean_vel_real:.4f} m/s")
    logger.info(f"Overall std velocity (real): {overall_std_vel_real:.4f} m/s")
    logger.info(f"Overall mean velocity (predicted): {overall_mean_vel_pred:.4f} m/s")
    logger.info(f"Overall std velocity (predicted): {overall_std_vel_pred:.4f} m/s")

    # Plot mean velocity difference over time
    plt.figure(figsize=(10, 6))
    plt.plot(mean_vel_diff, label="Mean Velocity Difference")
    plt.xlabel("Time Step")
    plt.ylabel("Velocity Difference (m/s)")
    plt.title(f"Mean Velocity Difference Over Time (Averaged Over Ocean Cells) - {month}")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_path, "velocity_difference_time.png"))
    plt.close()
    display(Image(os.path.join(output_path, "velocity_difference_time.png")))
    logger.info(f"Velocity difference time series plot saved to {os.path.join(output_path, 'velocity_difference_time.png')}")

    # Plot spatial heatmaps of velocity differences at selected time steps
    time_steps_to_plot = [0, 100, 200] if vel_diff.shape[0] > 200 else [0, vel_diff.shape[0] // 2, vel_diff.shape[0] - 1]
    for t in time_steps_to_plot:
        plt.figure(figsize=(12, 8))
        if ccrs is not None:
            ax = plt.axes(projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.LAND, facecolor='lightgray')
            ax.add_feature(cfeature.COASTLINE, edgecolor='black')
            ax.add_feature(cfeature.BORDERS, linestyle=':')
            ax.set_extent([119, 121, -6, -3], crs=ccrs.PlateCarree())
            gl = ax.gridlines(draw_labels=True, linestyle='--', color='gray', alpha=0.5)
            gl.top_labels = False
            gl.right_labels = False
        else:
            ax = plt.gca()
            logger.warning("Cartopy unavailable, plotting without map background")

        vmin, vmax = 0, np.percentile(vel_diff[t], 95)
        im = ax.pcolormesh(lon_grid, lat_grid, vel_diff[t], cmap='viridis', vmin=vmin, vmax=vmax,
                           transform=ccrs.PlateCarree() if ccrs else None)
        plt.colorbar(im, ax=ax, label='Velocity Difference (m/s)')
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(f"Velocity Difference at Time Step {t} - {month}")
        if ccrs is None:
            ax.grid(True)
        plt.savefig(os.path.join(output_path, f"velocity_difference_spatial_t{t}.png"))
        plt.close()
        display(Image(os.path.join(output_path, f"velocity_difference_spatial_t{t}.png")))
        logger.info(f"Spatial velocity difference plot for t={t} saved to {os.path.join(output_path, f'velocity_difference_spatial_t{t}.png')}")
    
    # --- Plot Mean Velocity (Real and Predicted) Over Time ---
    plt.figure(figsize=(10, 6))
    plt.plot(mean_vel_real, label="Mean Velocity (Real)", color='red')
    plt.plot(mean_vel_pred, label="Mean Velocity (Predicted)", color='blue')
    plt.xlabel("Time Step")
    plt.ylabel("Velocity Magnitude (m/s)")
    plt.title(f"Mean Velocity Magnitude Over Time (Averaged Over Ocean Cells) - {month}")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_path, "mean_velocity_time.png"))
    plt.close()
    display(Image(os.path.join(output_path, "mean_velocity_time.png")))
    logger.info(f"Mean velocity time series plot saved to {os.path.join(output_path, 'mean_velocity_time.png')}")

    # --- Plot Std Velocity (Real and Predicted) Over Time ---
    plt.figure(figsize=(10, 6))
    plt.plot(std_vel_real, label="Std Velocity (Real)", color='red')
    plt.plot(std_vel_pred, label="Std Velocity (Predicted)", color='blue')
    plt.xlabel("Time Step")
    plt.ylabel("Velocity Magnitude Std (m/s)")
    plt.title(f"Standard Deviation of Velocity Magnitude Over Time (Averaged Over Ocean Cells) - {month}")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_path, "std_velocity_time.png"))
    plt.close()
    display(Image(os.path.join(output_path, "std_velocity_time.png")))
    logger.info(f"Std velocity time series plot saved to {os.path.join(output_path, 'std_velocity_time.png')}")
    
    # --- Distance and Velocity Comparison ---
    distances = []
    median_distances = []
    rmsd_distances = []
    frechet_distances = []
    adjusted_mpds = []
    dtw_distances = []  # New list for DTW distances
    vel_metrics_visited = {
        "mae": [],
        "rmse": [],
        "mape": [],
        "mse": [],
        "max_error": []
    }
    river_metrics = []

    for i, pos in enumerate(positions):
        logger.info(f"Processing {river_names[i]}")

        # Run LPTM with real and predicted velocities
        real_traj = run_lptm([pos], real_vel[:, 0], real_vel[:, 1], DT, N_STEPS, lat_grid, lon_grid, valid_mask)
        pred_traj = run_lptm([pos], pred_vel[:, 0], pred_vel[:, 1], DT, N_STEPS, lat_grid, lon_grid, valid_mask)

        # Determine Valid Time Steps for Predicted Trajectory
        valid_steps_pred = []
        no_movement_count_pred = 0
        STUCK_THRESHOLD = 1e-8  # Match run_lptm's threshold
        prev_lat, prev_lon = pred_traj[0, 0, 0], pred_traj[0, 0, 1]
        for step in range(N_STEPS):
            lat, lon = pred_traj[step, 0, 0], pred_traj[step, 0, 1]
            lat_idx, lon_idx = find_nearest_grid_point(lat, lon, lat_grid, lon_grid)
            if not valid_mask[lat_idx, lon_idx]:
                logger.debug(f"River {river_names[i]} (Pred) stopped at step {step}: Invalid mask=True, Pos=({lat:.4f}, {lon:.4f})")
                break
            displacement = np.sqrt((lat - prev_lat)**2 + (lon - prev_lon)**2)
            if displacement < STUCK_THRESHOLD:
                no_movement_count_pred += 1
            else:
                no_movement_count_pred = 0
            if no_movement_count_pred >= 3:
                logger.debug(f"River {river_names[i]} (Pred) stopped at step {step}: Stuck for 3 steps, Displacement={displacement:.8f}, Pos=({lat:.4f}, {lon:.4f})")
                break
            valid_steps_pred.append(step)
            prev_lat, prev_lon = lat, lon
        valid_steps_pred = np.array(valid_steps_pred)

        # Determine Valid Time Steps for Real Trajectory
        valid_steps_real = []
        no_movement_count_real = 0
        prev_lat, prev_lon = real_traj[0, 0, 0], real_traj[0, 0, 1]
        for step in range(N_STEPS):
            lat, lon = real_traj[step, 0, 0], real_traj[step, 0, 1]
            lat_idx, lon_idx = find_nearest_grid_point(lat, lon, lat_grid, lon_grid)
            if not valid_mask[lat_idx, lon_idx]:
                logger.debug(f"River {river_names[i]} (Real) stopped at step {step}: Invalid mask=True, Pos=({lat:.4f}, {lon:.4f})")
                break
            displacement = np.sqrt((lat - prev_lat)**2 + (lon - prev_lon)**2)
            if displacement < STUCK_THRESHOLD:
                no_movement_count_real += 1
            else:
                no_movement_count_real = 0
            if no_movement_count_real >= 3:
                logger.debug(f"River {river_names[i]} (Real) stopped at step {step}: Stuck for 3 steps, Displacement={displacement:.8f}, Pos=({lat:.4f}, {lon:.4f})")
                break
            valid_steps_real.append(step)
            prev_lat, prev_lon = lat, lon
        valid_steps_real = np.array(valid_steps_real)

        # Take Minimum of Valid Steps for MPD and Fréchet
        valid_steps = valid_steps_pred[:min(len(valid_steps_pred), len(valid_steps_real))]
        n_valid_steps = len(valid_steps) if len(valid_steps) > 0 else 1
        logger.info(f"River {river_names[i]}: Valid Steps Pred={len(valid_steps_pred)}, Real={len(valid_steps_real)}, Combined={n_valid_steps}")

        # --- Calculate Position Distances ---
        position_dists = np.sqrt((pred_traj[:, 0, 0] - real_traj[:, 0, 0])**2 + (pred_traj[:, 0, 1] - real_traj[:, 0, 1])**2)
        mean_position_dist = np.mean(position_dists[valid_steps]) if len(valid_steps) > 0 else np.mean(position_dists)
        median_position_dist = np.median(position_dists[valid_steps]) if len(valid_steps) > 0 else np.median(position_dists)
        rmsd_position_dist = np.sqrt(np.mean(position_dists[valid_steps]**2)) if len(valid_steps) > 0 else np.sqrt(np.mean(position_dists**2))
        adjusted_mpd = mean_position_dist * (N_STEPS / n_valid_steps)  # Normalize by valid steps
        distances.append(mean_position_dist)
        median_distances.append(median_position_dist)
        rmsd_distances.append(rmsd_position_dist)
        adjusted_mpds.append(adjusted_mpd)

        # --- Calculate Fréchet Distance ---
        traj_real = np.column_stack((real_traj[valid_steps, 0, 0], real_traj[valid_steps, 0, 1]))
        traj_pred = np.column_stack((pred_traj[valid_steps, 0, 0], pred_traj[valid_steps, 0, 1]))
        frechet_dist = frechet_distance(traj_real, traj_pred) if len(valid_steps) > 1 else mean_position_dist
        frechet_distances.append(frechet_dist)

        # --- Calculate DTW Distance ---
        traj_real_dtw = np.column_stack((real_traj[:len(valid_steps_real), 0, 0], real_traj[:len(valid_steps_real), 0, 1]))
        traj_pred_dtw = np.column_stack((pred_traj[:len(valid_steps_pred), 0, 0], pred_traj[:len(valid_steps_pred), 0, 1]))
        dtw_dist = dynamic_time_warping(traj_pred_dtw, traj_real_dtw) if len(traj_pred_dtw) > 0 and len(traj_real_dtw) > 0 else np.nan
        dtw_distances.append(dtw_dist)

        logger.info(f"River {river_names[i]}: Mean Position Distance (MPD) = {mean_position_dist:.4f} degrees, "
                    f"Median Position Distance = {median_position_dist:.4f} degrees, "
                    f"RMSD Position Distance = {rmsd_position_dist:.4f} degrees, "
                    f"Adjusted MPD = {adjusted_mpd:.4f} degrees, "
                    f"Fréchet Distance = {frechet_dist:.4f} degrees, "
                    f"DTW Distance = {dtw_dist:.4f} degrees, "
                    f"Valid Steps Pred = {len(valid_steps_pred)}, Valid Steps Real = {len(valid_steps_real)}")

        # Save position distances to CSV
        time_steps = np.arange(N_STEPS)
        pred_lats = pred_traj[:, 0, 0]
        pred_lons = pred_traj[:, 0, 1]
        real_lats = real_traj[:, 0, 0]
        real_lons = real_traj[:, 0, 1]
        data = np.column_stack((
            time_steps,
            pred_lats,
            pred_lons,
            real_lats,
            real_lons,
            position_dists
        ))
        sanitized_river_name = river_names[i].replace(" ", "_")
        csv_filename = os.path.join(output_path, f"{sanitized_river_name}_position_distances.csv")
        header = "Time_Step,Pred_Lat,Pred_Lon,Real_Lat,Real_Lon,Position_Distance"
        np.savetxt(csv_filename, data, delimiter=",", header=header, fmt=["%d", "%.6f", "%.6f", "%.6f", "%.6f", "%.6f"], comments="")
        logger.info(f"Position distances for {river_names[i]} saved to {csv_filename}")

        # Print position distance summary
        print(f"\nPosition Distances for {river_names[i]} (First 5 and Last 5 Time Steps):")
        summary_indices = np.concatenate([np.arange(5), np.arange(len(time_steps) - 5, len(time_steps))])
        summary_data = data[summary_indices]
        print("Time_Step | Pred_Lat  | Pred_Lon  | Real_Lat  | Real_Lon  | Position_Dist")
        print("-" * 70)
        for row in summary_data:
            print(f"{int(row[0]):<9} | {row[1]:<9.4f} | {row[2]:<9.4f} | {row[3]:<9.4f} | {row[4]:<9.4f} | {row[5]:<13.4f}")
        print(f"\nPosition Metrics for {river_names[i]}:")
        print(f"Mean Position Distance (MPD): {mean_position_dist:.4f} degrees")
        print(f"Median Position Distance: {median_position_dist:.4f} degrees")
        print(f"RMSD Position Distance: {rmsd_position_dist:.4f} degrees")
        print(f"Adjusted MPD: {adjusted_mpd:.4f} degrees")
        print(f"Fréchet Distance: {frechet_dist:.4f} degrees")
        print(f"DTW Distance: {dtw_dist:.4f} degrees")
        print(f"Valid Steps: {n_valid_steps}")

        # --- Compare Velocities at Visited Locations ---
        visited_locations = []
        for step in valid_steps:  # Only consider valid steps
            lat, lon = real_traj[step, 0, 0], real_traj[step, 0, 1]
            lat_idx, lon_idx = find_nearest_grid_point(lat, lon, lat_grid, lon_grid)
            visited_locations.append((step, lat_idx, lon_idx, lat, lon))

        seen = set()
        unique_visited = []
        for loc in visited_locations:
            key = (loc[1], loc[2])
            if key not in seen:
                seen.add(key)
                unique_visited.append(loc)

        logger.info(f"River {river_names[i]}: Visited {len(unique_visited)} unique grid locations")

        velocity_data = []
        velocity_diffs = []
        real_magnitudes = []
        for step, lat_idx, lon_idx, lat, lon in visited_locations:
            real_u = real_vel[step, 0, lat_idx, lon_idx]
            real_v = real_vel[step, 1, lat_idx, lon_idx]
            pred_u = pred_vel[step, 0, lat_idx, lon_idx]
            pred_v = pred_vel[step, 1, lat_idx, lon_idx]
            vel_diff = np.sqrt((pred_u - real_u) ** 2 + (pred_v - real_v) ** 2)
            real_magnitude = np.sqrt(real_u ** 2 + real_v ** 2)
            velocity_diffs.append(vel_diff)
            real_magnitudes.append(real_magnitude)
            velocity_data.append([step, lat_idx, lon_idx, lat, lon, real_u, real_v, pred_u, pred_v, vel_diff])

        velocity_diffs = np.array(velocity_diffs)
        real_magnitudes = np.array(real_magnitudes)

        # Compute velocity metrics
        mae = np.mean(velocity_diffs) if len(velocity_diffs) > 0 else 0.0
        mse = np.mean(velocity_diffs ** 2) if len(velocity_diffs) > 0 else 0.0
        rmse = np.sqrt(mse)
        epsilon = 1e-10
        mape = np.mean(np.abs(velocity_diffs / (real_magnitudes + epsilon))) * 100 if len(velocity_diffs) > 0 else 0.0
        max_error = np.max(velocity_diffs) if len(velocity_diffs) > 0 else 0.0

        vel_metrics_visited["mae"].append(mae)
        vel_metrics_visited["rmse"].append(rmse)
        vel_metrics_visited["mape"].append(mape)
        vel_metrics_visited["mse"].append(mse)
        vel_metrics_visited["max_error"].append(max_error)

        logger.info(f"River {river_names[i]}: Velocity Metrics at Visited Locations - MAE: {mae:.4f} m/s, RMSE: {rmse:.4f} m/s, MAPE: {mape:.2f}%, MSE: {mse:.4f} (m/s)^2, Max Error: {max_error:.4f} m/s")

        # Save velocity comparison to CSV
        vel_csv_filename = os.path.join(output_path, f"{sanitized_river_name}_visited_velocities.csv")
        vel_header = "Time_Step,Lat_Idx,Lon_Idx,Latitude,Longitude,Real_U,Real_V,Pred_U,Pred_V,Velocity_Difference"
        np.savetxt(vel_csv_filename, velocity_data, delimiter=",", header=vel_header, fmt=["%d", "%d", "%d", "%.6f", "%.6f", "%.6f", "%.6f", "%.6f", "%.6f", "%.6f"], comments="")
        logger.info(f"Velocity comparison for {river_names[i]} saved to {vel_csv_filename}")

        # Print velocity comparison summary
        print(f"\nVelocity Comparison for {river_names[i]} (First 5 and Last 5 Visited Locations):")
        summary_indices = np.concatenate([np.arange(min(5, len(velocity_data))), np.arange(max(0, len(velocity_data) - 5), len(velocity_data))])
        summary_data = np.array(velocity_data)[summary_indices]
        print("Time_Step | Lat_Idx | Lon_Idx | Latitude  | Longitude | Real_U   | Real_V   | Pred_U   | Pred_V   | Vel_Diff")
        print("-" * 90)
        for row in summary_data:
            print(f"{int(row[0]):<9} | {int(row[1]):<7} | {int(row[2]):<7} | {row[3]:<9.4f} | {row[4]:<9.4f} | {row[5]:<8.4f} | {row[6]:<8.4f} | {row[7]:<8.4f} | {row[8]:<8.4f} | {row[9]:<8.4f}")
        print(f"\nVelocity Metrics for {river_names[i]}:")
        print(f"MAE: {mae:.4f} m/s")
        print(f"RMSE: {rmse:.4f} m/s")
        print(f"MAPE: {mape:.2f}%")
        print(f"MSE: {mse:.4f} (m/s)^2")
        print(f"Max Error: {max_error:.4f} m/s")

        # Store metrics for this river
        river_metrics.append({
            "River_Name": river_names[i],
            "Mean_Position_Distance": mean_position_dist,
            "Median_Position_Distance": median_position_dist,
            "RMSD_Position_Distance": rmsd_position_dist,
            "Adjusted_MPD": adjusted_mpd,
            "Frechet_Distance": frechet_dist,
            "DTW_Distance": dtw_dist,  # New DTW metric
            "Valid_Steps": n_valid_steps,
            "Valid_Steps_Pred": len(valid_steps_pred),
            "Valid_Steps_Real": len(valid_steps_real),
            "Velocity_MAE": mae,
            "Velocity_RMSE": rmse,
            "Velocity_MAPE": mape,
            "Velocity_MSE": mse,
            "Velocity_Max_Error": max_error
        })

        # Plot trajectories
        all_lats = np.concatenate([pred_traj[:len(valid_steps_pred), 0, 0], real_traj[:len(valid_steps_real), 0, 0]])
        all_lons = np.concatenate([pred_traj[:len(valid_steps_pred), 0, 1], real_traj[:len(valid_steps_real), 0, 1]])
        lon_min = np.min(all_lons)
        lon_max = np.max(all_lons)
        lat_min = np.min(all_lats)
        lat_max = np.max(all_lats)

        buffer = 0.3
        lon_min = max(lon_min - buffer, DATASET_LON_MIN)
        lon_max = min(lon_max + buffer, DATASET_LON_MAX)
        lat_min = max(lat_min - buffer, DATASET_LAT_MIN)
        lat_max = min(lat_max + buffer, DATASET_LAT_MAX)

        min_extent = 0.3
        if (lon_max - lon_min) < min_extent:
            lon_mid = (lon_max + lon_min) / 2
            lon_min = max(lon_mid - min_extent / 2, DATASET_LON_MIN)
            lon_max = min(lon_mid + min_extent / 2, DATASET_LON_MAX)
        if (lat_max - lat_min) < min_extent:
            lat_mid = (lat_max + lat_min) / 2
            lat_min = max(lat_mid - min_extent / 2, DATASET_LAT_MIN)
            lat_max = min(lat_mid + min_extent / 2, DATASET_LAT_MAX)

        logger.info(f"River {river_names[i]}: Trajectory extent [lon: {lon_min:.3f} to {lon_max:.3f}, lat: {lat_min:.3f} to {lat_max:.3f}]")

        plt.figure(figsize=(12, 8))
        if ccrs is not None:
            ax = plt.axes(projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.LAND, facecolor='lightgray')
            ax.add_feature(cfeature.COASTLINE, edgecolor='black')
            ax.add_feature(cfeature.BORDERS, linestyle=':')
            ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
            gl = ax.gridlines(draw_labels=True, linestyle='--', color='gray', alpha=0.5)
            gl.top_labels = False
            gl.right_labels = False
        else:
            ax = plt.gca()
            logger.warning("Cartopy unavailable, plotting without map background")

        ax.plot(pred_traj[:len(valid_steps_pred), 0, 1], pred_traj[:len(valid_steps_pred), 0, 0], 'b-', label='Predicted',
                alpha=0.6, transform=ccrs.PlateCarree() if ccrs else None)
        ax.plot(real_traj[:len(valid_steps_real), 0, 1], real_traj[:len(valid_steps_real), 0, 0], 'r--', label='Real',
                alpha=0.6, transform=ccrs.PlateCarree() if ccrs else None)
        ax.scatter(pred_traj[0, 0, 1], pred_traj[0, 0, 0], c='b', marker='o', s=100,
                   transform=ccrs.PlateCarree() if ccrs else None)
        ax.scatter(real_traj[0, 0, 1], real_traj[0, 0, 0], c='r', marker='^', s=100,
                   transform=ccrs.PlateCarree() if ccrs else None)

        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(f"Predicted vs Real Trajectory for {river_names[i]} ({month})")
        ax.legend()
        if ccrs is None:
            ax.grid(True)
        plt.savefig(os.path.join(output_path, f"trajectory_{sanitized_river_name}.png"))
        plt.close()
        display(Image(os.path.join(output_path, f"trajectory_{sanitized_river_name}.png")))
        logger.info(f"Trajectory plot for {river_names[i]} saved to {os.path.join(output_path, f'trajectory_{sanitized_river_name}.png')}")

    # --- Select Top 5 Rivers ---
    river_metrics_df = pd.DataFrame(river_metrics)
    # Filter rivers with at least 50% valid steps to avoid short trajectories
    filtered_river_metrics_df = river_metrics_df[river_metrics_df['Valid_Steps'] >= N_STEPS * 0.5]
    if len(filtered_river_metrics_df) < 3:
        logger.warning(f"Only {len(filtered_river_metrics_df)} rivers have sufficient valid steps (>= {N_STEPS * 0.5}). Using all rivers for ranking.")
        filtered_river_metrics_df = river_metrics_df

    # Select top 5 rivers by Fréchet Distance
    top_5_frechet = filtered_river_metrics_df.nsmallest(5, 'Frechet_Distance')[['River_Name', 'Mean_Position_Distance', 'Median_Position_Distance', 'Frechet_Distance', 'Adjusted_MPD', 'DTW_Distance', 'Valid_Steps']]
    logger.info(f"Top 5 Rivers by Fréchet Distance for {month}:\n{top_5_frechet.to_string()}")

    # Select top 5 rivers by Adjusted MPD
    top_5_adjusted_mpd = filtered_river_metrics_df.nsmallest(5, 'Adjusted_MPD')[['River_Name', 'Mean_Position_Distance', 'Median_Position_Distance', 'Frechet_Distance', 'Adjusted_MPD', 'DTW_Distance', 'Valid_Steps']]
    logger.info(f"Top 5 Rivers by Adjusted MPD for {month}:\n{top_5_adjusted_mpd.to_string()}")

    # Select top 5 rivers by RMSD Position Distance
    top_5_rmsd = filtered_river_metrics_df.nsmallest(5, 'RMSD_Position_Distance')[['River_Name', 'Mean_Position_Distance', 'Median_Position_Distance', 'Frechet_Distance', 'Adjusted_MPD', 'DTW_Distance', 'Valid_Steps']]
    logger.info(f"Top 5 Rivers by RMSD Position Distance for {month}:\n{top_5_rmsd.to_string()}")

    # Select top 5 rivers by DTW Distance
    top_5_dtw = filtered_river_metrics_df.nsmallest(5, 'DTW_Distance')[['River_Name', 'Mean_Position_Distance', 'Median_Position_Distance', 'Frechet_Distance', 'Adjusted_MPD', 'DTW_Distance', 'Valid_Steps']]
    logger.info(f"Top 5 Rivers by DTW Distance for {month}:\n{top_5_dtw.to_string()}")

    # Save river metrics to CSV
    river_metrics_csv = os.path.join(output_path, "river_metrics.csv")
    river_metrics_df.to_csv(river_metrics_csv, index=False)
    logger.info(f"River metrics saved to {river_metrics_csv}")

    # Save top 5 rivers to CSV
    top_5_frechet.to_csv(os.path.join(output_path, "top_5_rivers_frechet.csv"), index=False)
    top_5_adjusted_mpd.to_csv(os.path.join(output_path, "top_5_rivers_adjusted_mpd.csv"), index=False)
    top_5_rmsd.to_csv(os.path.join(output_path, "top_5_rivers_rmsd.csv"), index=False)
    top_5_dtw.to_csv(os.path.join(output_path, "top_5_rivers_dtw.csv"), index=False)
    logger.info(f"Top 5 rivers saved to {os.path.join(output_path, 'top_5_rivers_frechet.csv')}, {os.path.join(output_path, 'top_5_rivers_adjusted_mpd.csv')}, {os.path.join(output_path, 'top_5_rivers_rmsd.csv')}, and {os.path.join(output_path, 'top_5_rivers_dtw.csv')}")

    overall_mean_position_dist = np.mean(distances)
    overall_median_position_dist = np.mean(median_distances)
    overall_rmsd_position_dist = np.mean(rmsd_distances)
    overall_adjusted_mpd = np.mean(adjusted_mpds)
    overall_frechet_distance = np.mean(frechet_distances)
    overall_dtw_distance = np.nanmean(dtw_distances)  # Use nanmean to handle potential NaN values
    overall_vel_mae = np.mean(vel_metrics_visited["mae"])
    overall_vel_rmse = np.mean(vel_metrics_visited["rmse"])
    overall_vel_mape = np.mean(vel_metrics_visited["mape"])
    overall_vel_mse = np.mean(vel_metrics_visited["mse"])
    overall_vel_max_error = np.mean(vel_metrics_visited["max_error"])

    logger.info(f"Overall mean position distance (MPD): {overall_mean_position_dist:.4f} degrees")
    logger.info(f"Overall median position distance: {overall_median_position_dist:.4f} degrees")
    logger.info(f"Overall RMSD position distance: {overall_rmsd_position_dist:.4f} degrees")
    logger.info(f"Overall adjusted MPD: {overall_adjusted_mpd:.4f} degrees")
    logger.info(f"Overall Fréchet Distance: {overall_frechet_distance:.4f} degrees")
    logger.info(f"Overall DTW Distance: {overall_dtw_distance:.4f} degrees")
    logger.info(f"Overall velocity metrics at visited locations - MAE: {overall_vel_mae:.4f} m/s, RMSE: {overall_vel_rmse:.4f} m/s, MAPE: {overall_vel_mape:.2f}%, MSE: {overall_vel_mse:.4f} (m/s)^2, Max Error: {overall_vel_max_error:.4f} m/s")

    logger.info(f"Comparison completed in {time.time() - start_time:.2f} seconds")
    return overall_mean_vel_diff, overall_mean_position_dist, {
        "mae": overall_vel_mae,
        "rmse": overall_vel_rmse,
        "mape": overall_vel_mape,
        "mse": overall_vel_mse,
        "max_error": overall_vel_max_error,
        "median_position_distance": overall_median_position_dist,
        "rmsd_position_distance": overall_rmsd_position_dist,
        "adjusted_mpd": overall_adjusted_mpd,
        "frechet_distance": overall_frechet_distance,
        "dtw_distance": overall_dtw_distance,
        "mean_velocity_real": overall_mean_vel_real,
        "std_velocity_real": overall_std_vel_real,
        "mean_velocity_pred": overall_mean_vel_pred,
        "std_velocity_pred": overall_std_vel_pred
    }

# ===============================
# Main Process
# ===============================
if __name__ == "__main__":
    logger.info("Starting comparison process with velocity metrics")
    main_start = time.time()

# Definisikan hyperparameter secara manual (sama seperti di skrip training)
    logger.info("Defining model configuration manually")
    best_config = {
        'hidden_size': 128,
        'lstm_layers': 2,
        'dropout_rate': 0.3
    }

    # Dapatkan dimensi (height, width) dari salah satu file data
    # Ganti 'ds_train' menjadi 'ds_ref' agar lebih jelas
    ds_ref = xr.open_dataset(f"{DATASET_PATH}merged_data_2019-01.nc")
    height, width = ds_ref[FEATURES[0]].shape[1:3]
    ds_ref.close()
    
    # Buat instance model dengan konfigurasi di atas
    model = LSTMForecast(
        input_channels=len(FEATURES),
        height=height,
        width=width,
        hidden_size=best_config["hidden_size"],
        lstm_layers=best_config["lstm_layers"],
        dropout_rate=best_config["dropout_rate"]
    )
    
    # Muat bobot model yang sudah dilatih
    try:
        # Gunakan MODEL_PATH yang baru dan nama file yang benar
        model.load_state_dict(torch.load(f"{MODEL_PATH}final_model_3months.pth"))
    except Exception as e:
        logger.error(f"Error loading model weights: {e}")
        exit()
    model.to(DEVICE)
    model.eval()
    logger.info(f"Model loaded on {DEVICE}")

    # Load normalization stats
    logger.info("Computing normalization stats")
    try:
        ds_train = xr.open_dataset(f"{DATASET_PATH}merged_data_2019-01.nc")
        mean = np.stack([np.nanmean(ds_train[var].values) for var in FEATURES], axis=0).reshape(1, 1, 1, -1)
        std = np.stack([np.nanstd(ds_train[var].values) for var in FEATURES], axis=0).reshape(1, 1, 1, -1)
        std[std == 0] = 1
        std[np.isnan(std)] = 1
        std[np.isinf(std)] = 1
        mean[np.isnan(mean)] = 0
        mean[np.isinf(mean)] = 0
        ds_train.close()
        logger.info("Normalization stats computed")
    except Exception as e:
        logger.error(f"Error computing normalization stats: {e}")
        exit()

    # Load dataset
    for dataset in DATASET:
        os.makedirs(os.path.join(OUTPUT_PATH, dataset), exist_ok=True)
        logger.info(f"Loading {dataset} dataset")
        try:
            ds_test = xr.open_dataset(f"{DATASET_PATH}merged_data_{dataset}.nc")
            # Baris ini sudah benar
            logger.info(f"Test dataset time steps: {ds_test.time.size}")

            # Ubah baris ini
            if ds_test.time.size < TIME_WINDOW + FORECAST_STEP + 1:
                # Dan ubah juga di pesan errornya agar konsisten
                logger.error(f"Dataset has only {ds_test.time.size} time steps, need at least {TIME_WINDOW + FORECAST_STEP + 1}")
                ds_test.close()
                continue
        except Exception as e:
            logger.error(f"Error loading test dataset: {e}")
            exit()
    
        # Validate grid coordinates
        logger.info("Validating grid coordinates")
        lat_grid = ds_test.lat.values
        lon_grid = ds_test.lon.values
        if not np.all(np.diff(lat_grid) > 0):
            logger.warning("coordinate_lat is not strictly increasing. Sorting and removing duplicates.")
            lat_grid = np.unique(np.sort(lat_grid))
            if len(lat_grid) < 2:
                logger.error("coordinate_lat has insufficient unique values after sorting.")
                ds_test.close()
                exit()
        if not np.all(np.diff(lon_grid) > 0):
            logger.warning("coordinate_long is not strictly increasing. Sorting and removing duplicates.")
            lon_grid = np.unique(np.sort(lon_grid))
            if len(lon_grid) < 2:
                logger.error("coordinate_long has insufficient unique values after sorting.")
                ds_test.close()
                exit()
    
        lat_grid_2d, lon_grid_2d = np.meshgrid(lat_grid, lon_grid, indexing='ij')
        logger.info(f"Grid shape: {lat_grid_2d.shape}, lat range: {lat_grid.min()} to {lat_grid.max()}, lon range: {lon_grid.min()} to {lon_grid.max()}")
    
        # Determine valid ocean cells
        valid_mask = None
        for mask_var in ['land', 'mask', 'land_mask']:
            if mask_var in ds_test.variables:
                valid_mask = ds_test[mask_var].values
                if valid_mask.ndim == 3:
                    valid_mask = np.any(valid_mask == 0, axis=0)
                elif valid_mask.ndim == 2:
                    valid_mask = valid_mask == 0
                logger.info(f"Using {mask_var} for valid grid mask: {np.sum(valid_mask)} valid ocean cells out of {valid_mask.size}")
                break
        if valid_mask is None and 'surf_el' in ds_test.variables:
            surf_el = ds_test.surf_el.values
            valid_mask = np.any(~np.isnan(surf_el), axis=0) & np.any(surf_el != 0, axis=0)
            logger.info(f"Using surf_el for valid grid mask: {np.sum(valid_mask)} valid ocean cells out of {valid_mask.size}")
        if valid_mask is None:
            valid_mask = np.any(np.isfinite(ds_test.water_u.values), axis=0) & np.any(np.isfinite(ds_test.water_v.values), axis=0)
            logger.info(f"Using water_u, water_v for valid grid mask: {np.sum(valid_mask)} valid ocean cells out of {valid_mask.size}")
    
        if np.sum(valid_mask) == 0:
            logger.error("No valid grid cells found; cannot proceed")
            ds_test.close()
            exit()
    
        # Prepare river mouth starting points
        logger.info("Preparing river mouth starting points")
        positions = []
        river_names = [river["Nama Sungai"] for river in RIVERS]
        for i, river in enumerate(RIVERS):
            original_lat, original_lon = river["Lat"], river["Lon"]
            adjusted_lat, adjusted_lon = find_nearest_ocean_point(original_lat, original_lon, lat_grid, lon_grid, valid_mask)
            positions.append((adjusted_lat, adjusted_lon))
            logger.info(f"River {river_names[i]}: Original (lat={original_lat:.4f}, lon={original_lon:.4f}), Adjusted (lat={adjusted_lat:.4f}, lon={adjusted_lon:.4f})")
    
        # Create dataset
        test_set = OceanDataset(ds_test, mean, std, FORECAST_STEP)
        if len(test_set) == 0:
            logger.error("Test dataset is empty")
            ds_test.close()
            continue
        logger.info(f"Test dataset size: {len(test_set)} samples")
        test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    
        # Generate predicted currents
        logger.info("Generating predicted currents")
        all_preds = []
        start_time = time.time()
        with torch.no_grad():
            for i, (x, _) in enumerate(test_loader):
                logger.info(f"Processing prediction batch {i}/{len(test_loader)}")
                x = x.to(DEVICE)
                pred = model(x).cpu().detach().numpy()
                all_preds.append(pred)
                torch.cuda.empty_cache()
        all_preds = np.concatenate(all_preds, axis=0)
        logger.info(f"Predictions generated in {time.time() - start_time:.2f} seconds")
    
        # Extract real currents
        logger.info("Extracting real currents")
        real_currents = np.stack([
            np.nan_to_num(ds_test[var].isel(depth=0).values[TIME_WINDOW:-FORECAST_STEP], nan=0.0) 
            for var in TARGET
        ], axis=1)
        logger.info(f"Real currents shape: {real_currents.shape}")
    
        # Adjust N_STEPS
        N_STEPS = min(real_currents.shape[0], all_preds.shape[0])
        logger.info(f"Adjusted N_STEPS to {N_STEPS} based on available data")
        if N_STEPS < 10:
            logger.warning(f"Insufficient time steps ({N_STEPS}) for meaningful analysis in {dataset}. Skipping.")
            ds_test.close()
            continue
    
        # Compare movement distances and velocities
        mean_vel_diff, mean_position_dist, vel_metrics_visited = compare_pred_real(
            all_preds, real_currents, positions, valid_mask, os.path.join(OUTPUT_PATH, dataset), lat_grid, lon_grid, river_names, dataset
        )
    
        # Print overall metrics
        print(f"Dataset: {dataset}")
        print(f"Overall Mean Velocity Difference (All Ocean Cells): {mean_vel_diff:.4f} m/s")
        print(f"Overall Mean Velocity (Real): {vel_metrics_visited['mean_velocity_real']:.4f} m/s")
        print(f"Overall Std Velocity (Real): {vel_metrics_visited['std_velocity_real']:.4f} m/s")
        print(f"Overall Mean Velocity (Predicted): {vel_metrics_visited['mean_velocity_pred']:.4f} m/s")
        print(f"Overall Std Velocity (Predicted): {vel_metrics_visited['std_velocity_pred']:.4f} m/s")
        print(f"Overall Mean Position Distance (MPD): {mean_position_dist:.4f} degrees")
        print(f"Overall Median Position Distance: {vel_metrics_visited['median_position_distance']:.4f} degrees")
        print(f"Overall RMSD Position Distance: {vel_metrics_visited['rmsd_position_distance']:.4f} degrees")
        print(f"Overall Adjusted MPD: {vel_metrics_visited['adjusted_mpd']:.4f} degrees")
        print(f"Overall Fréchet Distance: {vel_metrics_visited['frechet_distance']:.4f} degrees")
        print(f"Overall DTW Distance: {vel_metrics_visited['dtw_distance']:.4f} degrees")
        print(f"Overall Velocity Metrics at Visited Locations:")
        print(f"MAE: {vel_metrics_visited['mae']:.4f} m/s")
        print(f"RMSE: {vel_metrics_visited['rmse']:.4f} m/s")
        print(f"MAPE: {vel_metrics_visited['mape']:.2f}%")
        print(f"MSE: {vel_metrics_visited['mse']:.4f} (m/s)^2")
        print(f"Max Error: {vel_metrics_visited['max_error']:.4f} m/s")
    
        # Save metrics
        metrics = {
            "mean_velocity_difference_all": mean_vel_diff,
            "mean_position_distance": mean_position_dist,
            "median_position_distance": vel_metrics_visited['median_position_distance'],
            "rmsd_position_distance": vel_metrics_visited['rmsd_position_distance'],
            "adjusted_mpd": vel_metrics_visited['adjusted_mpd'],
            "frechet_distance": vel_metrics_visited['frechet_distance'],
            "dtw_distance": vel_metrics_visited['dtw_distance'],
            "mean_velocity_real": vel_metrics_visited['mean_velocity_real'],
            "std_velocity_real": vel_metrics_visited['std_velocity_real'],
            "mean_velocity_pred": vel_metrics_visited['mean_velocity_pred'],
            "std_velocity_pred": vel_metrics_visited['std_velocity_pred'],
            "velocity_metrics_visited": {
                "mae": vel_metrics_visited['mae'],
                "rmse": vel_metrics_visited['rmse'],
                "mape": vel_metrics_visited['mape'],
                "mse": vel_metrics_visited['mse'],
                "max_error": vel_metrics_visited['max_error']
            }
        }

        def convert_numpy_types(obj):
            """Recursively convert NumPy types to Python types for JSON serialization."""
            if isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            return obj
            
        metrics = convert_numpy_types(metrics)    
        with open(os.path.join(OUTPUT_PATH, dataset, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Metrics saved to {os.path.join(OUTPUT_PATH, dataset, 'metrics.json')}")
    
        ds_test.close()

    # Clean up
    torch.cuda.empty_cache()
    gc.collect()
    logger.info(f"Memory usage: {psutil.virtual_memory().percent}%")
    if torch.cuda.is_available():
        logger.info(f"GPU memory allocated: {torch.cuda.memory_allocated(DEVICE) / 1024**2:.2f} MB")

    logger.info(f"Comparison process completed in {time.time() - main_start:.2f} seconds")
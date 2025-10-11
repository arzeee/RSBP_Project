import xarray as xr
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import gc
import json
import os
import glob
import logging
import time
import psutil
import sys
from itertools import product

# ===============================
# Logging Setup
# ===============================
logging.getLogger().handlers = []
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("training.log")
    ],
    force=True
)
logger = logging.getLogger(__name__)

# ===============================
# Config
# ===============================
FEATURES = ['surf_el', 'salinity', 'water_temp', 'water_u', 'water_v', 'tp', 'u10', 'v10']
TARGET = ['water_u', 'water_v']
TIME_WINDOW = 20
FORECAST_STEP = 1
EPOCHS = 5 # Epochs untuk setiap iterasi pelatihan
BATCH_SIZE = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = "lstm"
DATASET_PATH = "dataset/merged/"
OUTPUT_PATH = "output/" # Simpan output di direktori saat ini
USE_ACTIVE_LEARNING = False
ACTIVE_SAMPLES = 100
YEARS = [2019]
MONTH_TRIPLETS = [
    (1, 2, 3)
]

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ===============================
# Dataset Loader (FINAL - MENANGANI 'valid_time')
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
            
            # --- PERBAIKAN UTAMA: Tambahkan 'valid_time' ---
            if 'valid_time' in data_array.dims:
                rename_map['valid_time'] = 'time'
            # -----------------------------------------------
            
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

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = np.transpose(self.X[idx], (0, 3, 1, 2))
        y = np.transpose(self.Y[idx], (2, 0, 1))
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    
# ===============================
# Model Definition (LSTM only)
# ===============================
class LSTMForecast(nn.Module):
    def __init__(self, input_channels, height, width, hidden_size, lstm_layers, dropout_rate=0.3):
        super().__init__()
        self.input_size = input_channels * height * width
        self.height, self.width = height, width
        self.lstm = nn.LSTM(
            input_size=self.input_size, hidden_size=hidden_size,
            num_layers=lstm_layers, batch_first=True,
            dropout=dropout_rate if lstm_layers > 1 else 0
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2), nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size // 2, 2 * height * width)
        )
    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B, T, C * H * W)
        out, _ = self.lstm(x)
        x = self.fc(out[:, -1])
        return x.reshape(B, 2, H, W)

# ===============================
# Compute Metrics
# ===============================
def compute_metrics(preds, targets):
    metrics = {}
    eps = 1e-6
    for i, var in enumerate(['water_u', 'water_v']):
        y_true = targets[:, i, :, :].flatten()
        y_pred = preds[:, i, :, :].flatten()
        mse = np.mean((y_true - y_pred) ** 2)
        metrics[var] = {"RMSE": np.sqrt(mse), "MAE": np.mean(np.abs(y_true - y_pred))}
    return metrics

# ===============================
# Training Function
# ===============================
def train_model(model, train_loader, val_loader, epochs, lr, patience=3):
    logger.info(f"Starting training with LR={lr}")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    model.to(DEVICE)
    best_val_loss = float('inf')
    epochs_no_improve = 0
    for epoch in range(epochs):
        model.train()
        total_train_loss = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                pred = model(x)
                val_loss += criterion(pred, y).item()
        val_loss /= len(val_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Tidak menyimpan model selama tuning, hanya saat training final
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        logger.info(f"Epoch {epoch+1}/{epochs} | Train Loss: {total_train_loss / len(train_loader):.4f}, Val Loss: {val_loss:.4f}")
    return best_val_loss
# ===============================
# Main Execution Block (VERSI SEDERHANA UNTUK 3 BULAN)
# ===============================
if __name__ == "__main__":
    logger.info("Starting main process (Simplified for 3 months data)")
    
    # --- PENGATURAN UNTUK VERSI SEDERHANA ---
    # Karena tidak ada tuning, kita tentukan hyperparameter secara manual
    # Anda bisa mengubah nilai ini jika ingin bereksperimen
    BEST_CONFIG = {
        'lr': 0.001,
        'hidden_size': 128,
        'lstm_layers': 2,
        'dropout_rate': 0.3
    }
    logger.info(f"Using fixed hyperparameters: {BEST_CONFIG}")

    # =========================================================
    # BAGIAN 1: MEMUAT DATA DAN NORMALISASI
    # =========================================================
    logger.info("--- STAGE 1: Loading Data ---")
    
    try:
        # Gunakan Januari untuk training
        ds_train = xr.open_dataset(f"{DATASET_PATH}merged_data_2019-01.nc")
        
        # Gunakan Februari untuk validasi
        ds_val = xr.open_dataset(f"{DATASET_PATH}merged_data_2019-02.nc")

        # Gunakan Maret untuk testing
        ds_test = xr.open_dataset(f"{DATASET_PATH}merged_data_2019-03.nc")

        # Hitung mean/std HANYA dari data training (best practice)
        logger.info("Calculating normalization stats from training data (Jan 2019)")
        mean = np.stack([np.nan_to_num(np.nanmean(ds_train[var].values)) for var in FEATURES], axis=0).reshape(1, 1, 1, -1)
        std = np.stack([np.nan_to_num(np.nanstd(ds_train[var].values)) for var in FEATURES], axis=0).reshape(1, 1, 1, -1)
        std[std == 0] = 1 # Hindari pembagian dengan nol

        # Dapatkan dimensi spasial (height, width) dari data
        height, width = ds_train[FEATURES[0]].shape[1:3]

    except Exception as e:
        logger.error(f"Error loading data: {e}")
        exit()

    # =========================================================
    # BAGIAN 2: TRAINING DAN VALIDASI
    # =========================================================
    logger.info("\n--- STAGE 2: Training and Validation ---")

    # Inisialisasi model
    model = LSTMForecast(
        input_channels=len(FEATURES), height=height, width=width,
        hidden_size=BEST_CONFIG["hidden_size"],
        lstm_layers=BEST_CONFIG["lstm_layers"],
        dropout_rate=BEST_CONFIG["dropout_rate"]
    )

    # Buat dataset dan dataloader
    train_dataset = OceanDataset(ds_train, mean, std, FORECAST_STEP)
    val_dataset = OceanDataset(ds_val, mean, std, FORECAST_STEP)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Latih model
    train_model(model, train_loader, val_loader, EPOCHS, BEST_CONFIG["lr"])

    # Simpan model yang sudah dilatih
    torch.save(model.state_dict(), f"{OUTPUT_PATH}final_model_3months.pth")
    logger.info("Model training complete and saved as 'final_model_3months.pth'")

    # Bersihkan memori
    ds_train.close(); ds_val.close()
    del train_dataset, val_dataset, train_loader, val_loader
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================
    # BAGIAN 3: PENGUJIAN MODEL
    # =========================================================
    logger.info("\n--- STAGE 3: Testing on Holdout Data (March 2019) ---")
    
    try:
        test_set = OceanDataset(ds_test, mean, std, FORECAST_STEP)
        test_loader = DataLoader(test_set, batch_size=1, shuffle=False)

        all_preds, all_targets = [], []
        model.eval()
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(DEVICE)
                pred = model(x).cpu().detach().numpy()
                all_preds.append(pred)
                all_targets.append(y.detach().numpy())

        all_preds = np.concatenate(all_preds, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        metrics = compute_metrics(all_preds, all_targets)
        
        # Simpan metrik ke file json
        with open(os.path.join(OUTPUT_PATH, "metrics_3months.json"), "w") as f:
            # Mengonversi nilai numpy menjadi tipe data Python standar
            metrics_serializable = {k: {m: float(v) for m, v in vals.items()} for k, vals in metrics.items()}
            json.dump(metrics_serializable, f, indent=2)

        logger.info("Final Test Performance Metrics:")
        logger.info(json.dumps(metrics_serializable, indent=2))
        ds_test.close()

    except Exception as e:
        logger.error(f"Error during testing: {e}")

    logger.info("\nMain process completed.")
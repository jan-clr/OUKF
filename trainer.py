"""
Modular PyTorch Trainer for GasOKF (Optimized Kalman Filter) on Hybrid Sensor Array datasets.

Features:
- Batched unrolled BPTT optimization of Cholesky-parameterized Q and R
- Dynamic boundary state injection matching sliced trajectory conditions
- Warm-up / Burn-in loss masking (ignoring startup transient steps)
- Multi-scenario training & validation tracking (RMSE in ppm)
- Model checkpointing based on best validation score
"""

import os
import sys
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


class OKFTrainer:
    def __init__(
        self,
        model,
        train_dataset,
        val_dataset,
        batch_size=32,
        lr=1e-3,
        weight_decay=0.0,
        burn_in_steps=15,
        grad_clip=1.0,
        inject_state=True,
        log_dir=None,
        device="cpu",
    ):
        """
        Trainer for GasOKF.
        :param model: GasOKF instance
        :param train_dataset: HybridSensorDataset for training
        :param val_dataset: HybridSensorDataset for validation
        :param batch_size: int, training minibatch size
        :param lr: float, initial learning rate
        :param weight_decay: float, Adam weight decay (default: 0.0, weight decay on noise covariance is discouraged)
        :param burn_in_steps: int, steps to ignore at start of chunk in loss computation
        :param grad_clip: float, maximum gradient norm
        :param inject_state: bool, whether to inject ground truth concentration at t=0 of chunk (False for full-sequence)
        :param log_dir: str or None, directory for TensorBoard event logs
        :param device: "cpu" or "cuda"
        """
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.batch_size = batch_size
        self.burn_in_steps = int(burn_in_steps)
        self.grad_clip = float(grad_clip)
        self.inject_state = bool(inject_state)

        # Optimize only trainable parameters (Q_D, Q_L, R_D, R_L)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(
            trainable_params, lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
        )

        self.num_gases = self.model.num_gases
        self.global_step = 0

        # TensorBoard SummaryWriter initialization
        self.writer = None
        if log_dir is not None:
            try:
                from torch.utils.tensorboard import SummaryWriter
                os.makedirs(log_dir, exist_ok=True)
                self.writer = SummaryWriter(log_dir=log_dir)
                print(f"TensorBoard logging enabled: {log_dir}")
            except Exception as e:
                print(f"Warning: Failed to initialize TensorBoard SummaryWriter: {e}")

    def train_epoch(self, epoch):
        """
        Runs one training epoch of unrolled BPTT.
        """
        self.model.train()
        train_loader = DataLoader(
            self.train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=False
        )

        total_loss = 0.0
        num_batches = 0

        for batch_idx, (obs, target) in enumerate(train_loader):
            # obs: (B, T, n_obs), target: (B, T, n_gases)
            obs = obs.to(self.device)
            target = target.to(self.device)
            B, T, _ = obs.shape

            # Permute to (B, n_obs, T)
            y_seq = obs.permute(0, 2, 1)

            # Boundary state injection from targets at t=0 of this chunk (or None for unchunked)
            init_state = target[:, 0:1, :].permute(0, 2, 1) if self.inject_state else None  # (B, G, 1) or None

            self.optimizer.zero_grad()
            # Forward unrolled sequence: returns (B, m, T)
            x_pred = self.model.forward_sequence(y_seq, init_state=init_state)

            # Extract concentration predictions: (B, G, T)
            c_pred = x_pred[:, :self.num_gases, :]
            c_true = target.permute(0, 2, 1)  # (B, G, T)

            # Compute MSE loss in ppm with burn-in mask
            c_pred_ppm = c_pred * 1e6
            c_true_ppm = c_true * 1e6
            if self.burn_in_steps > 0 and T > self.burn_in_steps:
                loss = nn.functional.mse_loss(
                    c_pred_ppm[:, :, self.burn_in_steps:], c_true_ppm[:, :, self.burn_in_steps:]
                )
            else:
                loss = nn.functional.mse_loss(c_pred_ppm, c_true_ppm)

            loss.backward()

            if self.grad_clip > 0:
                grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            else:
                grad_norm = 0.0

            self.optimizer.step()

            if self.writer is not None:
                self.writer.add_scalar("Train/Loss_Step", loss.item(), self.global_step)
                if self.grad_clip > 0:
                    self.writer.add_scalar("Train/Grad_Norm", float(grad_norm), self.global_step)
            self.global_step += 1

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(1, num_batches)
        if self.writer is not None:
            self.writer.add_scalar("Train/Loss_Epoch", avg_loss, epoch)
        return avg_loss

    def evaluate(self, dataset, burn_in_sec=10.0):
        """
        Evaluates model on validation/test dataset.
        Returns:
        - rmse_full: numpy array of shape (G,) in ppm
        - rmse_burn: numpy array of shape (G,) in ppm (post burn-in)
        """
        self.model.eval()
        val_loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        all_preds = []
        all_trues = []
        dt = dataset.dt
        burn_steps = int(burn_in_sec / dt)

        with torch.no_grad():
            for obs, target in val_loader:
                obs = obs.to(self.device)
                target = target.to(self.device)
                y_seq = obs.permute(0, 2, 1)

                init_state = target[:, 0:1, :].permute(0, 2, 1) if self.inject_state else None
                x_pred = self.model.forward_sequence(y_seq, init_state=init_state)

                c_pred = x_pred[:, :self.num_gases, :].permute(0, 2, 1)  # (B, T, G)
                all_preds.append(c_pred.cpu().numpy())
                all_trues.append(target.cpu().numpy())

        preds = np.concatenate(all_preds, axis=0)  # (N, T, G)
        trues = np.concatenate(all_trues, axis=0)  # (N, T, G)

        # Full sequence RMSE in ppm
        rmse_full = np.sqrt(np.mean((trues - preds) ** 2, axis=(0, 1))) * 1e6

        # Burn-in RMSE in ppm
        if burn_steps < trues.shape[1]:
            rmse_burn = np.sqrt(np.mean((trues[:, burn_steps:] - preds[:, burn_steps:]) ** 2, axis=(0, 1))) * 1e6
        else:
            rmse_burn = rmse_full

        return rmse_full, rmse_burn

    def fit(self, n_epochs=30, checkpoint_path=None, verbose=True):
        """
        Executes full training loop for OKF.
        :param n_epochs: int, number of training epochs
        :param checkpoint_path: str, optional path to save best model checkpoint
        :param verbose: bool, print progress
        :return: dict containing training and validation loss history
        """
        best_val_rmse = float("inf")
        history = {"train_loss": [], "val_rmse_g1": [], "val_rmse_g2": []}

        if checkpoint_path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)

        # Log initial validation baseline and covariances at Epoch 0
        if self.writer is not None:
            val_full_0, val_burn_0 = self.evaluate(self.val_dataset)
            mean_val_0 = float(np.mean(val_burn_0))
            self.writer.add_scalar("Val/RMSE_PostBurnin_ppm/Mean", mean_val_0, 0)
            self.writer.add_scalar("Val/RMSE_PostBurnin_ppm/Gas1", float(val_burn_0[0]), 0)
            self.writer.add_scalar("Val/RMSE_PostBurnin_ppm/Gas2", float(val_burn_0[1]), 0)
            self.writer.add_scalar("Val/RMSE_Full_ppm/Mean", float(np.mean(val_full_0)), 0)
            self.writer.add_scalar("Val/RMSE_Full_ppm/Gas1", float(val_full_0[0]), 0)
            self.writer.add_scalar("Val/RMSE_Full_ppm/Gas2", float(val_full_0[1]), 0)
            self.writer.add_scalar("Optimization/Learning_Rate", float(self.optimizer.param_groups[0]["lr"]), 0)

            with torch.no_grad():
                Q_mat = self.model.get_Q()
                R_mat = self.model.get_R()
                self.writer.add_scalar("Covariances/Q_Gas1_Var", float(Q_mat[0, 0].item()), 0)
                self.writer.add_scalar("Covariances/Q_Gas2_Var", float(Q_mat[1, 1].item()), 0)
                self.writer.add_scalar("Covariances/R_MOS_Mean_Var", float(torch.mean(torch.diag(R_mat)[:self.model.num_mos]).item()), 0)
                if self.model.include_pid:
                    self.writer.add_scalar("Covariances/R_PID_Var", float(torch.mean(torch.diag(R_mat)[self.model.num_mos:]).item()), 0)
            self.writer.flush()

        for epoch in range(1, n_epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch(epoch)
            val_full, val_burn = self.evaluate(self.val_dataset)
            mean_val_rmse = np.mean(val_burn)

            self.scheduler.step(mean_val_rmse)

            history["train_loss"].append(train_loss)
            history["val_rmse_g1"].append(float(val_burn[0]))
            history["val_rmse_g2"].append(float(val_burn[1]))

            # Log epoch metrics to TensorBoard
            if self.writer is not None:
                self.writer.add_scalar("Val/RMSE_PostBurnin_ppm/Mean", float(mean_val_rmse), epoch)
                self.writer.add_scalar("Val/RMSE_PostBurnin_ppm/Gas1", float(val_burn[0]), epoch)
                self.writer.add_scalar("Val/RMSE_PostBurnin_ppm/Gas2", float(val_burn[1]), epoch)
                self.writer.add_scalar("Val/RMSE_Full_ppm/Mean", float(np.mean(val_full)), epoch)
                self.writer.add_scalar("Val/RMSE_Full_ppm/Gas1", float(val_full[0]), epoch)
                self.writer.add_scalar("Val/RMSE_Full_ppm/Gas2", float(val_full[1]), epoch)
                self.writer.add_scalar("Optimization/Learning_Rate", float(self.optimizer.param_groups[0]["lr"]), epoch)
                self.writer.add_scalar("Optimization/Best_Val_RMSE_ppm", float(min(best_val_rmse, mean_val_rmse)), epoch)

                with torch.no_grad():
                    Q_mat = self.model.get_Q()
                    R_mat = self.model.get_R()
                    self.writer.add_scalar("Covariances/Q_Gas1_Var", float(Q_mat[0, 0].item()), epoch)
                    self.writer.add_scalar("Covariances/Q_Gas2_Var", float(Q_mat[1, 1].item()), epoch)
                    self.writer.add_scalar("Covariances/R_MOS_Mean_Var", float(torch.mean(torch.diag(R_mat)[:self.model.num_mos]).item()), epoch)
                    if self.model.include_pid:
                        self.writer.add_scalar("Covariances/R_PID_Var", float(torch.mean(torch.diag(R_mat)[self.model.num_mos:]).item()), epoch)
                self.writer.flush()

            if verbose:
                gas_str = ", ".join(f"G{g+1} = {val_burn[g]:.2f} ppm" for g in range(len(val_burn)))
                print(
                    f"Epoch {epoch:02d}/{n_epochs:02d} [{time.time() - t0:.1f}s] | "
                    f"Train Loss: {train_loss:.2e} | "
                    f"Val RMSE (Post-10s): {gas_str}"
                )

            if mean_val_rmse < best_val_rmse:
                best_val_rmse = mean_val_rmse
                if checkpoint_path is not None:
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state_dict": self.model.state_dict(),
                            "optimizer_state_dict": self.optimizer.state_dict(),
                            "best_val_rmse": best_val_rmse,
                            "val_rmse_per_gas": val_burn,
                            "Q": self.model.get_Q().detach().cpu().numpy(),
                            "R": self.model.get_R().detach().cpu().numpy(),
                        },
                        checkpoint_path,
                    )
                    if verbose:
                        print(f"  --> Saved new best checkpoint to {checkpoint_path}")

        if self.writer is not None:
            self.writer.close()

        return history

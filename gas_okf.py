"""
GasOKF: Optimized Kalman Filter for Hybrid Sensor Arrays.
Implements differentiable, unrolled Kalman Filtering with trainable process noise (Q) 
and measurement noise (R) covariance matrices parameterized via Cholesky SPD decomposition.

Key features:
- Analytical Kalman equations ensuring strictly contractive closed-loop dynamics
- Differentiable Cholesky SPD log-parameterization: Q = L_Q * L_Q^T, R = L_R * L_R^T
- Joseph-form covariance updates for numerical symmetry and positive semi-definiteness
- Dynamic sensor slicing (With-PID, No-PID, arbitrary MOS subsets)
- Physical non-negativity state projection (c >= 0)
"""

import sys
import os
import torch
import torch.nn as nn
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.sensor.kalman import build_kf_matrices, build_calibrated_covariances


def encode_spd(matrix, eps=1e-12):
    """
    Encodes an SPD matrix into log-diagonal (D) and off-diagonal lower-triangular (L) parameters.
    """
    n = matrix.shape[0]
    mat_reg = matrix + eps * torch.eye(n, dtype=matrix.dtype, device=matrix.device)
    chol = torch.linalg.cholesky(mat_reg)
    D = torch.log(torch.diagonal(chol))
    tril_idx = torch.tril_indices(n, n, offset=-1)
    L = chol[tril_idx[0], tril_idx[1]]
    return D, L


def get_spd(D, L):
    """
    Reconstructs an SPD matrix from log-diagonal D and lower-triangular L:
    A = diag(exp(D)) + tril(L, -1)
    SPD = A @ A.T
    """
    n = D.shape[0]
    A = torch.zeros((n, n), dtype=D.dtype, device=D.device)
    A[torch.eye(n, dtype=torch.bool, device=D.device)] = torch.exp(D)
    tril_idx = torch.tril_indices(n, n, offset=-1)
    A[tril_idx[0], tril_idx[1]] = L
    return torch.matmul(A, A.T)


class GasOKF(nn.Module):
    def __init__(
        self,
        config,
        dt=0.05,
        mos_indices=None,
        include_pid=True,
        p0_val=1e-12,
        enforce_constraints=True,
        optimize=True,
        tie_gas_q=True,
        device="cpu",
        pid_lowpass=False,
    ):
        """
        Optimized Kalman Filter for chemical sensor arrays.
        :param config: dict, system configuration
        :param dt: float, sampling period in seconds
        :param mos_indices: list of int, active MOS indices
        :param include_pid: bool, whether PID sensor is included
        :param p0_val: float, prior covariance initialization (default: 1e-12)
        :param enforce_constraints: bool, project concentration c >= 0
        :param optimize: bool, whether Q and R parameters are trainable
        :param tie_gas_q: bool, tie concentration process noise variance across gases to prevent single-gas overfitting
        :param device: "cpu" or "cuda"
        :param pid_lowpass: bool, augment state with 1st-order low-pass filtered PID state
        """
        super().__init__()
        self.device = torch.device(device)
        self.enforce_constraints = enforce_constraints
        self.optimize = optimize
        self.tie_gas_q = tie_gas_q
        self.dt = dt
        self.p0_val = p0_val

        self.num_gases = config.get("num_gases", 2)
        mos_sensors = config.get("mos_sensors", [])
        num_mos_total = len(mos_sensors)

        if mos_indices is None:
            self.mos_indices = list(range(num_mos_total))
        else:
            self.mos_indices = list(mos_indices)
        self.num_mos = len(self.mos_indices)
        self.include_pid = include_pid
        self.pid_lowpass = bool(pid_lowpass and include_pid)

        import copy
        sub_config = copy.deepcopy(config)
        all_mos = config.get("mos_sensors", [])
        if mos_indices is not None:
            sub_config["mos_sensors"] = [all_mos[i] for i in mos_indices]
        if not self.include_pid:
            sub_config["pid_sensors"] = []

        # 1. Build analytical F and H matrices
        F_np, H_np = build_kf_matrices(sub_config, dt, pid_lowpass=self.pid_lowpass)

        self.m = F_np.shape[0]  # state dimension
        self.n = H_np.shape[0]  # measurement dimension

        # Register constant F and H buffers
        self.register_buffer("F", torch.tensor(F_np, dtype=torch.float32))
        self.register_buffer("H", torch.tensor(H_np, dtype=torch.float32))
        self.register_buffer("I_m", torch.eye(self.m, dtype=torch.float32))

        # 2. Build baseline analytical Q0 and R0 for parameter initialization with physical calibration
        Q0_np, R0_np = build_calibrated_covariances(
            sub_config, dt=dt, n_states=self.m, n_meas=self.n,
            num_gases=self.num_gases, num_mos=self.num_mos,
            include_pid=self.include_pid, q_gas_scale=0.5,
            pid_lowpass=self.pid_lowpass,
        )

        Q0_pt = torch.tensor(Q0_np, dtype=torch.float32)
        R0_pt = torch.tensor(R0_np, dtype=torch.float32)

        q_d_init, q_l_init = encode_spd(Q0_pt)
        r_d_init, r_l_init = encode_spd(R0_pt)

        # 3. Covariance parameters (Cholesky log-diagonal & off-diagonal)
        if self.optimize:
            self.Q_D = nn.Parameter(q_d_init, requires_grad=True)
            self.Q_L = nn.Parameter(q_l_init, requires_grad=True)
            self.R_D = nn.Parameter(r_d_init, requires_grad=True)
            self.R_L = nn.Parameter(r_l_init, requires_grad=True)
        else:
            self.register_buffer("Q_D", q_d_init)
            self.register_buffer("Q_L", q_l_init)
            self.register_buffer("R_D", r_d_init)
            self.register_buffer("R_L", r_l_init)

        self.to(self.device)

    def get_Q(self):
        """
        Reconstructs the current process noise covariance matrix Q (m x m)
        with physical bounds and optional gas process noise tying.
        """
        if self.tie_gas_q and self.num_gases > 1:
            mean_gas_d = torch.mean(self.Q_D[:self.num_gases])
            D = self.Q_D.clone()
            for g in range(self.num_gases):
                D[g] = mean_gas_d
        else:
            D = self.Q_D

        clamped_D = torch.clamp(D, min=-22.0, max=-8.0)
        clamped_L = torch.clamp(self.Q_L, min=-1e-4, max=1e-4)
        return get_spd(clamped_D, clamped_L)

    def get_R(self):
        """
        Reconstructs the current measurement noise covariance matrix R (n x n)
        with physical bounds.
        """
        clamped_D = torch.clamp(self.R_D, min=-16.0, max=-3.0)
        clamped_L = torch.clamp(self.R_L, min=-1e-4, max=1e-4)
        return get_spd(clamped_D, clamped_L)

    def predict(self, x, P, Q):
        """
        Batched Kalman prediction step.
        :param x: posterior state of shape (B, m, 1)
        :param P: posterior covariance of shape (B, m, m)
        :param Q: process noise covariance of shape (m, m)
        :return: (x_prior, P_prior)
        """
        # x_prior = F @ x  (B, m, 1)
        x_prior = torch.matmul(self.F.unsqueeze(0), x)
        # P_prior = F @ P @ F^T + Q  (B, m, m)
        FP = torch.matmul(self.F.unsqueeze(0), P)
        P_prior = torch.matmul(FP, self.F.T.unsqueeze(0)) + Q.unsqueeze(0)
        return x_prior, P_prior

    def update(self, x_prior, P_prior, y, R, return_diagnostics=False):
        """
        Batched Kalman update step with Joseph-form covariance update.
        :param x_prior: prior state of shape (B, m, 1)
        :param P_prior: prior covariance of shape (B, m, m)
        :param y: observation of shape (B, n, 1)
        :param R: measurement noise covariance of shape (n, n)
        :param return_diagnostics: bool, whether to return predicted observation and innovation
        :return: (x_post, P_post) or (x_post, P_post, y_pred, v)
        """
        B = x_prior.shape[0]

        # Innovation: v = y - H @ x_prior  (B, n, 1)
        y_pred = torch.matmul(self.H.unsqueeze(0), x_prior)
        v = y - y_pred

        # Innovation covariance: S = H @ P_prior @ H^T + R  (B, n, n)
        HP = torch.matmul(self.H.unsqueeze(0), P_prior)
        S = torch.matmul(HP, self.H.T.unsqueeze(0)) + R.unsqueeze(0)

        # Kalman Gain: K = P_prior @ H^T @ S^{-1}  (B, m, n)
        # Numerically solved via torch.linalg.solve: S @ K^T = H @ P_prior
        # => K^T = solve(S, H @ P_prior)
        HP_t = HP  # (B, n, m)
        K_T = torch.linalg.solve(S, HP_t)  # (B, n, m)
        K = K_T.permute(0, 2, 1)  # (B, m, n)

        # Posterior state: x_post = x_prior + K @ v  (B, m, 1)
        x_post = x_prior + torch.matmul(K, v)

        # Enforce physical non-negativity constraint on gas concentrations
        if self.enforce_constraints:
            c_clamped = torch.clamp(x_post[:, :self.num_gases, :], min=0.0)
            if self.m > self.num_gases:
                occ_end = self.num_gases + self.num_mos * self.num_gases
                r_clamped = torch.clamp(x_post[:, self.num_gases:occ_end, :], min=0.0, max=1.0)
                if self.pid_lowpass:
                    pid_clamped = torch.clamp(x_post[:, occ_end:, :], min=0.0)
                    x_post = torch.cat([c_clamped, r_clamped, pid_clamped], dim=1)
                else:
                    x_post = torch.cat([c_clamped, r_clamped], dim=1)
            else:
                x_post = c_clamped

        # Joseph form covariance update for guaranteed positive semi-definiteness:
        # P_post = (I - K @ H) @ P_prior @ (I - K @ H)^T + K @ R @ K^T
        I_KH = self.I_m.unsqueeze(0) - torch.matmul(K, self.H.unsqueeze(0))
        IKH_P = torch.matmul(I_KH, P_prior)
        P_term1 = torch.matmul(IKH_P, I_KH.permute(0, 2, 1))

        KR = torch.matmul(K, R.unsqueeze(0))
        P_term2 = torch.matmul(KR, K.permute(0, 2, 1))

        P_post = P_term1 + P_term2
        # Ensure exact matrix symmetry
        P_post = 0.5 * (P_post + P_post.permute(0, 2, 1))

        if return_diagnostics:
            return x_post, P_post, y_pred.squeeze(-1), v.squeeze(-1)
        return x_post, P_post

    def forward_sequence(self, y_seq, init_state=None, P0=None):
        """
        Runs unrolled OKF filtering over an entire trajectory or chunk.
        :param y_seq: torch.Tensor of shape (B, n, T) or (B, T, n)
        :param init_state: optional initial state tensor of shape (B, m, 1) or (B, m)
        :param P0: optional initial covariance tensor of shape (B, m, m) or (m, m)
        :return: state_traj: torch.Tensor of shape (B, m, T)
        """
        # Ensure shape (B, n, T)
        if y_seq.shape[1] != self.n and y_seq.shape[2] == self.n:
            y_seq = y_seq.permute(0, 2, 1)

        B, n, T = y_seq.shape

        # Initialize state estimate x0
        if init_state is None:
            x_curr = torch.zeros((B, self.m, 1), device=self.device, dtype=torch.float32)
        elif init_state.dim() == 2:
            x_curr = init_state.unsqueeze(-1).to(self.device)
        else:
            x_curr = init_state.to(self.device)

        if x_curr.shape[1] == self.num_gases and self.m > self.num_gases:
            full_init = torch.zeros((B, self.m, 1), device=self.device, dtype=torch.float32)
            full_init[:, :self.num_gases, :] = x_curr
            x_curr = full_init

        # Initialize covariance estimate P0
        if P0 is None:
            P_curr = self.I_m.unsqueeze(0).repeat(B, 1, 1) * float(self.p0_val)
        elif P0.dim() == 2:
            P_curr = P0.unsqueeze(0).repeat(B, 1, 1).to(self.device)
        else:
            P_curr = P0.to(self.device)

        # Get current differentiable covariance matrices
        Q = self.get_Q()
        R = self.get_R()

        traj_steps = []
        for t in range(T):
            y_t = y_seq[:, :, t:t + 1]  # (B, n, 1)
            x_prior, P_prior = self.predict(x_curr, P_curr, Q)
            x_post, P_post = self.update(x_prior, P_prior, y_t, R)

            traj_steps.append(x_post)
            x_curr = x_post
            P_curr = P_post

        state_traj = torch.cat(traj_steps, dim=-1)  # (B, m, T)
        return state_traj

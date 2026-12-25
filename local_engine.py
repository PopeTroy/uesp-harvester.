import os
import shutil
import time
import json
import copy
import math
from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np


# ==========================================
# 1. LOCAL FILESYSTEM & EPHEMERAL CLONE STATE
# ==========================================
class LocalFileSystem:
    """Provides local file operations without cloud reliance."""

    @staticmethod
    def mkdir(folder_path, quiet=False):
        os.makedirs(folder_path, exist_ok=True)
        if not quiet:
            print(f"📁 Created directory: {folder_path}")

    @staticmethod
    def write(file_path, content, quiet=False):
        folder = os.path.dirname(file_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        if not quiet:
            print(f"📝 Written to: {file_path}")

    @staticmethod
    def read(file_path):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    @staticmethod
    def delete(path, quiet=False):
        if os.path.isdir(path):
            shutil.rmtree(path)
            if not quiet:
                print(f"🗑️ Deleted directory: {path}")
        elif os.path.exists(path):
            os.remove(path)
            if not quiet:
                print(f"🗑️ Deleted file: {path}")

    @staticmethod
    def stat(path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Path not found: {path}")
        info = os.stat(path)
        return {
            "size_bytes": info.st_size,
            "created_time": time.ctime(info.st_ctime),
            "modified_time": time.ctime(info.st_mtime),
            "is_directory": os.path.isdir(path),
        }

    @staticmethod
    def copy(src_path, dest_path, quiet=False):
        if os.path.isdir(src_path):
            shutil.copytree(src_path, dest_path, dirs_exist_ok=True)
        else:
            shutil.copy2(src_path, dest_path)
        if not quiet:
            print(f"📋 Copied: {src_path} ➔ {dest_path}")

    @staticmethod
    def paste(src_path, dest_folder, quiet=False):
        os.makedirs(dest_folder, exist_ok=True)
        dest_path = os.path.join(dest_folder, os.path.basename(src_path))
        LocalFileSystem.copy(src_path, dest_path, quiet=quiet)


class ShadowCloneMemory:
    """Copy-on-Write ephemeral state manager for Kage Bunshin parallel branches."""

    def __init__(self, root_state: dict):
        self.root_state = copy.deepcopy(root_state)
        self.active_clones = {}

    def fork_clone(self, clone_id: str, persona_bias: float = 0.0) -> dict:
        forked = copy.deepcopy(self.root_state)
        forked["clone_id"] = clone_id
        forked["persona_bias"] = persona_bias
        self.active_clones[clone_id] = forked
        return forked

    def verify_and_resolve(self, clone_id: str, draft_score: float, critic_reject_prob: float, tau: float = 0.35) -> bool:
        if clone_id not in self.active_clones:
            return False
        if draft_score > 0.5 and critic_reject_prob < tau:
            accepted_branch = self.active_clones.pop(clone_id)
            self.root_state.update(accepted_branch)
            self.dispel_all()
            return True
        del self.active_clones[clone_id]
        return False

    def dispel_all(self):
        self.active_clones.clear()


# ==========================================
# 2. DIGITAL IMAGE PROCESSING (DIP) CORE
# ==========================================
class LocalDIPCore:
    """Executes array-based Digital Image Processing locally."""

    @staticmethod
    def apply_contrast_stretching(image_matrix):
        min_val, max_val = np.min(image_matrix), np.max(image_matrix)
        if max_val == min_val:
            return image_matrix
        stretched = ((image_matrix - min_val) / (max_val - min_val)) * 255.0
        return stretched.astype(np.uint8)

    @staticmethod
    def compute_edge_density(image_matrix):
        dx = np.abs(np.diff(image_matrix, axis=1))
        return float(np.mean(dx))


# ==========================================
# 3. TEACHER-STUDENT DISTILLATION MODULE
# ==========================================
class TeacherStudentDistillation:
    """Distills heavy NIM Teacher outputs into lightweight local Student parameters."""

    def __init__(self, storage_path, temperature=2.0):
        self.storage_path = storage_path
        self.temperature = temperature
        self.fs = LocalFileSystem()
        self.student_weights = np.array([0.5, 0.1], dtype=np.float32)

    def teacher_policy(self, current_speed, target_speed):
        error = target_speed - current_speed
        return float(np.tanh(error / self.temperature) * 15.0)

    def predict_student(self, current_speed, target_speed):
        inputs = np.array([target_speed - current_speed, current_speed / 100.0], dtype=np.float32)
        return float(np.dot(self.student_weights, inputs))

    def train_step(self, current_speed, target_speed, lr=0.01):
        teacher_out = self.teacher_policy(current_speed, target_speed)
        student_out = self.predict_student(current_speed, target_speed)
        loss = (student_out - teacher_out) ** 2
        grad = 2.0 * (student_out - teacher_out)
        inputs = np.array([target_speed - current_speed, current_speed / 100.0], dtype=np.float32)
        self.student_weights -= lr * grad * inputs
        return teacher_out, student_out, float(loss)

    def save_distillation_state(self, step, teacher_out, student_out, loss, quiet=True):
        data = {
            "step": step,
            "timestamp": time.time(),
            "student_weights": self.student_weights.tolist(),
            "teacher_output": teacher_out,
            "student_output": student_out,
            "distillation_loss": loss,
        }
        self.fs.write(self.storage_path, json.dumps(data, indent=2), quiet=quiet)


# ==========================================
# 4. PID CONTROLLER & ML ADAPTER
# ==========================================
class PIDController:
    """Discrete PID controller ensuring bounded, smooth policy execution."""

    def __init__(self, Kp=0.8, Ki=0.15, Kd=0.05, max_accel=10.0):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.max_accel = max_accel
        self.integral = 0.0
        self.prev_error = 0.0

    def compute(self, setpoint, measured_value, dt=0.1):
        error = setpoint - measured_value
        self.integral = float(np.clip(self.integral + error * dt, -20.0, 20.0))
        derivative = (error - self.prev_error) / dt if dt > 0 else 0.0
        output = np.clip(
            (self.Kp * error) + (self.Ki * self.integral) + (self.Kd * derivative),
            -self.max_accel,
            self.max_accel,
        )
        self.prev_error = error
        return float(output)


class LocalMLAdapter:
    """Simple stochastic gradient update model to auto-tune PID gains."""

    def __init__(self, lr=0.001):
        self.lr = lr

    def tune_pid(self, pid_instance, tracking_error):
        pid_instance.Kp = float(np.clip(pid_instance.Kp + self.lr * abs(tracking_error), 0.1, 3.0))


# ==========================================
# 5. UGPE & LDOW EQUATION ENGINE (MOVED FROM HARVESTER)
# ==========================================
def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


@dataclass
class EngineConfig:
    eps: float = 1e-6
    k_scaling: float = 0.666
    g_gravity: float = 9.80665
    d_crit: float = 6.66
    max_dim: int = 6

    p_cool_max: float = 100.0
    gamma_max: float = 1.0
    c_ctl_max: float = 50.0
    w_cool: float = 0.4
    w_gamma: float = 0.4
    w_ctl: float = 0.2

    n_bridge: int = 144_000
    lambda_omega: float = 0.25
    dynamic_horizon: bool = True
    horizon_steps: int = 100
    omega_dither: float = 2.0 * math.pi
    beta_dither: float = 0.0666
    gamma_prce: float = 0.666
    delta_prce: float = 0.25
    lambda_tti: float = 0.15
    mu_tti: float = 0.10
    eta_flux: float = 0.20
    theta_flux: float = 0.05

    f_ref: float = 100.0
    p_ref: float = 50.0
    gamma_n: float = 0.5
    beta_n: float = 0.3

    lambda_cosmo: float = 0.01
    kappa_e: float = 1.0
    s_scale: float = 10.0
    alpha_e: float = 0.5

    r_ref: float = 10.0
    beta_q: float = 0.6
    beta_phi: float = 0.4
    w_kappa: float = 0.5
    eta_q: float = 0.35
    cq_gamma_scale: float = 0.99

    tau_ugpe: float = 0.45
    delta_max: float = 0.75
    drift_tot_min: float = 0.01
    lambda_n_drift: float = 0.2
    lambda_k_drift: float = 0.25
    alpha_base: float = 0.65
    alpha_drift_cap: float = 1.2
    alpha_collapse_cap: float = 1.5
    mu_kappa: float = 0.4


@dataclass
class SystemTelemetry:
    nodes: float
    protocols: float
    filters: float
    time_space_eff: float
    bottlenecks: float
    corruption: float
    p_cool: float
    decoherence_gamma: float
    c_ctl: float
    logos_sum: float
    resistance_sum: float
    church_factor: float
    t_decay: float
    s_frag: float
    uesp: float
    prce: float
    friction_bd: float
    tti: float
    delta_sr: float
    tau_horizon: float = 1.0
    m_eff: float = 1.0
    m_nominal: float = 1.0
    f_drive: float = 10.0
    f_drag: float = 2.0
    grad_v_pot: float = 1.0
    velocity: float = 1.5
    ricci_scalar_e: float = 0.5
    trace_stress_energy: float = 0.48
    ricci_scalar_q: float = 1.2
    gamma_phase: float = 0.15
    state_vec: List[float] = field(default_factory=lambda: [0.6, 0.5, 0.4, 0.7])
    target_vec: List[float] = field(default_factory=lambda: [0.9, 0.9, 0.9, 0.9])
    base_drift: float = 0.2


@dataclass
class StepDiagnostics:
    shi_curv: float
    symbolic_drive: float
    sovereign_outcome: float
    phi_newton: float
    phi_einstein: float
    kappa_q: float
    c_q: float
    g_ugpe_full: float
    drift_tot: float
    overwrite_triggered: bool
    gain_mode: str
    alpha_drift: float
    alpha_collapse: float
    alpha_eff: float
    projection_distance: float
    effective_m_eff: float
    next_state: List[float]


class UGPELDOWEngine:
    def __init__(self, config: EngineConfig | None = None) -> None:
        self.cfg = config or EngineConfig()

    def validate_and_enforce_vector_invariants(self, state_vec: List[float], target_vec: List[float]) -> Tuple[List[float], List[float]]:
        c = self.cfg
        if not state_vec or not target_vec or len(state_vec) != len(target_vec):
            raise ValueError("Invalid state/target vectors.")
        dim = len(state_vec)
        if dim > c.max_dim or float(dim) >= c.d_crit:
            raise ValueError(f"Dimension D={dim} violates cap.")
        return (
            [max(0.0, min(1.0, float(x))) for x in state_vec],
            [max(0.0, min(1.0, float(x))) for x in target_vec],
        )

    def project_pi_apex(self, vec: List[float]) -> Tuple[List[float], float]:
        arr = np.asarray(vec, dtype=np.float64)
        proj = np.clip(arr, 0.0, 1.0)
        return proj.tolist(), float(np.linalg.norm(arr - proj))

    def compute_thermodynamic_penalty(self, tel: SystemTelemetry) -> Tuple[float, float]:
        c = self.cfg
        r_cool = max(0.0, tel.p_cool) / (c.p_cool_max + c.eps)
        r_gamma = max(0.0, tel.decoherence_gamma) / (c.gamma_max + c.eps)
        r_ctl = max(0.0, tel.c_ctl) / (c.c_ctl_max + c.eps)
        psi_therm = c.w_cool * r_cool + c.w_gamma * r_gamma + c.w_ctl * r_ctl
        gamma_safe = max(0.0, min(1.0, 1.0 - 0.5 * max(0.0, max(r_cool, r_gamma, r_ctl) - 0.5)))
        return psi_therm, gamma_safe

    def compute_symbolic_synthesis(self, tel: SystemTelemetry) -> float:
        c = self.cfg
        ratio_1 = tel.logos_sum / (abs(tel.resistance_sum) + c.eps)
        ratio_2 = tel.church_factor / (abs(tel.t_decay * tel.s_frag) + c.eps)
        return max(0.0, ratio_1 * ratio_2)

    def compute_sovereign_outcome(self, tel: SystemTelemetry, steps: int | None = None) -> float:
        c = self.cfg
        tau = max(0.0, tel.tau_horizon)
        if tau == 0.0:
            return 0.0
        n_steps = max(1, int(steps if steps is not None else c.horizon_steps))
        du = tau / n_steps
        u = np.arange(n_steps + 1, dtype=np.float64) * du

        uesp_u = np.clip(max(c.eps, tel.uesp) + np.cumsum(np.full(n_steps + 1, du)) * 0.0, c.eps, 10.0)
        prce_u = np.full(n_steps + 1, max(0.0, tel.prce), dtype=np.float64)
        tti_u = np.full(n_steps + 1, max(c.eps, tel.tti), dtype=np.float64)
        delta_sr_u = np.full(n_steps + 1, max(c.eps, tel.delta_sr), dtype=np.float64)
        bd_u = np.full(n_steps + 1, max(0.05, tel.friction_bd), dtype=np.float64)

        if c.dynamic_horizon and n_steps > 0:
            cur_u, cur_p, cur_bd = max(c.eps, tel.uesp), max(0.0, tel.prce), max(0.05, tel.friction_bd)
            for i in range(n_steps):
                d_uesp = -c.beta_dither * cur_u * (1.0 - cur_u) + c.beta_dither * math.sin(c.omega_dither * u[i])
                d_prce = -c.gamma_prce * cur_p + c.delta_prce * cur_u * tel.tti
                cur_u = max(c.eps, min(10.0, cur_u + du * d_uesp))
                cur_p = max(0.0, min(10.0, cur_p + du * d_prce))
                cur_tti = max(c.eps, tel.tti * math.exp(-c.lambda_tti * u[i + 1]) + c.mu_tti * delta_sr_u[i] * u[i + 1])
                cur_dsr = max(c.eps, c.eta_flux * (d_uesp ** 2) + c.theta_flux * c.g_gravity * c.k_scaling)
                eff_dim = min(c.d_crit - c.eps, 3.0 + c.k_scaling * math.log1p(max(0.0, cur_tti * u[i + 1])))
                cur_bd = max(0.05, min(tel.friction_bd, c.d_crit - eff_dim))
                uesp_u[i + 1], prce_u[i + 1], tti_u[i + 1], delta_sr_u[i + 1], bd_u[i + 1] = (
                    cur_u, cur_p, cur_tti, cur_dsr, cur_bd
                )

        mod = 1.0 + 0.05 * np.sin(math.pi * u / (tau + c.eps))
        vals = ((uesp_u * prce_u * mod) / (np.abs(bd_u + (1.0 - tti_u)) + c.eps)) * (c.n_bridge / (np.abs(delta_sr_u) + c.eps))
        weights = np.ones(n_steps + 1, dtype=np.float64)
        weights[0] = weights[-1] = 0.5
        return float(np.sum(weights * vals * du))

    def compute_newton_stage(self, tel: SystemTelemetry) -> Tuple[float, float, float]:
        c = self.cfg
        m_nom = tel.m_nominal if (math.isfinite(tel.m_nominal) and tel.m_nominal > c.eps) else 1.0
        m_active = tel.m_eff if (math.isfinite(tel.m_eff) and tel.m_eff > c.eps) else m_nom
        f_net = tel.f_drive - tel.f_drag - tel.grad_v_pot
        accel_mag = abs(f_net) / (m_active + c.eps)
        p_diss = abs(tel.f_drag * tel.velocity)
        norm_f = (abs(f_net) / (c.f_ref + c.eps)) * (m_nom / (m_active + c.eps))
        norm_p = p_diss / (c.p_ref + c.eps)
        phi_newton = 1.0 / (1.0 + c.gamma_n * (norm_f + 0.1 * accel_mag / (c.g_gravity + c.eps)) + c.beta_n * norm_p)
        return phi_newton, norm_f, m_active

    def compute_einstein_stage(self, tel: SystemTelemetry) -> float:
        c = self.cfg
        residual = abs(tel.ricci_scalar_e + c.lambda_cosmo - c.kappa_e * tel.trace_stress_energy)
        return math.exp(-c.alpha_e * (residual / (c.s_scale + c.eps)))

    def compute_quantum_curvature_stage(self, tel: SystemTelemetry) -> Tuple[float, float]:
        c = self.cfg
        kappa_q = math.tanh(c.beta_q * (tel.ricci_scalar_q / (c.r_ref + c.eps)) + c.beta_phi * tel.gamma_phase)
        c_q = 1.0 + (c.k_scaling * c.cq_gamma_scale) * math.tanh(c.eta_q * kappa_q)
        return kappa_q, c_q

    def compute_bifurcated_gains(self, g_ugpe_full, drift_tot, phi_newton, phi_einstein, gamma_safe, kappa_q):
        c = self.cfg
        drift_breach = drift_tot > c.delta_max
        health_collapse = g_ugpe_full < c.tau_ugpe
        alpha_drift = min(c.alpha_drift_cap, c.k_scaling * (drift_tot / (c.delta_max + c.eps)) * math.sqrt(max(0.0, g_ugpe_full)))
        drift_floor = max(c.drift_tot_min, abs(drift_tot))
        alpha_collapse = min(
            c.alpha_collapse_cap,
            c.k_scaling * max(0.0, 1.0 - (g_ugpe_full / (c.tau_ugpe + c.eps))) * (c.delta_max / (drift_floor + c.eps)),
        )

        if drift_breach and health_collapse:
            mode, raw_gain = "CRISIS_CONVERGENCE", max(alpha_drift, alpha_collapse)
        elif drift_breach:
            mode, raw_gain = "DRIFT_SUPPRESSION", alpha_drift
        elif health_collapse:
            mode, raw_gain = "COLLAPSE_MITIGATION", alpha_collapse
        else:
            mode, raw_gain = "STANDBY", 0.0

        damping = gamma_safe * phi_newton * phi_einstein * max(0.0, 1.0 - c.mu_kappa * abs(kappa_q))
        alpha_eff = max(0.0, min(1.0, raw_gain * damping))
        return mode, alpha_drift, alpha_collapse, alpha_eff

    def step(self, tel: SystemTelemetry) -> StepDiagnostics:
        c = self.cfg
        state_in, target_in = self.validate_and_enforce_vector_invariants(tel.state_vec, tel.target_vec)
        projected_target, proj_dist = self.project_pi_apex(target_in)
        psi_therm, gamma_safe = self.compute_thermodynamic_penalty(tel)
        a_sym = self.compute_symbolic_synthesis(tel)
        s_omega = self.compute_sovereign_outcome(tel)
        phi_newton, norm_f, m_active = self.compute_newton_stage(tel)
        phi_einstein = self.compute_einstein_stage(tel)
        kappa_q, c_q = self.compute_quantum_curvature_stage(tel)

        shi_curv = (tel.nodes * tel.protocols * tel.filters * tel.time_space_eff) / (
            1.0 + (tel.bottlenecks * tel.corruption) + psi_therm + c.w_kappa * abs(kappa_q) + c.eps
        )
        g_ugpe_full = (
            shi_curv
            * sigmoid(math.log(a_sym + c.eps))
            * (1.0 + c.lambda_omega * math.tanh(s_omega))
            * phi_newton
            * phi_einstein
            * c_q
        )
        drift_tot = tel.base_drift + c.lambda_n_drift * norm_f + c.lambda_k_drift * abs(kappa_q)
        mode, alpha_drift, alpha_collapse, alpha_eff = self.compute_bifurcated_gains(
            g_ugpe_full, drift_tot, phi_newton, phi_einstein, gamma_safe, kappa_q
        )
        trigger = mode != "STANDBY"
        blend = alpha_eff if trigger else 0.05
        next_state, _ = self.project_pi_apex([(1.0 - blend) * s + blend * t for s, t in zip(state_in, projected_target)])

        return StepDiagnostics(
            shi_curv=shi_curv, symbolic_drive=a_sym, sovereign_outcome=s_omega,
            phi_newton=phi_newton, phi_einstein=phi_einstein, kappa_q=kappa_q, c_q=c_q,
            g_ugpe_full=g_ugpe_full, drift_tot=drift_tot, overwrite_triggered=trigger,
            gain_mode=mode, alpha_drift=alpha_drift, alpha_collapse=alpha_collapse,
            alpha_eff=alpha_eff, projection_distance=proj_dist, effective_m_eff=m_active,
            next_state=next_state,
        )


class UnifiedHeuristicEngine:
    def __init__(self, goal_vector, covariance_matrix, target_distribution, k_constant=0.666, max_threshold=12.0):
        self.goal = np.asarray(goal_vector, dtype=np.float64)
        self.sigma = np.asarray(covariance_matrix, dtype=np.float64)
        self.sigma_inv = np.linalg.inv(self.sigma + np.eye(self.sigma.shape[0]) * 1e-5)
        self.q_dist = np.asarray(target_distribution, dtype=np.float64)
        self.q_dist /= np.sum(self.q_dist)
        self.k = float(k_constant)
        self.d_crit = self.k * float(max_threshold)

    def evaluate_swarm_batch(self, states: np.ndarray, distributions: np.ndarray) -> Tuple[int, int, list]:
        diffs = self.goal - states
        h_euc = np.linalg.norm(diffs, axis=1)
        h_mah = np.sqrt(np.maximum(0.0, np.einsum("ni,ij,nj->n", diffs, self.sigma_inv, diffs)))

        p = np.clip(distributions / np.maximum(np.sum(distributions, axis=1, keepdims=True), 1e-10), 1e-10, 1.0)
        q = np.clip(self.q_dist, 1e-10, 1.0)
        h_kl = np.sum(p * np.log(p / q), axis=1)

        scores = self.k * ((0.35 * h_euc) + (0.45 * h_mah) + (0.20 * h_kl))
        poof_mask = (scores > self.d_crit) | ~np.isfinite(scores)
        poofed = int(np.sum(poof_mask))
        survived = int(len(scores) - poofed)

        dispelled = []
        for idx in np.flatnonzero(poof_mask)[:5]:
            score_val = float(scores[idx])
            dispelled.append({
                "name": f"Clone_{int(idx) + 1}_Heuristic",
                "lens": "Unified Heuristic Stress Divergence",
                "confidence": max(0.5, 1.0 - score_val / 20.0) if np.isfinite(score_val) else 0.5,
                "critic": score_val,
            })
        return survived, poofed, dispelled

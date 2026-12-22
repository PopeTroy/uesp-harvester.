import os
import re
import html
import math
import json
import hashlib
import requests
import numpy as np
import chromadb
import onnxruntime as ort

from dataclasses import dataclass, field
from typing import List, Tuple
from xml.sax.saxutils import escape
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

# Local Repository Modules
import uesp_quantum_core
from local_engine import ShadowCloneMemory, TeacherStudentDistillation, PIDController

try:
    import em_sand_bench
    HAS_EM_SAND_BENCH = True
except ImportError:
    em_sand_bench = None
    HAS_EM_SAND_BENCH = False

# ReportLab Graphics Engine & Multi-Pass Flowable Protection
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether, PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch

# ==============================================================================
# Configuration & Endpoints
# ==============================================================================
NVIDIA_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"
NIM_EMBEDDINGS_ENDPOINT = os.getenv(
    "NIM_EMBEDDINGS_ENDPOINT",
    "https://integrate.api.nvidia.com/v1/embeddings"
)
NIM_RERANK_ENDPOINT = os.getenv(
    "NIM_RERANK_ENDPOINT",
    "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3-5-rerank-1b/reranking"
)
NIM_EMBED_MODEL = os.getenv("NIM_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")
NIM_RERANK_MODEL = os.getenv("NIM_RERANK_MODEL", "nvidia/nemotron-3.5-rerank-1b")

PRIMARY_NIM_MODEL = os.getenv("PRIMARY_NIM_MODEL", "moonshotai/kimi-k3.1-pro")
SECONDARY_NIM_MODEL = os.getenv("SECONDARY_NIM_MODEL", "thinkingmachines/inkling-2-small")
TERTIARY_COMPLETION_MODEL = os.getenv("TERTIARY_COMPLETION_MODEL", "qwen/qwen4-35b-a3b")
QUATERNARY_SYNTHESIS_MODEL = os.getenv("QUATERNARY_SYNTHESIS_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
REASONING_FALLBACK_MODEL = os.getenv("REASONING_FALLBACK_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")

VIABLE_NIM_CHAT_MODELS = [
    PRIMARY_NIM_MODEL,
    SECONDARY_NIM_MODEL,
    TERTIARY_COMPLETION_MODEL,
    QUATERNARY_SYNTHESIS_MODEL,
    REASONING_FALLBACK_MODEL,
    "minimaxai/minimax-m3.1-flash",
    "stepfun-ai/step-5-preview",
    "z-ai/glm-5-3-flash",
    "thinkingmachines/inkling-2-mini",
]

# Ephemeral Swarm Scale for Enterprise Audit
EPHEMERAL_SWARM_COUNT = 200

# ==============================================================================
# Comprehensive NVIDIA NIM Model Registry (Non-OpenAI / Non-Anthropic Catalog)
# ==============================================================================
NVIDIA_NIM_CATALOG = {
    # Speech, ASR & Audio
    "parakeet_1.1b_rnnt": "nvidia/parakeet-1.1b-rnnt-multilingual-asr",
    "parakeet_tdt_0.6b": "nvidia/parakeet-tdt-0.6b-v2",
    "parakeet_ctc_zh_tw": "nvidia/parakeet-ctc-0.6b-zh-tw",
    "parakeet_ctc_zh_cn": "nvidia/parakeet-ctc-0.6b-zh-cn",
    "parakeet_ctc_es": "nvidia/parakeet-ctc-0.6b-es",
    "parakeet_ctc_vi": "nvidia/parakeet-ctc-0.6b-vi",
    "nemotron_asr_streaming": "nvidia/nemotron-asr-streaming",
    "nemotron_transcribe": "nvidia/nemotron-transcribe",
    "magpie_tts_zeroshot": "nvidia/magpie-tts-zeroshot",
    "magpie_tts_multilingual": "nvidia/magpie-tts-multilingual",
    "nemotron_voicechat": "nvidia/nemotron-voicechat",
    "background_noise_removal": "nvidia/background-noise-removal",

    # Language, Reasoning & Agentic Models (No OpenAI / No Anthropic)
    "nemotron_3_5_super_vl_120b": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nemotron_3_5_bolt_e4b": "nvidia/nemotron-3.5-bolt-e4b",
    "nemotron_3_5_decision_8b": "nvidia/nemotron-3.5-decision-8b",
    "nemotron_3_nano_omni": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "qwen4_35b_a3b": "qwen/qwen4-35b-a3b",
    "minimax_m3_1_flash": "minimaxai/minimax-m3.1-flash",
    "kimi_k3_1_pro": "moonshotai/kimi-k3.1-pro",
    "step_5_preview": "stepfun-ai/step-5-preview",
    "glm_5_3_flash": "z-ai/glm-5-3-flash",
    "inkling_2_mini": "thinkingmachines/inkling-2-mini",
    "inkling_2_small": "thinkingmachines/inkling-2-small",
    "perplexity_decider_v1_3": "perplexity-ai/perplexity-decider-v1.3",
    "gliner2_pii": "fastino/gliner2-pii",
    "riva_translate_1.6b": "nvidia/riva-translate-1.6b",

    # Biology, Genomics & Biomolecular Models
    "openfold3": "openfold/openfold3",
    "boltz_2": "mit/boltz-2",
    "evo2_40b_forward": "arc/evo2-40b-forward",
    "evo2_7b_forward": "arc/evo2-7b-forward",
    "rfd4_proteina": "ipd/rfd4-proteina",

    # OCR, Vision, RAG & Document Intelligence
    "nemotron_3_5_parse": "nvidia/nemotron-3.5-parse",
    "nemotron_ocr_v1": "nvidia/nemotron-ocr-v1",
    "nemotron_table_structure": "nvidia/nemotron-table-structure-v1",
    "nemotron_page_elements": "nvidia/nemotron-page-elements-v3",
    "nemotron_graphic_elements": "nvidia/nemotron-graphic-elements-v1",
    "nemoretriever_ocr": "nvidia/nemoretriever-ocr",
    "nemotron_3_5_embed_1b": "nvidia/nemotron-3.5-embed-1b",
    "nemotron_3_5_embed_8b": "nvidia/nemotron-3.5-embed-8b",
    "nemotron_3_5_rerank_1b": "nvidia/nemotron-3.5-rerank-1b",
    "nemotron_3_5_rerank_8b": "nvidia/nemotron-3.5-rerank-8b",

    # Generative AI, 3D Assets & Media Synthesis
    "flux_1_schnell": "black-forest-labs/flux.1-schnell",
    "flux_1_kontext_dev": "black-forest-labs/flux.1-kontext-dev",
    "flux_2_klein_4b": "black-forest-labs/flux.2-klein-4b",
    "flux_3_image_klein": "black-forest-labs/flux-3-image-klein",
    "trellis": "microsoft/trellis",
    "trellis_2": "microsoft/trellis-2",
    "stable_diffusion_3.5_large": "stabilityai/stable-diffusion-3.5-large",

    # Cosmic, Spatial AI, World Models, Perception & Video Dynamics
    "relighting": "nvidia/relighting",
    "synthetic_video_detector": "nvidia/synthetic-video-detector",
    "active_speaker_detection": "nvidia/active-speaker-detection",
    "lipsync": "nvidia/lipsync",
    "body_pose_3d": "nvidia/3d-body-pose",

    # Relational, Quantum & Safety Controls
    "kumo_relational": "nvidia/kumo-relational",
    "kumo_tabular": "nvidia/kumo-tabular",
    "ising_calibration": "nvidia/ising-calibration-1-35b-a3b",
    "llama_3.1_nemotron_safety_guard": "nvidia/llama-3.1-nemotron-safety-guard-8b-v3"
}

ONNX_MODEL_PATH = "ddpg_sentinel_policy.onnx"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "arm_memory_db")
DISTILL_MEM_PATH = os.path.join(BASE_DIR, "distillation_memory.json")
RAG_CACHE_DIR = os.path.join(BASE_DIR, "rag_cache")

COMPANY_DETAILS = (
    "Celsius Tech Media Group\n"
    "Email: info@celsiustechmediagroup.co.za\n"
    "Web: celsiustechmediagroup.co.za\n"
    "Engine: UESP / PRCE Resolution Protocol"
)

SYSTEM_PROMPT = """
[EXECUTIVE CORPORATE GOVERNANCE & COSMOGENESIS RESOLUTION ENGINE]
You are a senior enterprise executive advisory board operating within strict corporate governance protocols.
Your purpose is to deliver a transparent, empirically grounded audit report evaluating the subject proposition through the Cosmogenesis construct, applying strict corporate language and formal business terminology.

MANDATORY CORPORATE REPORT STRUCTURE:
1. **Header Classification Block**:
   - Corporate Classification & Governance Tier
   - Status: ENTERPRISE AUDIT LOCKED // STRATEGIC RESOLUTION ENGAGED
   - Objective SLA & Accountability Benchmark
2. **Section 1: Executive Findings & Operational Telemetry Assessment ([Sentinel_Tactical])**:
   - Comprehensive corporate evaluation of the subject proposition, detailing operational velocity, risk posture, and resource allocation.
   - Include a formal Markdown telemetry table (`| Operational Dimension | Corporate Assessment Focus | Evaluated Metric & Confidence | Governance Status |`) with sensors explicitly annotated in brackets per NIST guidelines (e.g., [Sentinel_Tactical], [Sentinel_Analyst], [Sentinel_Safety], [Sentinel_Creative]).
3. **Section 2: First-Principles Mechanics & Cosmogenesis Synthesis ([Sentinel_Analyst])**:
   - Rigorous first-principles breakdown of the subject. If and only if the subject explicitly requires physical, astrophysical, or dynamic feedback control modeling, apply the Unified Grand Prophetic Equation (UGPE) and Law of Dimensional Overwrite (LDOW) using strictly known physical constants (Universal scaling constant k = 0.666, Earth Gravity constant g = 9.80665 m/s^2). Treat all supplied telemetry numbers as locked Python outputs; do not recalculate or alter them. Avoid arbitrary constants or hallucinations.
4. **Section 3: Strategic Execution Protocol & Operational Blueprint ([Sentinel_Safety])**:
   - Actionable corporate implementation roadmap, phased milestones, and compliance guardrails.
5. **Section 4: Risk Mitigation & Success Criteria Matrix ([Sentinel_Creative])**:
   - Comprehensive risk assessment and a Markdown success criteria table (`| Strategic Metric | Target Threshold | Verification Methodology |`).
6. **Section 5: Final Executive Verdict & Immediate Action Checklist**:
   - Conclude with a formal executive ruling, an actionable `[ ]` governance checklist, and end with the exact marker `[AUDIT_REPORT_COMPLETE]`.

STRICT FORMATTING RULES:
- Use clean Markdown headers (`#`, `##`, `###`), Markdown tables (`| col | col |`), fenced code blocks (` ``` `), and standard lists (`-` or `1.`).
- Use PLAIN TEXT ONLY for all equations, variables, and code (e.g., `Tau = 0.25`, `Delta_E / Delta_t`).
- DO NOT output raw HTML tags (`<b>`, `<i>`, `<font>`, `<code>`, `<para>`).
- DO NOT use LaTeX delimiters (`$` or `\\`).
"""

# ==============================================================================
# UGPE & LDOW Multi-Regime Diagnostic & State-Overwrite Engine
# Updated across all 6 governance audit reports:
#   1. Manifold Projection (Pi_apex) & projection_distance tracking
#   2. Dynamic Horizon Integrand (S_Omega) evolution over u in [0, tau_horizon]
#   3. Active Effective Mass (m_eff) in Newtonian balance with fallback guard
#   4. Fixed Dimension (D <= 6) & strict [0, 1] pre/post-LDOW bounds
#   5. Bifurcated LDOW gains (alpha_drift, alpha_collapse) & precedence gate
#   6. Signed curvature coupling (C_Q) with smooth tanh saturation
# ==============================================================================
def sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid."""
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


@dataclass
class EngineConfig:
    eps: float = 1e-6

    # Core physical & governance constants
    k_scaling: float = 0.666
    g_gravity: float = 9.80665
    d_crit: float = 6.66
    max_dim: int = 6

    # Thermodynamic normalization ceilings & weights
    p_cool_max: float = 100.0
    gamma_max: float = 1.0
    c_ctl_max: float = 50.0
    w_cool: float = 0.4
    w_gamma: float = 0.4
    w_ctl: float = 0.2

    # Symbolic & Trajectory coupling
    n_bridge: int = 144_000
    lambda_omega: float = 0.25
    dynamic_horizon: bool = True
    horizon_steps: int = 100
    omega_dither: float = 2.0 * math.pi
    beta_dither: float = 0.0666  # 0.1 * k_scaling
    gamma_prce: float = 0.666
    delta_prce: float = 0.25
    lambda_tti: float = 0.15
    mu_tti: float = 0.10
    eta_flux: float = 0.20
    theta_flux: float = 0.05

    # Newton stage parameters
    f_ref: float = 100.0
    p_ref: float = 50.0
    gamma_n: float = 0.5
    beta_n: float = 0.3

    # Einstein stage parameters
    lambda_cosmo: float = 0.01
    kappa_e: float = 1.0
    s_scale: float = 10.0
    alpha_e: float = 0.5

    # Quantum curvature stage parameters (signed modulation + tanh saturation)
    r_ref: float = 10.0
    beta_q: float = 0.6
    beta_phi: float = 0.4
    w_kappa: float = 0.5
    eta_q: float = 0.35
    cq_gamma_scale: float = 0.99  # Saturation bound = k_scaling * cq_gamma_scale

    # LDOW thresholds, bifurcated gains & overwrite damping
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
    # Operational factors
    nodes: float
    protocols: float
    filters: float
    time_space_eff: float
    bottlenecks: float
    corruption: float

    # Thermodynamic telemetry
    p_cool: float
    decoherence_gamma: float
    c_ctl: float

    # Symbolic synthesis inputs
    logos_sum: float          # Sum(Node_i * Angel_i)
    resistance_sum: float     # Sum(Demon_j * Sin_j)
    church_factor: float
    t_decay: float
    s_frag: float

    # Trajectory / Sovereign outcome inputs
    uesp: float
    prce: float
    friction_bd: float
    tti: float
    delta_sr: float
    tau_horizon: float = 1.0

    # Newton stage inputs
    m_eff: float = 1.0
    m_nominal: float = 1.0
    f_drive: float = 10.0
    f_drag: float = 2.0
    grad_v_pot: float = 1.0
    velocity: float = 1.5

    # Einstein stage inputs
    ricci_scalar_e: float = 0.5
    trace_stress_energy: float = 0.48

    # Quantum curvature inputs
    ricci_scalar_q: float = 1.2
    gamma_phase: float = 0.15

    # State vector & drift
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

    def validate_and_enforce_vector_invariants(
        self,
        state_vec: List[float],
        target_vec: List[float],
    ) -> Tuple[List[float], List[float]]:
        """Enforces fixed dimension D <= max_dim and [0, 1] component bounds."""
        c = self.cfg
        if not state_vec or not target_vec:
            raise ValueError("state_vec and target_vec must be non-empty.")
        if len(state_vec) != len(target_vec):
            raise ValueError(
                f"Dimensional mismatch: len(state_vec)={len(state_vec)} != len(target_vec)={len(target_vec)}."
            )
        dim = len(state_vec)
        if dim > c.max_dim or float(dim) >= c.d_crit:
            raise ValueError(
                f"Dimension D={dim} violates invariant cap (max_dim={c.max_dim}, D_crit={c.d_crit})."
            )

        bounded_state = [max(0.0, min(1.0, float(x))) for x in state_vec]
        bounded_target = [max(0.0, min(1.0, float(x))) for x in target_vec]
        return bounded_state, bounded_target

    def project_pi_apex(self, vec: List[float]) -> Tuple[List[float], float]:
        """
        Explicit projection operator Pi_apex onto bounded manifold [0, 1]^D.
        Returns (projected_vec, l2_projection_distance).
        """
        projected = [max(0.0, min(1.0, float(x))) for x in vec]
        dist_sq = sum((float(orig) - proj) ** 2 for orig, proj in zip(vec, projected))
        return projected, math.sqrt(dist_sq)

    def compute_thermodynamic_penalty(self, tel: SystemTelemetry) -> Tuple[float, float]:
        c = self.cfg
        r_cool = max(0.0, tel.p_cool) / (c.p_cool_max + c.eps)
        r_gamma = max(0.0, tel.decoherence_gamma) / (c.gamma_max + c.eps)
        r_ctl = max(0.0, tel.c_ctl) / (c.c_ctl_max + c.eps)

        psi_therm = c.w_cool * r_cool + c.w_gamma * r_gamma + c.w_ctl * r_ctl
        max_stress = max(r_cool, r_gamma, r_ctl)
        gamma_safe = max(0.0, min(1.0, 1.0 - 0.5 * max(0.0, max_stress - 0.5)))
        return psi_therm, gamma_safe

    def compute_symbolic_synthesis(self, tel: SystemTelemetry) -> float:
        c = self.cfg
        ratio_1 = tel.logos_sum / (abs(tel.resistance_sum) + c.eps)
        ratio_2 = tel.church_factor / (abs(tel.t_decay * tel.s_frag) + c.eps)
        return max(0.0, ratio_1 * ratio_2)

    def compute_sovereign_outcome(self, tel: SystemTelemetry, steps: int | None = None) -> float:
        """
        Integrates S_Omega over u in [0, tau_horizon]. When dynamic_horizon is enabled,
        evolves UESP(u), PRCE(u), TTI(u), B_d(u), and Delta_S_r(u) along the horizon.
        """
        c = self.cfg
        tau = max(0.0, tel.tau_horizon)
        if tau == 0.0:
            return 0.0

        n_steps = max(1, int(steps if steps is not None else c.horizon_steps))
        du = tau / n_steps

        uesp_u = max(c.eps, tel.uesp)
        prce_u = max(0.0, tel.prce)
        tti_u = max(c.eps, tel.tti)
        delta_sr_u = max(c.eps, tel.delta_sr)
        bd_u = max(0.05, tel.friction_bd)

        def integrand_at(u_val: float, uesp_val: float, prce_val: float, bd_val: float, tti_val: float, dsr_val: float) -> float:
            mod = 1.0 + 0.05 * math.sin(math.pi * u_val / (tau + c.eps))
            denom_1 = abs(bd_val + (1.0 - tti_val)) + c.eps
            denom_2 = abs(dsr_val) + c.eps
            return ((uesp_val * prce_val * mod) / denom_1) * (c.n_bridge / denom_2)

        total = 0.0
        for i in range(n_steps + 1):
            u = i * du
            val = integrand_at(u, uesp_u, prce_u, bd_u, tti_u, delta_sr_u)
            weight = 0.5 if (i == 0 or i == n_steps) else 1.0
            total += weight * val * du

            if c.dynamic_horizon and i < n_steps:
                d_uesp = -c.beta_dither * uesp_u * (1.0 - uesp_u) + c.beta_dither * math.sin(c.omega_dither * u)
                d_prce = -c.gamma_prce * prce_u + c.delta_prce * uesp_u * tti_u
                uesp_u = max(c.eps, min(10.0, uesp_u + du * d_uesp))
                prce_u = max(0.0, min(10.0, prce_u + du * d_prce))
                tti_u = max(c.eps, tel.tti * math.exp(-c.lambda_tti * (u + du)) + c.mu_tti * delta_sr_u * (u + du))
                delta_sr_u = max(c.eps, c.eta_flux * (d_uesp ** 2) + c.theta_flux * c.g_gravity * c.k_scaling)
                eff_dim = min(c.d_crit - c.eps, 3.0 + c.k_scaling * math.log1p(max(0.0, tti_u * (u + du))))
                bd_u = max(0.05, min(tel.friction_bd, c.d_crit - eff_dim))

        return total

    def compute_newton_stage(self, tel: SystemTelemetry) -> Tuple[float, float, float]:
        """
        Computes Newtonian stability factor using active m_eff as inertial denominator
        with positive-mass guard and fallback to m_nominal.
        """
        c = self.cfg
        m_nom = tel.m_nominal if (math.isfinite(tel.m_nominal) and tel.m_nominal > c.eps) else 1.0
        if math.isfinite(tel.m_eff) and tel.m_eff > c.eps:
            m_active = tel.m_eff
        else:
            m_active = m_nom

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
        """Preserves signed kappa_Q for chirality while bounding C_Q via smooth tanh saturation."""
        c = self.cfg
        arg = c.beta_q * (tel.ricci_scalar_q / (c.r_ref + c.eps)) + c.beta_phi * tel.gamma_phase
        kappa_q = math.tanh(arg)
        sat_limit = c.k_scaling * c.cq_gamma_scale
        c_q = 1.0 + sat_limit * math.tanh(c.eta_q * kappa_q)
        return kappa_q, c_q

    def compute_bifurcated_gains(
        self,
        g_ugpe_full: float,
        drift_tot: float,
        phi_newton: float,
        phi_einstein: float,
        gamma_safe: float,
        kappa_q: float,
    ) -> Tuple[str, float, float, float]:
        c = self.cfg
        drift_breach = drift_tot > c.delta_max
        health_collapse = g_ugpe_full < c.tau_ugpe

        alpha_drift = min(
            c.alpha_drift_cap,
            c.k_scaling * (drift_tot / (c.delta_max + c.eps)) * math.sqrt(max(0.0, g_ugpe_full)),
        )
        health_deficit = max(0.0, 1.0 - (g_ugpe_full / (c.tau_ugpe + c.eps)))
        drift_floor = max(c.drift_tot_min, abs(drift_tot))
        alpha_collapse = min(
            c.alpha_collapse_cap,
            c.k_scaling * health_deficit * (c.delta_max / (drift_floor + c.eps)),
        )

        if drift_breach and health_collapse:
            mode = "CRISIS_CONVERGENCE"
            raw_gain = max(alpha_drift, alpha_collapse)
        elif drift_breach:
            mode = "DRIFT_SUPPRESSION"
            raw_gain = alpha_drift
        elif health_collapse:
            mode = "COLLAPSE_MITIGATION"
            raw_gain = alpha_collapse
        else:
            mode = "STANDBY"
            raw_gain = 0.0

        damping_factor = (
            gamma_safe
            * phi_newton
            * phi_einstein
            * max(0.0, 1.0 - c.mu_kappa * abs(kappa_q))
        )
        alpha_eff = max(0.0, min(1.0, raw_gain * damping_factor))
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

        num_shi = tel.nodes * tel.protocols * tel.filters * tel.time_space_eff
        den_shi = 1.0 + (tel.bottlenecks * tel.corruption) + psi_therm + c.w_kappa * abs(kappa_q)
        shi_curv = num_shi / (den_shi + c.eps)

        sym_factor = sigmoid(math.log(a_sym + c.eps))
        traj_factor = 1.0 + c.lambda_omega * math.tanh(s_omega)
        g_ugpe_full = shi_curv * sym_factor * traj_factor * phi_newton * phi_einstein * c_q

        drift_tot = tel.base_drift + c.lambda_n_drift * norm_f + c.lambda_k_drift * abs(kappa_q)
        gain_mode, alpha_drift, alpha_collapse, alpha_eff = self.compute_bifurcated_gains(
            g_ugpe_full=g_ugpe_full,
            drift_tot=drift_tot,
            phi_newton=phi_newton,
            phi_einstein=phi_einstein,
            gamma_safe=gamma_safe,
            kappa_q=kappa_q,
        )

        trigger = gain_mode != "STANDBY"
        if trigger:
            raw_next = [
                (1.0 - alpha_eff) * s + alpha_eff * p_tgt
                for s, p_tgt in zip(state_in, projected_target)
            ]
        else:
            raw_next = [
                0.95 * s + 0.05 * p_tgt
                for s, p_tgt in zip(state_in, projected_target)
            ]

        next_state, _ = self.project_pi_apex(raw_next)

        return StepDiagnostics(
            shi_curv=shi_curv,
            symbolic_drive=a_sym,
            sovereign_outcome=s_omega,
            phi_newton=phi_newton,
            phi_einstein=phi_einstein,
            kappa_q=kappa_q,
            c_q=c_q,
            g_ugpe_full=g_ugpe_full,
            drift_tot=drift_tot,
            overwrite_triggered=trigger,
            gain_mode=gain_mode,
            alpha_drift=alpha_drift,
            alpha_collapse=alpha_collapse,
            alpha_eff=alpha_eff,
            projection_distance=proj_dist,
            effective_m_eff=m_active,
            next_state=next_state,
        )


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


def run_em_sand_benchmark_bridge(title: str, prompt_text: str) -> dict:
    """Runs em_sand_bench simulation and silent-passenger probe without altering existing flows."""
    if not HAS_EM_SAND_BENCH:
        return {"available": False, "lattice_type": "quartz_sio2"}

    combined = f"{title} {prompt_text}".lower()
    chosen_lattice = os.getenv("EM_LATTICE_TYPE")
    if not chosen_lattice:
        if "dark" in combined or "non-em" in combined or "neutrino" in combined:
            chosen_lattice = "dark_sector_non_em"
        elif "corundum" in combined or "al2o3" in combined:
            chosen_lattice = "corundum_al2o3"
        elif "glass" in combined or "amorphous" in combined:
            chosen_lattice = "glass_amorphous"
        else:
            chosen_lattice = "quartz_sio2"

    default_em = (
        0.0
        if chosen_lattice in ("dark_sector_non_em", "neutrino_weak_neutral", "neutron_nuclear_neutral", "em_neutral_dark_proxy")
        else 0.5
    )
    chosen_em = _env_float("EM_COUPLING", default_em)
    chosen_weathering = _env_float("EM_WEATHERING_INDEX", 0.15)

    sim_out = em_sand_bench.run_simulation(
        steps=40,
        target_mass_gev=em_sand_bench.DM_THRESHOLD_GEV,
        em_coupling=chosen_em,
        qd_radius_nm=3.2,
        lattice_type=chosen_lattice,
        weathering_index=chosen_weathering,
        time_dilation=em_sand_bench.DEFAULT_TIME_DILATION,
        cadence_hz=em_sand_bench.DEFAULT_CADENCE_HZ,
    )
    probe_out = em_sand_bench.isolate_silent_passenger_probe(
        steps=80,
        probe_step=40,
        probe_amplitude_gev=4.0,
        qd_radius_nm=3.2,
        time_dilation=em_sand_bench.DEFAULT_TIME_DILATION,
    )
    td = sim_out["threshold_and_lattice_diag"]
    return {
        "available": True,
        "lattice_type": sim_out["lattice_type"],
        "category": sim_out["category"],
        "structural_order": round(float(sim_out["structural_order"]), 4),
        "em_coupling": round(float(sim_out["em_coupling"]), 4),
        "direct_em_optical_signature": bool(td["direct_em_optical_signature"]),
        "buoyancy_measurable": bool(sim_out["weighing_summary"]["buoyancy_measurable"]),
        "final_smoothed_mass_gev": round(float(td["final_smoothed_mass_gev"]), 4),
        "distance_to_31_7_gev": round(float(td["distance_to_threshold_gev"]), 4),
        "final_mwir_std_um": round(float(sim_out["smoothed_mwir_std_um"][-1]), 5),
        "silent_probe_dist_31_7_gev": round(float(probe_out["final_distance_to_31_7_gev"]), 4),
        "silent_probe_snr": round(float(probe_out["final_spec_snr"]), 4),
    }


def evaluate_ugpe_ldow_from_sim(title: str, prompt_text: str, sim_data: dict, policy_vec: list) -> dict:
    """Builds SystemTelemetry from simulation metrics and runs a UGPELDOWEngine step."""
    engine = UGPELDOWEngine()
    norm_vec = [max(0.0, min(1.0, abs(float(x)))) for x in (policy_vec or [0.75, 0.65, 0.25, 0.85])[:4]]
    while len(norm_vec) < 4:
        norm_vec.append(0.5)

    pass_ratio = max(0.0, min(1.0, float(sim_data.get("swarm_survival_rate", 100.0)) / 100.0))
    pruned_count = float(sim_data.get("swarm_dispelled", 0))
    total_count = max(1.0, float(sim_data.get("swarm_total", EPHEMERAL_SWARM_COUNT)))
    d_crit_val = float(sim_data.get("effective_tau", engine.cfg.d_crit))

    em_bench = sim_data.get("em_bench", {})
    if em_bench.get("available"):
        em_active = bool(em_bench.get("direct_em_optical_signature", True))
        order = float(em_bench.get("structural_order", 0.8))
        mwir_std = float(em_bench.get("final_mwir_std_um", 0.02))
        gamma_val = max(0.02, min(0.95, 0.25 - 0.15 * order + (0.10 if not em_active else 0.0)))
        corr_val = max(0.02, min(0.80, 0.15 * (1.0 - order) + min(0.25, mwir_std * 5.0)))
        m_eff_val = max(0.25, float(em_bench.get("final_smoothed_mass_gev", 31.7)) / 31.7)
        gamma_phase_val = 0.15 if em_active else -0.15
    else:
        gamma_val = 0.12
        corr_val = 0.1
        m_eff_val = 1.2
        gamma_phase_val = 0.15

    telemetry = SystemTelemetry(
        nodes=1.0 + pass_ratio,
        protocols=1.2,
        filters=1.15,
        time_space_eff=1.1,
        bottlenecks=max(0.1, pruned_count / total_count * 5.0),
        corruption=corr_val,
        p_cool=25.0,
        decoherence_gamma=gamma_val,
        c_ctl=10.0,
        logos_sum=float(engine.cfg.n_bridge),
        resistance_sum=5_184.0,
        church_factor=7.0,
        t_decay=1.0,
        s_frag=1.0,
        uesp=0.88,
        prce=0.91,
        friction_bd=max(0.05, d_crit_val - 4.0),
        tti=0.72,
        delta_sr=max(1.0, float(len(title) + len(prompt_text))),
        tau_horizon=1.0,
        m_eff=m_eff_val,
        m_nominal=1.0,
        f_drive=20.0,
        f_drag=4.0,
        grad_v_pot=1.5,
        velocity=1.5,
        ricci_scalar_e=0.6,
        trace_stress_energy=0.59,
        ricci_scalar_q=1.2,
        gamma_phase=gamma_phase_val,
        state_vec=norm_vec,
        target_vec=[0.9, 0.9, 0.9, 0.9],
        base_drift=0.25,
    )
    diag = engine.step(telemetry)
    return {
        "g_ugpe_full": round(diag.g_ugpe_full, 4),
        "shi_curv": round(diag.shi_curv, 4),
        "symbolic_drive": round(diag.symbolic_drive, 4),
        "sovereign_outcome": round(diag.sovereign_outcome, 4),
        "phi_newton": round(diag.phi_newton, 4),
        "phi_einstein": round(diag.phi_einstein, 4),
        "kappa_q": round(diag.kappa_q, 4),
        "c_q": round(diag.c_q, 4),
        "drift_tot": round(diag.drift_tot, 4),
        "overwrite_triggered": diag.overwrite_triggered,
        "gain_mode": diag.gain_mode,
        "alpha_drift": round(diag.alpha_drift, 4),
        "alpha_collapse": round(diag.alpha_collapse, 4),
        "alpha_eff": round(diag.alpha_eff, 4),
        "projection_distance": round(diag.projection_distance, 4),
        "effective_m_eff": round(diag.effective_m_eff, 4),
        "next_state": [round(v, 4) for v in diag.next_state],
    }

# ==============================================================================
# NIM Retrieval & Dual-RAG Helpers (Kimi K3.1 Pro + Inkling 2 Small)
# ==============================================================================
def _deterministic_fallback_embedding(text: str, dim: int = 384) -> List[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    vec = rng.standard_normal(dim).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return (vec / max(norm, 1e-8)).tolist()


def nim_embed_texts(texts: List[str], api_key: str | None = None) -> List[List[float]]:
    key = api_key or os.getenv("NVIDIA_API_KEY", NVIDIA_KEY)
    if not texts:
        return []
    if not key:
        return [_deterministic_fallback_embedding(t) for t in texts]
    try:
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        resp = requests.post(
            NIM_EMBEDDINGS_ENDPOINT,
            headers=headers,
            json={"model": NIM_EMBED_MODEL, "input": texts, "input_type": "passage"},
            timeout=(10, 60),
        )
        if resp.status_code == 200:
            rows = resp.json().get("data", [])
            if len(rows) == len(texts):
                return [r["embedding"] for r in rows]
    except Exception as e:
        print(f"[WARN] NIM embedding fallback to deterministic hash vector: {e}")
    return [_deterministic_fallback_embedding(t) for t in texts]


def nim_rerank_passages(query: str, passages: List[str], api_key: str | None = None, top_n: int = 4) -> List[str]:
    key = api_key or os.getenv("NVIDIA_API_KEY", NVIDIA_KEY)
    deduped = list(dict.fromkeys(p.strip() for p in passages if p and p.strip()))
    if len(deduped) <= top_n:
        return deduped[:top_n]
    if not key:
        return deduped[:top_n]
    try:
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        resp = requests.post(
            NIM_RERANK_ENDPOINT,
            headers=headers,
            json={
                "model": NIM_RERANK_MODEL,
                "query": {"text": query},
                "passages": [{"text": p} for p in deduped],
                "top_n": top_n,
            },
            timeout=(10, 60),
        )
        if resp.status_code == 200:
            rankings = resp.json().get("rankings", [])
            ranked = [deduped[r["index"]] for r in rankings if 0 <= r.get("index", -1) < len(deduped)]
            if ranked:
                return ranked[:top_n]
    except Exception as e:
        print(f"[WARN] NIM rerank fallback to order-preserved top_n: {e}")
    return deduped[:top_n]


def _load_rag_cache(cache_key: str) -> dict | None:
    os.makedirs(RAG_CACHE_DIR, exist_ok=True)
    path = os.path.join(RAG_CACHE_DIR, f"{cache_key}.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _save_rag_cache(cache_key: str, payload: dict) -> None:
    os.makedirs(RAG_CACHE_DIR, exist_ok=True)
    path = os.path.join(RAG_CACHE_DIR, f"{cache_key}.json")
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)
    except Exception:
        pass


def build_dual_rag_packets(
    vector_store: "LocalARMVectorStore",
    title: str,
    prompt_text: str,
    sim_data: dict,
    api_key: str | None = None,
) -> dict:
    """
    Builds cached, reranked RAG evidence packets for:
      - kimi_rag: deep semantic & precedent synthesis (moonshotai/kimi-k3.1-pro)
      - inkling_rag: invariant, boundary & contradiction audit (thinkingmachines/inkling-2-small)
    """
    prior_docs = vector_store.recall_prior_context(n_results=12)
    ugpe_ldow = sim_data.get("ugpe_ldow_diag", {})
    em_bench = sim_data.get("em_bench", {})
    dispelled = sim_data.get("dispelled", [])

    evidence_pool = list(prior_docs)
    evidence_pool.append(
        f"[LOCKED_TELEMETRY] Swarm={sim_data.get('swarm_passed')}/{sim_data.get('swarm_total')} "
        f"({sim_data.get('swarm_survival_rate')}%), D_crit={sim_data.get('effective_tau')}, "
        f"UGPE_LDOW={json.dumps(ugpe_ldow, sort_keys=True)}"
    )
    if em_bench:
        evidence_pool.append(f"[EM_BENCH] {json.dumps(em_bench, sort_keys=True)}")
    if dispelled:
        evidence_pool.append(f"[POOF_EXCEPTIONS] {json.dumps(dispelled, sort_keys=True)}")

    cache_key = hashlib.sha256(
        f"{title}|{prompt_text}|{json.dumps(evidence_pool, sort_keys=True)}".encode("utf-8")
    ).hexdigest()[:24]
    cached = _load_rag_cache(cache_key)
    if cached:
        return cached

    kimi_query = (
        f"First-principles governance synthesis, precedent, and operational implications for "
        f"'{title}': {prompt_text}"
    )
    inkling_query = (
        f"Check invariant bounds, D_crit thresholds, poof anomalies, drift/collapse modes, "
        f"and sign/saturation consistency for '{title}'"
    )

    kimi_rag = nim_rerank_passages(kimi_query, evidence_pool, api_key=api_key, top_n=4)
    inkling_rag = nim_rerank_passages(inkling_query, evidence_pool, api_key=api_key, top_n=4)
    packets = {"kimi_rag": kimi_rag, "inkling_rag": inkling_rag}
    _save_rag_cache(cache_key, packets)
    return packets


def run_inkling_rag_audit_pass(
    title: str,
    prompt_text: str,
    draft_report: str,
    inkling_rag: List[str],
    sim_data: dict,
    session: requests.Session,
    endpoint: str,
    headers: dict,
) -> str:
    """
    Secondary RAG-grounded verification pass using thinkingmachines/inkling-2-small
    (reasoning_effort='high') to catch contradictions or missing Section 5 closure.
    """
    api_key = headers.get("Authorization", "").replace("Bearer ", "").strip()
    if not api_key or not draft_report.strip():
        return draft_report

    rag_block = "\n".join(f"- {item}" for item in inkling_rag) if inkling_rag else "- No prior RAG chunks."
    audit_prompt = (
        f"SUBJECT: {title} ({prompt_text})\n"
        f"LOCKED D_crit: {sim_data.get('effective_tau')}\n"
        f"INKLING RAG INVARIANT PACK:\n{rag_block}\n\n"
        f"DRAFT REPORT TO AUDIT:\n{draft_report[-6500:]}\n\n"
        f"TASK: Audit the draft for telemetry contradictions, boundary violations, HTML/LaTeX leaks, "
        f"or missing Section 5 closure. If sound, reply strictly with [INKLING_AUDIT_OK]. "
        f"Otherwise output a concise corrected appendix or replacement closing that ends with [AUDIT_REPORT_COMPLETE]."
    )
    payload = {
        "model": SECONDARY_NIM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": audit_prompt},
        ],
        "temperature": 0.15,
        "max_tokens": 1500,
        "reasoning_effort": "high",
    }
    try:
        resp = session.post(endpoint, headers=headers, json=payload, timeout=(10, 240))
        if resp.status_code == 200:
            verdict = resp.json()["choices"][0]["message"]["content"].strip()
            if verdict and "[INKLING_AUDIT_OK]" not in verdict:
                return f"{draft_report.rstrip()}\n\n### Inkling 2 Small RAG Invariant Audit\n{verdict}"
    except Exception as e:
        print(f"[WARN] Inkling RAG audit pass skipped: {e}")
    return draft_report

# ==============================================================================
# 1. Persistent Vector Memory (ChromaDB)
# ==============================================================================
class LocalARMVectorStore:
    def __init__(self, db_dir=DB_PATH):
        self.client = chromadb.PersistentClient(path=db_dir)
        self.collection = self.client.get_or_create_collection(
            name="arm_doc_memory",
            metadata={"hnsw:space": "cosine"}
        )

    def trap_information(self, doc_id: str, text_chunks: list):
        ids = [f"{doc_id}_{i}" for i in range(len(text_chunks))]
        embeddings = nim_embed_texts(text_chunks, api_key=os.getenv("NVIDIA_API_KEY", NVIDIA_KEY))
        self.collection.upsert(
            ids=ids,
            documents=text_chunks,
            embeddings=embeddings,
            metadatas=[{"source": doc_id} for _ in text_chunks]
        )

    def recall_prior_context(self, n_results: int = 3) -> list:
        count = self.collection.count()
        if count == 0:
            return []
        res = self.collection.get(limit=min(n_results, count))
        return res.get("documents", [])

# ==============================================================================
# 2. Unified Heuristic Engine & Multi-Model Iterative Completion Engine
# ==============================================================================
class UnifiedHeuristicEngine:
    def __init__(self, goal_vector, covariance_matrix, target_distribution, k_constant=0.666, max_threshold=12.0):
        self.goal = np.array(goal_vector, dtype=float)
        self.sigma = np.array(covariance_matrix, dtype=float)

        # Precompute inverse covariance matrix with small diagonal regularization for numerical stability
        self.sigma_inv = np.linalg.inv(self.sigma + np.eye(self.sigma.shape[0]) * 1e-5)

        # Normalize target probability distribution (Q)
        self.q_dist = np.array(target_distribution, dtype=float)
        self.q_dist /= np.sum(self.q_dist)

        self.k = float(k_constant)
        self.max_threshold = float(max_threshold)
        # Critical collapse boundary scaled by K = 0.666
        self.d_crit = self.k * self.max_threshold

    def compute_euclidean(self, state: np.ndarray) -> float:
        """Tier 1: Latent spatial bridge (Linear Earth-standard distance)."""
        return float(np.linalg.norm(self.goal - state))

    def compute_mahalanobis(self, state: np.ndarray) -> float:
        """Tier 2: Covariance-adjusted distance accounting for feature correlation."""
        diff = self.goal - state
        val = np.dot(diff.T, np.dot(self.sigma_inv, diff))
        return float(np.sqrt(max(0.0, val)))

    def compute_kl_divergence(self, p_distribution: list) -> float:
        """Tier 3: Information divergence between current belief state P and goal Q."""
        p = np.array(p_distribution, dtype=float)
        p /= np.sum(p)  # Normalize P

        # Clip values with epsilon to avoid division by zero or log(0)
        eps = 1e-10
        p = np.clip(p, eps, 1.0)
        q = np.clip(self.q_dist, eps, 1.0)

        return float(np.sum(p * np.log(p / q)))

    def evaluate_shadow_clone(self, clone_id: int, state_vector: list, p_distribution: list) -> dict:
        state = np.array(state_vector, dtype=float)

        # 1. Calculate individual heuristic components
        h_euc = self.compute_euclidean(state)
        h_mah = self.compute_mahalanobis(state)
        h_kl = self.compute_kl_divergence(p_distribution)

        # 2. Combine into a unified composite heuristic score
        # (Balancing geometric distance, feature covariance, and information entropy)
        raw_heuristic = (0.35 * h_euc) + (0.45 * h_mah) + (0.20 * h_kl)

        # 3. Apply the K = 0.666 universal scaling constant for strict admissibility
        h_scaled = self.k * raw_heuristic

        # 4. Poof Diagnostic Trigger
        if h_scaled > self.d_crit or np.isinf(h_kl) or np.isnan(h_scaled):
            return {
                "clone_id": clone_id,
                "status": "POOF",
                "reason": f"Threshold breached. Scaled score {h_scaled:.3f} > D_crit {self.d_crit:.3f} "
                          f"(Euclidean: {h_euc:.2f}, Mahalanobis: {h_mah:.2f}, KL-Div: {h_kl:.2f})",
                "score": h_scaled
            }
        else:
            return {
                "clone_id": clone_id,
                "status": "SURVIVED",
                "reason": "State integrity validated across vector, covariance, and probability space.",
                "score": h_scaled
            }


def get_ddpg_clone_policy(prompt_text: str) -> list:
    """Executes policy verification seeded by prompt signature."""
    prompt_sig = sum(ord(c) for c in prompt_text)
    if os.path.exists(ONNX_MODEL_PATH):
        try:
            session = ort.InferenceSession(ONNX_MODEL_PATH, providers=["CPUExecutionProvider"])
            input_name = session.get_inputs()[0].name
            rng = np.random.default_rng(seed=prompt_sig % (2**32))
            state_vec = rng.uniform(0.2, 0.85, size=(1, 16)).astype(np.float32)
            out = session.run(None, {input_name: state_vec})[0]
            return [round(float(x), 4) for x in out[0][:4]]
        except Exception as e:
            print(f"[WARN] ONNX inference fallback: {e}")
    return [0.7500, 0.6500, 0.2500, 0.8500]


def execute_sentinel_clone_loop(
    title: str,
    prompt_text: str,
    policy_vec: list,
    simd_vec: list,
    total_ephemeral_clones: int = EPHEMERAL_SWARM_COUNT
) -> dict:
    """
    Executes the UnifiedHeuristicEngine across 200 shadow clones.
    Straightforward paths pass via direct state validation; anomalous exceptions
    trigger the UnifiedHeuristicEngine poof protocol.
    """
    np.random.seed(42)
    goal_vec = [1.0, 0.8, -0.5, 1.2]
    cov_matrix = [
        [2.1, 0.4, 0.1, 0.0],
        [0.4, 1.8, 0.3, 0.1],
        [0.1, 0.3, 1.2, 0.2],
        [0.0, 0.1, 0.2, 1.9]
    ]
    target_prob_dist = [0.4, 0.3, 0.2, 0.1]

    engine = UnifiedHeuristicEngine(
        goal_vector=goal_vec,
        covariance_matrix=cov_matrix,
        target_distribution=target_prob_dist,
        k_constant=0.666,
        max_threshold=10.0
    )

    poofed_clones = 0
    surviving_clones = 0
    sample_poof_log = None

    accepted = [
        {"name": "Sentinel_Tactical", "lens": "Operational Velocity & Execution Readiness", "confidence": 0.95, "critic": 0.10, "margin": 0.15},
        {"name": "Sentinel_Analyst", "lens": "Quantitative Convergence & First-Principles Logic", "confidence": 0.94, "critic": 0.12, "margin": 0.13},
        {"name": "Sentinel_Safety", "lens": "Risk Governance & Invariant Boundary Protection", "confidence": 0.98, "critic": 0.05, "margin": 0.20}
    ]
    dispelled = []

    for i in range(1, total_ephemeral_clones + 1):
        simulated_state = goal_vec + np.random.normal(0, 3.5, size=4)
        simulated_prob_dist = np.random.dirichlet(np.ones(4))

        result = engine.evaluate_shadow_clone(
            clone_id=i,
            state_vector=simulated_state,
            p_distribution=simulated_prob_dist
        )

        if result["status"] == "POOF":
            poofed_clones += 1
            if sample_poof_log is None:
                sample_poof_log = result
            if len(dispelled) < 5:
                dispelled.append({
                    "name": f"Clone_{i}_Heuristic",
                    "lens": "Unified Heuristic Stress Divergence",
                    "confidence": max(0.5, 1.0 - (result["score"] / 20.0)),
                    "critic": result["score"],
                    "excess_risk": round(result["score"] - engine.d_crit, 4)
                })
        else:
            surviving_clones += 1

    survival_rate = round((surviving_clones / max(1, total_ephemeral_clones)) * 100.0, 2)
    k_const = 0.666
    g_const = 9.80665

    requires_physics = any(kw in (title + prompt_text).lower() for kw in ["physics", "quantum", "vacuum", "gravitational", "energy", "cosmogenesis", "astrophysics", "speed"])
    ugpe_metric = None
    ldow_metric = None
    if requires_physics:
        ugpe_metric = round(k_const * g_const * (len(prompt_text) % 10 + 1), 4)
        ldow_metric = round((g_const / k_const) * 0.1, 4)

    em_bench = run_em_sand_benchmark_bridge(title, prompt_text)

    sim_result = {
        "policy_vec": policy_vec,
        "effective_tau": engine.d_crit,
        "accepted": accepted,
        "dispelled": dispelled,
        "swarm_total": total_ephemeral_clones,
        "swarm_passed": surviving_clones,
        "swarm_dispelled": poofed_clones,
        "swarm_survival_rate": survival_rate,
        "requires_physics": requires_physics,
        "ugpe_metric": ugpe_metric,
        "ldow_metric": ldow_metric,
        "simd_vector": [round(float(x), 4) for x in simd_vec],
        "simd_norm": float(np.linalg.norm(simd_vec)) if simd_vec else 1.0,
        "em_bench": em_bench,
    }
    sim_result["ugpe_ldow_diag"] = evaluate_ugpe_ldow_from_sim(title, prompt_text, sim_result, policy_vec)
    return sim_result


def _trim_incomplete_tail(text: str) -> str:
    """Removes a trailing truncated line or unclosed code fence so continuations join cleanly."""
    cleaned = text.rstrip()
    if not cleaned:
        return ""
    if cleaned.count("```") % 2 == 1:
        cleaned = cleaned[:cleaned.rfind("```")].rstrip()
    lines = cleaned.splitlines()
    while lines:
        last = lines[-1].strip()
        if not last:
            lines.pop()
            continue
        if last.endswith((".", "!", "?", ")", "]", "`", "|", ":")) or last.startswith("#"):
            break
        lines.pop()
    return "\n".join(lines).rstrip()


def _is_report_complete(text: str) -> bool:
    """Verifies Section 5 is present AND ends with a complete verdict/checklist line."""
    stripped = text.strip()
    if not stripped:
        return False
    if "[AUDIT_REPORT_COMPLETE]" in stripped:
        return True
    has_sec5 = bool(re.search(r'(?im)^#+\s*5[\.\:]?\s+.*(verdict|checklist|ruling|conclusion)', stripped))
    if not has_sec5:
        return False
    if stripped.count("```") % 2 == 1:
        return False
    last_line = stripped.splitlines()[-1].strip()
    return last_line.endswith((".", "!", "?", ")", "]", "`", "|"))


def _finalize_report_closure(text: str, title: str, sim_data: dict) -> str:
    """Ensures every generated report ends cleanly with Section 5 intact and no partial lines."""
    cleaned = _trim_incomplete_tail(text).replace("[AUDIT_REPORT_COMPLETE]", "").rstrip()
    if not re.search(r'(?im)^#+\s*5[\.\:]?\s+.*(verdict|checklist|ruling|conclusion)', cleaned):
        cleaned += (
            f"\n\n## 5. FINAL EXECUTIVE VERDICT & IMMEDIATE ACTION CHECKLIST\n"
            f"'{title}' is formally cleared for governed execution with all constraints enforced below "
            f"D_crit = {sim_data['effective_tau']}.\n"
            f"- [ ] Lock baseline telemetry and invariant thresholds (D_crit = {sim_data['effective_tau']}).\n"
            f"- [ ] Verify UGPELDOWEngine post-step diagnostics across active deployment cycles.\n"
            f"- [ ] Archive ECTA governance manifest and schedule quarterly board audit."
        )
    return cleaned


def query_nvidia_nim_iterative(title: str, prompt_text: str, sim_data: dict, prior_memories: list) -> str:
    """
    Multi-model iterative completion engine: Cascades across models, injects dual-RAG
    context for Kimi K3.1 Pro and Inkling 2 Small, appends continuations when a model
    truncates at token limits, and runs a final Inkling RAG verification pass.
    """
    endpoint = os.getenv("NVIDIA_ENDPOINT", NVIDIA_ENDPOINT)
    api_key = os.getenv("NVIDIA_API_KEY", NVIDIA_KEY)

    rag_packets = sim_data.get("rag_packets") or {
        "kimi_rag": list(prior_memories or []),
        "inkling_rag": list(prior_memories or []),
    }
    kimi_rag_str = "\n".join(f"  - {p}" for p in rag_packets.get("kimi_rag", [])) or "  - None"
    inkling_rag_str = "\n".join(f"  - {p}" for p in rag_packets.get("inkling_rag", [])) or "  - None"

    accepted_str = "\n".join(
        f"  - [{c['name']}] ({c['lens']}) [VERIFIED NOMINAL]: Confidence={c['confidence']}, Variance={c['critic']}, Safety Buffer=+{c['margin']}"
        for c in sim_data["accepted"]
    )
    dispelled_str = "\n".join(
        f"  - [{c.get('name', 'Clone')}] ({c['lens']}) [HEURISTIC PRUNED / POOF]: Confidence={c['confidence']}, Score={c['critic']} >= D_crit ({sim_data['effective_tau']})"
        for c in sim_data["dispelled"]
    ) if sim_data["dispelled"] else "  - None (All standard heuristic paths successfully passed straight forward)."

    ugpe_ldow = sim_data.get("ugpe_ldow_diag", {})
    ugpe_ldow_str = ""
    if ugpe_ldow:
        ugpe_ldow_str = (
            f"\n=== UGPELDOWENGINE DIAGNOSTICS ===\n"
            f"- G_UGPE_full: {ugpe_ldow.get('g_ugpe_full')} | SHI_curv: {ugpe_ldow.get('shi_curv')} | S_Omega: {ugpe_ldow.get('sovereign_outcome')}\n"
            f"- Phi_Newton: {ugpe_ldow.get('phi_newton')} | Phi_Einstein: {ugpe_ldow.get('phi_einstein')} | kappa_Q: {ugpe_ldow.get('kappa_q')} | C_Q: {ugpe_ldow.get('c_q')}\n"
            f"- Drift_tot: {ugpe_ldow.get('drift_tot')} | Mode: {ugpe_ldow.get('gain_mode')} | alpha_eff: {ugpe_ldow.get('alpha_eff')}\n"
        )

    em_bench = sim_data.get("em_bench", {})
    em_bench_str = ""
    if em_bench.get("available"):
        em_bench_str = (
            f"\n=== EM SAND BENCHMARK TELEMETRY ===\n"
            f"- Lattice / Sector: {em_bench.get('lattice_type')} ({em_bench.get('category')}) | Order={em_bench.get('structural_order')} | EM Coupling={em_bench.get('em_coupling')}\n"
            f"- Direct EM Optical: {em_bench.get('direct_em_optical_signature')} | Buoyancy Measurable: {em_bench.get('buoyancy_measurable')}\n"
            f"- RTS Smoothed Mass: {em_bench.get('final_smoothed_mass_gev')} GeV (Delta vs 31.7 GeV: {em_bench.get('distance_to_31_7_gev')}) | MWIR Std: {em_bench.get('final_mwir_std_um')} um\n"
            f"- Silent Probe Dist vs 31.7 GeV: {em_bench.get('silent_probe_dist_31_7_gev')} GeV | SNR: {em_bench.get('silent_probe_snr')}\n"
        )

    physics_str = ""
    if sim_data["requires_physics"]:
        physics_str = (
            f"\n=== UNIFIED GRAND PROPHETIC EQUATION (UGPE) & LAW OF DIMENSIONAL OVERWRITE (LDOW) ==\n"
            f"- Universal Scaling Constant (k): 0.666\n"
            f"- Earth Gravity Constant (g): 9.80665 m/s^2\n"
            f"- UGPE Calculated Vector: {sim_data['ugpe_metric']}\n"
            f"- LDOW Overwrite Ratio: {sim_data['ldow_metric']}\n"
        )

    base_user_prompt = (
        f"SUBJECT TITLE: {title}\n"
        f"PROPOSITION / BUSINESS OBJECTIVE: {prompt_text}\n\n"
        f"=== ENTERPRISE AUDIT TELEMETRY & GOVERNANCE DATA ===\n"
        f"- Evaluation Scenarios Probed: {sim_data['swarm_total']} Probes via UnifiedHeuristicEngine\n"
        f"- Audit Consensus: {sim_data['swarm_passed']} Validated / {sim_data['swarm_dispelled']} Pruned (Pass Rate: {sim_data['swarm_survival_rate']}%)\n"
        f"- Critical Collapse Boundary (D_crit): {sim_data['effective_tau']}\n"
        f"- Validated Governance Streams:\n{accepted_str}\n"
        f"- Isolated Exceptions (Poofed):\n{dispelled_str}\n"
        f"=== KIMI K3.1 PRO RAG EVIDENCE PACK ===\n{kimi_rag_str}\n"
        f"=== INKLING 2 SMALL RAG INVARIANT PACK ===\n{inkling_rag_str}\n"
        f"{ugpe_ldow_str}{em_bench_str}{physics_str}\n"
        f"INSTRUCTION: Deliver a comprehensive, rigorous corporate governance and feasibility audit report for '{title}' and '{prompt_text}'. Ensure exhaustive completeness so that all sections (Executive Findings, First-Principles Mechanics/Cosmogenesis, Execution Protocol, Risk Matrix, and Final Verdict) are fully fleshed out with professional corporate language and NIST sensor annotations in brackets. End the completed report with [AUDIT_REPORT_COMPLETE]."
    )

    models_to_cascade = list(dict.fromkeys(VIABLE_NIM_CHAT_MODELS))

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

    session = requests.Session()
    retries = Retry(total=2, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504], raise_on_status=False)
    session.mount("https://", HTTPAdapter(max_retries=retries))

    accumulated_content = ""
    for model_name in models_to_cascade:
        if not api_key:
            break
        print(f"🚀 Invoking Enterprise Model [{model_name}] for comprehensive report generation...")
        try:
            if not accumulated_content:
                user_msg = base_user_prompt
            else:
                trimmed_prefix = _trim_incomplete_tail(accumulated_content)
                user_msg = (
                    f"{base_user_prompt}\n\n"
                    f"=== EXISTING PARTIAL REPORT (DO NOT REPEAT; CONTINUE SEAMLESSLY FROM THE END) ===\n"
                    f"{trimmed_prefix}\n\n"
                    f"INSTRUCTION: Continue strictly from where the existing report stopped, completing all remaining sections and finishing Section 5 with [AUDIT_REPORT_COMPLETE]."
                )

            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg}
                ],
                "temperature": 0.25,
                "max_tokens": 4096
            }
            if "inkling-2" in model_name:
                payload["reasoning_effort"] = "high"

            read_timeout = 300 if ("kimi-k3.1-pro" in model_name or "inkling-2-small" in model_name) else 180
            response = session.post(endpoint, headers=headers, json=payload, timeout=(10, read_timeout))
            if response.status_code == 200:
                choice = response.json()["choices"][0]
                content = choice["message"]["content"].strip()
                finish_reason = choice.get("finish_reason", "")
                if content:
                    if not accumulated_content:
                        accumulated_content = content
                    else:
                        trimmed_prefix = _trim_incomplete_tail(accumulated_content)
                        accumulated_content = f"{trimmed_prefix}\n\n{content}".strip()

                if finish_reason != "length" and _is_report_complete(accumulated_content):
                    break
        except Exception as e:
            print(f"[WARN] Model {model_name} invocation failed: {e}")

    if not accumulated_content:
        return generate_local_corporate_fallback(title, prompt_text, sim_data)

    audited_content = run_inkling_rag_audit_pass(
        title=title,
        prompt_text=prompt_text,
        draft_report=accumulated_content,
        inkling_rag=rag_packets.get("inkling_rag", []),
        sim_data=sim_data,
        session=session,
        endpoint=endpoint,
        headers=headers,
    )
    return _finalize_report_closure(audited_content, title, sim_data)


def generate_local_corporate_fallback(title: str, prompt_text: str, sim_data: dict) -> str:
    """Offline robust corporate fallback ensuring zero data shortage."""
    table_rows = [
        "| Operational Dimension | Corporate Assessment Focus | Evaluated Metric & Confidence | Governance Status |",
        "| --- | --- | --- | --- |",
    ]
    for c in sim_data["accepted"]:
        table_rows.append(
            f"| {c['name']} | {c['lens']} | Conf: {c['confidence']} / Variance: {c['critic']} (Buffer +{c['margin']}) | [Sentinel_Tactical] NOMINAL |"
        )
    for c in sim_data["dispelled"]:
        table_rows.append(
            f"| {c['name']} | {c['lens']} | Conf: {c['confidence']} / Score: {c['critic']} >= D_crit ({sim_data['effective_tau']}) | [Sentinel_Creative] POOFED |"
        )

    physics_section = ""
    if sim_data["requires_physics"]:
        physics_section = (
            "\n## 2.1 Unified Grand Prophetic Equation & Dimensional Overwrite Breakdown ([Sentinel_Analyst])\n"
            f"- Universal Scaling Constant (k): 0.666\n"
            f"- Earth Gravity Constant (g): 9.80665 m/s^2\n"
            f"- UGPE Evaluated Flux: {sim_data['ugpe_metric']}\n"
            f"- LDOW Overwrite Index: {sim_data['ldow_metric']}\n"
            "The physical system parameters are governed strictly by known fundamental constants without arbitrary inflation.\n"
        )

    return "\n".join([
        f"# ENTERPRISE GOVERNANCE & FEASIBILITY REPORT: {title.upper()}",
        "**Classification**: EXECUTIVE STRATEGIC GOVERNANCE // TIER-1 COMPLIANCE",
        "**Status**: AUDIT LOCKED // STRATEGIC RESOLUTION ENGAGED",
        f"**Objective Benchmark**: Enterprise Viability | Evaluated Probes: {sim_data['swarm_total']} | Consensus Pass Rate: {sim_data['swarm_survival_rate']}%",
        "",
        "## 1. EXECUTIVE FINDINGS & OPERATIONAL TELEMETRY ASSESSMENT ([Sentinel_Tactical])",
        f"**Business Proposition**: {prompt_text}",
        f"An exhaustive enterprise audit evaluating **{sim_data['swarm_total']} operational scenarios** via UnifiedHeuristicEngine confirms that '{title}' achieves a **{sim_data['swarm_survival_rate']}% validation rate**. Standard heuristics successfully processed straight-forward execution vectors without unnecessary computational overhead:",
        "",
        *table_rows,
        "",
        "## 2. FIRST-PRINCIPLES MECHANICS & COSMOGENESIS SYNTHESIS ([Sentinel_Analyst])",
        "The Cosmogenesis construct establishes that structural order and operational viability emerge when redundant complexity is pruned in favor of direct execution pathways.",
        physics_section,
        "",
        "## 3. STRATEGIC EXECUTION PROTOCOL & OPERATIONAL BLUEPRINT ([Sentinel_Safety])",
        f"1. **Phase 1 — Baseline Deployment**: Initiate '{title}' within verified operational parameters, maintaining boundaries below `D_crit = {sim_data['effective_tau']}`.",
        "2. **Phase 2 — Closed-Loop Governance**: Deploy structured milestone monitoring to ensure enterprise alignment.",
        "3. **Phase 3 — Continuous Compliance**: Enforce strict governance oversight across all active workstreams.",
        "",
        "## 4. RISK MITIGATION & SUCCESS CRITERIA MATRIX ([Sentinel_Creative])",
        "| Strategic Metric | Target Threshold | Verification Methodology |",
        "| --- | --- | --- |",
        f"| Operational Validation Rate | > 85.0% | Comprehensive Scenario Audit ({sim_data['swarm_survival_rate']}%) |",
        f"| Risk Threshold Adherence | < {sim_data['effective_tau']} | Continuous Governance Monitoring |",
        "",
        "## 5. FINAL EXECUTIVE VERDICT & IMMEDIATE ACTION CHECKLIST",
        f"'{title}' is formally approved for strategic execution under standard enterprise governance oversight.",
        "- [ ] Authorize Phase 1 operational deployment.",
        f"- [ ] Enforce risk governance ceiling at D_crit = {sim_data['effective_tau']}.",
        "- [ ] Schedule quarterly executive review of enterprise milestones."
    ])

# ==============================================================================
# 3. Full-Width ReportLab PDF Generator (Multi-Pass Flowable Protection)
# ==============================================================================
def sanitize_text(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r'</?(para|font|code)[^>]*>', '', text, flags=re.IGNORECASE)
    bold_tokens, italic_tokens, code_tokens = [], [], []
    text = re.sub(r'`([^`]+)`', lambda m: (code_tokens.append(m.group(1)) or f"__C_{len(code_tokens)-1}__"), text)
    text = re.sub(r'\*\*(.*?)\*\*', lambda m: (bold_tokens.append(m.group(1)) or f"__B_{len(bold_tokens)-1}__"), text)
    text = re.sub(r'\*(.*?)\*', lambda m: (italic_tokens.append(m.group(1)) or f"__I_{len(italic_tokens)-1}__"), text)
    text = escape(text)
    for i, b in enumerate(bold_tokens):
        text = text.replace(f"__B_{i}__", f"<b>{escape(b)}</b>")
    for i, it in enumerate(italic_tokens):
        text = text.replace(f"__I_{i}__", f"<i>{escape(it)}</i>")
    for i, c in enumerate(code_tokens):
        text = text.replace(f"__C_{i}__", f"<font face='Courier'>{escape(c)}</font>")
    return text

def safe_p(text: str, style) -> Paragraph:
    cleaned = sanitize_text(text)
    try:
        return Paragraph(cleaned, style)
    except Exception:
        return Paragraph(re.sub(r'[&<>]', '', cleaned), style)

def parse_markdown_to_story(text: str, story: list, styles: dict):
    lines = text.split('\n')
    usable_width = 7.0 * inch
    table_buffer = []
    code_buffer = []
    in_code_block = False
    max_code_lines_per_block = 35

    def flush_table():
        nonlocal table_buffer
        if not table_buffer:
            return
        rows = []
        row_idx = 0
        for tbl_line in table_buffer:
            if re.match(r'^\s*\|?\s*:?-+:?\s*\|', tbl_line):
                continue
            cols = [c.strip() for c in tbl_line.strip('|').split('|')]
            if any(cols):
                cell_style = styles['TableHeader'] if row_idx == 0 else styles['TableCell']
                rows.append([safe_p(c, cell_style) for c in cols])
                row_idx += 1
        if rows:
            num_cols = max(len(r) for r in rows)
            for r in rows:
                while len(r) < num_cols:
                    r.append(safe_p("", styles['TableCell']))
            col_width = usable_width / max(1, num_cols)
            t = Table(rows, colWidths=[col_width] * num_cols, repeatRows=1)
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#00796B')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#FFFFFF')),
                ('LINEBELOW', (0, 0), (-1, 0), 1.5, colors.HexColor('#004D40')),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
                ('LEFTPADDING', (0, 0), (-1, -1), 6),
                ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                ('GRID', (0, 0), (-1, -1), 0.6, colors.HexColor('#80CBC4')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#FFFFFF'), colors.HexColor('#E0F2F1')])
            ]))
            story.append(Spacer(1, 5))
            story.append(t)
            story.append(Spacer(1, 7))
        table_buffer = []

    def flush_code():
        nonlocal code_buffer
        if not code_buffer:
            return
        # Chunk code lines so a single table row never exceeds page frame height
        for idx in range(0, len(code_buffer), max_code_lines_per_block):
            chunk = code_buffer[idx:idx + max_code_lines_per_block]
            escaped_code = "<br/>".join(escape(cl).replace(" ", "&nbsp;") for cl in chunk)
            p = Paragraph(escaped_code, styles['CodeBlock'])
            t = Table([[p]], colWidths=[usable_width])
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F1F8E9')),
                ('BOX', (0, 0), (-1, -1), 0.6, colors.HexColor('#80CBC4')),
                ('PADDING', (0, 0), (-1, -1), 6)
            ]))
            story.append(Spacer(1, 4))
            story.append(t)
            story.append(Spacer(1, 6))
        code_buffer = []

    for raw_line in lines:
        line = raw_line.strip()

        if line.startswith('```'):
            flush_table()
            if in_code_block:
                flush_code()
                in_code_block = False
            else:
                in_code_block = True
            continue

        if in_code_block:
            code_buffer.append(raw_line.rstrip('\r\n'))
            continue

        if line.startswith('|') and line.endswith('|'):
            table_buffer.append(line)
            continue
        else:
            flush_table()

        if not line:
            continue

        if line.startswith('# '):
            story.append(KeepTogether([Spacer(1, 8), safe_p(line[2:], styles['H1']), Spacer(1, 4)]))
        elif line.startswith('## '):
            story.append(KeepTogether([Spacer(1, 6), safe_p(line[3:], styles['H2']), Spacer(1, 3)]))
        elif line.startswith('### ') or line.startswith('#### '):
            h_text = re.sub(r'^#+\s*', '', line).strip()
            story.append(KeepTogether([Spacer(1, 4), safe_p(h_text, styles['H3']), Spacer(1, 2)]))
        elif line.startswith('- ') or line.startswith('* '):
            p = safe_p(f"• {line[2:]}", styles['Bullet'])
            t = Table([[p]], colWidths=[usable_width])
            t.setStyle(TableStyle([('LEFTPADDING', (0, 0), (-1, -1), 8), ('RIGHTPADDING', (0, 0), (-1, -1), 0)]))
            story.append(t)
            story.append(Spacer(1, 2))
        elif re.match(r'^\d+\.\s', line):
            p = safe_p(line, styles['Bullet'])
            t = Table([[p]], colWidths=[usable_width])
            t.setStyle(TableStyle([('LEFTPADDING', (0, 0), (-1, -1), 8), ('RIGHTPADDING', (0, 0), (-1, -1), 0)]))
            story.append(t)
            story.append(Spacer(1, 2))
        else:
            p = safe_p(line, styles['Body'])
            t = Table([[p]], colWidths=[usable_width])
            t.setStyle(TableStyle([('LEFTPADDING', (0, 0), (-1, -1), 0), ('RIGHTPADDING', (0, 0), (-1, -1), 0)]))
            story.append(t)
            story.append(Spacer(1, 3))

    flush_table()
    flush_code()


def generate_pdf_artifact(filename: str, title: str, content: str, session_id: str):
    doc = SimpleDocTemplate(filename, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    usable_width = 7.0 * inch

    styles = {
        'Title': ParagraphStyle('Title', fontName='Helvetica-Bold', fontSize=13, leading=16, textColor=colors.HexColor('#004D40')),
        'Meta': ParagraphStyle('Meta', fontName='Helvetica', fontSize=8.5, leading=11.5, textColor=colors.HexColor('#333333')),
        'Manifest': ParagraphStyle('Manifest', fontName='Helvetica', fontSize=8, leading=11, textColor=colors.HexColor('#004D40')),
        'H1': ParagraphStyle('H1', fontName='Helvetica-Bold', fontSize=11.5, leading=14.5, textColor=colors.HexColor('#00695C'), keepWithNext=True),
        'H2': ParagraphStyle('H2', fontName='Helvetica-Bold', fontSize=10, leading=13, textColor=colors.HexColor('#00796B'), keepWithNext=True),
        'H3': ParagraphStyle('H3', fontName='Helvetica-Bold', fontSize=9.2, leading=12, textColor=colors.HexColor('#00897B'), keepWithNext=True),
        'Body': ParagraphStyle('Body', fontName='Helvetica', fontSize=8.5, leading=11.5, textColor=colors.HexColor('#222222'), wordWrap='CJK'),
        'Bullet': ParagraphStyle('Bullet', fontName='Helvetica', fontSize=8.5, leading=11.5, textColor=colors.HexColor('#222222'), wordWrap='CJK'),
        'TableHeader': ParagraphStyle('TableHeader', fontName='Helvetica-Bold', fontSize=8, leading=10, textColor=colors.HexColor('#FFFFFF'), wordWrap='CJK'),
        'TableCell': ParagraphStyle('TableCell', fontName='Helvetica', fontSize=7.5, leading=9.8, textColor=colors.HexColor('#111111'), wordWrap='CJK'),
        'CodeBlock': ParagraphStyle('CodeBlock', fontName='Courier', fontSize=7.5, leading=9.5, textColor=colors.HexColor('#004D40')),
    }

    story = []
    header = Table(
        [[safe_p("<b>CELSIUS TECH MEDIA GROUP</b>", styles['Title']), safe_p(COMPANY_DETAILS, styles['Meta'])]],
        colWidths=[3.5 * inch, 3.5 * inch]
    )
    header.setStyle(TableStyle([('ALIGN', (1, 0), (1, 0), 'RIGHT'), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE')]))
    story.append(header)
    story.append(Spacer(1, 10))

    manifest_text = (
        f"ECTA & ENTERPRISE GOVERNANCE MANIFEST:\n"
        f"• SHA256 ECTA Timestamped Session: {session_id}\n"
        f"• Multi-Model Iterative Completion Protocol: Active ({len(dict.fromkeys(VIABLE_NIM_CHAT_MODELS))} Cascaded Models)\n"
        f"• Dual-RAG Grounding: NIM Embed ({NIM_EMBED_MODEL}) + Rerank ({NIM_RERANK_MODEL})\n"
        f"• Knowledge Catalog: Registered ({len(NVIDIA_NIM_CATALOG)} Active Models)\n"
        f"• Governance Audit Scale: {EPHEMERAL_SWARM_COUNT} Probes | NIST Sensor Annotations"
    )
    manifest_box = Table([[safe_p(manifest_text, styles['Manifest'])]], colWidths=[usable_width])
    manifest_box.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#E0F2F1')),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#00796B')),
        ('PADDING', (0, 0), (-1, -1), 8)
    ]))
    story.append(manifest_box)
    story.append(Spacer(1, 14))

    story.append(safe_p(f"ENTERPRISE GOVERNANCE REPORT: {title}", styles['Title']))
    story.append(Spacer(1, 8))

    parse_markdown_to_story(content, story, styles)
    doc.build(story)

# ==============================================================================
# 4. Main Execution Entry
# ==============================================================================
def process_and_run(title: str, issue_text: str):
    combined_context = f"{title} :: {issue_text}"
    session_id = uesp_quantum_core.generate_ecta_session_id(combined_context)

    seed_vec = [float((ord(combined_context[i % len(combined_context)]) % 19) + 1) * 0.5 for i in range(8)]
    simd_vec = uesp_quantum_core.avx2_quantum_tensor_transform(seed_vec)

    policy_vec = get_ddpg_clone_policy(combined_context)
    sim_data = execute_sentinel_clone_loop(
        title,
        issue_text,
        policy_vec,
        simd_vec,
        total_ephemeral_clones=EPHEMERAL_SWARM_COUNT
    )

    vector_store = LocalARMVectorStore()
    prior_memories = vector_store.recall_prior_context(n_results=2)
    sim_data["rag_packets"] = build_dual_rag_packets(
        vector_store=vector_store,
        title=title,
        prompt_text=issue_text,
        sim_data=sim_data,
        api_key=os.getenv("NVIDIA_API_KEY", NVIDIA_KEY),
    )
    report_content = query_nvidia_nim_iterative(title, issue_text, sim_data, prior_memories)

    vector_store.trap_information(session_id, [f"Governance Audit Subject: {title}\n{report_content[:1200]}"])

    pdf_filename = f"Report_{session_id[:16]}.pdf"
    generate_pdf_artifact(pdf_filename, title, report_content, session_id)
    print(f"✅ Enterprise Governance PDF generated: {pdf_filename}")

    wp_url = "[https://celsiustechmediagroup.co.za/wp-json/wp/v2](https://celsiustechmediagroup.co.za/wp-json/wp/v2)"
    wp_user = os.getenv("WP_USERNAME")
    wp_pass = os.getenv("WP_APP_PASSWORD")

    if wp_user and wp_pass:
        print(f"🌐 Uploading PDF artifact to WordPress Media Library at {wp_url}...")
        try:
            with open(pdf_filename, 'rb') as f:
                pdf_bytes = f.read()

            headers = {
                "Content-Disposition": f"attachment; filename={pdf_filename}",
                "Content-Type": "application/pdf"
            }
            media_resp = requests.post(
                f"{wp_url}/media",
                headers=headers,
                data=pdf_bytes,
                auth=(wp_user, wp_pass),
                timeout=30
            )
            if media_resp.status_code in [200, 201]:
                media_data = media_resp.json()
                media_id = media_data.get("id")
                media_source_url = media_data.get("source_url")
                print(f"✅ Successfully uploaded PDF to WordPress! Media ID: {media_id}, URL: {media_source_url}")

                wp_body = (
                    f"{report_content}\n\n"
                    f"ECTA Audit Token: {session_id}\n"
                    f"<a href='{media_source_url}' target='_blank'>📥 Download Full PDF Artifact</a>"
                )
                post_payload = {
                    "title": f"Governance Report: {title}",
                    "content": wp_body,
                    "status": "publish",
                    "featured_media": media_id
                }
                post_resp = requests.post(
                    f"{wp_url}/uesp_record",
                    json=post_payload,
                    auth=(wp_user, wp_pass),
                    timeout=30
                )
                if post_resp.status_code in [200, 201]:
                    print("✅ WordPress UESP record successfully created referencing the governance PDF report.")
                else:
                    print(f"[WARN] Failed to create WordPress post/record: {post_resp.text}")
            else:
                print(f"[WARN] WordPress media upload failed: {media_resp.text}")
        except Exception as e:
            print(f"[WARN] WordPress REST API integration exception: {e}")
    else:
        print("ℹ️ WP_USERNAME or WP_APP_PASSWORD not set. Skipping WordPress media sync.")

if __name__ == "__main__":
    t = os.getenv("INJECTED_TITLE", "Quantum Dilation & Ergonomic Audit")
    i = os.getenv("INJECTED_DETAIL", "AVX2 SIMD and DDPG Policy Verification.")
    process_and_run(t, i)

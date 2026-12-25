import os
import re
import io
import html
import math
import json
import hashlib
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import List, Tuple
from xml.sax.saxutils import escape

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry
import onnxruntime as ort
import numpy as np
import chromadb
from PIL import Image as PILImage

import uesp_quantum_core  # Compiled Rust Module

try:
    from local_engine import ShadowCloneMemory, TeacherStudentDistillation, PIDController
    HAS_LOCAL_ENGINE = True
except ImportError:
    ShadowCloneMemory = TeacherStudentDistillation = PIDController = None
    HAS_LOCAL_ENGINE = False

try:
    import em_sand_bench
    HAS_EM_SAND_BENCH = True
except ImportError:
    em_sand_bench = None
    HAS_EM_SAND_BENCH = False

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch

# ==============================================================================
# Credentials, Endpoints & Model Cascade
# ==============================================================================
WP_BASE_URL = "https://celsiustechmediagroup.co.za/wp-json/wp/v2"
WP_RECORD_URL = f"{WP_BASE_URL}/uesp_record"
WP_MEDIA_URL = f"{WP_BASE_URL}/media"
WP_USER = os.getenv("WP_USERNAME")
WP_PASS = os.getenv("WP_APP_PASSWORD")
NEWS_KEY = os.getenv("NEWS_API_KEY")
NVIDIA_KEY = os.getenv("NVIDIA_API_KEY")

LOGO_URL = "https://celsiustechmediagroup.co.za/wp-content/uploads/2026/01/CTMG.webp"
NVIDIA_ENDPOINT = os.getenv("NVIDIA_ENDPOINT", "https://integrate.api.nvidia.com/v1/chat/completions")
NIM_EMBEDDINGS_ENDPOINT = os.getenv(
    "NIM_EMBEDDINGS_ENDPOINT",
    "https://integrate.api.nvidia.com/v1/embeddings",
)
NIM_RERANK_ENDPOINT = os.getenv(
    "NIM_RERANK_ENDPOINT",
    "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3-5-rerank-1b/reranking",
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

EPHEMERAL_SWARM_COUNT = 200
ONNX_MODEL_PATH = "ddpg_sentinel_policy.onnx"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "arm_memory_db")
DISTILL_MEM_PATH = os.path.join(BASE_DIR, "distillation_memory.json")
RAG_CACHE_DIR = os.path.join(BASE_DIR, "rag_cache")
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")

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

    # Language, Reasoning & Agentic Models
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
    "llama_3.1_nemotron_safety_guard": "nvidia/llama-3.1-nemotron-safety-guard-8b-v3",
}

COMPANY_DETAILS = (
    "Celsius Tech Media Group\n"
    "Email: info@celsiustechmediagroup.co.za\n"
    "Web: celsiustechmediagroup.co.za\n"
    "Engine: UESP / PRCE Resolution Protocol"
)

SYSTEM_PROMPT = """
[EXECUTIVE CORPORATE GOVERNANCE & COSMOGENESIS RESOLUTION ENGINE]
You are an elite PhD-level AI Research Agent and senior enterprise executive advisory board operating
at the convergence of Advanced Quantum Physics, Astrophysics, Physical Ergonomics, and Design Ergonomics.
Evaluate domain inputs using strategic tactical frameworks (diagnostic precision, structural integrity,
energy/flow equilibrium) and strict corporate governance terminology.

MANDATORY CORPORATE REPORT STRUCTURE:
1. Header Classification Block (Classification, Status, SLA & Benchmark)
2. Section 1: Executive Findings & Operational Telemetry Assessment ([Sentinel_Tactical]) with Markdown table
3. Section 2: First-Principles Mechanics & Cosmogenesis Synthesis ([Sentinel_Analyst]) — treat all supplied Python telemetry as locked; do not recalculate or alter it
4. Section 3: Strategic Execution Protocol & Operational Blueprint ([Sentinel_Safety])
5. Section 4: Risk Mitigation & Success Criteria Matrix ([Sentinel_Creative]) with Markdown table
6. Section 5: Final Executive Verdict & Immediate Action Checklist, ending with [AUDIT_REPORT_COMPLETE]

STRICT FORMATTING PROTOCOL:
- Structure output using clean Markdown headers (#, ##, ###), tables (| col | col |), and lists (- or 1.).
- Use PLAIN TEXT for all equations, code snippets, and variable names (e.g., Frame_t+1, Input_t, Render_Set(t)).
- DO NOT output raw HTML tags (NO <i>, <b>, <font>, <para>, or <code> tags).
- DO NOT use LaTeX delimiters ($ or \\).
"""

# ==============================================================================
# HTML / ReportLab Sanitization Helpers (Python 3.10+ compatible)
# ==============================================================================
class EphemeralSentinelParser(HTMLParser):
    """Extracts pure text nodes to guarantee ReportLab tag stack stability."""
    def __init__(self):
        super().__init__()
        self.text_chunks = []

    def handle_data(self, data):
        self.text_chunks.append(data)

    def get_clean_text(self):
        return "".join(self.text_chunks)


def sanitize_reportlab_text(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"</?(para|font|code)[^>]*>", "", text, flags=re.IGNORECASE)

    bold_tokens = []
    italic_tokens = []

    def _save_bold(match):
        bold_tokens.append(match.group(1))
        return f"__RL_BOLD_{len(bold_tokens)-1}__"

    def _save_italic(match):
        italic_tokens.append(match.group(1))
        return f"__RL_ITALIC_{len(italic_tokens)-1}__"

    text = re.sub(r"\*\*(.*?)\*\*", _save_bold, text)
    text = re.sub(r"\*(.*?)\*", _save_italic, text)

    text = escape(text)
    for i, b_text in enumerate(bold_tokens):
        text = text.replace(f"__RL_BOLD_{i}__", f"<b>{escape(b_text)}</b>")
    for i, i_text in enumerate(italic_tokens):
        text = text.replace(f"__RL_ITALIC_{i}__", f"<i>{escape(i_text)}</i>")
    return text


def safe_paragraph(text: str, style) -> Paragraph:
    sanitized = sanitize_reportlab_text(text)
    try:
        return Paragraph(sanitized, style)
    except Exception:
        fallback = re.sub(r"[&<>]", "", sanitized)
        return Paragraph(fallback, style)


# ==============================================================================
# UGPE & LDOW Multi-Regime Diagnostic & State-Overwrite Engine
# ==============================================================================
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
        projected = [max(0.0, min(1.0, float(x))) for x in vec]
        dist_sq = sum((float(orig) - proj) ** 2 for orig, proj in zip(vec, projected))
        return projected, math.sqrt(dist_sq)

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
        uesp_u, prce_u = max(c.eps, tel.uesp), max(0.0, tel.prce)
        tti_u, delta_sr_u = max(c.eps, tel.tti), max(c.eps, tel.delta_sr)
        bd_u = max(0.05, tel.friction_bd)
        total = 0.0
        for i in range(n_steps + 1):
            u = i * du
            mod = 1.0 + 0.05 * math.sin(math.pi * u / (tau + c.eps))
            val = ((uesp_u * prce_u * mod) / (abs(bd_u + (1.0 - tti_u)) + c.eps)) * (c.n_bridge / (abs(delta_sr_u) + c.eps))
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


# ==============================================================================
# NIM Retrieval & Dual-RAG + Persistent Vector Store
# ==============================================================================
def _deterministic_fallback_embedding(text: str, dim: int = 384) -> List[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    vec = rng.standard_normal(dim).astype(np.float32)
    return (vec / max(float(np.linalg.norm(vec)), 1e-8)).tolist()


def nim_embed_texts(texts: List[str], api_key: str | None = None) -> List[List[float]]:
    key = api_key or os.getenv("NVIDIA_API_KEY", NVIDIA_KEY)
    if not texts:
        return []
    if key:
        try:
            resp = requests.post(
                NIM_EMBEDDINGS_ENDPOINT,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": NIM_EMBED_MODEL, "input": texts, "input_type": "passage"},
                timeout=(10, 60),
            )
            if resp.status_code == 200:
                rows = resp.json().get("data", [])
                if len(rows) == len(texts):
                    return [r["embedding"] for r in rows]
        except Exception as e:
            print(f"[WARN] NIM embedding fallback: {e}")
    return [_deterministic_fallback_embedding(t) for t in texts]


def nim_rerank_passages(query: str, passages: List[str], api_key: str | None = None, top_n: int = 4) -> List[str]:
    key = api_key or os.getenv("NVIDIA_API_KEY", NVIDIA_KEY)
    deduped = list(dict.fromkeys(p.strip() for p in passages if p and p.strip()))
    if len(deduped) <= top_n or not key:
        return deduped[:top_n]
    try:
        resp = requests.post(
            NIM_RERANK_ENDPOINT,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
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
        print(f"[WARN] NIM rerank fallback: {e}")
    return deduped[:top_n]


class LocalARMVectorStore:
    def __init__(self, db_dir=DB_PATH):
        self.client = chromadb.PersistentClient(path=db_dir)
        self.collection = self.client.get_or_create_collection(name="arm_doc_memory", metadata={"hnsw:space": "cosine"})

    def trap_information(self, doc_id: str, text_chunks: list):
        ids = [f"{doc_id}_{i}" for i in range(len(text_chunks))]
        embeddings = nim_embed_texts(text_chunks, api_key=os.getenv("NVIDIA_API_KEY", NVIDIA_KEY))
        self.collection.upsert(
            ids=ids,
            documents=text_chunks,
            embeddings=embeddings,
            metadatas=[{"source": doc_id} for _ in text_chunks],
        )

    def recall_prior_context(self, n_results: int = 3) -> list:
        count = self.collection.count()
        if count == 0:
            return []
        return self.collection.get(limit=min(n_results, count)).get("documents", [])


def build_dual_rag_packets(vector_store: LocalARMVectorStore, title: str, prompt_text: str, sim_data: dict, api_key: str | None = None) -> dict:
    os.makedirs(RAG_CACHE_DIR, exist_ok=True)
    pool = list(vector_store.recall_prior_context(n_results=12))
    pool.append(f"[LOCKED_TELEMETRY] UGPE_LDOW={json.dumps(sim_data.get('ugpe_ldow_diag', {}), sort_keys=True)}")
    if sim_data.get("em_bench"):
        pool.append(f"[EM_BENCH] {json.dumps(sim_data['em_bench'], sort_keys=True)}")

    cache_key = hashlib.sha256(f"{title}|{prompt_text}|{json.dumps(pool, sort_keys=True)}".encode("utf-8")).hexdigest()[:24]
    cache_path = os.path.join(RAG_CACHE_DIR, f"{cache_key}.json")
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    packets = {
        "kimi_rag": nim_rerank_passages(f"Synthesis & precedent for {title}: {prompt_text}", pool, api_key=api_key, top_n=4),
        "inkling_rag": nim_rerank_passages(f"Invariants, D_crit, poof & sign checks for {title}", pool, api_key=api_key, top_n=4),
    }
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(packets, f, indent=2)
    except Exception:
        pass
    return packets


# ==============================================================================
# Heuristic Swarm, EM Sand Bridge & ONNX Fallback
# ==============================================================================
class UnifiedHeuristicEngine:
    def __init__(self, goal_vector, covariance_matrix, target_distribution, k_constant=0.666, max_threshold=12.0):
        self.goal = np.array(goal_vector, dtype=float)
        self.sigma = np.array(covariance_matrix, dtype=float)
        self.sigma_inv = np.linalg.inv(self.sigma + np.eye(self.sigma.shape[0]) * 1e-5)
        self.q_dist = np.array(target_distribution, dtype=float)
        self.q_dist /= np.sum(self.q_dist)
        self.k = float(k_constant)
        self.d_crit = self.k * float(max_threshold)

    def evaluate_shadow_clone(self, clone_id: int, state_vector: list, p_distribution: list) -> dict:
        state = np.array(state_vector, dtype=float)
        h_euc = float(np.linalg.norm(self.goal - state))
        diff = self.goal - state
        h_mah = float(np.sqrt(max(0.0, float(np.dot(diff.T, np.dot(self.sigma_inv, diff))))))
        p = np.clip(np.array(p_distribution, dtype=float) / np.sum(p_distribution), 1e-10, 1.0)
        q = np.clip(self.q_dist, 1e-10, 1.0)
        h_kl = float(np.sum(p * np.log(p / q)))
        h_scaled = self.k * ((0.35 * h_euc) + (0.45 * h_mah) + (0.20 * h_kl))
        if h_scaled > self.d_crit or np.isinf(h_kl) or np.isnan(h_scaled):
            return {"clone_id": clone_id, "status": "POOF", "score": h_scaled}
        return {"clone_id": clone_id, "status": "SURVIVED", "score": h_scaled}


def run_em_sand_benchmark_bridge(title: str, prompt_text: str) -> dict:
    if not HAS_EM_SAND_BENCH:
        return {"available": False, "lattice_type": "quartz_sio2"}
    combined = f"{title} {prompt_text}".lower()
    lattice = os.getenv("EM_LATTICE_TYPE") or (
        "dark_sector_non_em" if any(k in combined for k in ("dark", "non-em", "neutrino"))
        else "corundum_al2o3" if any(k in combined for k in ("corundum", "al2o3"))
        else "glass_amorphous" if any(k in combined for k in ("glass", "amorphous"))
        else "quartz_sio2"
    )
    default_em = 0.0 if lattice in ("dark_sector_non_em", "neutrino_weak_neutral", "neutron_nuclear_neutral", "em_neutral_dark_proxy") else 0.5
    em_coupling = float(os.getenv("EM_COUPLING", default_em))
    weathering = float(os.getenv("EM_WEATHERING_INDEX", 0.15))
    sim_out = em_sand_bench.run_simulation(
        steps=40, target_mass_gev=em_sand_bench.DM_THRESHOLD_GEV, em_coupling=em_coupling,
        qd_radius_nm=3.2, lattice_type=lattice, weathering_index=weathering,
        time_dilation=em_sand_bench.DEFAULT_TIME_DILATION, cadence_hz=em_sand_bench.DEFAULT_CADENCE_HZ,
    )
    probe_out = em_sand_bench.isolate_silent_passenger_probe(
        steps=80, probe_step=40, probe_amplitude_gev=4.0, qd_radius_nm=3.2,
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
    engine = UGPELDOWEngine()
    norm_vec = [max(0.0, min(1.0, abs(float(x)))) for x in (policy_vec or [0.75, 0.65, 0.25, 0.85])[:4]]
    while len(norm_vec) < 4:
        norm_vec.append(0.5)
    pass_ratio = max(0.0, min(1.0, float(sim_data.get("swarm_survival_rate", 100.0)) / 100.0))
    pruned = float(sim_data.get("swarm_dispelled", 0))
    total = max(1.0, float(sim_data.get("swarm_total", EPHEMERAL_SWARM_COUNT)))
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
        gamma_val, corr_val, m_eff_val, gamma_phase_val = 0.12, 0.1, 1.2, 0.15

    diag = engine.step(SystemTelemetry(
        nodes=1.0 + pass_ratio, protocols=1.2, filters=1.15, time_space_eff=1.1,
        bottlenecks=max(0.1, pruned / total * 5.0), corruption=corr_val,
        p_cool=25.0, decoherence_gamma=gamma_val, c_ctl=10.0,
        logos_sum=float(engine.cfg.n_bridge), resistance_sum=5_184.0, church_factor=7.0,
        t_decay=1.0, s_frag=1.0, uesp=0.88, prce=0.91,
        friction_bd=max(0.05, d_crit_val - 4.0), tti=0.72,
        delta_sr=max(1.0, float(len(title) + len(prompt_text))), tau_horizon=1.0,
        m_eff=m_eff_val, m_nominal=1.0, f_drive=20.0, f_drag=4.0, grad_v_pot=1.5, velocity=1.5,
        ricci_scalar_e=0.6, trace_stress_energy=0.59, ricci_scalar_q=1.2, gamma_phase=gamma_phase_val,
        state_vec=norm_vec, target_vec=[0.9, 0.9, 0.9, 0.9], base_drift=0.25,
    ))
    return {
        "g_ugpe_full": round(diag.g_ugpe_full, 4), "shi_curv": round(diag.shi_curv, 4),
        "symbolic_drive": round(diag.symbolic_drive, 4), "sovereign_outcome": round(diag.sovereign_outcome, 4),
        "phi_newton": round(diag.phi_newton, 4), "phi_einstein": round(diag.phi_einstein, 4),
        "kappa_q": round(diag.kappa_q, 4), "c_q": round(diag.c_q, 4), "drift_tot": round(diag.drift_tot, 4),
        "overwrite_triggered": diag.overwrite_triggered, "gain_mode": diag.gain_mode,
        "alpha_drift": round(diag.alpha_drift, 4), "alpha_collapse": round(diag.alpha_collapse, 4),
        "alpha_eff": round(diag.alpha_eff, 4), "projection_distance": round(diag.projection_distance, 4),
        "effective_m_eff": round(diag.effective_m_eff, 4), "next_state": [round(v, 4) for v in diag.next_state],
    }


def get_ddpg_clone_policy(prompt_text: str) -> list:
    if os.path.exists(ONNX_MODEL_PATH):
        try:
            session = ort.InferenceSession(ONNX_MODEL_PATH, providers=["CPUExecutionProvider"])
            input_name = session.get_inputs()[0].name
            rng = np.random.default_rng(seed=sum(ord(c) for c in prompt_text) % (2**32))
            out = session.run(None, {input_name: rng.uniform(0.2, 0.85, size=(1, 16)).astype(np.float32)})[0]
            return [round(float(x), 4) for x in out[0][:4]]
        except Exception as e:
            print(f"[WARN] ONNX inference fallback: {e}")
    return [0.75, 0.65, 0.25, 0.85]


def execute_sentinel_clone_loop(title: str, prompt_text: str, policy_vec: list, simd_vec: list, total_ephemeral_clones: int = EPHEMERAL_SWARM_COUNT) -> dict:
    np.random.seed(42)
    goal_vec = [1.0, 0.8, -0.5, 1.2]
    cov_matrix = [[2.1, 0.4, 0.1, 0.0], [0.4, 1.8, 0.3, 0.1], [0.1, 0.3, 1.2, 0.2], [0.0, 0.1, 0.2, 1.9]]
    engine = UnifiedHeuristicEngine(goal_vec, cov_matrix, [0.4, 0.3, 0.2, 0.1], k_constant=0.666, max_threshold=10.0)
    poofed, survived, dispelled = 0, 0, []
    for i in range(1, total_ephemeral_clones + 1):
        res = engine.evaluate_shadow_clone(i, goal_vec + np.random.normal(0, 3.5, size=4), np.random.dirichlet(np.ones(4)))
        if res["status"] == "POOF":
            poofed += 1
            if len(dispelled) < 5:
                dispelled.append({
                    "name": f"Clone_{i}_Heuristic",
                    "lens": "Unified Heuristic Stress Divergence",
                    "confidence": max(0.5, 1.0 - res["score"] / 20.0),
                    "critic": res["score"],
                })
        else:
            survived += 1
    requires_physics = any(kw in (title + prompt_text).lower() for kw in ["physics", "quantum", "vacuum", "gravitational", "energy", "cosmogenesis", "astrophysics", "speed"])
    sim_data = {
        "policy_vec": policy_vec, "effective_tau": engine.d_crit,
        "accepted": [
            {"name": "Sentinel_Tactical", "lens": "Operational Velocity & Execution Readiness", "confidence": 0.95, "critic": 0.10, "margin": 0.15},
            {"name": "Sentinel_Analyst", "lens": "Quantitative Convergence & First-Principles Logic", "confidence": 0.94, "critic": 0.12, "margin": 0.13},
            {"name": "Sentinel_Safety", "lens": "Risk Governance & Invariant Boundary Protection", "confidence": 0.98, "critic": 0.05, "margin": 0.20},
        ],
        "dispelled": dispelled, "swarm_total": total_ephemeral_clones, "swarm_passed": survived,
        "swarm_dispelled": poofed, "swarm_survival_rate": round((survived / max(1, total_ephemeral_clones)) * 100.0, 2),
        "requires_physics": requires_physics,
        "ugpe_metric": round(0.666 * 9.80665 * (len(prompt_text) % 10 + 1), 4) if requires_physics else None,
        "ldow_metric": round((9.80665 / 0.666) * 0.1, 4) if requires_physics else None,
        "simd_vector": [round(float(x), 4) for x in simd_vec],
        "em_bench": run_em_sand_benchmark_bridge(title, prompt_text),
    }
    sim_data["ugpe_ldow_diag"] = evaluate_ugpe_ldow_from_sim(title, prompt_text, sim_data, policy_vec)
    return sim_data


# ==============================================================================
# Multi-Model NIM Cascade + Inkling 2 Small RAG Audit
# ==============================================================================
def _trim_incomplete_tail(text: str) -> str:
    cleaned = text.rstrip()
    if not cleaned:
        return ""
    if cleaned.count("```") % 2 == 1:
        cleaned = cleaned[:cleaned.rfind("```")].rstrip()
    lines = cleaned.splitlines()
    while lines and not lines[-1].strip().endswith((".", "!", "?", ")", "]", "`", "|", ":")) and not lines[-1].strip().startswith("#"):
        lines.pop()
    return "\n".join(lines).rstrip()


def _finalize_report_closure(text: str, title: str, sim_data: dict) -> str:
    cleaned = _trim_incomplete_tail(text).replace("[AUDIT_REPORT_COMPLETE]", "").rstrip()
    if not re.search(r"(?im)^#+\s*5[\.\:]?\s+.*(verdict|checklist|ruling|conclusion)", cleaned):
        cleaned += (
            f"\n\n## 5. FINAL EXECUTIVE VERDICT & IMMEDIATE ACTION CHECKLIST\n"
            f"'{title}' is cleared under D_crit = {sim_data['effective_tau']}.\n"
            f"- [ ] Lock baseline telemetry and invariant thresholds.\n"
            f"- [ ] Verify UGPELDOWEngine post-step diagnostics.\n"
            f"- [ ] Archive ECTA governance manifest."
        )
    return cleaned


def run_aetheric_archon_onnx_synthesis(prompt_text: str, sim_data: dict) -> str:
    if not os.path.exists(ONNX_MODEL_PATH):
        return f"# UESP Diagnostic Report (Local Baseline)\n\nContext: {prompt_text}\n\nTelemetry: {json.dumps(sim_data.get('ugpe_ldow_diag', {}))}"
    session = ort.InferenceSession(ONNX_MODEL_PATH, providers=["CPUExecutionProvider"])
    vec = np.zeros((1, 16), dtype=np.float32)
    vec[0, :4] = [len(prompt_text) % 100 / 100.0, 0.45, 0.88, 0.12]
    out = session.run(None, {session.get_inputs()[0].name: vec})[0]
    return f"# UESP Diagnostic Report (ONNX Fallback)\n\nAction Tensor: {np.round(out[0], 4).tolist()}\n\nTelemetry: {json.dumps(sim_data.get('ugpe_ldow_diag', {}))}"


def query_nvidia_nim_iterative(title: str, prompt_text: str, sim_data: dict, prior_memories: list) -> str:
    api_key = os.getenv("NVIDIA_API_KEY", NVIDIA_KEY)
    if not api_key:
        return run_aetheric_archon_onnx_synthesis(prompt_text, sim_data)

    rag_packets = sim_data.get("rag_packets") or {"kimi_rag": prior_memories, "inkling_rag": prior_memories}
    base_prompt = (
        f"SUBJECT: {title}\nPROPOSITION: {prompt_text}\n"
        f"SWARM: {sim_data['swarm_passed']}/{sim_data['swarm_total']} ({sim_data['swarm_survival_rate']}%), D_crit={sim_data['effective_tau']}\n"
        f"UGPE_LDOW: {json.dumps(sim_data.get('ugpe_ldow_diag', {}), sort_keys=True)}\n"
        f"EM_BENCH: {json.dumps(sim_data.get('em_bench', {}), sort_keys=True)}\n"
        f"KIMI_RAG: {json.dumps(rag_packets.get('kimi_rag', []))}\n"
        f"INKLING_RAG: {json.dumps(rag_packets.get('inkling_rag', []))}\n"
        f"Deliver all 5 sections ending with [AUDIT_REPORT_COMPLETE]."
    )

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "Accept": "application/json"}
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504], raise_on_status=False)))

    accumulated = ""
    for model_name in dict.fromkeys(VIABLE_NIM_CHAT_MODELS):
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": base_prompt if not accumulated else f"{base_prompt}\n\nCONTINUE FROM:\n{_trim_incomplete_tail(accumulated)}"},
            ],
            "temperature": 0.25,
            "max_tokens": 4096,
        }
        if "inkling-2" in model_name:
            payload["reasoning_effort"] = "high"
        timeout = (10, 300 if ("kimi-k3.1-pro" in model_name or "inkling-2-small" in model_name) else 180)
        try:
            resp = session.post(NVIDIA_ENDPOINT, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 200:
                choice = resp.json()["choices"][0]
                content = choice["message"]["content"].strip()
                if content:
                    accumulated = content if not accumulated else f"{_trim_incomplete_tail(accumulated)}\n\n{content}"
                if choice.get("finish_reason") != "length" and "[AUDIT_REPORT_COMPLETE]" in accumulated:
                    break
        except Exception as e:
            print(f"[WARN] Model {model_name} failed: {e}")

    if not accumulated:
        return run_aetheric_archon_onnx_synthesis(prompt_text, sim_data)

    try:
        audit_resp = session.post(
            NVIDIA_ENDPOINT,
            headers=headers,
            json={
                "model": SECONDARY_NIM_MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Audit invariants & D_crit={sim_data['effective_tau']} against "
                            f"RAG={json.dumps(rag_packets.get('inkling_rag', []))}. Reply [INKLING_AUDIT_OK] "
                            f"or append fixes:\n{accumulated[-6000:]}"
                        ),
                    },
                ],
                "temperature": 0.15,
                "max_tokens": 1500,
                "reasoning_effort": "high",
            },
            timeout=(10, 240),
        )
        if audit_resp.status_code == 200:
            verdict = audit_resp.json()["choices"][0]["message"]["content"].strip()
            if verdict and "[INKLING_AUDIT_OK]" not in verdict:
                accumulated = f"{accumulated.rstrip()}\n\n### Inkling 2 Small RAG Invariant Audit\n{verdict}"
    except Exception as e:
        print(f"[WARN] Inkling RAG audit skipped: {e}")

    return _finalize_report_closure(accumulated, title, sim_data)


# ==============================================================================
# ReportLab PDF Generation (WebP->PNG Logo + Multi-Pass Flowables)
# ==============================================================================
def parse_markdown_to_story(text: str, story: list, styles: dict):
    lines = text.split("\n")
    usable_width = 7.0 * inch
    table_buffer = []

    def flush_table():
        nonlocal table_buffer
        if not table_buffer:
            return
        rows = []
        for tbl_line in table_buffer:
            if re.match(r"^\s*\|?\s*:?-+:?\s*\|", tbl_line):
                continue
            cols = [c.strip() for c in tbl_line.strip("|").split("|")]
            if any(cols):
                rows.append([safe_paragraph(c, styles["TableCell"]) for c in cols])
        if rows:
            num_cols = max(len(r) for r in rows)
            for r in rows:
                while len(r) < num_cols:
                    r.append(safe_paragraph("", styles["TableCell"]))
            t = Table(rows, colWidths=[usable_width / num_cols] * num_cols, repeatRows=1)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#00796B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#80CBC4")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#E0F2F1")]),
            ]))
            story.extend([Spacer(1, 4), t, Spacer(1, 6)])
        table_buffer = []

    for raw in lines:
        line = raw.strip()
        if line.startswith("|") and line.endswith("|"):
            table_buffer.append(line)
            continue
        flush_table()
        if not line or line == "...":
            continue
        if line.startswith("# "):
            story.append(KeepTogether([Spacer(1, 8), safe_paragraph(line[2:], styles["H1"]), Spacer(1, 4)]))
        elif line.startswith("## "):
            story.append(KeepTogether([Spacer(1, 6), safe_paragraph(line[3:], styles["H2"]), Spacer(1, 3)]))
        elif line.startswith("### ") or line.startswith("#### "):
            heading_text = re.sub(r"^#+\s*", "", line)
            story.append(KeepTogether([Spacer(1, 4), safe_paragraph(heading_text, styles["H3"]), Spacer(1, 2)]))
        elif line.startswith(("- ", "* ", "> ")):
            bullet_text = re.sub(r"^[-*>]\s*", "", line)
            story.append(safe_paragraph(f"• {bullet_text}", styles["Bullet"]))
            story.append(Spacer(1, 2))
        else:
            story.append(safe_paragraph(line, styles["Body"]))
            story.append(Spacer(1, 3))
    flush_table()


def generate_pdf_artifact(filename: str, title: str, content: str, session_id: str):
    doc = SimpleDocTemplate(filename, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = {
        "DocTitle": ParagraphStyle("DocTitle", fontName="Helvetica-Bold", fontSize=14, leading=17, textColor=colors.HexColor("#004D40")),
        "DocBody": ParagraphStyle("DocBody", fontName="Helvetica", fontSize=8.5, leading=11.5, textColor=colors.HexColor("#333333")),
        "CompBox": ParagraphStyle("CompBox", fontName="Helvetica", fontSize=8, leading=11, textColor=colors.HexColor("#004D40")),
        "H1": ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=colors.HexColor("#00695C"), keepWithNext=True),
        "H2": ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=10.5, leading=13.5, textColor=colors.HexColor("#00796B"), keepWithNext=True),
        "H3": ParagraphStyle("H3", fontName="Helvetica-Bold", fontSize=9.5, leading=12, textColor=colors.HexColor("#00897B"), keepWithNext=True),
        "Body": ParagraphStyle("Body", fontName="Helvetica", fontSize=8.5, leading=11.5, textColor=colors.HexColor("#222222")),
        "Bullet": ParagraphStyle("Bullet", fontName="Helvetica", fontSize=8.5, leading=11.5, leftIndent=12, textColor=colors.HexColor("#222222")),
        "TableCell": ParagraphStyle("TableCell", fontName="Helvetica", fontSize=7.5, leading=9.5, textColor=colors.HexColor("#111111")),
    }

    logo_img = None
    try:
        r = requests.get(LOGO_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        if r.status_code == 200 and r.content:
            pil_img = PILImage.open(io.BytesIO(r.content))
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            buf.seek(0)
            logo_img = Image(buf, width=1.8 * inch, height=0.6 * inch)
    except Exception as e:
        print(f"[WARN] Logo fallback: {e}")

    if not logo_img:
        logo_img = safe_paragraph("<b>CELSIUS TECH MEDIA GROUP</b>", styles["DocTitle"])

    story = [
        Table([[logo_img, safe_paragraph(COMPANY_DETAILS, styles["DocBody"])]], colWidths=[3.5 * inch, 3.5 * inch]),
        Spacer(1, 10),
    ]
    manifest = (
        f"ECTA & NIM DUAL-RAG MANIFEST:\n"
        f"• Session: {session_id}\n"
        f"• Primary / Verifier: {PRIMARY_NIM_MODEL} / {SECONDARY_NIM_MODEL}\n"
        f"• Embed / Rerank: {NIM_EMBED_MODEL} / {NIM_RERANK_MODEL}\n"
        f"• Catalog Models: {len(NVIDIA_NIM_CATALOG)}"
    )
    box = Table([[safe_paragraph(manifest, styles["CompBox"])]], colWidths=[7.0 * inch])
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#E0F2F1")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#004D40")),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.extend([box, Spacer(1, 14), safe_paragraph(f"UESP DIAGNOSTIC REPORT: {title}", styles["DocTitle"]), Spacer(1, 8)])
    parse_markdown_to_story(content, story, styles)
    doc.build(story)


# ==============================================================================
# User Artifact Bundler (JSON + Markdown + PDF) & WordPress Sync
# ==============================================================================
def write_user_artifact_bundle(
    session_id: str,
    title: str,
    issue_text: str,
    report_text: str,
    sim_data: dict,
    pdf_path: str,
    source_meta: dict | None = None,
) -> dict:
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    short_id = session_id[:12]
    md_path = os.path.join(ARTIFACT_DIR, f"Report_{short_id}.md")
    json_path = os.path.join(ARTIFACT_DIR, f"Artifact_{short_id}.json")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(
            f"# {title}\n\n"
            f"- Session ID: `{session_id}`\n"
            f"- PDF Artifact: `{os.path.basename(pdf_path)}`\n\n"
            f"{report_text}\n"
        )

    artifact_payload = {
        "schema": "uesp.user_artifact.v1",
        "session_id": session_id,
        "title": title,
        "source_input": issue_text,
        "source_metadata": source_meta or {},
        "files": {
            "pdf": os.path.abspath(pdf_path),
            "markdown": os.path.abspath(md_path),
            "json": os.path.abspath(json_path),
        },
        "telemetry": {
            "swarm_total": sim_data.get("swarm_total"),
            "swarm_passed": sim_data.get("swarm_passed"),
            "swarm_dispelled": sim_data.get("swarm_dispelled"),
            "swarm_survival_rate": sim_data.get("swarm_survival_rate"),
            "effective_tau": sim_data.get("effective_tau"),
            "ugpe_ldow_diag": sim_data.get("ugpe_ldow_diag", {}),
            "em_bench": sim_data.get("em_bench", {}),
        },
        "report_markdown": report_text,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(artifact_payload, f, indent=2)

    return artifact_payload["files"]


def sync_artifact_to_wp(title: str, report_text: str, session_id: str, pdf_name: str, artifact_files: dict):
    if not (WP_USER and WP_PASS):
        print("[INFO] WP_USERNAME/WP_APP_PASSWORD not set; skipping WordPress sync.")
        return

    pdf_url = None
    try:
        with open(pdf_name, "rb") as f:
            m_res = requests.post(
                WP_MEDIA_URL,
                headers={"Content-Disposition": f'attachment; filename="{pdf_name}"', "Content-Type": "application/pdf"},
                data=f,
                auth=(WP_USER, WP_PASS),
                timeout=30,
            )
        if m_res.status_code in (200, 201):
            pdf_url = m_res.json().get("source_url")
    except Exception as e:
        print(f"[WARN] WP media upload failed: {e}")

    download_line = (
        f"<a href='{pdf_url}' target='_blank'>Download Full PDF Artifact</a>"
        if pdf_url
        else f"Local Artifact: <code>{os.path.basename(pdf_name)}</code>"
    )
    wp_body = (
        f"{report_text}\n\n"
        f"ECTA Audit Token: {session_id}\n"
        f"Artifact JSON: {os.path.basename(artifact_files['json'])}\n"
        f"{download_line}"
    )
    res = requests.post(
        WP_RECORD_URL,
        json={"title": title, "content": wp_body, "status": "publish"},
        auth=(WP_USER, WP_PASS),
        timeout=30,
    )
    if res.status_code in (200, 201):
        print(f"✅ Published '{title}'")
    else:
        print(f"❌ Sync Failed: {res.status_code} - {res.text}")


def process_and_run(title: str, issue_text: str, source_meta: dict | None = None) -> dict:
    combined = f"{title} :: {issue_text}"
    if hasattr(uesp_quantum_core, "generate_ecta_session_id"):
        session_id = uesp_quantum_core.generate_ecta_session_id(combined)
    else:
        session_id = hashlib.sha256(combined.encode("utf-8")).hexdigest()

    seed_vec = [float((ord(combined[i % len(combined)]) % 19) + 1) * 0.5 for i in range(8)]
    if hasattr(uesp_quantum_core, "avx2_quantum_tensor_transform"):
        simd_vec = uesp_quantum_core.avx2_quantum_tensor_transform(seed_vec)
    else:
        simd_vec = seed_vec

    policy_vec = get_ddpg_clone_policy(combined)
    sim_data = execute_sentinel_clone_loop(title, issue_text, policy_vec, simd_vec, EPHEMERAL_SWARM_COUNT)

    vector_store = LocalARMVectorStore()
    prior_memories = vector_store.recall_prior_context(n_results=2)
    sim_data["rag_packets"] = build_dual_rag_packets(
        vector_store, title, issue_text, sim_data, api_key=os.getenv("NVIDIA_API_KEY", NVIDIA_KEY)
    )

    report_text = query_nvidia_nim_iterative(title, issue_text, sim_data, prior_memories)
    vector_store.trap_information(session_id, [f"Governance Audit Subject: {title}\n{report_text[:1200]}"])

    pdf_name = f"Report_{session_id[:12]}.pdf"
    generate_pdf_artifact(pdf_name, title, report_text, session_id)
    artifact_files = write_user_artifact_bundle(
        session_id=session_id,
        title=title,
        issue_text=issue_text,
        report_text=report_text,
        sim_data=sim_data,
        pdf_path=pdf_name,
        source_meta=source_meta,
    )
    sync_artifact_to_wp(title, report_text, session_id, pdf_name, artifact_files)
    return artifact_files


def run_harvest():
    # 1. Fetch News (South Africa Construction)
    if NEWS_KEY:
        news_url = f"https://newsapi.org/v2/everything?q=South+Africa+Construction&apiKey={NEWS_KEY}"
        try:
            news_res = requests.get(news_url, timeout=20).json()
            if news_res.get("articles"):
                for art in news_res["articles"][:2]:
                    title = f"News Analysis: {art['title']}"
                    detail = f"URL: {art['url']}\nSummary: {art.get('description', '')}"
                    process_and_run(title, detail, source_meta={"source": "newsapi", "url": art.get("url")})
        except Exception as e:
            print(f"❌ News API Error: {e}")

    # 2. Fetch Academic Journals (OpenAlex - Physics/Tech)
    try:
        acad_res = requests.get(
            "https://api.openalex.org/works?search=quantum+construction&filter=is_oa:true",
            timeout=20,
        ).json()
        if acad_res.get("results"):
            for paper in acad_res["results"][:2]:
                doi = paper.get("doi", "N/A")
                paper_title = paper.get("display_name", "Academic Paper")
                process_and_run(
                    f"Academic Audit: {paper_title}",
                    f"DOI: {doi}",
                    source_meta={"source": "openalex", "doi": doi},
                )
    except Exception as e:
        print(f"❌ OpenAlex API Error: {e}")


if __name__ == "__main__":
    if os.getenv("RUN_HARVEST", "").lower() in ("1", "true", "yes"):
        run_harvest()
    else:
        t = os.getenv("INJECTED_TITLE", "Quantum Dilation & Ergonomic Audit")
        i = os.getenv("INJECTED_DETAIL", "AVX2 SIMD and DDPG Policy Verification.")
        process_and_run(t, i, source_meta={"source": "env_injected"})

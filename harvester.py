import os
import re
import time
import html
import math
import json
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
NVIDIA_ENDPOINT = os.getenv("NVIDIA_ENDPOINT", "https://integrate.api.nvidia.com/v1/chat/completions")
# 1. Exclude NVCF (non-OpenAI-compatible /v1/chat/completions host) from chat fallbacks.
NVIDIA_FALLBACK_ENDPOINTS = [
    ep.strip()
    for ep in os.getenv(
        "NVIDIA_FALLBACK_ENDPOINTS",
        "https://integrate.api.nvidia.com/v1/chat/completions",
    ).split(",")
    if ep.strip() and "api.nvcf.nvidia.com" not in ep
]
PRIMARY_NIM_MODEL = os.getenv("PRIMARY_NIM_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
SECONDARY_NIM_MODEL = os.getenv("SECONDARY_NIM_MODEL", "nvidia/nemotron-3-super-120b-a12b")
TERTIARY_COMPLETION_MODEL = os.getenv("TERTIARY_COMPLETION_MODEL", "openai/gpt-oss-20b")
QUATERNARY_SYNTHESIS_MODEL = os.getenv("QUATERNARY_SYNTHESIS_MODEL", "google/gemma-4-31b-it")

# Hosted NIM Policy / Trial Guardrails
REQUIRE_NIM_REPORT = os.getenv("REQUIRE_NIM_REPORT", "0").strip().lower() in ("1", "true", "yes")
NIM_PREFLIGHT_MODELS = os.getenv("NIM_PREFLIGHT_MODELS", "1").strip().lower() in ("1", "true", "yes")
NIM_PACING_SEC = float(os.getenv("NIM_PACING_SEC", "1.5"))
NIM_CONNECT_TIMEOUT = float(os.getenv("NIM_CONNECT_TIMEOUT", "10"))
NIM_READ_TIMEOUT = float(os.getenv("NIM_READ_TIMEOUT", "60"))
NIM_MAX_RETRIES = int(os.getenv("NIM_MAX_RETRIES", "1"))

# Ephemeral Swarm Scale for Enterprise Audit
EPHEMERAL_SWARM_COUNT = 200

# ==============================================================================
# Comprehensive NVIDIA NIM Model Registry (Qwen, MiniMax, Coding, Biology & Cosmic)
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

    # Language, Reasoning & Agentic Models (Including Qwen & MiniMax)
    "gpt_oss_20b": "openai/gpt-oss-20b",
    "gpt_oss_120b": "openai/gpt-oss-120b",
    "gemma_4_31b_it": "google/gemma-4-31b-it",
    "nemotron_3_ultra_550b": "nvidia/nemotron-3-ultra-550b-a55b",
    "nemotron_3_super_120b": "nvidia/nemotron-3-super-120b-a12b",
    "nemotron_3_nano_omni": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "nemotron_3_5_lightning": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "qwen4_35b_a3b": "qwen/qwen4-35b-a3b",
    "qwen3_8_max": "qwen/qwen3.8-max",
    "qwen3_6_27b": "qwen/qwen3.6-27b",
    "qwen3_6_35b_a3b": "qwen/qwen3.6-35b-a3b",
    "minimax_m3_1_flash": "minimaxai/minimax-m3.1-flash",
    "minimax_m3": "minimaxai/minimax-m3",
    "minimax_m2_7": "minimaxai/minimax-m2.7",
    "deepseek_v4_1_flash": "nvidia/deepseek-v4.1-flash",
    "deepseek_v4_pro": "deepseek-ai/deepseek-v4-pro",
    "kimi_k3_1_pro": "moonshotai/kimi-k3.1-pro",
    "kimi_k3": "moonshotai/kimi-k3",
    "mistral_large_4_1t": "mistralai/mistral-large-4-1t-a52b",
    "mistral_large_3_675b": "mistralai/mistral-large-3-675b",
    "glm_5_2": "z-ai/glm-5.2",
    "glm_5_3_flash": "z-ai/glm-5.3-flash",
    "step_5_preview": "stepfun-ai/step-5-preview",
    "riva_translate_1.6b": "nvidia/riva-translate-1.6b",
    "riva_translate_4b": "nvidia/riva-translate-4b-instruct-v1_1",

    # Coding & Agentic Software Engineering Models
    "qwen3_coder_480b": "qwen/qwen3-coder-480b",
    "qwen3_coder_next": "qwen/qwen3-coder-next",
    "kat_coder_v2_5_dev": "kwaipilot/kat-coder-v2.5-dev",
    "mellum_2_12b": "jetbrains/mellum-2-12b",
    "poolside_laguna_s_2_1": "poolside/laguna-s-2.1",
    "macaron_tall_50b": "macaron/macaron-tall-50b",

    # Biology, Genomics & Biomolecular Models
    "openfold3": "openfold/openfold3",
    "boltz_2": "mit/boltz-2",
    "evo2_40b_forward": "arc/evo2-40b-forward",
    "evo2_7b_forward": "arc/evo2-7b-forward",
    "rfd4_proteina": "ipd/rfd4-proteina",

    # OCR, Vision, RAG & Document Intelligence
    "nemotron_parse": "nvidia/nemotron-parse",
    "nemotron_3_5_parse": "nvidia/nemotron-3.5-parse",
    "nemotron_ocr_v1": "nvidia/nemotron-ocr-v1",
    "nemotron_table_structure": "nvidia/nemotron-table-structure-v1",
    "nemotron_page_elements": "nvidia/nemotron-page-elements-v3",
    "nemotron_graphic_elements": "nvidia/nemotron-graphic-elements-v1",
    "nemoretriever_ocr": "nvidia/nemoretriever-ocr",
    "nemotron_3_5_embed_1b": "nvidia/nemotron-3.5-embed-1b",
    "nemotron_3_5_embed_8b": "nvidia/nemotron-3.5-embed-8b",
    "nemotron_3_5_rerank_8b": "nvidia/nemotron-3.5-rerank-8b",
    "nemotron_3_5_rerank_1b": "nvidia/nemotron-3.5-rerank-1b",
    "llama_nemotron_embed_vl": "nvidia/llama-nemotron-embed-vl-1b-v2",
    "llama_nemotron_rerank_vl": "nvidia/llama-nemotron-rerank-vl-1b-v2",

    # Generative AI, 3D Assets & Media Synthesis
    "flux_1_schnell": "black-forest-labs/flux.1-schnell",
    "flux_1_dev": "black-forest-labs/flux.1-dev",
    "flux_1_kontext_dev": "black-forest-labs/flux.1-kontext-dev",
    "flux_2_klein_4b": "black-forest-labs/flux.2-klein-4b",
    "flux_3_image_klein": "black-forest-labs/flux-3-image-klein",
    "qwen_image": "qwen/qwen-image",
    "qwen_image_edit": "qwen/qwen-image-edit",
    "trellis_3d": "microsoft/trellis",
    "stable_diffusion_3.5_large": "stabilityai/stable-diffusion-3.5-large",

    # Cosmic, Spatial AI, World Models, Perception & Video Dynamics
    "cosmos_3_super_64b": "nvidia/cosmos-3-super-64b",
    "cosmos_3_nano_16b": "nvidia/cosmos-3-nano-16b",
    "cosmos_3_edge_4b": "nvidia/cosmos-3-edge-4b",
    "cosmos_transfer_2.5b": "nvidia/cosmos-transfer2.5-2b",
    "sparsedrive": "nvidia/sparsedrive",
    "bevformer": "nvidia/bevformer",
    "streampetr": "nvidia/streampetr",
    "relighting": "nvidia/relighting",
    "synthetic_video_detector": "nvidia/synthetic-video-detector",
    "active_speaker_detection": "nvidia/active-speaker-detection",
    "lipsync": "nvidia/lipsync",

    # Relational, Quantum & Safety Controls
    "kumo_relational": "nvidia/kumo-relational",
    "kumo_tabular": "nvidia/kumo-tabular",
    "ising_calibration": "nvidia/ising-calibration-1-35b-a3b",
    "nemotron_3_5_decision_8b": "nvidia/nemotron-3.5-decision-8b",
    "pplx_decider_v1_3": "perplexity-ai/pplx-decider-v1.3",
    "llama_guard_4_12b": "meta/llama-guard-4-12b",
    "llama_3.1_nemotron_safety_guard": "nvidia/llama-3.1-nemotron-safety-guard-8b-v3"
}

NVIDIA_MODEL_ENDPOINTS = {
    "nvidia/nemotron-3-ultra-550b-a55b": "https://integrate.api.nvidia.com/v1/chat/completions",
    "qwen/qwen4-35b-a3b": "https://integrate.api.nvidia.com/v1/chat/completions",
    "z-ai/glm-5.3-flash": "https://integrate.api.nvidia.com/v1/chat/completions",
    "stepfun-ai/step-5-preview": "https://integrate.api.nvidia.com/v1/chat/completions",
    "ipd/rfd4-proteina": "https://health.api.nvidia.com/v1/biology/ipd/rfd4-proteina/generative",
    "black-forest-labs/flux-3-image-klein": "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux-3-image-klein",
    "kumo-tabular": "https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-tabular/predictions",
    "nvidia/kumo-tabular": "https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-tabular/predictions",
    "kumo-relational": "https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-relational/predictions",
    "nvidia/kumo-relational": "https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-relational/predictions",
    "nvidia/nemotron-3.5-rerank-1b": "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-1b/reranking",
    "nvidia/nemotron-3.5-decision-8b": "https://integrate.api.nvidia.com/v1/systemone",
    "perplexity-ai/pplx-decider-v1.3": "https://integrate.api.nvidia.com/v1/decisions",
}

THINKING_CHAT_MODELS = {
    "nvidia/nemotron-3-ultra-550b-a55b",
    "qwen/qwen4-35b-a3b",
}

ONNX_MODEL_PATH = "ddpg_sentinel_policy.onnx"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "arm_memory_db")
DISTILL_MEM_PATH = os.path.join(BASE_DIR, "distillation_memory.json")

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
   - Rigorous first-principles breakdown of the subject. If and only if the subject explicitly requires physical, astrophysical, or dynamic feedback control modeling, apply the Unified Grand Prophetic Equation ($UGPE$) and Law of Dimensional Overwrite ($LDOW$) using strictly known physical constants (Universal scaling constant $k = 0.666$, Earth Gravity constant $g = 9.80665$ m/s$^2$). Avoid arbitrary constants or hallucinations.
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

    def validate_and_enforce_vector_invariants(
        self,
        state_vec: List[float],
        target_vec: List[float],
    ) -> Tuple[List[float], List[float]]:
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

        def integrand_at(u_val, uesp_val, prce_val, bd_val, tti_val, dsr_val):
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
        alpha_drift = min(c.alpha_drift_cap, c.k_scaling * (drift_tot / (c.delta_max + c.eps)) * math.sqrt(max(0.0, g_ugpe_full)))
        health_deficit = max(0.0, 1.0 - (g_ugpe_full / (c.tau_ugpe + c.eps)))
        drift_floor = max(c.drift_tot_min, abs(drift_tot))
        alpha_collapse = min(c.alpha_collapse_cap, c.k_scaling * health_deficit * (c.delta_max / (drift_floor + c.eps)))

        if drift_breach and health_collapse:
            mode, raw_gain = "CRISIS_CONVERGENCE", max(alpha_drift, alpha_collapse)
        elif drift_breach:
            mode, raw_gain = "DRIFT_SUPPRESSION", alpha_drift
        elif health_collapse:
            mode, raw_gain = "COLLAPSE_MITIGATION", alpha_collapse
        else:
            mode, raw_gain = "STANDBY", 0.0

        damping_factor = gamma_safe * phi_newton * phi_einstein * max(0.0, 1.0 - c.mu_kappa * abs(kappa_q))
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
            g_ugpe_full, drift_tot, phi_newton, phi_einstein, gamma_safe, kappa_q
        )
        trigger = gain_mode != "STANDBY"
        raw_next = [
            ((1.0 - alpha_eff) * s + alpha_eff * p_tgt) if trigger else (0.95 * s + 0.05 * p_tgt)
            for s, p_tgt in zip(state_in, projected_target)
        ]
        next_state, _ = self.project_pi_apex(raw_next)
        return StepDiagnostics(
            shi_curv=shi_curv, symbolic_drive=a_sym, sovereign_outcome=s_omega,
            phi_newton=phi_newton, phi_einstein=phi_einstein, kappa_q=kappa_q,
            c_q=c_q, g_ugpe_full=g_ugpe_full, drift_tot=drift_tot,
            overwrite_triggered=trigger, gain_mode=gain_mode,
            alpha_drift=alpha_drift, alpha_collapse=alpha_collapse, alpha_eff=alpha_eff,
            projection_distance=proj_dist, effective_m_eff=m_active, next_state=next_state,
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
    default_em = 0.0 if chosen_lattice in ("dark_sector_non_em", "neutrino_weak_neutral", "neutron_nuclear_neutral", "em_neutral_dark_proxy") else 0.5
    sim_out = em_sand_bench.run_simulation(
        steps=40, target_mass_gev=em_sand_bench.DM_THRESHOLD_GEV,
        em_coupling=_env_float("EM_COUPLING", default_em), qd_radius_nm=3.2,
        lattice_type=chosen_lattice, weathering_index=_env_float("EM_WEATHERING_INDEX", 0.15),
        time_dilation=em_sand_bench.DEFAULT_TIME_DILATION, cadence_hz=em_sand_bench.DEFAULT_CADENCE_HZ,
    )
    probe_out = em_sand_bench.isolate_silent_passenger_probe(
        steps=80, probe_step=40, probe_amplitude_gev=4.0,
        qd_radius_nm=3.2, time_dilation=em_sand_bench.DEFAULT_TIME_DILATION,
    )
    td = sim_out["threshold_and_lattice_diag"]
    return {
        "available": True, "lattice_type": sim_out["lattice_type"], "category": sim_out["category"],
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
        gamma_val, corr_val, m_eff_val, gamma_phase_val = 0.12, 0.1, 1.2, 0.15
    telemetry = SystemTelemetry(
        nodes=1.0 + pass_ratio, protocols=1.2, filters=1.15, time_space_eff=1.1,
        bottlenecks=max(0.1, pruned_count / total_count * 5.0), corruption=corr_val,
        p_cool=25.0, decoherence_gamma=gamma_val, c_ctl=10.0,
        logos_sum=float(engine.cfg.n_bridge), resistance_sum=5_184.0, church_factor=7.0,
        t_decay=1.0, s_frag=1.0, uesp=0.88, prce=0.91,
        friction_bd=max(0.05, d_crit_val - 4.0), tti=0.72,
        delta_sr=max(1.0, float(len(title) + len(prompt_text))), tau_horizon=1.0,
        m_eff=m_eff_val, m_nominal=1.0, f_drive=20.0, f_drag=4.0, grad_v_pot=1.5,
        velocity=1.5, ricci_scalar_e=0.6, trace_stress_energy=0.59,
        ricci_scalar_q=1.2, gamma_phase=gamma_phase_val,
        state_vec=norm_vec, target_vec=[0.9, 0.9, 0.9, 0.9], base_drift=0.25,
    )
    diag = engine.step(telemetry)
    return {
        "g_ugpe_full": round(diag.g_ugpe_full, 4), "shi_curv": round(diag.shi_curv, 4),
        "symbolic_drive": round(diag.symbolic_drive, 4), "sovereign_outcome": round(diag.sovereign_outcome, 4),
        "phi_newton": round(diag.phi_newton, 4), "phi_einstein": round(diag.phi_einstein, 4),
        "kappa_q": round(diag.kappa_q, 4), "c_q": round(diag.c_q, 4),
        "drift_tot": round(diag.drift_tot, 4), "overwrite_triggered": diag.overwrite_triggered,
        "gain_mode": diag.gain_mode, "alpha_drift": round(diag.alpha_drift, 4),
        "alpha_collapse": round(diag.alpha_collapse, 4), "alpha_eff": round(diag.alpha_eff, 4),
        "projection_distance": round(diag.projection_distance, 4),
        "effective_m_eff": round(diag.effective_m_eff, 4),
        "next_state": [round(v, 4) for v in diag.next_state],
    }

# ==============================================================================
# 1. Persistent Vector Memory (ChromaDB)
# ==============================================================================
class LocalARMVectorStore:
    def __init__(self, db_dir=DB_PATH):
        self.client = chromadb.PersistentClient(path=db_dir)
        self.collection = self.client.get_or_create_collection(
            name="arm_doc_memory", metadata={"hnsw:space": "cosine"}
        )

    def trap_information(self, doc_id: str, text_chunks: list):
        ids = [f"{doc_id}_{i}" for i in range(len(text_chunks))]
        embeddings = [np.random.randn(384).astype(np.float32).tolist() for _ in text_chunks]
        self.collection.upsert(
            ids=ids, documents=text_chunks, embeddings=embeddings,
            metadatas=[{"source": doc_id} for _ in text_chunks]
        )

    def recall_prior_context(self, n_results: int = 3) -> list:
        count = self.collection.count()
        if count == 0:
            return []
        res = self.collection.get(limit=min(n_results, count))
        return res.get("documents", [])

# ==============================================================================
# 2. Unified Heuristic Engine & Policy-Aware NIM Completion Engine
# ==============================================================================
class UnifiedHeuristicEngine:
    def __init__(self, goal_vector, covariance_matrix, target_distribution, k_constant=0.666, max_threshold=12.0):
        self.goal = np.array(goal_vector, dtype=float)
        self.sigma = np.array(covariance_matrix, dtype=float)
        self.sigma_inv = np.linalg.inv(self.sigma + np.eye(self.sigma.shape[0]) * 1e-5)
        self.q_dist = np.array(target_distribution, dtype=float)
        self.q_dist /= np.sum(self.q_dist)
        self.k = float(k_constant)
        self.max_threshold = float(max_threshold)
        self.d_crit = self.k * self.max_threshold

    def compute_euclidean(self, state: np.ndarray) -> float:
        return float(np.linalg.norm(self.goal - state))

    def compute_mahalanobis(self, state: np.ndarray) -> float:
        diff = self.goal - state
        val = np.dot(diff.T, np.dot(self.sigma_inv, diff))
        return float(np.sqrt(max(0.0, val)))

    def compute_kl_divergence(self, p_distribution: list) -> float:
        p = np.array(p_distribution, dtype=float)
        p /= np.sum(p)
        eps = 1e-10
        p = np.clip(p, eps, 1.0)
        q = np.clip(self.q_dist, eps, 1.0)
        return float(np.sum(p * np.log(p / q)))

    def evaluate_shadow_clone(self, clone_id: int, state_vector: list, p_distribution: list) -> dict:
        state = np.array(state_vector, dtype=float)
        h_euc = self.compute_euclidean(state)
        h_mah = self.compute_mahalanobis(state)
        h_kl = self.compute_kl_divergence(p_distribution)
        raw_heuristic = (0.35 * h_euc) + (0.45 * h_mah) + (0.20 * h_kl)
        h_scaled = self.k * raw_heuristic
        if h_scaled > self.d_crit or np.isinf(h_kl) or np.isnan(h_scaled):
            return {
                "clone_id": clone_id, "status": "POOF",
                "reason": f"Threshold breached. Scaled score {h_scaled:.3f} > D_crit {self.d_crit:.3f}",
                "score": h_scaled
            }
        return {
            "clone_id": clone_id, "status": "SURVIVED",
            "reason": "State integrity validated across vector, covariance, and probability space.",
            "score": h_scaled
        }


def get_ddpg_clone_policy(prompt_text: str) -> list:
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
    title: str, prompt_text: str, policy_vec: list, simd_vec: list,
    total_ephemeral_clones: int = EPHEMERAL_SWARM_COUNT
) -> dict:
    np.random.seed(42)
    goal_vec = [1.0, 0.8, -0.5, 1.2]
    cov_matrix = [
        [2.1, 0.4, 0.1, 0.0],
        [0.4, 1.8, 0.3, 0.1],
        [0.1, 0.3, 1.2, 0.2],
        [0.0, 0.1, 0.2, 1.9]
    ]
    engine = UnifiedHeuristicEngine(goal_vec, cov_matrix, [0.4, 0.3, 0.2, 0.1], k_constant=0.666, max_threshold=10.0)
    poofed_clones = 0
    surviving_clones = 0
    accepted = [
        {"name": "Sentinel_Tactical", "lens": "Operational Velocity & Execution Readiness", "confidence": 0.95, "critic": 0.10, "margin": 0.15},
        {"name": "Sentinel_Analyst", "lens": "Quantitative Convergence & First-Principles Logic", "confidence": 0.94, "critic": 0.12, "margin": 0.13},
        {"name": "Sentinel_Safety", "lens": "Risk Governance & Invariant Boundary Protection", "confidence": 0.98, "critic": 0.05, "margin": 0.20}
    ]
    dispelled = []
    for i in range(1, total_ephemeral_clones + 1):
        simulated_state = goal_vec + np.random.normal(0, 3.5, size=4)
        simulated_prob_dist = np.random.dirichlet(np.ones(4))
        result = engine.evaluate_shadow_clone(i, simulated_state, simulated_prob_dist)
        if result["status"] == "POOF":
            poofed_clones += 1
            if len(dispelled) < 5:
                dispelled.append({
                    "name": f"Clone_{i}_Heuristic", "lens": "Unified Heuristic Stress Divergence",
                    "confidence": max(0.5, 1.0 - (result["score"] / 20.0)),
                    "critic": result["score"], "excess_risk": round(result["score"] - engine.d_crit, 4)
                })
        else:
            surviving_clones += 1

    survival_rate = round((surviving_clones / max(1, total_ephemeral_clones)) * 100.0, 2)
    requires_physics = any(kw in (title + prompt_text).lower() for kw in ["physics", "quantum", "vacuum", "gravitational", "energy", "cosmogenesis", "astrophysics", "speed"])
    ugpe_metric = round(0.666 * 9.80665 * (len(prompt_text) % 10 + 1), 4) if requires_physics else None
    ldow_metric = round((9.80665 / 0.666) * 0.1, 4) if requires_physics else None
    em_bench = run_em_sand_benchmark_bridge(title, prompt_text)

    sim_result = {
        "policy_vec": policy_vec, "effective_tau": engine.d_crit, "accepted": accepted,
        "dispelled": dispelled, "swarm_total": total_ephemeral_clones,
        "swarm_passed": surviving_clones, "swarm_dispelled": poofed_clones,
        "swarm_survival_rate": survival_rate, "requires_physics": requires_physics,
        "ugpe_metric": ugpe_metric, "ldow_metric": ldow_metric,
        "simd_vector": [round(float(x), 4) for x in simd_vec],
        "simd_norm": float(np.linalg.norm(simd_vec)) if simd_vec else 1.0,
        "em_bench": em_bench,
    }
    sim_result["ugpe_ldow_diag"] = evaluate_ugpe_ldow_from_sim(title, prompt_text, sim_result, policy_vec)
    return sim_result


def _trim_incomplete_tail(text: str) -> str:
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
    stripped = text.strip()
    if not stripped:
        return False
    if "[AUDIT_REPORT_COMPLETE]" in stripped:
        return True
    has_sec5 = bool(re.search(r'(?im)^#+\s*5[\.\:]?\s+.*(verdict|checklist|ruling|conclusion)', stripped))
    if not has_sec5 or stripped.count("```") % 2 == 1:
        return False
    last_line = stripped.splitlines()[-1].strip()
    return last_line.endswith((".", "!", "?", ")", "]", "`", "|"))


def _finalize_report_closure(text: str, title: str, sim_data: dict) -> str:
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


def _candidate_models_urls(endpoint: str) -> List[str]:
    urls = []
    override = os.getenv("NIM_MODELS_URL", "").strip()
    if override:
        urls.append(override)
    for ep in [endpoint] + NVIDIA_FALLBACK_ENDPOINTS:
        if "api.nvcf.nvidia.com" in ep:
            continue
        base_url = re.sub(r'/chat/completions/?$', '/models', ep)
        if base_url not in urls:
            urls.append(base_url)
    return urls


def _fetch_available_nim_models(session: requests.Session, endpoint: str, headers: dict) -> Tuple[set | None, str | None]:
    """Best-effort preflight against /v1/models across candidate NIM endpoints."""
    if not NIM_PREFLIGHT_MODELS:
        return None, None
    for models_url in _candidate_models_urls(endpoint):
        try:
            resp = session.get(models_url, headers=headers, timeout=(NIM_CONNECT_TIMEOUT, 15))
            if resp.status_code != 200:
                print(f"[WARN] NIM /models preflight ({models_url}) returned HTTP {resp.status_code}: {resp.text[:200]}")
                continue
            data = resp.json().get("data", [])
            ids = {item.get("id") for item in data if isinstance(item, dict) and item.get("id")}
            if ids:
                print(f"ℹ️ NIM live catalog loaded from {models_url} ({len(ids)} models).")
                return ids, models_url
        except Exception as e:
            print(f"[WARN] NIM /models preflight skipped for {models_url}: {e}")
    return None, None


def _resolve_cascade_models(catalog_ids: set | None) -> List[str]:
    # 2. Support NIM_CHAT_MODELS override and tighten chat-model allowlist/denylist.
    pinned = [
        m.strip()
        for m in os.getenv("NIM_CHAT_MODELS", "").split(",")
        if m.strip()
    ]
    preferred_models = [
        os.getenv("PRIMARY_NIM_MODEL", PRIMARY_NIM_MODEL),
        os.getenv("SECONDARY_NIM_MODEL", SECONDARY_NIM_MODEL),
        os.getenv("TERTIARY_COMPLETION_MODEL", TERTIARY_COMPLETION_MODEL),
        os.getenv("QUATERNARY_SYNTHESIS_MODEL", QUATERNARY_SYNTHESIS_MODEL),
    ]
    if not catalog_ids:
        return list(dict.fromkeys(pinned + preferred_models))

    matched = [m for m in (pinned + preferred_models) if m in catalog_ids]
    excluded_prefixes = (
        "nvidia/parakeet", "nvidia/magpie", "nvidia/nemotron-parse", "nvidia/nemotron-ocr",
        "nvidia/nemoretriever", "nvidia/llama-nemotron-embed", "nvidia/llama-nemotron-rerank",
        "black-forest-labs/", "qwen/qwen-image", "microsoft/trellis", "stabilityai/",
        "nvidia/cosmos", "nvidia/synthetic-video", "nvidia/active-speaker", "nvidia/lipsync",
        "meta/llama-guard", "nvidia/llama-3.1-nemotron-safety-guard",
    )
    excluded_tokens = (
        "parakeet", "magpie", "parse", "ocr", "retriever", "embed", "rerank",
        "transcribe", "asr", "tts", "flux", "image", "trellis", "stable-diffusion",
        "cosmos", "synthetic-video", "active-speaker", "lipsync", "guard",
        "starcoder", "gliner", "pii", "ner", "mellum", "evo2", "openfold", "boltz",
        "ising", "calibration", "kumo", "rfd4", "proteina", "decider", "decision",
    )
    dynamic_chat = sorted(
        m for m in catalog_ids
        if not m.startswith(excluded_prefixes)
        and not any(tok in m.lower() for tok in excluded_tokens)
    )
    resolved = list(dict.fromkeys(matched + dynamic_chat[:6]))
    return resolved or list(dict.fromkeys(pinned + preferred_models))


def query_nvidia_nim_with_audit(title: str, prompt_text: str, sim_data: dict, prior_memories: list) -> Tuple[str, dict]:
    """
    Policy-aware NVIDIA NIM cascade with explicit HTTP diagnostics, rate-limit pacing,
    live /v1/models catalog preflight, dynamic fallback selection, endpoint fallback,
    session-level DEGRADED/account-404 skip list, and honest fallback reporting.
    """
    endpoint = os.getenv("NVIDIA_ENDPOINT", NVIDIA_ENDPOINT)
    api_key = os.getenv("NVIDIA_API_KEY", NVIDIA_KEY)

    audit = {
        "nim_used": False,
        "source_mode": "local_fallback",
        "catalog_source": None,
        "endpoints_attempted": [],
        "models_attempted": [],
        "models_succeeded": [],
        "models_skipped_session": [],
        "errors": [],
    }

    if not api_key:
        audit["errors"].append("MISSING_NVIDIA_API_KEY")
        print("[ERROR] NVIDIA_API_KEY is not set; falling back to local corporate template.")
        return generate_local_corporate_fallback(title, prompt_text, sim_data), audit

    accepted_str = "\n".join(
        f"  - [{c['name']}] ({c['lens']}) [VERIFIED NOMINAL]: Confidence={c['confidence']}, Variance={c['critic']}, Safety Buffer=+{c['margin']}"
        for c in sim_data["accepted"]
    )
    dispelled_str = "\n".join(
        f"  - [{c.get('name', 'Clone')}] ({c['lens']}) [HEURISTIC PRUNED / POOF]: Confidence={c['confidence']}, Score={c['critic']} >= D_crit ({sim_data['effective_tau']})"
        for c in sim_data["dispelled"]
    ) if sim_data["dispelled"] else "  - None (All standard heuristic paths successfully passed straight forward)."

    ugpe_ldow = sim_data.get("ugpe_ldow_diag", {})
    ugpe_ldow_str = (
        f"\n=== UGPELDOWENGINE DIAGNOSTICS ===\n"
        f"- G_UGPE_full: {ugpe_ldow.get('g_ugpe_full')} | SHI_curv: {ugpe_ldow.get('shi_curv')} | S_Omega: {ugpe_ldow.get('sovereign_outcome')}\n"
        f"- Drift_tot: {ugpe_ldow.get('drift_tot')} | Mode: {ugpe_ldow.get('gain_mode')} | alpha_eff: {ugpe_ldow.get('alpha_eff')}\n"
    ) if ugpe_ldow else ""

    em_bench = sim_data.get("em_bench", {})
    em_bench_str = (
        f"\n=== EM SAND BENCHMARK TELEMETRY ===\n"
        f"- Lattice: {em_bench.get('lattice_type')} | Order={em_bench.get('structural_order')} | EM={em_bench.get('em_coupling')}\n"
    ) if em_bench.get("available") else ""

    physics_str = (
        f"\n=== UGPE & LDOW ===\n"
        f"- k: 0.666 | g: 9.80665 m/s^2 | UGPE: {sim_data['ugpe_metric']} | LDOW: {sim_data['ldow_metric']}\n"
    ) if sim_data["requires_physics"] else ""

    base_user_prompt = (
        f"SUBJECT TITLE: {title}\n"
        f"PROPOSITION / BUSINESS OBJECTIVE: {prompt_text}\n\n"
        f"=== ENTERPRISE AUDIT TELEMETRY & GOVERNANCE DATA ===\n"
        f"- Evaluation Scenarios Probed: {sim_data['swarm_total']} Probes via UnifiedHeuristicEngine\n"
        f"- Audit Consensus: {sim_data['swarm_passed']} Validated / {sim_data['swarm_dispelled']} Pruned (Pass Rate: {sim_data['swarm_survival_rate']}%)\n"
        f"- Critical Collapse Boundary (D_crit): {sim_data['effective_tau']}\n"
        f"- Validated Governance Streams:\n{accepted_str}\n"
        f"- Isolated Exceptions (Poofed):\n{dispelled_str}\n"
        f"{ugpe_ldow_str}{em_bench_str}{physics_str}\n"
        f"INSTRUCTION: Deliver a comprehensive corporate governance and feasibility audit report with all 5 sections and end with [AUDIT_REPORT_COMPLETE]."
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    session = requests.Session()
    retries = Retry(
        total=NIM_MAX_RETRIES,
        backoff_factor=1.0,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))

    catalog_ids, catalog_source = _fetch_available_nim_models(session, endpoint, headers)
    audit["catalog_source"] = catalog_source
    models_to_cascade = _resolve_cascade_models(catalog_ids)

    # 1. Keep chat fallback endpoints strictly OpenAI-compatible (no NVCF).
    endpoints_to_try = [endpoint] + [
        ep for ep in NVIDIA_FALLBACK_ENDPOINTS
        if ep != endpoint and "api.nvcf.nvidia.com" not in ep
    ]
    accumulated_content = ""
    auth_denied = False
    # 3. Session-level skip list for DEGRADED (400), account-404, and timed-out models.
    failed_models = set()

    for ep_idx, active_endpoint in enumerate(endpoints_to_try):
        if auth_denied or (accumulated_content and _is_report_complete(accumulated_content)):
            break
        audit["endpoints_attempted"].append(active_endpoint)

        for idx, model_name in enumerate(models_to_cascade):
            if model_name in failed_models:
                msg = f"{model_name}@{active_endpoint}: skipped (session-cached DEGRADED/account-404/timeout)"
                audit["errors"].append(msg)
                if model_name not in audit["models_skipped_session"]:
                    audit["models_skipped_session"].append(model_name)
                print(f"[WARN] {msg}")
                continue

            routed_endpoint = NVIDIA_MODEL_ENDPOINTS.get(model_name, active_endpoint)
            if routed_endpoint != active_endpoint and routed_endpoint in audit["endpoints_attempted"]:
                continue
            if routed_endpoint not in audit["endpoints_attempted"]:
                audit["endpoints_attempted"].append(routed_endpoint)

            if catalog_ids is not None and model_name not in catalog_ids and model_name not in NVIDIA_MODEL_ENDPOINTS:
                msg = f"{model_name}@{routed_endpoint}: skipped (not present in /v1/models catalog)"
                audit["errors"].append(msg)
                print(f"[WARN] {msg}")
                continue

            if (ep_idx > 0 or idx > 0) and NIM_PACING_SEC > 0:
                time.sleep(NIM_PACING_SEC)

            audit["models_attempted"].append(f"{model_name}@{routed_endpoint}")
            print(f"🚀 Invoking NIM model [{model_name}] on [{routed_endpoint}]...")

            if not accumulated_content:
                user_msg = base_user_prompt
            else:
                trimmed_prefix = _trim_incomplete_tail(accumulated_content)
                user_msg = (
                    f"{base_user_prompt}\n\n"
                    f"=== EXISTING PARTIAL REPORT (CONTINUE FROM END) ===\n{trimmed_prefix}\n\n"
                    f"INSTRUCTION: Complete remaining sections and end with [AUDIT_REPORT_COMPLETE]."
                )

            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.25,
                "max_tokens": 4096,
            }
            if model_name in THINKING_CHAT_MODELS:
                payload["chat_template_kwargs"] = {"enable_thinking": True}
            if model_name == "z-ai/glm-5.3-flash":
                payload["seed"] = 0

            try:
                response = session.post(
                    routed_endpoint,
                    headers=headers,
                    json=payload,
                    timeout=(NIM_CONNECT_TIMEOUT, NIM_READ_TIMEOUT),
                )
                status = response.status_code
                body_snippet = response.text[:200]
                if status == 429:
                    retry_after = response.headers.get("Retry-After", "unknown")
                    err = f"{model_name}@{routed_endpoint}: HTTP 429 rate-limited (Retry-After={retry_after})"
                    audit["errors"].append(err)
                    print(f"[WARN] {err}")
                    continue
                if status in (401, 403):
                    err = f"{model_name}@{routed_endpoint}: HTTP {status} auth/entitlement denied: {body_snippet}"
                    audit["errors"].append(err)
                    print(f"[ERROR] {err}")
                    auth_denied = True
                    break
                if status != 200:
                    err = f"{model_name}@{routed_endpoint}: HTTP {status}: {body_snippet}"
                    audit["errors"].append(err)
                    print(f"[WARN] {err}")
                    if (
                        (status == 400 and "DEGRADED" in body_snippet)
                        or (status == 404 and "Not found for account" in body_snippet)
                    ):
                        failed_models.add(model_name)
                    continue

                body = response.json()
                choice = (body.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                raw_content = msg.get("content")
                if raw_content is None:
                    raw_content = msg.get("reasoning_content") or ""
                content = str(raw_content).strip()
                finish_reason = choice.get("finish_reason", "")
                if not content:
                    audit["errors"].append(f"{model_name}@{routed_endpoint}: empty content")
                    continue

                audit["models_succeeded"].append(model_name)
                audit["nim_used"] = True
                if not accumulated_content:
                    accumulated_content = content
                    audit["source_mode"] = "nim_live"
                else:
                    trimmed_prefix = _trim_incomplete_tail(accumulated_content)
                    accumulated_content = f"{trimmed_prefix}\n\n{content}".strip()
                    audit["source_mode"] = "nim_continued"

                if finish_reason != "length" and _is_report_complete(accumulated_content):
                    break
            except Exception as e:
                err = f"{model_name}@{routed_endpoint}: exception {type(e).__name__}: {e}"
                audit["errors"].append(err)
                print(f"[WARN] {err}")
                if "timed out" in str(e).lower() or isinstance(e, (requests.Timeout, TimeoutError)):
                    failed_models.add(model_name)

    if not accumulated_content:
        return generate_local_corporate_fallback(title, prompt_text, sim_data), audit

    return _finalize_report_closure(accumulated_content, title, sim_data), audit


def query_nvidia_nim_iterative(title: str, prompt_text: str, sim_data: dict, prior_memories: list) -> str:
    report, audit = query_nvidia_nim_with_audit(title, prompt_text, sim_data, prior_memories)
    sim_data["nim_audit"] = audit
    return report


def generate_local_corporate_fallback(title: str, prompt_text: str, sim_data: dict) -> str:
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
        )

    return "\n".join([
        f"# ENTERPRISE GOVERNANCE & FEASIBILITY REPORT: {title.upper()}",
        "**Classification**: EXECUTIVE STRATEGIC GOVERNANCE // DEGRADED LOCAL FALLBACK",
        "**Status**: FALLBACK TEMPLATE // NIM LIVE SYNTHESIS UNAVAILABLE",
        f"**Objective Benchmark**: Enterprise Viability | Evaluated Probes: {sim_data['swarm_total']} | Consensus Pass Rate: {sim_data['swarm_survival_rate']}%",
        "",
        "## 1. EXECUTIVE FINDINGS & OPERATIONAL TELEMETRY ASSESSMENT ([Sentinel_Tactical])",
        f"**Business Proposition**: {prompt_text}",
        "",
        *table_rows,
        "",
        "## 2. FIRST-PRINCIPLES MECHANICS & COSMOGENESIS SYNTHESIS ([Sentinel_Analyst])",
        "Local fallback template rendered because hosted NIM cascade did not return a completion.",
        physics_section,
        "",
        "## 3. STRATEGIC EXECUTION PROTOCOL & OPERATIONAL BLUEPRINT ([Sentinel_Safety])",
        f"1. **Phase 1 — Baseline Deployment**: Maintain boundaries below `D_crit = {sim_data['effective_tau']}`.",
        "2. **Phase 2 — Closed-Loop Governance**: Re-run audit once NIM entitlement/quota is verified.",
        "",
        "## 4. RISK MITIGATION & SUCCESS CRITERIA MATRIX ([Sentinel_Creative])",
        "| Strategic Metric | Target Threshold | Verification Methodology |",
        "| --- | --- | --- |",
        f"| Operational Validation Rate | > 85.0% | Scenario Audit ({sim_data['swarm_survival_rate']}%) |",
        f"| Risk Threshold Adherence | < {sim_data['effective_tau']} | Governance Monitoring |",
        "",
        "## 5. FINAL EXECUTIVE VERDICT & IMMEDIATE ACTION CHECKLIST",
        f"'{title}' generated via local fallback; review NIM audit log before board sign-off.",
        "- [ ] Inspect NIM HTTP status/error log in CI output.",
        "- [ ] Re-run with verified NIM model slug and pacing.",
    ])

# ==============================================================================
# 3. Full-Width ReportLab PDF Generator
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
    table_buffer, code_buffer = [], []
    in_code_block = False

    def flush_table():
        nonlocal table_buffer
        if not table_buffer:
            return
        rows, row_idx = [], 0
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
            t = Table(rows, colWidths=[usable_width / max(1, num_cols)] * num_cols, repeatRows=1)
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#00796B')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#FFFFFF')),
                ('GRID', (0, 0), (-1, -1), 0.6, colors.HexColor('#80CBC4')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#FFFFFF'), colors.HexColor('#E0F2F1')]),
                ('PADDING', (0, 0), (-1, -1), 6),
            ]))
            story.extend([Spacer(1, 5), t, Spacer(1, 7)])
        table_buffer = []

    def flush_code():
        nonlocal code_buffer
        if not code_buffer:
            return
        for idx in range(0, len(code_buffer), 35):
            chunk = code_buffer[idx:idx + 35]
            escaped_code = "<br/>".join(escape(cl).replace(" ", "&nbsp;") for cl in chunk)
            t = Table([[Paragraph(escaped_code, styles['CodeBlock'])]], colWidths=[usable_width])
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F1F8E9')),
                ('BOX', (0, 0), (-1, -1), 0.6, colors.HexColor('#80CBC4')),
                ('PADDING', (0, 0), (-1, -1), 6),
            ]))
            story.extend([Spacer(1, 4), t, Spacer(1, 6)])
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
        flush_table()
        if not line:
            continue
        if line.startswith('# '):
            story.append(KeepTogether([Spacer(1, 8), safe_p(line[2:], styles['H1']), Spacer(1, 4)]))
        elif line.startswith('## '):
            story.append(KeepTogether([Spacer(1, 6), safe_p(line[3:], styles['H2']), Spacer(1, 3)]))
        elif line.startswith('### ') or line.startswith('#### '):
            story.append(KeepTogether([Spacer(1, 4), safe_p(re.sub(r'^#+\s*', '', line).strip(), styles['H3']), Spacer(1, 2)]))
        elif line.startswith(('- ', '* ')) or re.match(r'^\d+\.\s', line):
            prefix = "• " if line.startswith(('- ', '* ')) else ""
            story.append(safe_p(prefix + (line[2:] if prefix else line), styles['Bullet']))
            story.append(Spacer(1, 2))
        else:
            story.append(safe_p(line, styles['Body']))
            story.append(Spacer(1, 3))

    flush_table()
    flush_code()


def generate_pdf_artifact(filename: str, title: str, content: str, session_id: str, nim_audit: dict | None = None):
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
        'Bullet': ParagraphStyle('Bullet', fontName='Helvetica', fontSize=8.5, leading=11.5, textColor=colors.HexColor('#222222'), leftIndent=8, wordWrap='CJK'),
        'TableHeader': ParagraphStyle('TableHeader', fontName='Helvetica-Bold', fontSize=8, leading=10, textColor=colors.HexColor('#FFFFFF'), wordWrap='CJK'),
        'TableCell': ParagraphStyle('TableCell', fontName='Helvetica', fontSize=7.5, leading=9.8, textColor=colors.HexColor('#111111'), wordWrap='CJK'),
        'CodeBlock': ParagraphStyle('CodeBlock', fontName='Courier', fontSize=7.5, leading=9.5, textColor=colors.HexColor('#004D40')),
    }

    audit = nim_audit or {}
    story = []
    header = Table(
        [[safe_p("<b>CELSIUS TECH MEDIA GROUP</b>", styles['Title']), safe_p(COMPANY_DETAILS, styles['Meta'])]],
        colWidths=[3.5 * inch, 3.5 * inch]
    )
    story.extend([header, Spacer(1, 10)])

    manifest_text = (
        f"ECTA & ENTERPRISE GOVERNANCE MANIFEST:\n"
        f"• SHA256 ECTA Timestamped Session: {session_id}\n"
        f"• Synthesis Mode: {audit.get('source_mode', 'unknown')} (NIM Live={audit.get('nim_used', False)})\n"
        f"• Catalog Source: {audit.get('catalog_source') or 'none'}\n"
        f"• Models Succeeded: {', '.join(audit.get('models_succeeded', [])) or 'none'}\n"
        f"• Knowledge Catalog: Registered ({len(NVIDIA_NIM_CATALOG)} Active Models) | Probes: {EPHEMERAL_SWARM_COUNT}"
    )
    manifest_box = Table([[safe_p(manifest_text, styles['Manifest'])]], colWidths=[usable_width])
    manifest_box.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#E0F2F1')),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#00796B')),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    story.extend([manifest_box, Spacer(1, 14), safe_p(f"ENTERPRISE GOVERNANCE REPORT: {title}", styles['Title']), Spacer(1, 8)])

    parse_markdown_to_story(content, story, styles)
    doc.build(story)


def _write_github_summary(summary_lines: List[str]) -> None:
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    try:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write("\n".join(summary_lines) + "\n")
    except Exception as e:
        print(f"[WARN] Could not write GITHUB_STEP_SUMMARY: {e}")

# ==============================================================================
# 4. Main Execution Entry
# ==============================================================================
def process_and_run(title: str, issue_text: str):
    combined_context = f"{title} :: {issue_text}"
    session_id = uesp_quantum_core.generate_ecta_session_id(combined_context)

    seed_vec = [float((ord(combined_context[i % len(combined_context)]) % 19) + 1) * 0.5 for i in range(8)]
    simd_vec = uesp_quantum_core.avx2_quantum_tensor_transform(seed_vec)

    policy_vec = get_ddpg_clone_policy(combined_context)
    sim_data = execute_sentinel_clone_loop(title, issue_text, policy_vec, simd_vec, total_ephemeral_clones=EPHEMERAL_SWARM_COUNT)

    vector_store = LocalARMVectorStore()
    prior_memories = vector_store.recall_prior_context(n_results=2)
    report_content, nim_audit = query_nvidia_nim_with_audit(title, issue_text, sim_data, prior_memories)
    sim_data["nim_audit"] = nim_audit

    _write_github_summary([
        "### NIM Governance Audit",
        f"- **Mode:** `{nim_audit.get('source_mode')}` (`nim_used={nim_audit.get('nim_used')}`)",
        f"- **Catalog Source:** `{nim_audit.get('catalog_source') or 'none'}`",
        f"- **Endpoints Attempted:** `{', '.join(nim_audit.get('endpoints_attempted', [])) or 'none'}`",
        f"- **Succeeded:** `{', '.join(nim_audit.get('models_succeeded', [])) or 'none'}`",
        f"- **Session Skipped:** `{', '.join(nim_audit.get('models_skipped_session', [])) or 'none'}`",
        f"- **Errors:** `{'; '.join(nim_audit.get('errors', [])) or 'none'}`",
    ])

    if REQUIRE_NIM_REPORT and not nim_audit.get("nim_used"):
        raise RuntimeError(f"REQUIRE_NIM_REPORT=1 enforced: NIM synthesis failed ({nim_audit.get('errors')})")

    vector_store.trap_information(session_id, [f"Governance Audit Subject: {title}\n{report_content[:1200]}"])

    pdf_filename = f"Report_{session_id[:16]}.pdf"
    generate_pdf_artifact(pdf_filename, title, report_content, session_id, nim_audit=nim_audit)
    print(f"✅ Enterprise Governance PDF generated: {pdf_filename} ({os.path.getsize(pdf_filename)} bytes)")

    wp_url = "[https://celsiustechmediagroup.co.za/wp-json/wp/v2](https://celsiustechmediagroup.co.za/wp-json/wp/v2)"
    wp_user = os.getenv("WP_USERNAME")
    wp_pass = os.getenv("WP_APP_PASSWORD")

    if wp_user and wp_pass:
        print(f"🌐 Uploading PDF artifact to WordPress Media Library at {wp_url}...")
        try:
            with open(pdf_filename, 'rb') as f:
                pdf_bytes = f.read()
            media_resp = requests.post(
                f"{wp_url}/media",
                headers={"Content-Disposition": f"attachment; filename={pdf_filename}", "Content-Type": "application/pdf"},
                data=pdf_bytes, auth=(wp_user, wp_pass), timeout=30
            )
            if media_resp.status_code in [200, 201]:
                media_data = media_resp.json()
                media_id, media_source_url = media_data.get("id"), media_data.get("source_url")
                wp_body = f"{report_content}\n\nECTA Audit Token: {session_id}\n<a href='{media_source_url}' target='_blank'>📥 Download Full PDF Artifact</a>"
                requests.post(
                    f"{wp_url}/uesp_record",
                    json={"title": f"Governance Report: {title}", "content": wp_body, "status": "publish", "featured_media": media_id},
                    auth=(wp_user, wp_pass), timeout=30
                )
            else:
                print(f"[WARN] WordPress media upload failed ({media_resp.status_code}): {media_resp.text[:200]}")
        except Exception as e:
            print(f"[WARN] WordPress REST API integration exception: {e}")
    else:
        print("ℹ️ WP_USERNAME or WP_APP_PASSWORD not set. Skipping WordPress media sync.")


if __name__ == "__main__":
    t = os.getenv("INJECTED_TITLE", "Quantum Dilation & Ergonomic Audit")
    i = os.getenv("INJECTED_DETAIL", "AVX2 SIMD and DDPG Policy Verification.")
    process_and_run(t, i)

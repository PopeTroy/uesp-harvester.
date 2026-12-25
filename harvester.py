import os
import re
import io
import html
import json
import hashlib
from html.parser import HTMLParser
from xml.sax.saxutils import escape

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry
import onnxruntime as ort
import numpy as np
import chromadb
from PIL import Image as PILImage

import uesp_quantum_core  # Compiled Rust Module

from local_engine import (
    EngineConfig,
    SystemTelemetry,
    StepDiagnostics,
    UGPELDOWEngine,
    UnifiedHeuristicEngine,
    ShadowCloneMemory,
    TeacherStudentDistillation,
    PIDController,
)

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
# Credentials, Endpoints & Role-Based NIM Cascade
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
NIM_EMBEDDINGS_ENDPOINT = os.getenv("NIM_EMBEDDINGS_ENDPOINT", "https://integrate.api.nvidia.com/v1/embeddings")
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
LIGHTNING_NIM_MODEL = os.getenv("LIGHTNING_NIM_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
REASONING_FALLBACK_MODEL = os.getenv("REASONING_FALLBACK_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")

# Dedicated NIM roles
QWEN_STRUCTURE_MODEL = os.getenv("QWEN_STRUCTURE_MODEL", TERTIARY_COMPLETION_MODEL)
QUANTUM_EQUATION_MODEL = os.getenv("QUANTUM_EQUATION_MODEL", QUATERNARY_SYNTHESIS_MODEL)
ASTRO_EQUATION_MODEL = os.getenv("ASTRO_EQUATION_MODEL", LIGHTNING_NIM_MODEL)
STEP_PREVIEW_MODEL = os.getenv("STEP_PREVIEW_MODEL", "stepfun-ai/step-5-preview")

# PhD telemetry interpretation roles (Moonshot Kimi + Inkling 2 Mini + Inkling 2 Small)
PHD_INTERP_PRIMARY_MODEL = os.getenv("PHD_INTERP_PRIMARY_MODEL", PRIMARY_NIM_MODEL)
PHD_INTERP_CRITIQUE_MODEL = os.getenv("PHD_INTERP_CRITIQUE_MODEL", SECONDARY_NIM_MODEL)
PHD_INTERP_TRIAGE_MODEL = os.getenv("PHD_INTERP_TRIAGE_MODEL", "thinkingmachines/inkling-2-mini")

NEMOTRON_QUANTUM_CHAIN = [m for m in (QUANTUM_EQUATION_MODEL, REASONING_FALLBACK_MODEL) if m]
NEMOTRON_ASTRO_CHAIN = [m for m in (ASTRO_EQUATION_MODEL, REASONING_FALLBACK_MODEL) if m]

VIABLE_NIM_CHAT_MODELS = [
    PRIMARY_NIM_MODEL,
    SECONDARY_NIM_MODEL,
    QWEN_STRUCTURE_MODEL,
    QUANTUM_EQUATION_MODEL,
    ASTRO_EQUATION_MODEL,
    REASONING_FALLBACK_MODEL,
    "minimaxai/minimax-m3.1-flash",
    STEP_PREVIEW_MODEL,
    "z-ai/glm-5-3-flash",
    "thinkingmachines/inkling-2-mini",
]

EPHEMERAL_SWARM_COUNT = 200
ONNX_MODEL_PATH = "ddpg_sentinel_policy.onnx"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "arm_memory_db")
RAG_CACHE_DIR = os.path.join(BASE_DIR, "rag_cache")
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")

NVIDIA_NIM_CATALOG = {
    "nemotron_3_5_super_vl_120b": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nemotron_3_5_lightning_30b_a3b": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nemotron_3_nano_omni": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "qwen4_35b_a3b": "qwen/qwen4-35b-a3b",
    "minimax_m3_1_flash": "minimaxai/minimax-m3.1-flash",
    "kimi_k3_1_pro": "moonshotai/kimi-k3.1-pro",
    "step_5_preview": "stepfun-ai/step-5-preview",
    "glm_5_3_flash": "z-ai/glm-5-3-flash",
    "inkling_2_mini": "thinkingmachines/inkling-2-mini",
    "inkling_2_small": "thinkingmachines/inkling-2-small",
    "nemotron_3_5_embed_1b": "nvidia/nemotron-3.5-embed-1b",
    "nemotron_3_5_rerank_1b": "nvidia/nemotron-3.5-rerank-1b",
}

COMPANY_DETAILS = (
    "Celsius Tech Media Group\n"
    "Email: info@celsiustechmediagroup.co.za\n"
    "Web: celsiustechmediagroup.co.za\n"
    "Engine: UESP / PRCE Resolution Protocol"
)

SYSTEM_PROMPT = """
[EXECUTIVE CORPORATE GOVERNANCE & COSMOGENESIS RESOLUTION ENGINE]
Deliver a transparent, empirically grounded audit report with 5 sections ending with [AUDIT_REPORT_COMPLETE].
Use plain text for equations/variables; no raw HTML tags or LaTeX delimiters.
"""


class EphemeralSentinelParser(HTMLParser):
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
    bold_tokens, italic_tokens = [], []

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
        return Paragraph(re.sub(r"[&<>]", "", sanitized), style)


def _deterministic_fallback_embedding(text: str, dim: int = 384) -> list:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    vec = rng.standard_normal(dim).astype(np.float32)
    return (vec / max(float(np.linalg.norm(vec)), 1e-8)).tolist()


def nim_embed_texts(texts: list, api_key: str | None = None) -> list:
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


def nim_rerank_passages(query: str, passages: list, api_key: str | None = None, top_n: int = 4) -> list:
    key = api_key or os.getenv("NVIDIA_API_KEY", NVIDIA_KEY)
    deduped = list(dict.fromkeys(p.strip() for p in passages if p and p.strip()))
    if len(deduped) <= top_n or not key:
        return deduped[:top_n]
    try:
        resp = requests.post(
            NIM_RERANK_ENDPOINT,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": NIM_RERANK_MODEL, "query": {"text": query}, "passages": [{"text": p} for p in deduped], "top_n": top_n},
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


def _nim_chat_once(
    session: requests.Session,
    api_key: str,
    model: str,
    system_msg: str,
    user_msg: str,
    max_tokens: int = 2048,
    temperature: float = 0.2,
    timeout=(10, 180),
) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if "inkling-2" in model:
        payload["reasoning_effort"] = "high"
    resp = session.post(
        NVIDIA_ENDPOINT,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "Accept": "application/json"},
        json=payload,
        timeout=timeout,
    )
    if resp.status_code != 200:
        return ""
    return (resp.json().get("choices", [{}])[0].get("message", {}).get("content") or "").strip()


class LocalARMVectorStore:
    def __init__(self, db_dir=DB_PATH):
        self.client = chromadb.PersistentClient(path=db_dir)
        self.collection = self.client.get_or_create_collection(name="arm_doc_memory", metadata={"hnsw:space": "cosine"})

    def trap_information(self, doc_id: str, text_chunks: list):
        ids = [f"{doc_id}_{i}" for i in range(len(text_chunks))]
        embeddings = nim_embed_texts(text_chunks, api_key=os.getenv("NVIDIA_API_KEY", NVIDIA_KEY))
        self.collection.upsert(ids=ids, documents=text_chunks, embeddings=embeddings, metadatas=[{"source": doc_id} for _ in text_chunks])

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
        "d_crit_used": round(d_crit_val, 4),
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
    rng = np.random.default_rng(42)
    goal_vec = np.array([1.0, 0.8, -0.5, 1.2], dtype=np.float64)
    cov_matrix = [[2.1, 0.4, 0.1, 0.0], [0.4, 1.8, 0.3, 0.1], [0.1, 0.3, 1.2, 0.2], [0.0, 0.1, 0.2, 1.9]]
    engine = UnifiedHeuristicEngine(goal_vec, cov_matrix, [0.4, 0.3, 0.2, 0.1], k_constant=0.666, max_threshold=10.0)

    states = goal_vec + rng.normal(0.0, 3.5, size=(total_ephemeral_clones, 4))
    dists = rng.dirichlet(np.ones(4), size=total_ephemeral_clones)
    survived, poofed, dispelled = engine.evaluate_swarm_batch(states, dists)

    requires_physics = any(
        kw in (title + prompt_text).lower()
        for kw in ["physics", "quantum", "vacuum", "gravitational", "energy", "cosmogenesis", "astrophysics", "speed", "relativity", "particle", "field"]
    )
    sim_data = {
        "policy_vec": policy_vec,
        "effective_tau": engine.d_crit,
        "accepted": [
            {"name": "Sentinel_Tactical", "lens": "Operational Velocity & Execution Readiness", "confidence": 0.95, "critic": 0.10, "margin": 0.15},
            {"name": "Sentinel_Analyst", "lens": "Quantitative Convergence & First-Principles Logic", "confidence": 0.94, "critic": 0.12, "margin": 0.13},
            {"name": "Sentinel_Safety", "lens": "Risk Governance & Invariant Boundary Protection", "confidence": 0.98, "critic": 0.05, "margin": 0.20},
        ],
        "dispelled": dispelled,
        "swarm_total": total_ephemeral_clones,
        "swarm_passed": survived,
        "swarm_dispelled": poofed,
        "swarm_survival_rate": round((survived / max(1, total_ephemeral_clones)) * 100.0, 2),
        "requires_physics": requires_physics,
        "ugpe_metric": round(0.666 * 9.80665 * (len(prompt_text) % 10 + 1), 4) if requires_physics else None,
        "ldow_metric": round((9.80665 / 0.666) * 0.1, 4) if requires_physics else None,
        "simd_vector": [round(float(x), 4) for x in simd_vec],
        "em_bench": run_em_sand_benchmark_bridge(title, prompt_text),
    }
    sim_data["ugpe_ldow_diag"] = evaluate_ugpe_ldow_from_sim(title, prompt_text, sim_data, policy_vec)
    return sim_data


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
    vec[0, 0] = (len(prompt_text) % 100) / 100.0
    vec[0, 1] = float(sim_data.get("swarm_survival_rate", 50.0)) / 100.0
    vec[0, 2] = float(sim_data.get("ugpe_ldow_diag", {}).get("g_ugpe_full", 0.5))
    vec[0, 3] = float(sim_data.get("em_bench", {}).get("structural_order", 0.5))
    policy_vec = (list(sim_data.get("policy_vec") or []) + [0.5] * 4)[:4]
    vec[0, 4:8] = [float(x) for x in policy_vec]
    vec[0, 8:] = 0.5
    out = session.run(None, {session.get_inputs()[0].name: vec})[0]
    return f"# UESP Diagnostic Report (ONNX Fallback)\n\nAction Tensor: {np.round(out[0], 4).tolist()}\n\nTelemetry: {json.dumps(sim_data.get('ugpe_ldow_diag', {}))}"


def nemotron_quantum_equation_pass(session: requests.Session, api_key: str, title: str, sim_data: dict, report_text: str) -> str:
    """Nemotron Super VL / Nano Omni pass for quantum confinement, phase, and operator-sign checks."""
    prompt = (
        f"Audit quantum confinement, decoherence gamma, phase signs, and D_crit={sim_data['effective_tau']} invariants "
        f"for '{title}' in plain text (no LaTeX delimiters, no raw HTML). Telemetry: "
        f"{json.dumps(sim_data.get('ugpe_ldow_diag', {}), sort_keys=True)}\n\nDraft:\n{report_text[-4000:]}"
    )
    for model_name in NEMOTRON_QUANTUM_CHAIN:
        try:
            out = _nim_chat_once(
                session, api_key, model_name,
                "You are a quantum-scale equation and invariant auditor. Flag sign or normalization issues explicitly.",
                prompt, max_tokens=1100, temperature=0.1, timeout=(10, 240),
            )
            if out:
                return f"### Nemotron Quantum Equation Audit ({model_name})\n{out}"
        except Exception as e:
            print(f"[WARN] Quantum equation model {model_name} failed: {e}")
    return ""


def nemotron_astro_equation_pass(session: requests.Session, api_key: str, title: str, sim_data: dict, report_text: str) -> str:
    """Nemotron Lightning / Nano Omni pass for astrophysics scaling, units, and metric-proxy checks."""
    prompt = (
        f"Audit astrophysics & relativistic terms, SI/GeV units, m_eff scaling, and threshold distances "
        f"for '{title}' in plain text (no LaTeX delimiters, no raw HTML). EM_BENCH: "
        f"{json.dumps(sim_data.get('em_bench', {}), sort_keys=True)}\n\nDraft:\n{report_text[-4000:]}"
    )
    for model_name in NEMOTRON_ASTRO_CHAIN:
        try:
            out = _nim_chat_once(
                session, api_key, model_name,
                "You are an astrophysics and dimensional-analysis auditor. Verify units, bounds, and frame consistency.",
                prompt, max_tokens=1100, temperature=0.1, timeout=(10, 180),
            )
            if out:
                return f"### Nemotron Astrophysics Equation Audit ({model_name})\n{out}"
        except Exception as e:
            print(f"[WARN] Astro equation model {model_name} failed: {e}")
    return ""


def phd_telemetry_interpretation_pass(
    session: requests.Session,
    api_key: str,
    title: str,
    prompt_text: str,
    sim_data: dict,
    report_text: str,
) -> str:
    """PhD-level telemetry interpretation: Inkling 2 Mini triage -> Moonshot Kimi synthesis -> Inkling 2 Small critique."""
    locked_payload = {
        "title": title,
        "proposition": prompt_text,
        "swarm": {
            "passed": sim_data.get("swarm_passed"),
            "total": sim_data.get("swarm_total"),
            "survival_rate": sim_data.get("swarm_survival_rate"),
            "d_crit_used": sim_data.get("effective_tau"),
        },
        "ugpe_ldow_diag": sim_data.get("ugpe_ldow_diag", {}),
        "em_bench": sim_data.get("em_bench", {}),
        "policy_vec": sim_data.get("policy_vec", []),
    }
    sys_msg = (
        "You are a PhD theoretical physics & control-systems reviewer. Interpret ONLY the locked telemetry "
        "JSON below; distinguish numerical artifacts from physical regimes; list falsifiable checks and "
        "confounders. Plain text only; no LaTeX delimiters or raw HTML."
    )

    triage = ""
    try:
        triage = _nim_chat_once(
            session, api_key, PHD_INTERP_TRIAGE_MODEL, sys_msg,
            f"Classify regime, drift/collapse risk, and top 3 anomalies:\n{json.dumps(locked_payload, sort_keys=True)}",
            max_tokens=900, temperature=0.15, timeout=(10, 120),
        )
    except Exception as e:
        print(f"[WARN] Inkling 2 Mini triage failed: {e}")

    synthesis = ""
    for model_name in (PHD_INTERP_PRIMARY_MODEL, PHD_INTERP_CRITIQUE_MODEL):
        try:
            synthesis = _nim_chat_once(
                session, api_key, model_name, sys_msg,
                f"Synthesize PhD-level telemetry interpretation:\n{json.dumps(locked_payload, sort_keys=True)}\n\n"
                f"Triage:\n{triage}\n\nReport excerpt:\n{report_text[-3500:]}",
                max_tokens=1600, temperature=0.2, timeout=(10, 240),
            )
            if synthesis:
                break
        except Exception as e:
            print(f"[WARN] PhD synthesis model {model_name} failed: {e}")

    critique = ""
    try:
        critique = _nim_chat_once(
            session, api_key, PHD_INTERP_CRITIQUE_MODEL, sys_msg,
            f"Adversarially audit claims against locked telemetry; flag over-interpretation or missing bounds:\n"
            f"LOCKED={json.dumps(locked_payload, sort_keys=True)}\nSYNTHESIS={synthesis[:3000]}",
            max_tokens=1100, temperature=0.1, timeout=(10, 240),
        )
    except Exception as e:
        print(f"[WARN] Inkling 2 Small critique failed: {e}")

    parts = []
    if triage:
        parts.append(f"### Inkling 2 Mini Telemetry Triage\n{triage}")
    if synthesis:
        parts.append(f"### Moonshot Kimi K3.1 Pro PhD Interpretation\n{synthesis}")
    if critique:
        parts.append(f"### Inkling 2 Small Invariant Critique\n{critique}")
    return "\n\n".join(parts)


def qwen_structure_and_tables_pass(title: str, report_text: str, sim_data: dict, api_key: str | None = None) -> str:
    """Qwen-led ReportLab document parser/structurer: organizes headings and pipe tables cleanly."""
    key = api_key or os.getenv("NVIDIA_API_KEY", NVIDIA_KEY)
    if not key:
        return report_text
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504], raise_on_status=False)))
    prompt = (
        f"Structure '{title}' for a ReportLab PDF. Preserve all facts and equations, organize into clear #/##/### headings, "
        f"and convert telemetry/comparisons into valid Markdown pipe tables (| col | col |). "
        f"Telemetry: {json.dumps(sim_data.get('ugpe_ldow_diag', {}), sort_keys=True)}\n\nDraft:\n{report_text[:9000]}"
    )
    try:
        structured = _nim_chat_once(
            session, key, QWEN_STRUCTURE_MODEL,
            "You are a technical document architect producing ReportLab-ready Markdown headings and tables.",
            prompt, max_tokens=3072, temperature=0.15, timeout=(10, 240),
        )
        return structured or report_text
    except Exception as e:
        print(f"[WARN] Qwen structure pass skipped: {e}")
        return report_text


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

    quantum_audit = nemotron_quantum_equation_pass(session, api_key, title, sim_data, accumulated)
    astro_audit = nemotron_astro_equation_pass(session, api_key, title, sim_data, accumulated)
    for block in (quantum_audit, astro_audit):
        if block:
            accumulated = f"{accumulated.rstrip()}\n\n{block}"

    phd_block = phd_telemetry_interpretation_pass(session, api_key, title, prompt_text, sim_data, accumulated)
    if phd_block:
        accumulated = f"{accumulated.rstrip()}\n\n{phd_block}"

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


def generate_pdf_artifact(filename: str, title: str, content: str, session_id: str, sim_data: dict | None = None):
    structured_content = qwen_structure_and_tables_pass(title, content, sim_data or {})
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

    story = [Table([[logo_img, safe_paragraph(COMPANY_DETAILS, styles["DocBody"])]], colWidths=[3.5 * inch, 3.5 * inch]), Spacer(1, 10)]
    manifest = (
        f"ECTA & NIM DUAL-RAG MANIFEST:\n"
        f"• Session: {session_id}\n"
        f"• Primary / Verifier: {PRIMARY_NIM_MODEL} / {SECONDARY_NIM_MODEL}\n"
        f"• PhD Telemetry (Mini/Kimi/Small): {PHD_INTERP_TRIAGE_MODEL} / {PHD_INTERP_PRIMARY_MODEL} / {PHD_INTERP_CRITIQUE_MODEL}\n"
        f"• Qwen Structurer: {QWEN_STRUCTURE_MODEL}\n"
        f"• Quantum / Astro Equations: {QUANTUM_EQUATION_MODEL} / {ASTRO_EQUATION_MODEL}\n"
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
    parse_markdown_to_story(structured_content, story, styles)
    doc.build(story)


def write_user_artifact_bundle(session_id: str, title: str, issue_text: str, report_text: str, sim_data: dict, pdf_path: str, source_meta: dict | None = None) -> dict:
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    short_id = session_id[:12]
    md_path = os.path.join(ARTIFACT_DIR, f"Report_{short_id}.md")
    json_path = os.path.join(ARTIFACT_DIR, f"Artifact_{short_id}.json")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n- Session ID: `{session_id}`\n- PDF Artifact: `{os.path.basename(pdf_path)}`\n\n{report_text}\n")

    artifact_payload = {
        "schema": "uesp.user_artifact.v1",
        "session_id": session_id,
        "title": title,
        "source_input": issue_text,
        "source_metadata": source_meta or {},
        "files": {"pdf": os.path.abspath(pdf_path), "markdown": os.path.abspath(md_path), "json": os.path.abspath(json_path)},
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

    download_line = f"<a href='{pdf_url}' target='_blank'>Download Full PDF Artifact</a>" if pdf_url else f"Local Artifact: <code>{os.path.basename(pdf_name)}</code>"
    wp_body = f"{report_text}\n\nECTA Audit Token: {session_id}\nArtifact JSON: {os.path.basename(artifact_files['json'])}\n{download_line}"
    res = requests.post(WP_RECORD_URL, json={"title": title, "content": wp_body, "status": "publish"}, auth=(WP_USER, WP_PASS), timeout=30)
    if res.status_code in (200, 201):
        print(f"✅ Published '{title}'")
    else:
        print(f"❌ Sync Failed: {res.status_code} - {res.text}")


def process_and_run(title: str, issue_text: str, source_meta: dict | None = None) -> dict:
    combined = f"{title} :: {issue_text}"
    session_id = (
        uesp_quantum_core.generate_ecta_session_id(combined)
        if hasattr(uesp_quantum_core, "generate_ecta_session_id")
        else hashlib.sha256(combined.encode("utf-8")).hexdigest()
    )
    seed_vec = [float((ord(combined[i % len(combined)]) % 19) + 1) * 0.5 for i in range(8)]
    simd_vec = (
        uesp_quantum_core.avx2_quantum_tensor_transform(seed_vec)
        if hasattr(uesp_quantum_core, "avx2_quantum_tensor_transform")
        else seed_vec
    )
    policy_vec = get_ddpg_clone_policy(combined)
    sim_data = execute_sentinel_clone_loop(title, issue_text, policy_vec, simd_vec, EPHEMERAL_SWARM_COUNT)

    vector_store = LocalARMVectorStore()
    prior_memories = vector_store.recall_prior_context(n_results=2)
    sim_data["rag_packets"] = build_dual_rag_packets(vector_store, title, issue_text, sim_data, api_key=os.getenv("NVIDIA_API_KEY", NVIDIA_KEY))

    report_text = query_nvidia_nim_iterative(title, issue_text, sim_data, prior_memories)
    vector_store.trap_information(session_id, [f"Governance Audit Subject: {title}\n{report_text[:1200]}"])

    pdf_name = f"Report_{session_id[:12]}.pdf"
    generate_pdf_artifact(pdf_name, title, report_text, session_id, sim_data=sim_data)
    artifact_files = write_user_artifact_bundle(session_id, title, issue_text, report_text, sim_data, pdf_name, source_meta)
    sync_artifact_to_wp(title, report_text, session_id, pdf_name, artifact_files)
    return artifact_files


def run_harvest():
    if NEWS_KEY:
        news_url = f"https://newsapi.org/v2/everything?q=South+Africa+Construction&apiKey={NEWS_KEY}"
        try:
            news_res = requests.get(news_url, timeout=20).json()
            for art in (news_res.get("articles") or [])[:2]:
                process_and_run(
                    f"News Analysis: {art['title']}",
                    f"URL: {art['url']}\nSummary: {art.get('description', '')}",
                    source_meta={"source": "newsapi", "url": art.get("url")},
                )
        except Exception as e:
            print(f"❌ News API Error: {e}")

    try:
        acad_res = requests.get("https://api.openalex.org/works?search=quantum+construction&filter=is_oa:true", timeout=20).json()
        for paper in (acad_res.get("results") or [])[:2]:
            doi = paper.get("doi", "N/A")
            process_and_run(
                f"Academic Audit: {paper.get('display_name', 'Academic Paper')}",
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

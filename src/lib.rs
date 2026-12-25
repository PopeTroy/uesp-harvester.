use chrono::Utc;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use sha2::{Digest, Sha256};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Locked telemetry parameters for the `avx350z` (VQ35DE / AVX2 1:6000) runtime.
#[pyclass]
#[derive(Clone, Debug)]
pub struct Avx350zTelemetryConfig {
    #[pyo3(get, set)]
    pub dilation_factor: f32,
    #[pyo3(get, set)]
    pub d_crit: f32,
    #[pyo3(get, set)]
    pub c_q: f32,
    #[pyo3(get, set)]
    pub ldow_ratio: f32,
    #[pyo3(get, set)]
    pub ugpe_vector: f32,
    #[pyo3(get, set)]
    pub drift_tot: f32,
    #[pyo3(get, set)]
    pub alpha_eff: f32,
    #[pyo3(get, set)]
    pub overwrite_triggered: bool,
    #[pyo3(get, set)]
    pub gain_mode: String,
    #[pyo3(get, set)]
    pub cylinder_lanes: usize,
    #[pyo3(get, set)]
    pub turbo_reserve_lanes: usize,
}

impl Default for Avx350zTelemetryConfig {
    fn default() -> Self {
        Self {
            dilation_factor: 6000.0,
            d_crit: 6.66,
            c_q: 1.0303,
            ldow_ratio: 1.4725,
            ugpe_vector: 6.5312,
            drift_tot: 0.307,
            alpha_eff: 0.0,
            overwrite_triggered: false,
            gain_mode: "STANDBY".to_string(),
            cylinder_lanes: 6,
            turbo_reserve_lanes: 2,
        }
    }
}

#[pymethods]
impl Avx350zTelemetryConfig {
    #[new]
    #[pyo3(signature = (
        dilation_factor = 6000.0,
        d_crit = 6.66,
        c_q = 1.0303,
        ldow_ratio = 1.4725,
        ugpe_vector = 6.5312,
        drift_tot = 0.307,
        alpha_eff = 0.0,
        overwrite_triggered = false,
        gain_mode = "STANDBY".to_string(),
        cylinder_lanes = 6,
        turbo_reserve_lanes = 2
    ))]
    pub fn new(
        dilation_factor: f32,
        d_crit: f32,
        c_q: f32,
        ldow_ratio: f32,
        ugpe_vector: f32,
        drift_tot: f32,
        alpha_eff: f32,
        overwrite_triggered: bool,
        gain_mode: String,
        cylinder_lanes: usize,
        turbo_reserve_lanes: usize,
    ) -> Self {
        Self {
            dilation_factor,
            d_crit,
            c_q,
            ldow_ratio,
            ugpe_vector,
            drift_tot,
            alpha_eff,
            overwrite_triggered,
            gain_mode,
            cylinder_lanes,
            turbo_reserve_lanes,
        }
    }

    pub fn is_within_guardrails(&self) -> bool {
        !self.overwrite_triggered
            && self.ugpe_vector <= self.d_crit
            && self.drift_tot <= 0.5
    }
}

#[pyfunction]
fn generate_ecta_session_id(user_payload: &str) -> PyResult<String> {
    let now = Utc::now();
    let ecta_timestamp = now.format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string();
    let dilated_quantum_ticks = now.timestamp_nanos_opt().unwrap_or(0) * 6000;
    let raw_seed = format!(
        "ECTA_AVX350Z_VALIDATED::{}:{}:DILATION_6000::{}",
        ecta_timestamp, dilated_quantum_ticks, user_payload
    );
    let mut hasher = Sha256::new();
    hasher.update(raw_seed.as_bytes());
    let hash_result = hasher.finalize();
    Ok(format!("UESP-SESSION-{:x}", hash_result))
}

/// Computes the effective `avx350z` scale factor while enforcing governance guardrails.
fn compute_avx350z_factor(cfg: &Avx350zTelemetryConfig) -> f32 {
    if cfg.overwrite_triggered || cfg.ugpe_vector > cfg.d_crit {
        return 1.0;
    }

    let lane_ratio = (cfg.cylinder_lanes + cfg.turbo_reserve_lanes).max(1) as f32 / 8.0;
    let drift_damping = if cfg.drift_tot > 0.5 { 0.5 } else { 1.0 };
    let effective_dilation = cfg.dilation_factor * (cfg.ldow_ratio / 1.4725);
    let coupling_gain = if cfg.gain_mode.eq_ignore_ascii_case("ACTIVE") {
        cfg.c_q
    } else {
        1.0
    };

    effective_dilation * coupling_gain * lane_ratio * drift_damping
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx350z_transform_impl(data: &[f32], factor: f32, c_q: f32) -> Vec<f32> {
    let len = data.len();
    let mut output = vec![0.0f32; len];
    let mut i = 0;

    // SAFETY: Caller verified `avx2` feature detection and bounds (`i + 8 <= len`).
    unsafe {
        let factor_vec = _mm256_set1_ps(factor);
        let cq_vec = _mm256_set1_ps(c_q);

        while i + 8 <= len {
            let vec_in = _mm256_loadu_ps(data.as_ptr().add(i));
            // VQ35DE-inspired dual-lane coupling: scale by factor and modulate with c_q
            let scaled = _mm256_mul_ps(vec_in, factor_vec);
            let coupled = _mm256_fmadd_ps(scaled, cq_vec, scaled);
            _mm256_storeu_ps(output.as_mut_ptr().add(i), coupled);
            i += 8;
        }

        while i < len {
            let scaled = data[i] * factor;
            output[i] = scaled * c_q + scaled;
            i += 1;
        }
    }

    output
}

fn scalar_avx350z_transform(data: &[f32], factor: f32, c_q: f32) -> Vec<f32> {
    data.iter()
        .map(|x| {
            let scaled = x * factor;
            scaled * c_q + scaled
        })
        .collect()
}

/// Applies the `avx350z` VQ35DE/AVX2 tensor transform with optional telemetry config.
#[pyfunction]
#[pyo3(signature = (data, config=None))]
fn avx350z_quantum_tensor_transform(
    data: Vec<f32>,
    config: Option<Avx350zTelemetryConfig>,
) -> PyResult<Vec<f32>> {
    let cfg = config.unwrap_or_default();
    let factor = compute_avx350z_factor(&cfg);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return Ok(unsafe { avx350z_transform_impl(&data, factor, cfg.c_q) });
        }
    }

    Ok(scalar_avx350z_transform(&data, factor, cfg.c_q))
}

/// Backward-compatible alias keeping the original exported function name.
#[pyfunction]
fn avx2_quantum_tensor_transform(data: Vec<f32>) -> PyResult<Vec<f32>> {
    avx350z_quantum_tensor_transform(data, None)
}

#[pymodule]
fn uesp_quantum_core(_py: Python<'_>, m: &PyModule) -> PyResult<()> {
    m.add_class::<Avx350zTelemetryConfig>()?;
    m.add_function(wrap_pyfunction!(generate_ecta_session_id, m)?)?;
    m.add_function(wrap_pyfunction!(avx350z_quantum_tensor_transform, m)?)?;
    m.add_function(wrap_pyfunction!(avx2_quantum_tensor_transform, m)?)?;
    Ok(())
}

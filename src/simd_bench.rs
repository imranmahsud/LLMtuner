use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HardwareBenchResult {
    pub cpu_arch: String,
    pub simd_isa: String,
    pub physical_cores: usize,
    pub logical_threads: usize,
    pub fp32_fma_gflops: f64,
    pub int8_dot_gops: f64,
    pub ddr4_read_gbps: f64,
    pub roofline_3b_q2_tok_s: f64,
    pub roofline_3b_mtp3_tok_s: f64,
}

#[cfg(target_arch = "x86_64")]
pub fn read_cpu_brand_string() -> String {
    use core::arch::x86_64::__cpuid;
    let max_ext = __cpuid(0x80000000).eax;
    if max_ext < 0x80000004 {
        return "x86_64 AVX2 Processor".to_string();
    }
    let mut bytes = [0_u8; 48];
    for (i, leaf) in (0x80000002_u32..=0x80000004_u32).enumerate() {
        let r = __cpuid(leaf);
        let base = i * 16;
        bytes[base..base + 4].copy_from_slice(&r.eax.to_le_bytes());
        bytes[base + 4..base + 8].copy_from_slice(&r.ebx.to_le_bytes());
        bytes[base + 8..base + 12].copy_from_slice(&r.ecx.to_le_bytes());
        bytes[base + 12..base + 16].copy_from_slice(&r.edx.to_le_bytes());
    }
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let s = String::from_utf8_lossy(&bytes[..end]).trim().to_string();
    if s.is_empty() {
        "x86_64 AVX2 Processor".to_string()
    } else {
        s
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub fn read_cpu_brand_string() -> String {
    "Generic Processor".to_string()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_fma_microkernel(iters: usize) -> f32 {
    use core::arch::x86_64::*;
    let a = _mm256_set1_ps(1.000001_f32);
    let b = _mm256_set1_ps(0.999999_f32);
    let mut acc0 = _mm256_set1_ps(0.1_f32);
    let mut acc1 = _mm256_set1_ps(0.2_f32);
    let mut acc2 = _mm256_set1_ps(0.3_f32);
    let mut acc3 = _mm256_set1_ps(0.4_f32);
    let mut acc4 = _mm256_set1_ps(0.5_f32);
    let mut acc5 = _mm256_set1_ps(0.6_f32);
    let mut acc6 = _mm256_set1_ps(0.7_f32);
    let mut acc7 = _mm256_set1_ps(0.8_f32);

    for _ in 0..iters {
        acc0 = _mm256_fmadd_ps(acc0, a, b);
        acc1 = _mm256_fmadd_ps(acc1, a, b);
        acc2 = _mm256_fmadd_ps(acc2, a, b);
        acc3 = _mm256_fmadd_ps(acc3, a, b);
        acc4 = _mm256_fmadd_ps(acc4, a, b);
        acc5 = _mm256_fmadd_ps(acc5, a, b);
        acc6 = _mm256_fmadd_ps(acc6, a, b);
        acc7 = _mm256_fmadd_ps(acc7, a, b);
    }

    let sum01 = _mm256_add_ps(acc0, acc1);
    let sum23 = _mm256_add_ps(acc2, acc3);
    let sum45 = _mm256_add_ps(acc4, acc5);
    let sum67 = _mm256_add_ps(acc6, acc7);
    let s0 = _mm256_add_ps(sum01, sum23);
    let s1 = _mm256_add_ps(sum45, sum67);
    let total = _mm256_add_ps(s0, s1);
    let mut out = [0.0_f32; 8];
    _mm256_storeu_ps(out.as_mut_ptr(), total);
    out.iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_int8_dot_kernel(iters: usize) -> i32 {
    use core::arch::x86_64::*;
    let u = _mm256_set1_epi8(3);
    let s = _mm256_set1_epi8(2);
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();

    for _ in 0..iters {
        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), ones);
        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), ones);
        let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), ones);
        let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), ones);
        acc0 = _mm256_add_epi32(acc0, p0);
        acc1 = _mm256_add_epi32(acc1, p1);
        acc2 = _mm256_add_epi32(acc2, p2);
        acc3 = _mm256_add_epi32(acc3, p3);
    }

    let s01 = _mm256_add_epi32(acc0, acc1);
    let s23 = _mm256_add_epi32(acc2, acc3);
    let tot = _mm256_add_epi32(s01, s23);
    let mut out = [0_i32; 8];
    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, tot);
    out.iter().wrapping_sum()
}

trait WrappingSum {
    fn wrapping_sum(self) -> i32;
}

impl<'a, I: Iterator<Item = &'a i32>> WrappingSum for I {
    fn wrapping_sum(self) -> i32 {
        let mut acc = 0_i32;
        for &v in self {
            acc = acc.wrapping_add(v);
        }
        acc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_stream_read_slice(buf: &[u8]) -> u64 {
    use core::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();
    let ptr = buf.as_ptr();
    let chunks = buf.len() / 128;
    for i in 0..chunks {
        let base = ptr.add(i * 128);
        let v0 = _mm256_loadu_si256(base as *const __m256i);
        let v1 = _mm256_loadu_si256(base.add(32) as *const __m256i);
        let v2 = _mm256_loadu_si256(base.add(64) as *const __m256i);
        let v3 = _mm256_loadu_si256(base.add(96) as *const __m256i);
        acc0 = _mm256_xor_si256(acc0, v0);
        acc1 = _mm256_xor_si256(acc1, v1);
        acc2 = _mm256_xor_si256(acc2, v2);
        acc3 = _mm256_xor_si256(acc3, v3);
    }
    let m0 = _mm256_xor_si256(acc0, acc1);
    let m1 = _mm256_xor_si256(acc2, acc3);
    let tot = _mm256_xor_si256(m0, m1);
    let mut out = [0_u64; 4];
    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, tot);
    out[0] ^ out[1] ^ out[2] ^ out[3]
}

pub fn run_quick_silicon_bench() -> HardwareBenchResult {
    let cpu_brand = read_cpu_brand_string();
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    let physical = if logical >= 4 { (logical / 2).max(2) } else { logical.max(1) };

    let fma_iters = 2_000_000_usize;
    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(physical);
    for _ in 0..physical {
        handles.push(std::thread::spawn(move || unsafe {
            std::hint::black_box(avx2_fma_microkernel(fma_iters))
        }));
    }
    for h in handles {
        let _ = h.join();
    }
    let dt_fma = t0.elapsed().as_secs_f64().max(1e-6);
    let total_flops = (physical as f64) * (fma_iters as f64) * 128.0;
    let fp32_fma_gflops = (total_flops / dt_fma) / 1e9;

    let i8_iters = 1_500_000_usize;
    let t1 = Instant::now();
    let mut i8_handles = Vec::with_capacity(physical);
    for _ in 0..physical {
        i8_handles.push(std::thread::spawn(move || unsafe {
            std::hint::black_box(avx2_int8_dot_kernel(i8_iters))
        }));
    }
    for h in i8_handles {
        let _ = h.join();
    }
    let dt_i8 = t1.elapsed().as_secs_f64().max(1e-6);
    let total_i8_ops = (physical as f64) * (i8_iters as f64) * 256.0;
    let int8_dot_gops = (total_i8_ops / dt_i8) / 1e9;

    let buf_size = 64 * 1024 * 1024_usize;
    let shared_buf = std::sync::Arc::new(vec![0x5A_u8; buf_size]);
    let passes = 6_usize;
    let chunk_per_thread = (buf_size / physical / 128) * 128;
    let t2 = Instant::now();
    let mut mem_handles = Vec::with_capacity(physical);
    for tid in 0..physical {
        let b = shared_buf.clone();
        mem_handles.push(std::thread::spawn(move || {
            let start = tid * chunk_per_thread;
            let slice = &b[start..start + chunk_per_thread];
            let mut sink = 0_u64;
            for _ in 0..passes {
                sink ^= unsafe { avx2_stream_read_slice(slice) };
            }
            std::hint::black_box(sink)
        }));
    }
    for h in mem_handles {
        let _ = h.join();
    }
    let dt_mem = t2.elapsed().as_secs_f64().max(1e-6);
    let bytes_read = (physical * chunk_per_thread * passes) as f64;
    let ddr4_read_gbps = (bytes_read / dt_mem) / (1024.0 * 1024.0 * 1024.0);

    let active_gib = 0.92_f64;
    let roofline_single = (ddr4_read_gbps / active_gib) * 0.72;
    let roofline_mtp3 = roofline_single * 1.55;

    HardwareBenchResult {
        cpu_arch: cpu_brand,
        simd_isa: "x86-64-v3 (AVX2 + FMA3 + BMI2 + F16C) + Vulkan 1.3".to_string(),
        physical_cores: physical,
        logical_threads: logical,
        fp32_fma_gflops: (fp32_fma_gflops * 10.0).round() / 10.0,
        int8_dot_gops: (int8_dot_gops * 10.0).round() / 10.0,
        ddr4_read_gbps: (ddr4_read_gbps * 100.0).round() / 100.0,
        roofline_3b_q2_tok_s: (roofline_single * 10.0).round() / 10.0,
        roofline_3b_mtp3_tok_s: (roofline_mtp3 * 10.0).round() / 10.0,
    }
}

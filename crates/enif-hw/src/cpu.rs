//! Cross-platform CPU and host memory telemetry.
//!
//! Static facts (vendor, cache topology, sockets, NUMA nodes, SIMD features, OS/kernel strings,
//! rated clocks) are collected once per process; dynamic readings (live clock, package temperature,
//! swap, load average, uptime) update on each hardware snapshot.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use sysinfo::System;

/// Hardware facts and live readings about the CPU and host memory.
/// Every field is optional: platforms and VMs report different subsets.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CpuDetails {
    /// CPU vendor string (e.g. `AMD`, `Intel`, `Apple`).
    pub vendor: Option<String>,
    /// Current average active CPU frequency in MHz.
    pub frequency_mhz: Option<u32>,
    /// Rated base frequency in MHz.
    pub base_frequency_mhz: Option<u32>,
    /// Maximum boost / turbo frequency in MHz.
    pub max_frequency_mhz: Option<u32>,
    /// CPU package / die temperature in °C.
    pub temperature_c: Option<f32>,
    /// Physical CPU sockets / packages.
    pub sockets: Option<u32>,
    /// NUMA memory nodes (relevant for multi-socket and Threadripper/EPYC MoE RAM bandwidth).
    pub numa_nodes: Option<u32>,
    /// Total L2 cache in bytes across the CPU.
    pub l2_cache_bytes: Option<u64>,
    /// Total L3 cache in bytes across the CPU.
    pub l3_cache_bytes: Option<u64>,
    /// Swap memory total and used in bytes.
    pub swap_total_bytes: Option<u64>,
    pub swap_used_bytes: Option<u64>,
    /// 1 / 5 / 15-minute load averages (Linux / macOS).
    pub load_avg_1m: Option<f32>,
    pub load_avg_5m: Option<f32>,
    pub load_avg_15m: Option<f32>,
    /// System uptime in seconds.
    pub uptime_seconds: Option<u64>,
    /// OS display version (e.g. `Ubuntu 24.04.2 LTS`, `Windows 11 Pro`).
    pub os_version: Option<String>,
    /// Kernel release string (e.g. `6.8.0-52-generic`).
    pub kernel_version: Option<String>,
    /// Instruction sets that accelerate llama.cpp / ggml CPU and MoE kernels.
    pub features: Vec<String>,
}

#[derive(Debug, Clone, Default)]
struct StaticCpuFacts {
    vendor: Option<String>,
    base_frequency_mhz: Option<u32>,
    max_frequency_mhz: Option<u32>,
    sockets: Option<u32>,
    numa_nodes: Option<u32>,
    l2_cache_bytes: Option<u64>,
    l3_cache_bytes: Option<u64>,
    os_version: Option<String>,
    kernel_version: Option<String>,
    features: Vec<String>,
}

static STATIC_FACTS: OnceLock<StaticCpuFacts> = OnceLock::new();

pub fn collect(sys: Option<&System>) -> CpuDetails {
    let facts = STATIC_FACTS.get_or_init(|| probe_static_facts(sys));

    let frequency_mhz = live_frequency_mhz(sys).or(facts.base_frequency_mhz);
    let temperature_c = live_temperature_c();

    let (swap_total_bytes, swap_used_bytes) = match sys {
        Some(s) if s.total_swap() > 0 => (Some(s.total_swap()), Some(s.used_swap())),
        _ => (None, None),
    };

    let (load_avg_1m, load_avg_5m, load_avg_15m) = {
        #[cfg(not(windows))]
        {
            match System::load_average() {
                Ok(avg) => (
                    Some(avg.one as f32),
                    Some(avg.five as f32),
                    Some(avg.fifteen as f32),
                ),
                Err(_) => (None, None, None),
            }
        }
        #[cfg(windows)]
        {
            (None, None, None)
        }
    };

    let uptime_seconds = System::uptime().ok().filter(|&u| u > 0);

    CpuDetails {
        vendor: facts.vendor.clone(),
        frequency_mhz,
        base_frequency_mhz: facts.base_frequency_mhz,
        max_frequency_mhz: facts.max_frequency_mhz,
        temperature_c,
        sockets: facts.sockets,
        numa_nodes: facts.numa_nodes,
        l2_cache_bytes: facts.l2_cache_bytes,
        l3_cache_bytes: facts.l3_cache_bytes,
        swap_total_bytes,
        swap_used_bytes,
        load_avg_1m,
        load_avg_5m,
        load_avg_15m,
        uptime_seconds,
        os_version: facts.os_version.clone(),
        kernel_version: facts.kernel_version.clone(),
        features: facts.features.clone(),
    }
}

fn clean_vendor(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("amd") {
        Some("AMD".to_string())
    } else if lower.contains("intel") {
        Some("Intel".to_string())
    } else if lower.contains("apple") {
        Some("Apple".to_string())
    } else if lower.contains("arm") {
        Some("ARM".to_string())
    } else {
        Some(trimmed.to_string())
    }
}

fn probe_static_facts(sys: Option<&System>) -> StaticCpuFacts {
    let mut facts = StaticCpuFacts {
        vendor: sys
            .and_then(|s| s.cpus().first())
            .and_then(|c| clean_vendor(c.vendor_id())),
        os_version: System::long_os_version()
            .ok()
            .filter(|s| !s.trim().is_empty()),
        kernel_version: System::kernel_version()
            .ok()
            .filter(|s| !s.trim().is_empty()),
        features: detect_cpu_features(),
        ..StaticCpuFacts::default()
    };

    #[cfg(target_os = "linux")]
    probe_linux_static(&mut facts);

    #[cfg(windows)]
    probe_windows_static(&mut facts);

    #[cfg(target_os = "macos")]
    probe_macos_static(&mut facts);

    facts
}

fn live_frequency_mhz(sys: Option<&System>) -> Option<u32> {
    #[cfg(target_os = "linux")]
    if let Some(mhz) = read_linux_live_freq_mhz() {
        return Some(mhz);
    }

    let cpus = sys?.cpus();
    let mut sum = 0u64;
    let mut count = 0u64;
    for cpu in cpus {
        let f = cpu.frequency();
        if f > 0 {
            sum += f;
            count += 1;
        }
    }
    sum.checked_div(count).map(|f| f as u32)
}

fn live_temperature_c() -> Option<f32> {
    #[cfg(target_os = "linux")]
    {
        read_linux_cpu_temp_c()
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Detects CPU instruction sets relevant to llama.cpp / ggml performance.
fn detect_cpu_features() -> Vec<String> {
    let mut out = Vec::new();

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            out.push("AVX2".into());
        }
        if std::arch::is_x86_feature_detected!("fma") {
            out.push("FMA".into());
        }
        if std::arch::is_x86_feature_detected!("f16c") {
            out.push("F16C".into());
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            out.push("AVX-512".into());
        }
        if std::arch::is_x86_feature_detected!("avx512vnni") {
            out.push("VNNI".into());
        }
        if std::arch::is_x86_feature_detected!("avx512bf16") {
            out.push("BF16".into());
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            out.push("NEON".into());
        }
        if std::arch::is_aarch64_feature_detected!("fp16") {
            out.push("FP16".into());
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            out.push("DotProd".into());
        }
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            out.push("I8MM".into());
        }
        if std::arch::is_aarch64_feature_detected!("bf16") {
            out.push("BF16".into());
        }
        if std::arch::is_aarch64_feature_detected!("sve") {
            out.push("SVE".into());
        }
        #[cfg(target_os = "macos")]
        if macos_sysctl_u64("hw.optional.arm.FEAT_SME") == Some(1) {
            out.push("SME".into());
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Linux sysfs / procfs readers
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
fn probe_linux_static(facts: &mut StaticCpuFacts) {
    use std::collections::HashSet;
    use std::fs;
    use std::path::Path;

    // Sockets & clocks from /sys/devices/system/cpu/cpu*
    let mut sockets = HashSet::new();
    let mut max_khz = 0u64;
    let mut base_khz = 0u64;
    let mut l2_seen: HashSet<(String, u64)> = HashSet::new();
    let mut l3_seen: HashSet<(String, u64)> = HashSet::new();

    if let Ok(entries) = fs::read_dir("/sys/devices/system/cpu") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if !name_str
                .strip_prefix("cpu")
                .is_some_and(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))
            {
                continue;
            }
            let dir = entry.path();
            if let Ok(pkg) = fs::read_to_string(dir.join("topology/physical_package_id"))
                && let Ok(id) = pkg.trim().parse::<u32>()
            {
                sockets.insert(id);
            }
            if let Ok(v) = fs::read_to_string(dir.join("cpufreq/cpuinfo_max_freq"))
                && let Ok(khz) = v.trim().parse::<u64>()
            {
                max_khz = max_khz.max(khz);
            }
            if let Ok(v) = fs::read_to_string(dir.join("cpufreq/base_frequency"))
                && let Ok(khz) = v.trim().parse::<u64>()
            {
                base_khz = base_khz.max(khz);
            }
            // Deduplicate shared caches by (shared_cpu_list, size_bytes) so we get total L2 & L3.
            let cache_dir = dir.join("cache");
            if let Ok(indices) = fs::read_dir(&cache_dir) {
                for idx in indices.flatten() {
                    let p = idx.path();
                    let level = fs::read_to_string(p.join("level"))
                        .ok()
                        .and_then(|s| s.trim().parse::<u32>().ok());
                    let size = fs::read_to_string(p.join("size"))
                        .ok()
                        .and_then(|s| parse_sysfs_cache_size(&s));
                    let shared = fs::read_to_string(p.join("shared_cpu_list"))
                        .ok()
                        .map(|s| s.trim().to_string())
                        .unwrap_or_else(|| name_str.to_string());
                    match (level, size) {
                        (Some(2), Some(bytes)) => {
                            l2_seen.insert((shared, bytes));
                        }
                        (Some(3), Some(bytes)) => {
                            l3_seen.insert((shared, bytes));
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    if !sockets.is_empty() {
        facts.sockets = Some(sockets.len() as u32);
    }
    if max_khz > 0 {
        facts.max_frequency_mhz = Some((max_khz / 1000) as u32);
    }
    if base_khz > 0 {
        facts.base_frequency_mhz = Some((base_khz / 1000) as u32);
    }
    let l2_total: u64 = l2_seen.iter().map(|(_, b)| *b).sum();
    if l2_total > 0 {
        facts.l2_cache_bytes = Some(l2_total);
    }
    let l3_total: u64 = l3_seen.iter().map(|(_, b)| *b).sum();
    if l3_total > 0 {
        facts.l3_cache_bytes = Some(l3_total);
    }

    // NUMA nodes from /sys/devices/system/node/online
    if let Ok(online) = fs::read_to_string(Path::new("/sys/devices/system/node/online")) {
        let count = count_linux_cpulist(&online);
        if count > 0 {
            facts.numa_nodes = Some(count);
        }
    }

    // Fallback vendor / base frequency from /proc/cpuinfo (especially useful inside VMs).
    if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
        for line in cpuinfo.lines() {
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim();
                let val = v.trim();
                if facts.vendor.is_none() && key == "vendor_id" {
                    facts.vendor = clean_vendor(val);
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn read_linux_live_freq_mhz() -> Option<u32> {
    use std::fs;
    let mut sum_khz = 0u64;
    let mut count = 0u64;
    if let Ok(entries) = fs::read_dir("/sys/devices/system/cpu") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(s) = name.to_str() else { continue };
            if !s
                .strip_prefix("cpu")
                .is_some_and(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))
            {
                continue;
            }
            if let Ok(v) = fs::read_to_string(entry.path().join("cpufreq/scaling_cur_freq"))
                && let Ok(khz) = v.trim().parse::<u64>()
                && khz > 0
            {
                sum_khz += khz;
                count += 1;
            }
        }
    }
    if let Some(avg_khz) = sum_khz.checked_div(count) {
        return Some((avg_khz / 1000) as u32);
    }
    // Fallback for VMs without cpufreq: average `cpu MHz` lines in /proc/cpuinfo.
    if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
        let mut sum = 0.0f64;
        let mut n = 0u64;
        for line in cpuinfo.lines() {
            if let Some((k, v)) = line.split_once(':')
                && k.trim() == "cpu MHz"
                && let Ok(mhz) = v.trim().parse::<f64>()
                && mhz > 0.0
            {
                sum += mhz;
                n += 1;
            }
        }
        if n > 0 {
            return Some((sum / n as f64).round() as u32);
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn read_linux_cpu_temp_c() -> Option<f32> {
    use std::fs;
    // Prefer dedicated CPU drivers in priority order; inside a driver prefer Tctl/Tdie/Package.
    const DRIVERS: &[&str] = &["k10temp", "zenpower", "coretemp", "cpu_thermal", "acpitz"];
    let entries: Vec<_> = fs::read_dir("/sys/class/hwmon").ok()?.flatten().collect();
    for driver in DRIVERS {
        for entry in &entries {
            let dir = entry.path();
            let name = fs::read_to_string(dir.join("name")).ok();
            if name.as_deref().map(str::trim) != Some(*driver) {
                continue;
            }
            let mut fallback: Option<f32> = None;
            for idx in 1..=16 {
                let raw = fs::read_to_string(dir.join(format!("temp{idx}_input")))
                    .ok()
                    .and_then(|s| s.trim().parse::<i64>().ok());
                let Some(mc) = raw else { continue };
                let c = mc as f32 / 1000.0;
                if !(0.0..150.0).contains(&c) {
                    continue;
                }
                let label = fs::read_to_string(dir.join(format!("temp{idx}_label")))
                    .ok()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .unwrap_or_default();
                if label.contains("tctl")
                    || label.contains("tdie")
                    || label.contains("package")
                    || label == "cpu"
                {
                    return Some(c);
                }
                fallback.get_or_insert(c);
            }
            if let Some(c) = fallback {
                return Some(c);
            }
        }
    }
    None
}

#[cfg(any(target_os = "linux", test))]
fn parse_sysfs_cache_size(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if let Some(n) = s.strip_suffix('K').or_else(|| s.strip_suffix('k')) {
        n.trim().parse::<u64>().ok().map(|v| v * 1024)
    } else if let Some(n) = s.strip_suffix('M').or_else(|| s.strip_suffix('m')) {
        n.trim().parse::<u64>().ok().map(|v| v * 1024 * 1024)
    } else if let Some(n) = s.strip_suffix('G').or_else(|| s.strip_suffix('g')) {
        n.trim().parse::<u64>().ok().map(|v| v * 1024 * 1024 * 1024)
    } else {
        s.parse::<u64>().ok()
    }
}

#[cfg(any(target_os = "linux", test))]
fn count_linux_cpulist(raw: &str) -> u32 {
    let mut total = 0u32;
    for part in raw.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            if let (Ok(start), Ok(end)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>())
                && end >= start
            {
                total += end - start + 1;
            }
        } else if p.parse::<u32>().is_ok() {
            total += 1;
        }
    }
    total
}

// ---------------------------------------------------------------------------
// Windows native readers (Registry + GetLogicalProcessorInformationEx)
// ---------------------------------------------------------------------------

#[cfg(windows)]
fn probe_windows_static(facts: &mut StaticCpuFacts) {
    use windows::Win32::System::Registry::{
        HKEY, HKEY_LOCAL_MACHINE, KEY_READ, REG_DWORD, REG_VALUE_TYPE, RegCloseKey, RegOpenKeyExW,
        RegQueryValueExW,
    };
    use windows::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationCache, RelationNumaNode,
        RelationProcessorPackage, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    use windows::core::PCWSTR;

    // 1. Base frequency from HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0\~MHz
    unsafe {
        let subkey: Vec<u16> = "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0\0"
            .encode_utf16()
            .collect();
        let mut hkey = HKEY::default();
        if RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            PCWSTR(subkey.as_ptr()),
            Some(0),
            KEY_READ,
            &mut hkey,
        )
        .is_ok()
        {
            let value_name: Vec<u16> = "~MHz\0".encode_utf16().collect();
            let mut val = 0u32;
            let mut size = std::mem::size_of::<u32>() as u32;
            let mut reg_type = REG_VALUE_TYPE::default();
            if RegQueryValueExW(
                hkey,
                PCWSTR(value_name.as_ptr()),
                None,
                Some(&mut reg_type),
                Some(&mut val as *mut u32 as *mut u8),
                Some(&mut size),
            )
            .is_ok()
                && reg_type == REG_DWORD
                && val > 0
            {
                facts.base_frequency_mhz = Some(val);
            }
            let _ = RegCloseKey(hkey);
        }
    }

    // Helper: each variable-length record starts with (Relationship: i32, Size: u32).
    const HEADER_BYTES: usize = 8;

    // 2. NUMA node count (RelationNumaNode)
    unsafe {
        let mut len = 0u32;
        let _ = GetLogicalProcessorInformationEx(RelationNumaNode, None, &mut len);
        if len > 0 {
            let mut buf = vec![0u8; len as usize];
            if GetLogicalProcessorInformationEx(
                RelationNumaNode,
                Some(buf.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX),
                &mut len,
            )
            .is_ok()
            {
                let mut offset = 0usize;
                let mut nodes = 0u32;
                while offset + HEADER_BYTES <= len as usize {
                    let info = &*(buf.as_ptr().add(offset)
                        as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX);
                    let rec_size = info.Size as usize;
                    if rec_size < HEADER_BYTES || offset + rec_size > len as usize {
                        break;
                    }
                    nodes += 1;
                    offset += rec_size;
                }
                if nodes > 0 {
                    facts.numa_nodes = Some(nodes);
                }
            }
        }
    }

    // 3. Socket count (RelationProcessorPackage)
    unsafe {
        let mut len = 0u32;
        let _ = GetLogicalProcessorInformationEx(RelationProcessorPackage, None, &mut len);
        if len > 0 {
            let mut buf = vec![0u8; len as usize];
            if GetLogicalProcessorInformationEx(
                RelationProcessorPackage,
                Some(buf.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX),
                &mut len,
            )
            .is_ok()
            {
                let mut offset = 0usize;
                let mut sockets = 0u32;
                while offset + HEADER_BYTES <= len as usize {
                    let info = &*(buf.as_ptr().add(offset)
                        as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX);
                    let rec_size = info.Size as usize;
                    if rec_size < HEADER_BYTES || offset + rec_size > len as usize {
                        break;
                    }
                    sockets += 1;
                    offset += rec_size;
                }
                if sockets > 0 {
                    facts.sockets = Some(sockets);
                }
            }
        }
    }

    // 4. Total L2 and L3 cache sizes (RelationCache)
    unsafe {
        let mut len = 0u32;
        let _ = GetLogicalProcessorInformationEx(RelationCache, None, &mut len);
        if len > 0 {
            let mut buf = vec![0u8; len as usize];
            if GetLogicalProcessorInformationEx(
                RelationCache,
                Some(buf.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX),
                &mut len,
            )
            .is_ok()
            {
                let mut offset = 0usize;
                let mut l2 = 0u64;
                let mut l3 = 0u64;
                while offset + HEADER_BYTES <= len as usize {
                    let info = &*(buf.as_ptr().add(offset)
                        as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX);
                    let rec_size = info.Size as usize;
                    if rec_size < HEADER_BYTES || offset + rec_size > len as usize {
                        break;
                    }
                    let cache = &info.Anonymous.Cache;
                    match cache.Level {
                        2 => l2 += u64::from(cache.CacheSize),
                        3 => l3 += u64::from(cache.CacheSize),
                        _ => {}
                    }
                    offset += rec_size;
                }
                if l2 > 0 {
                    facts.l2_cache_bytes = Some(l2);
                }
                if l3 > 0 {
                    facts.l3_cache_bytes = Some(l3);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// macOS sysctl readers
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
fn macos_sysctl_u64(key: &str) -> Option<u64> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", key])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

#[cfg(target_os = "macos")]
fn probe_macos_static(facts: &mut StaticCpuFacts) {
    if facts.vendor.is_none() && cfg!(target_arch = "aarch64") {
        facts.vendor = Some("Apple".into());
    }
    if let Some(pkgs) = macos_sysctl_u64("hw.packages")
        && pkgs > 0
    {
        facts.sockets = Some(pkgs as u32);
    }
    // Apple Silicon exposes per-cluster L2 sizes under hw.perflevel0/1.l2cachesize.
    let l2 = match (
        macos_sysctl_u64("hw.perflevel0.l2cachesize"),
        macos_sysctl_u64("hw.perflevel1.l2cachesize"),
    ) {
        (Some(p), Some(e)) => Some(p + e),
        (Some(p), None) => Some(p),
        _ => macos_sysctl_u64("hw.l2cachesize"),
    };
    if let Some(bytes) = l2
        && bytes > 0
    {
        facts.l2_cache_bytes = Some(bytes);
    }
    if let Some(bytes) = macos_sysctl_u64("hw.l3cachesize")
        && bytes > 0
    {
        facts.l3_cache_bytes = Some(bytes);
    }
    if let Some(hz) = macos_sysctl_u64("hw.cpufrequency_max")
        && hz > 0
    {
        facts.max_frequency_mhz = Some((hz / 1_000_000) as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sysfs_cache_sizes_and_cpulists() {
        assert_eq!(parse_sysfs_cache_size("512K\n"), Some(512 * 1024));
        assert_eq!(parse_sysfs_cache_size("64M"), Some(64 * 1024 * 1024));
        assert_eq!(parse_sysfs_cache_size("1024"), Some(1024));
        assert_eq!(count_linux_cpulist("0\n"), 1);
        assert_eq!(count_linux_cpulist("0-3\n"), 4);
        assert_eq!(count_linux_cpulist("0-1,4-5"), 4);
        assert_eq!(count_linux_cpulist(""), 0);
    }

    #[test]
    fn clean_vendor_normalizes_known_brands() {
        assert_eq!(clean_vendor("AuthenticAMD").as_deref(), Some("AMD"));
        assert_eq!(clean_vendor("GenuineIntel").as_deref(), Some("Intel"));
        assert_eq!(clean_vendor("Apple").as_deref(), Some("Apple"));
        assert_eq!(clean_vendor("   "), None);
    }
}

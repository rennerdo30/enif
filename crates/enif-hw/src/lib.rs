use enif_core::BackendPreference;
use serde::{Deserialize, Serialize};
use sysinfo::System;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Unknown,
}

impl GpuVendor {
    pub fn label(self) -> &'static str {
        match self {
            Self::Nvidia => "NVIDIA",
            Self::Amd => "AMD",
            Self::Intel => "Intel",
            Self::Apple => "Apple",
            Self::Unknown => "Unknown",
        }
    }

    pub fn from_pci_vendor_id(id: u32) -> Self {
        match id {
            0x10DE => Self::Nvidia,
            0x1002 | 0x1022 => Self::Amd,
            0x8086 => Self::Intel,
            0x106B => Self::Apple,
            _ => Self::Unknown,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuInfo {
    pub index: usize,
    pub name: String,
    pub vendor: GpuVendor,
    pub vram_total_bytes: u64,
    pub vram_used_bytes: u64,
    pub vram_free_bytes: u64,
    pub vram_budget_bytes: u64,
    pub is_integrated: bool,
    pub is_unified_memory: bool,
    pub supported_backends: Vec<BackendPreference>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareSnapshot {
    pub os: String,
    pub arch: String,
    pub cpu_brand: String,
    pub cpu_physical_cores: usize,
    pub cpu_logical_cores: usize,
    pub cpu_usage_percent: f32,
    pub ram_total_bytes: u64,
    pub ram_used_bytes: u64,
    pub ram_available_bytes: u64,
    pub gpus: Vec<GpuInfo>,
    pub recommended_backend: BackendPreference,
}

impl HardwareSnapshot {
    /// Returns the primary compute GPU (preferring discrete GPUs with highest VRAM).
    pub fn primary_gpu(&self) -> Option<&GpuInfo> {
        self.gpus
            .iter()
            .max_by_key(|g| (!g.is_integrated, g.vram_total_bytes))
    }

    pub fn total_vram_bytes(&self) -> u64 {
        let discrete: u64 = self
            .gpus
            .iter()
            .filter(|g| !g.is_integrated)
            .map(|g| g.vram_total_bytes)
            .sum();
        if discrete > 0 {
            discrete
        } else {
            self.gpus.iter().map(|g| g.vram_total_bytes).sum()
        }
    }

    pub fn used_vram_bytes(&self) -> u64 {
        let has_discrete = self.gpus.iter().any(|g| !g.is_integrated);
        self.gpus
            .iter()
            .filter(|g| !has_discrete || !g.is_integrated)
            .map(|g| g.vram_used_bytes)
            .sum()
    }

    pub fn available_vram_bytes(&self) -> u64 {
        let has_discrete = self.gpus.iter().any(|g| !g.is_integrated);
        self.gpus
            .iter()
            .filter(|g| !has_discrete || !g.is_integrated)
            .map(|g| g.vram_free_bytes)
            .sum()
    }

    pub fn resolve_backend(&self, pref: BackendPreference) -> BackendPreference {
        if pref == BackendPreference::Auto {
            self.recommended_backend
        } else {
            pref
        }
    }
}

pub struct HardwareMonitor {
    /// `None` when the OS refused to provide system information; snapshots then report
    /// zeroed CPU/RAM figures instead of failing the whole hardware probe.
    sys: Option<System>,
}

impl Default for HardwareMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl HardwareMonitor {
    pub fn new() -> Self {
        let sys = match System::new() {
            Ok(mut sys) => {
                sys.refresh_memory();
                sys.refresh_cpu_all();
                Some(sys)
            }
            Err(err) => {
                tracing::warn!("system information unavailable: {err}");
                None
            }
        };
        Self { sys }
    }

    pub fn snapshot(&mut self) -> HardwareSnapshot {
        let (ram_total_bytes, ram_available_bytes, cpu_brand, cpu_logical_cores, cpu_usage_percent) =
            match self.sys.as_mut() {
                Some(sys) => {
                    sys.refresh_memory();
                    sys.refresh_cpu_usage();
                    let brand = sys
                        .cpus()
                        .first()
                        .map(|c| c.brand().trim().to_string())
                        .filter(|s| !s.is_empty());
                    (
                        sys.total_memory(),
                        sys.available_memory(),
                        brand,
                        sys.cpus().len().max(1),
                        sys.global_cpu_usage(),
                    )
                }
                None => (0, 0, None, 1, 0.0),
            };
        let ram_used_bytes = ram_total_bytes.saturating_sub(ram_available_bytes);
        let cpu_brand = cpu_brand.unwrap_or_else(|| "Unknown CPU".to_string());
        let cpu_physical_cores = System::physical_core_count().unwrap_or(cpu_logical_cores);

        let gpus = detect_gpus(ram_total_bytes, ram_available_bytes);
        let recommended_backend = recommend_backend(&gpus);

        HardwareSnapshot {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            cpu_brand,
            cpu_physical_cores,
            cpu_logical_cores,
            cpu_usage_percent,
            ram_total_bytes,
            ram_used_bytes,
            ram_available_bytes,
            gpus,
            recommended_backend,
        }
    }
}

pub fn detect_hardware() -> HardwareSnapshot {
    HardwareMonitor::new().snapshot()
}

fn recommend_backend(gpus: &[GpuInfo]) -> BackendPreference {
    if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") {
        return BackendPreference::Metal;
    }

    let primary = gpus
        .iter()
        .max_by_key(|g| (!g.is_integrated, g.vram_total_bytes));

    let Some(gpu) = primary else {
        return BackendPreference::Cpu;
    };

    match gpu.vendor {
        GpuVendor::Nvidia => BackendPreference::Cuda,
        GpuVendor::Amd => {
            if cfg!(target_os = "linux") && std::path::Path::new("/opt/rocm").exists() {
                BackendPreference::Rocm
            } else {
                BackendPreference::Vulkan
            }
        }
        GpuVendor::Intel => BackendPreference::Vulkan,
        GpuVendor::Apple => BackendPreference::Metal,
        GpuVendor::Unknown => BackendPreference::Cpu,
    }
}

fn supported_backends_for(vendor: GpuVendor) -> Vec<BackendPreference> {
    match vendor {
        GpuVendor::Nvidia => vec![
            BackendPreference::Cuda,
            BackendPreference::Vulkan,
            BackendPreference::Cpu,
        ],
        GpuVendor::Amd => {
            if cfg!(target_os = "linux") {
                vec![
                    BackendPreference::Rocm,
                    BackendPreference::Vulkan,
                    BackendPreference::Cpu,
                ]
            } else {
                vec![
                    BackendPreference::Vulkan,
                    BackendPreference::Rocm,
                    BackendPreference::Cpu,
                ]
            }
        }
        GpuVendor::Intel => vec![BackendPreference::Vulkan, BackendPreference::Cpu],
        GpuVendor::Apple => vec![BackendPreference::Metal, BackendPreference::Cpu],
        GpuVendor::Unknown => vec![BackendPreference::Cpu],
    }
}

#[cfg(windows)]
fn detect_gpus(_ram_total: u64, _ram_available: u64) -> Vec<GpuInfo> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
        DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3, IDXGIFactory4,
    };
    use windows::core::Interface;

    let mut gpus = Vec::new();
    let factory: IDXGIFactory4 = match unsafe { CreateDXGIFactory1() } {
        Ok(f) => f,
        Err(err) => {
            tracing::warn!("DXGI factory creation failed: {err}");
            return detect_nvidia_smi();
        }
    };

    let mut i = 0u32;
    while let Ok(adapter1) = unsafe { factory.EnumAdapters1(i) } {
        i += 1;
        let Ok(desc) = (unsafe { adapter1.GetDesc1() }) else {
            continue;
        };
        if (desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0 {
            continue;
        }

        let name_len = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..name_len])
            .trim()
            .to_string();

        let vendor = GpuVendor::from_pci_vendor_id(desc.VendorId);
        let dedicated = desc.DedicatedVideoMemory as u64;

        let mut used = 0u64;
        let mut budget = dedicated;
        if let Ok(adapter3) = adapter1.cast::<IDXGIAdapter3>() {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            if unsafe {
                adapter3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
            }
            .is_ok()
            {
                used = info.CurrentUsage;
                if info.Budget > 0 {
                    budget = info.Budget;
                }
            }
        }

        let total = if dedicated > 0 { dedicated } else { budget };
        let free = total.saturating_sub(used);

        // Heuristic: integrated Radeon/UHD graphics typically report <= 2 GiB dedicated VRAM.
        let lower = name.to_ascii_lowercase();
        let is_integrated = dedicated <= 2 * 1024 * 1024 * 1024
            || lower.contains("uhd graphics")
            || lower.contains("iris")
            || lower == "amd radeon(tm) graphics"
            || lower == "amd radeon graphics";

        gpus.push(GpuInfo {
            index: gpus.len(),
            name,
            vendor,
            vram_total_bytes: total,
            vram_used_bytes: used,
            vram_free_bytes: free,
            vram_budget_bytes: budget,
            is_integrated,
            is_unified_memory: false,
            supported_backends: supported_backends_for(vendor),
        });
    }

    // Sort discrete high-VRAM GPUs first and re-index.
    gpus.sort_by(|a, b| {
        b.is_integrated
            .cmp(&a.is_integrated)
            .reverse()
            .then_with(|| b.vram_total_bytes.cmp(&a.vram_total_bytes))
    });
    for (idx, g) in gpus.iter_mut().enumerate() {
        g.index = idx;
    }

    gpus
}

#[cfg(target_os = "macos")]
fn detect_gpus(ram_total: u64, ram_available: u64) -> Vec<GpuInfo> {
    if cfg!(target_arch = "aarch64") {
        // Apple Silicon shares unified memory; Metal typically allows ~75% of RAM for GPU workloads.
        let budget = (ram_total as f64 * 0.75) as u64;
        let used = ram_total.saturating_sub(ram_available);
        let free = budget.saturating_sub(used.min(budget));
        vec![GpuInfo {
            index: 0,
            name: "Apple Silicon GPU (Metal Unified Memory)".to_string(),
            vendor: GpuVendor::Apple,
            vram_total_bytes: budget,
            vram_used_bytes: used.min(budget),
            vram_free_bytes: free,
            vram_budget_bytes: budget,
            is_integrated: false,
            is_unified_memory: true,
            supported_backends: supported_backends_for(GpuVendor::Apple),
        }]
    } else {
        Vec::new()
    }
}

#[cfg(target_os = "linux")]
fn detect_gpus(_ram_total: u64, _ram_available: u64) -> Vec<GpuInfo> {
    let mut gpus = detect_nvidia_smi();

    // Probe DRM sysfs for AMD / Intel GPUs.
    if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if !name.starts_with("card") || name.contains('-') {
                continue;
            }
            let dev = entry.path().join("device");
            let vendor_hex = std::fs::read_to_string(dev.join("vendor")).unwrap_or_default();
            let vendor_id =
                u32::from_str_radix(vendor_hex.trim().trim_start_matches("0x"), 16).unwrap_or(0);
            let vendor = GpuVendor::from_pci_vendor_id(vendor_id);
            if vendor == GpuVendor::Nvidia && !gpus.is_empty() {
                continue;
            }
            let total = std::fs::read_to_string(dev.join("mem_info_vram_total"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0);
            if total == 0 {
                continue;
            }
            let used = std::fs::read_to_string(dev.join("mem_info_vram_used"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0);
            let product = std::fs::read_to_string(dev.join("product_name"))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("{} GPU ({name})", vendor.label()));

            gpus.push(GpuInfo {
                index: gpus.len(),
                name: product,
                vendor,
                vram_total_bytes: total,
                vram_used_bytes: used,
                vram_free_bytes: total.saturating_sub(used),
                vram_budget_bytes: total,
                is_integrated: total <= 2 * 1024 * 1024 * 1024,
                is_unified_memory: false,
                supported_backends: supported_backends_for(vendor),
            });
        }
    }

    gpus
}

#[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
fn detect_gpus(_ram_total: u64, _ram_available: u64) -> Vec<GpuInfo> {
    Vec::new()
}

#[allow(dead_code)]
fn detect_nvidia_smi() -> Vec<GpuInfo> {
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let Ok(out) = output else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut gpus = Vec::new();
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() < 4 {
            continue;
        }
        let mib = 1024 * 1024u64;
        let total = parts[1].parse::<u64>().unwrap_or(0) * mib;
        let used = parts[2].parse::<u64>().unwrap_or(0) * mib;
        let free = parts[3].parse::<u64>().unwrap_or(0) * mib;
        gpus.push(GpuInfo {
            index: gpus.len(),
            name: parts[0].to_string(),
            vendor: GpuVendor::Nvidia,
            vram_total_bytes: total,
            vram_used_bytes: used,
            vram_free_bytes: free,
            vram_budget_bytes: total,
            is_integrated: false,
            is_unified_memory: false,
            supported_backends: supported_backends_for(GpuVendor::Nvidia),
        });
    }
    gpus
}

const MIB: u64 = 1024 * 1024;
const KIB: u64 = 1024;

/// Measured GPU memory per process, for the given process ids.
///
/// Uses `nvidia-smi --query-compute-apps` when `query_nvidia` is set (works on Linux and Windows
/// with the NVIDIA driver) and, on Linux, the kernel's per-client DRM accounting in
/// `/proc/<pid>/fdinfo` (amdgpu, i915/xe). Processes without a reading are absent.
pub fn process_vram_usage(pids: &[u32], query_nvidia: bool) -> std::collections::HashMap<u32, u64> {
    let mut usage = std::collections::HashMap::new();
    if pids.is_empty() {
        return usage;
    }
    if query_nvidia {
        for (pid, bytes) in nvidia_process_usage() {
            if pids.contains(&pid) {
                *usage.entry(pid).or_insert(0) += bytes;
            }
        }
    }
    #[cfg(target_os = "linux")]
    for pid in pids {
        if !usage.contains_key(pid)
            && let Some(bytes) = drm_fdinfo_vram(*pid)
        {
            usage.insert(*pid, bytes);
        }
    }
    usage
}

/// `(pid, bytes)` per process and GPU from `nvidia-smi`.
fn nvidia_process_usage() -> Vec<(u32, u64)> {
    let Ok(out) = std::process::Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    parse_nvidia_process_usage(&String::from_utf8_lossy(&out.stdout))
}

fn parse_nvidia_process_usage(stdout: &str) -> Vec<(u32, u64)> {
    stdout
        .lines()
        .filter_map(|line| {
            let (pid, mem) = line.split_once(',')?;
            // Windows WDDM reports "[N/A]" for per-process memory; such lines are skipped.
            let mib = mem.trim().parse::<u64>().ok()?;
            Some((pid.trim().parse::<u32>().ok()?, mib * MIB))
        })
        .collect()
}

/// Sums `drm-memory-vram` over the process's distinct DRM clients.
#[cfg(target_os = "linux")]
fn drm_fdinfo_vram(pid: u32) -> Option<u64> {
    let dir = std::fs::read_dir(format!("/proc/{pid}/fdinfo")).ok()?;
    let mut clients = std::collections::HashMap::<String, u64>::new();
    for entry in dir.flatten() {
        let Ok(text) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        if let Some((client, bytes)) = parse_drm_fdinfo(&text) {
            clients.insert(client, bytes);
        }
    }
    (!clients.is_empty()).then(|| clients.values().sum())
}

/// `(client id, VRAM bytes)` from one fdinfo file, if it describes a DRM client.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_drm_fdinfo(text: &str) -> Option<(String, u64)> {
    let mut client = None;
    let mut vram = None;
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        match key.trim() {
            "drm-client-id" => client = Some(value.trim().to_string()),
            "drm-memory-vram" | "drm-resident-vram0" | "drm-total-vram0" => {
                let mut parts = value.split_whitespace();
                let amount = parts.next()?.parse::<u64>().ok()?;
                let unit = match parts.next() {
                    Some("KiB") => KIB,
                    Some("MiB") => MIB,
                    Some("GiB") => MIB * KIB,
                    _ => 1,
                };
                vram = Some(vram.unwrap_or(0).max(amount * unit));
            }
            _ => {}
        }
    }
    Some((client?, vram?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_process_vram_readings() {
        let rows = parse_nvidia_process_usage("4242, 23510\n4242, 22000\n77, [N/A]\n");
        assert_eq!(rows, vec![(4242, 23510 * MIB), (4242, 22000 * MIB)]);
        let fdinfo = "pos:\t0\ndrm-driver:\tamdgpu\ndrm-client-id:\t17\ndrm-memory-vram:\t1048576 KiB\ndrm-memory-gtt:\t2048 KiB\n";
        assert_eq!(
            parse_drm_fdinfo(fdinfo),
            Some(("17".to_string(), 1024 * MIB))
        );
        assert_eq!(parse_drm_fdinfo("pos:\t0\nflags:\t02\n"), None);
    }

    #[test]
    fn detects_hardware_snapshot_cleanly() {
        let snap = detect_hardware();
        assert!(snap.ram_total_bytes > 0);
        assert!(snap.cpu_logical_cores > 0);
        println!(
            "Detected HW: {} ({} cores), RAM {} MiB, {} GPU(s), backend {:?}",
            snap.cpu_brand,
            snap.cpu_physical_cores,
            snap.ram_total_bytes / (1024 * 1024),
            snap.gpus.len(),
            snap.recommended_backend
        );
        for g in &snap.gpus {
            println!(
                "  GPU[{}]: {} ({:?}) total={} MiB used={} MiB free={} MiB integrated={}",
                g.index,
                g.name,
                g.vendor,
                g.vram_total_bytes / (1024 * 1024),
                g.vram_used_bytes / (1024 * 1024),
                g.vram_free_bytes / (1024 * 1024),
                g.is_integrated
            );
        }
    }
}

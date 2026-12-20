use std::time::Instant;

use enif_core::BackendPreference;
use serde::{Deserialize, Serialize};
use sysinfo::System;

pub mod cpu;
#[cfg(windows)]
mod win_gpu;

pub use cpu::CpuDetails;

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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// Live readings and hardware facts, as far as the driver reports them.
    #[serde(default)]
    pub details: GpuDetails,
}

/// What the driver tells about a GPU beyond its memory. Every field is optional: drivers and
/// platforms report different subsets.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuDetails {
    #[serde(default)]
    pub cuda_uuid: Option<String>,
    /// Share of time the GPU was busy, percent.
    pub utilization_percent: Option<f32>,
    pub temperature_c: Option<f32>,
    pub power_draw_watts: Option<f32>,
    pub power_limit_watts: Option<f32>,
    pub fan_percent: Option<f32>,
    pub core_clock_mhz: Option<u32>,
    pub core_clock_max_mhz: Option<u32>,
    pub memory_clock_mhz: Option<u32>,
    pub memory_clock_max_mhz: Option<u32>,
    /// PCIe generation and lane count now (links slow down when idle) and at most.
    pub pcie_gen: Option<u32>,
    pub pcie_gen_max: Option<u32>,
    pub pcie_width: Option<u32>,
    pub pcie_width_max: Option<u32>,
    pub driver_version: Option<String>,
    /// Video BIOS / firmware version.
    pub firmware_version: Option<String>,
    /// CUDA compute capability (NVIDIA).
    pub compute_capability: Option<String>,
    pub pci_bus_id: Option<String>,
    /// Performance state (`P0` = full speed … `P12` = idle, NVIDIA).
    pub performance_state: Option<String>,
    /// GPU cores (Apple Silicon).
    pub cores: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareSnapshot {
    pub os: String,
    pub arch: String,
    pub cpu_brand: String,
    pub cpu_physical_cores: usize,
    pub cpu_logical_cores: usize,
    pub cpu_usage_percent: f32,
    /// Live readings and hardware facts about the CPU and host memory.
    #[serde(default)]
    pub cpu_details: CpuDetails,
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
    /// Guards against 0ms delta spikes on the first snapshot (e.g. `detect_hardware()`).
    last_cpu_refresh: Instant,
    last_cpu_usage: f32,
    /// Live WDDM GPU engine utilization counter (AMD, Intel, NVIDIA on Windows).
    #[cfg(windows)]
    pdh_gpu: Option<win_gpu::PdhGpuUtilization>,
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
        Self {
            sys,
            last_cpu_refresh: Instant::now(),
            last_cpu_usage: 0.0,
            #[cfg(windows)]
            pdh_gpu: win_gpu::PdhGpuUtilization::new(),
        }
    }

    pub fn snapshot(&mut self) -> HardwareSnapshot {
        let now = Instant::now();
        let (ram_total_bytes, ram_available_bytes, cpu_brand, cpu_logical_cores, cpu_usage_percent) =
            match self.sys.as_mut() {
                Some(sys) => {
                    sys.refresh_memory();
                    sys.refresh_cpu_frequency();
                    if now.duration_since(self.last_cpu_refresh)
                        >= sysinfo::MINIMUM_CPU_UPDATE_INTERVAL
                    {
                        sys.refresh_cpu_usage();
                        self.last_cpu_refresh = now;
                        let raw = sys.global_cpu_usage();
                        self.last_cpu_usage = if raw.is_finite() {
                            raw.clamp(0.0, 100.0)
                        } else {
                            0.0
                        };
                    }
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
                        self.last_cpu_usage,
                    )
                }
                None => (0, 0, None, 1, 0.0),
            };
        let ram_used_bytes = ram_total_bytes.saturating_sub(ram_available_bytes);
        let cpu_brand = cpu_brand.unwrap_or_else(|| "Unknown CPU".to_string());
        let cpu_physical_cores = System::physical_core_count().unwrap_or(cpu_logical_cores);
        let cpu_details = cpu::collect(self.sys.as_ref());

        #[cfg(windows)]
        let gpus = detect_gpus(ram_total_bytes, ram_available_bytes, self.pdh_gpu.as_mut());
        #[cfg(not(windows))]
        let gpus = detect_gpus(ram_total_bytes, ram_available_bytes);
        let recommended_backend = recommend_backend(&gpus);

        HardwareSnapshot {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            cpu_brand,
            cpu_physical_cores,
            cpu_logical_cores,
            cpu_usage_percent,
            cpu_details,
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
fn detect_gpus(
    _ram_total: u64,
    _ram_available: u64,
    pdh_gpu: Option<&mut win_gpu::PdhGpuUtilization>,
) -> Vec<GpuInfo> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
        DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3, IDXGIFactory4,
    };
    use windows::core::Interface;

    let mut pnp_list = win_gpu::query_pnp_display_info();
    let pdh_loads = pdh_gpu
        .map(win_gpu::PdhGpuUtilization::sample)
        .unwrap_or_default();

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

        // The user-mode driver version, packed as four 16-bit parts (e.g. 32.0.15.6614).
        let dxgi_driver = unsafe {
            adapter1.CheckInterfaceSupport(&windows::Win32::Graphics::Dxgi::IDXGIDevice::IID)
        }
        .ok()
        .map(|v| {
            let v = v as u64;
            format!(
                "{}.{}.{}.{}",
                v >> 48,
                (v >> 32) & 0xFFFF,
                (v >> 16) & 0xFFFF,
                v & 0xFFFF
            )
        });

        // Match the SetupAPI display device by PCI vendor/device (+ subsys when available) to get
        // PCIe link speed/width, PCI bus ID, VBIOS/firmware, and registry driver version.
        let pnp = pnp_list
            .iter()
            .position(|p| {
                p.vendor_id == desc.VendorId
                    && p.device_id == desc.DeviceId
                    && p.subsys_id == Some(desc.SubSysId)
            })
            .or_else(|| {
                pnp_list
                    .iter()
                    .position(|p| p.vendor_id == desc.VendorId && p.device_id == desc.DeviceId)
            })
            .map(|pos| pnp_list.remove(pos));

        let luid = (desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart);
        let utilization_percent = pdh_loads.get(&luid).copied();
        let details = match pnp {
            Some(p) => GpuDetails {
                utilization_percent,
                pcie_gen: p.pcie_gen,
                pcie_gen_max: p.pcie_gen_max,
                pcie_width: p.pcie_width,
                pcie_width_max: p.pcie_width_max,
                driver_version: p.driver_version.or(dxgi_driver),
                firmware_version: p.firmware_version,
                pci_bus_id: p.pci_bus_id,
                ..GpuDetails::default()
            },
            None => GpuDetails {
                utilization_percent,
                driver_version: dxgi_driver,
                ..GpuDetails::default()
            },
        };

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
            details,
        });
    }

    // DXGI knows memory; the NVIDIA driver also reports temperature, power, clocks and pstate.
    if gpus.iter().any(|g| g.vendor == GpuVendor::Nvidia) {
        let mut smi = detect_nvidia_smi();
        for gpu in gpus.iter_mut().filter(|g| g.vendor == GpuVendor::Nvidia) {
            if let Some(pos) = smi
                .iter()
                .position(|s| s.name.eq_ignore_ascii_case(&gpu.name))
            {
                let found = smi.remove(pos);
                let fallback = std::mem::take(&mut gpu.details);
                gpu.details = GpuDetails {
                    utilization_percent: found
                        .details
                        .utilization_percent
                        .or(fallback.utilization_percent),
                    pcie_gen: found.details.pcie_gen.or(fallback.pcie_gen),
                    pcie_gen_max: found.details.pcie_gen_max.or(fallback.pcie_gen_max),
                    pcie_width: found.details.pcie_width.or(fallback.pcie_width),
                    pcie_width_max: found.details.pcie_width_max.or(fallback.pcie_width_max),
                    driver_version: found.details.driver_version.or(fallback.driver_version),
                    firmware_version: found.details.firmware_version.or(fallback.firmware_version),
                    pci_bus_id: found.details.pci_bus_id.or(fallback.pci_bus_id),
                    ..found.details
                };
            }
        }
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
        let facts = apple_gpu_facts();
        vec![GpuInfo {
            index: 0,
            name: facts.chip.as_deref().map_or_else(
                || "Apple Silicon GPU (Metal Unified Memory)".to_string(),
                |chip| format!("{chip} GPU (Metal Unified Memory)"),
            ),
            vendor: GpuVendor::Apple,
            vram_total_bytes: budget,
            vram_used_bytes: used.min(budget),
            vram_free_bytes: free,
            vram_budget_bytes: budget,
            is_integrated: false,
            is_unified_memory: true,
            supported_backends: supported_backends_for(GpuVendor::Apple),
            details: GpuDetails {
                utilization_percent: apple_gpu_utilization(),
                cores: facts.cores,
                firmware_version: facts.metal.clone(),
                ..GpuDetails::default()
            },
        }]
    } else {
        Vec::new()
    }
}

/// Chip name, GPU core count and Metal support of this Mac (read once; they do not change).
#[cfg(target_os = "macos")]
struct AppleGpuFacts {
    chip: Option<String>,
    cores: Option<u32>,
    metal: Option<String>,
}

#[cfg(target_os = "macos")]
fn apple_gpu_facts() -> &'static AppleGpuFacts {
    static FACTS: std::sync::OnceLock<AppleGpuFacts> = std::sync::OnceLock::new();
    FACTS.get_or_init(|| {
        let run = |cmd: &str, args: &[&str]| {
            std::process::Command::new(cmd)
                .args(args)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        };
        let chip = run("sysctl", &["-n", "machdep.cpu.brand_string"])
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        // `system_profiler` is slow (about a second), so it runs only once.
        let display = run("system_profiler", &["-json", "SPDisplaysDataType"])
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
        let first = display
            .as_ref()
            .and_then(|v| v.get("SPDisplaysDataType"))
            .and_then(|v| v.get(0));
        let cores = first
            .and_then(|g| g.get("sppci_cores"))
            .and_then(|c| c.as_str()?.parse().ok());
        let metal = first
            .and_then(|g| g.get("spdisplays_mtlgpufamilysupport"))
            .and_then(|m| m.as_str())
            .map(|m| m.replace("spdisplays_", "").replace('-', " "));
        AppleGpuFacts { chip, cores, metal }
    })
}

/// GPU load from the accelerator's performance statistics in the I/O registry.
#[cfg(target_os = "macos")]
fn apple_gpu_utilization() -> Option<f32> {
    let out = std::process::Command::new("ioreg")
        .args(["-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let key = "\"Device Utilization %\"=";
    let start = text.find(key)? + key.len();
    text[start..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .ok()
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
                details: sysfs_details(&dev),
            });
        }
    }

    gpus
}

#[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
fn detect_gpus(_ram_total: u64, _ram_available: u64) -> Vec<GpuInfo> {
    Vec::new()
}

/// Fields asked from `nvidia-smi`, in output order (one process per snapshot gives all of them).
const NVIDIA_QUERY: &str = "name,memory.total,memory.used,memory.free,utilization.gpu,\
temperature.gpu,power.draw,power.limit,fan.speed,clocks.gr,clocks.max.gr,clocks.mem,\
clocks.max.mem,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,\
pcie.link.width.max,driver_version,vbios_version,compute_cap,pci.bus_id,pstate,uuid";

/// A reading, or `None` for the placeholders `nvidia-smi` prints when a value is not available.
fn smi_value(raw: &str) -> Option<&str> {
    let v = raw.trim();
    (!v.is_empty() && !v.starts_with('[') && !v.eq_ignore_ascii_case("N/A")).then_some(v)
}

fn smi_num<T: std::str::FromStr>(raw: &str) -> Option<T> {
    smi_value(raw)?.parse().ok()
}

/// One `nvidia-smi --query-gpu` line (in [`NVIDIA_QUERY`] order).
fn parse_nvidia_line(line: &str, index: usize) -> Option<GpuInfo> {
    let p: Vec<&str> = line.split(',').map(str::trim).collect();
    if p.len() < 4 {
        return None;
    }
    let field = |i: usize| p.get(i).copied().unwrap_or_default();
    let total = smi_num::<u64>(field(1)).unwrap_or(0) * MIB;
    let used = smi_num::<u64>(field(2)).unwrap_or(0) * MIB;
    let free = smi_num::<u64>(field(3)).unwrap_or(0) * MIB;
    let text = |i: usize| smi_value(field(i)).map(str::to_string);
    Some(GpuInfo {
        index,
        name: p[0].to_string(),
        vendor: GpuVendor::Nvidia,
        vram_total_bytes: total,
        vram_used_bytes: used,
        vram_free_bytes: free,
        vram_budget_bytes: total,
        is_integrated: false,
        is_unified_memory: false,
        supported_backends: supported_backends_for(GpuVendor::Nvidia),
        details: GpuDetails {
            utilization_percent: smi_num(field(4)),
            temperature_c: smi_num(field(5)),
            power_draw_watts: smi_num(field(6)),
            power_limit_watts: smi_num(field(7)),
            fan_percent: smi_num(field(8)),
            core_clock_mhz: smi_num(field(9)),
            core_clock_max_mhz: smi_num(field(10)),
            memory_clock_mhz: smi_num(field(11)),
            memory_clock_max_mhz: smi_num(field(12)),
            pcie_gen: smi_num(field(13)),
            pcie_gen_max: smi_num(field(14)),
            pcie_width: smi_num(field(15)),
            pcie_width_max: smi_num(field(16)),
            driver_version: text(17),
            firmware_version: text(18),
            compute_capability: text(19),
            pci_bus_id: text(20),
            performance_state: text(21),
            cuda_uuid: text(22),
            cores: None,
        },
    })
}

#[allow(dead_code)]
fn detect_nvidia_smi() -> Vec<GpuInfo> {
    let output = std::process::Command::new("nvidia-smi")
        .args([
            &format!("--query-gpu={NVIDIA_QUERY}"),
            "--format=csv,noheader,nounits",
        ])
        .output();
    let Ok(out) = output else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|line| !line.trim().is_empty())
        .enumerate()
        .filter_map(|(i, line)| parse_nvidia_line(line, i))
        .collect()
}

/// PCIe generation from a link speed such as `16.0 GT/s PCIe`.
#[allow(dead_code)]
fn pcie_gen_from_speed(speed: &str) -> Option<u32> {
    let gts: f32 = speed.split_whitespace().next()?.parse().ok()?;
    PCIE_GENERATIONS
        .iter()
        .find(|(rate, _)| (gts - rate).abs() < PCIE_RATE_TOLERANCE)
        .map(|(_, generation)| *generation)
}

/// Transfer rate (GT/s) of each PCIe generation.
#[allow(dead_code)]
const PCIE_GENERATIONS: [(f32, u32); 6] = [
    (2.5, 1),
    (5.0, 2),
    (8.0, 3),
    (16.0, 4),
    (32.0, 5),
    (64.0, 6),
];
#[allow(dead_code)]
const PCIE_RATE_TOLERANCE: f32 = 0.1;
#[allow(dead_code)]
const MILLI: f32 = 1000.0;
#[allow(dead_code)]
const MICRO: f32 = 1_000_000.0;
/// sysfs `pwm1` runs from 0 to this value.
#[allow(dead_code)]
const PWM_MAX: f32 = 255.0;
#[allow(dead_code)]
const PERCENT_F: f32 = 100.0;

/// Readings of an AMD or Intel GPU from the kernel's sysfs files (`device` = `/sys/class/drm/cardN/device`).
#[cfg(target_os = "linux")]
fn sysfs_details(device: &std::path::Path) -> GpuDetails {
    let read = |name: &str| {
        std::fs::read_to_string(device.join(name))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };
    let num = |name: &str| read(name).and_then(|s| s.parse::<f32>().ok());
    let hwmon = std::fs::read_dir(device.join("hwmon"))
        .ok()
        .and_then(|mut d| d.next())
        .and_then(Result::ok)
        .map(|e| e.path());
    let hw = |name: &str| {
        hwmon
            .as_ref()
            .and_then(|h| std::fs::read_to_string(h.join(name)).ok())
            .and_then(|s| s.trim().parse::<f32>().ok())
    };
    // `pp_dpm_sclk` lists clock levels like `1: 2100Mhz *`; the starred one is active.
    let dpm = |name: &str| -> (Option<u32>, Option<u32>) {
        let Some(table) = read(name) else {
            return (None, None);
        };
        let mhz = |line: &str| {
            line.split_whitespace().nth(1).and_then(|v| {
                v.trim_end_matches(|c: char| !c.is_ascii_digit())
                    .parse()
                    .ok()
            })
        };
        let current = table.lines().find(|l| l.contains('*')).and_then(mhz);
        let max = table.lines().filter_map(mhz).max();
        (current, max)
    };
    let (core, core_max) = dpm("pp_dpm_sclk");
    let (mem, mem_max) = dpm("pp_dpm_mclk");
    GpuDetails {
        utilization_percent: num("gpu_busy_percent"),
        temperature_c: hw("temp1_input").map(|t| t / MILLI),
        power_draw_watts: hw("power1_average")
            .or_else(|| hw("power1_input"))
            .map(|p| p / MICRO),
        power_limit_watts: hw("power1_cap").map(|p| p / MICRO),
        fan_percent: hw("pwm1").map(|p| p / PWM_MAX * PERCENT_F),
        core_clock_mhz: core,
        core_clock_max_mhz: core_max,
        memory_clock_mhz: mem,
        memory_clock_max_mhz: mem_max,
        pcie_gen: read("current_link_speed")
            .as_deref()
            .and_then(pcie_gen_from_speed),
        pcie_gen_max: read("max_link_speed")
            .as_deref()
            .and_then(pcie_gen_from_speed),
        pcie_width: read("current_link_width").and_then(|s| s.parse().ok()),
        pcie_width_max: read("max_link_width").and_then(|s| s.parse().ok()),
        driver_version: std::fs::read_link(device.join("driver"))
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
            .map(|driver| {
                let version = std::fs::read_to_string(format!("/sys/module/{driver}/version"))
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty());
                match version {
                    Some(v) => format!("{driver} {v}"),
                    None => driver,
                }
            }),
        firmware_version: read("vbios_version"),
        compute_capability: None,
        pci_bus_id: std::fs::canonicalize(device)
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string())),
        performance_state: read("power_dpm_force_performance_level"),
        cuda_uuid: None,
        cores: None,
    }
}

const MIB: u64 = 1024 * 1024;
const KIB: u64 = 1024;

/// Measured GPU memory per process, for the given process ids.
///
/// Uses `nvidia-smi --query-compute-apps` when `query_nvidia` is set (works on Linux and Windows
/// with the NVIDIA driver) and, on Linux, the kernel's per-client DRM accounting in
/// `/proc/<pid>/fdinfo` (amdgpu, i915/xe). Processes without a reading are absent.
pub fn process_vram_usage(pids: &[u32], query_nvidia: bool) -> std::collections::HashMap<u32, u64> {
    process_memory(pids, query_nvidia).totals
}

#[derive(Default)]
pub struct ProcessMemory {
    pub totals: std::collections::HashMap<u32, u64>,
    pub devices: std::collections::HashMap<u32, std::collections::BTreeMap<String, u64>>,
}

pub fn process_memory(pids: &[u32], query_nvidia: bool) -> ProcessMemory {
    let mut result = ProcessMemory::default();
    let usage = &mut result.totals;
    if pids.is_empty() {
        return result;
    }
    if query_nvidia {
        for (pid, bytes, device) in nvidia_process_usage() {
            if pids.contains(&pid) {
                *usage.entry(pid).or_insert(0) += bytes;
                if let Some(uuid) = device {
                    *result
                        .devices
                        .entry(pid)
                        .or_default()
                        .entry(uuid)
                        .or_default() += bytes;
                }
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
    #[cfg(target_os = "macos")]
    for (pid, bytes) in process_memory_from_sysinfo(pids) {
        usage.entry(pid).or_insert(bytes);
    }
    result
}

/// Queries per-process resident memory bytes via `sysinfo` (used on Apple Silicon macOS
/// where unified memory processes do not report discrete GPU allocations).
#[cfg(any(target_os = "macos", test))]
fn process_memory_from_sysinfo(pids: &[u32]) -> std::collections::HashMap<u32, u64> {
    let mut out = std::collections::HashMap::new();
    if pids.is_empty() {
        return out;
    }
    let Ok(mut sys) = System::new() else {
        return out;
    };
    let target_pids: Vec<sysinfo::Pid> = pids.iter().copied().map(sysinfo::Pid::from_u32).collect();
    sys.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::Some(&target_pids),
        true,
        sysinfo::ProcessRefreshKind::nothing().with_memory(),
    );
    for &pid in pids {
        if let Some(proc_info) = sys.process(sysinfo::Pid::from_u32(pid)) {
            let bytes = proc_info.memory();
            if bytes > 0 {
                out.insert(pid, bytes);
            }
        }
    }
    out
}

/// `(pid, bytes, UUID)` per process and GPU from `nvidia-smi`.
fn nvidia_process_usage() -> Vec<(u32, u64, Option<String>)> {
    let Ok(out) = std::process::Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_memory,gpu_uuid",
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

fn parse_nvidia_process_usage(stdout: &str) -> Vec<(u32, u64, Option<String>)> {
    stdout
        .lines()
        .filter_map(|line| {
            let mut fields = line.split(',').map(str::trim);
            let pid = fields.next()?;
            let mem = fields.next()?;
            let uuid = fields
                .next()
                .filter(|id| id.starts_with("GPU-"))
                .map(str::to_owned);
            // Windows WDDM reports "[N/A]" for per-process memory; such lines are skipped.
            let mib = mem.trim().parse::<u64>().ok()?;
            Some((pid.trim().parse::<u32>().ok()?, mib.checked_mul(MIB)?, uuid))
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
    fn parses_nvidia_details_and_missing_values() {
        let line = "NVIDIA GeForce RTX 3090, 24576, 15770, 8806, 64, 61, 221.53, 350.00, 45, \
                    1695, 2100, 9501, 9751, 4, 4, 16, 16, 580.95.05, 94.02.42.00.A9, 8.6, \
                    00000000:41:00.0, P2";
        let gpu = parse_nvidia_line(line, 1).expect("gpu");
        assert_eq!(gpu.index, 1);
        assert_eq!(gpu.vram_total_bytes, 24576 * MIB);
        let d = &gpu.details;
        assert_eq!(d.utilization_percent, Some(64.0));
        assert_eq!(d.power_draw_watts, Some(221.53));
        assert_eq!((d.pcie_gen, d.pcie_width_max), (Some(4), Some(16)));
        assert_eq!(d.firmware_version.as_deref(), Some("94.02.42.00.A9"));
        assert_eq!(d.compute_capability.as_deref(), Some("8.6"));
        assert_eq!(d.performance_state.as_deref(), Some("P2"));

        // Laptop GPUs and older drivers report placeholders; older ones also fewer columns.
        let sparse = parse_nvidia_line(
            "Quadro P1000, 4096, 100, 3996, 3, 40, [N/A], [N/A], [Not Supported]",
            0,
        )
        .expect("gpu");
        assert_eq!(sparse.details.power_draw_watts, None);
        assert_eq!(sparse.details.fan_percent, None);
        assert_eq!(sparse.details.driver_version, None);
        assert!(parse_nvidia_line("garbage", 0).is_none());
    }

    #[test]
    fn pcie_generation_from_link_speed() {
        assert_eq!(pcie_gen_from_speed("16.0 GT/s PCIe"), Some(4));
        assert_eq!(pcie_gen_from_speed("8.0 GT/s PCIe"), Some(3));
        assert_eq!(pcie_gen_from_speed("2.5 GT/s"), Some(1));
        assert_eq!(pcie_gen_from_speed("Unknown"), None);
    }

    #[test]
    fn parses_process_vram_readings() {
        let rows = parse_nvidia_process_usage("4242, 23510, GPU-1\n4242, 22000\n77, [N/A]\n");
        assert_eq!(
            rows,
            vec![
                (4242, 23510 * MIB, Some("GPU-1".into())),
                (4242, 22000 * MIB, None)
            ]
        );
        let fdinfo = "pos:\t0\ndrm-driver:\tamdgpu\ndrm-client-id:\t17\ndrm-memory-vram:\t1048576 KiB\ndrm-memory-gtt:\t2048 KiB\n";
        assert_eq!(
            parse_drm_fdinfo(fdinfo),
            Some(("17".to_string(), 1024 * MIB))
        );
        assert_eq!(parse_drm_fdinfo("pos:\t0\nflags:\t02\n"), None);
    }

    #[test]
    fn sysinfo_process_memory_reports_current_process() {
        assert!(process_memory_from_sysinfo(&[]).is_empty());
        let me = std::process::id();
        let mem = process_memory_from_sysinfo(&[me]);
        assert!(
            mem.get(&me).copied().unwrap_or(0) > 0,
            "expected positive resident memory for PID {me}, got {mem:?}"
        );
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
                "  GPU[{}]: {} ({:?}) total={} MiB used={} MiB free={} MiB integrated={} details={:?}",
                g.index,
                g.name,
                g.vendor,
                g.vram_total_bytes / (1024 * 1024),
                g.vram_used_bytes / (1024 * 1024),
                g.vram_free_bytes / (1024 * 1024),
                g.is_integrated,
                g.details,
            );
        }
    }
}

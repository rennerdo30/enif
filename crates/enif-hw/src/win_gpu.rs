//! Windows GPU telemetry via SetupAPI (PCIe link, PCI bus, VBIOS) and PDH (live GPU load).
//!
//! Uses only built-in Win32 APIs so AMD, Intel, and NVIDIA WDDM 2.0+ adapters all report
//! load, PCIe link speed/width, PCI bus ID, driver version, and firmware/VBIOS version.

use std::collections::HashMap;

use windows::Win32::Devices::DeviceAndDriverInstallation::{
    DICS_FLAG_GLOBAL, DIGCF_PRESENT, DIREG_DRV, GUID_DEVCLASS_DISPLAY, HDEVINFO, SP_DEVINFO_DATA,
    SetupDiDestroyDeviceInfoList, SetupDiEnumDeviceInfo, SetupDiGetClassDevsW,
    SetupDiGetDeviceInstanceIdW, SetupDiGetDevicePropertyW, SetupDiOpenDevRegKey,
};
use windows::Win32::Devices::Properties::{
    DEVPKEY_Device_Address, DEVPKEY_Device_BusNumber, DEVPROP_TYPE_UINT32, DEVPROPTYPE,
};
use windows::Win32::Foundation::{DEVPROPKEY, ERROR_SUCCESS};
use windows::Win32::System::Performance::{
    PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE, PDH_HCOUNTER, PDH_HQUERY, PDH_MORE_DATA,
    PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData, PdhGetFormattedCounterArrayW,
    PdhOpenQueryW,
};
use windows::Win32::System::Registry::{
    HKEY, KEY_READ, REG_BINARY, REG_MULTI_SZ, REG_SZ, REG_VALUE_TYPE, RegCloseKey, RegQueryValueExW,
};
use windows::core::{GUID, PCWSTR, w};

/// Standard PCI device property keys (`pciprop.h`).
const PCI_DEVPROP_GUID: GUID = GUID::from_u128(0x3ab22e31_8264_4b4e_9af5_a8d2d8e33e62);
const DEVPKEY_PCI_CURRENT_LINK_SPEED: DEVPROPKEY = DEVPROPKEY {
    fmtid: PCI_DEVPROP_GUID,
    pid: 9,
};
const DEVPKEY_PCI_CURRENT_LINK_WIDTH: DEVPROPKEY = DEVPROPKEY {
    fmtid: PCI_DEVPROP_GUID,
    pid: 10,
};
const DEVPKEY_PCI_MAX_LINK_SPEED: DEVPROPKEY = DEVPROPKEY {
    fmtid: PCI_DEVPROP_GUID,
    pid: 11,
};
const DEVPKEY_PCI_MAX_LINK_WIDTH: DEVPROPKEY = DEVPROPKEY {
    fmtid: PCI_DEVPROP_GUID,
    pid: 12,
};

/// Adapter LUID `(HighPart, LowPart)`, matching `DXGI_ADAPTER_DESC1::AdapterLuid`.
pub(crate) type AdapterLuid = (i32, u32);

/// Hardware properties for one Windows display adapter from SetupAPI + driver registry.
#[derive(Debug, Clone, Default)]
pub(crate) struct PnpDisplayInfo {
    pub vendor_id: u32,
    pub device_id: u32,
    pub subsys_id: Option<u32>,
    pub pcie_gen: Option<u32>,
    pub pcie_gen_max: Option<u32>,
    pub pcie_width: Option<u32>,
    pub pcie_width_max: Option<u32>,
    pub pci_bus_id: Option<String>,
    pub driver_version: Option<String>,
    pub firmware_version: Option<String>,
}

struct DevInfoSet(HDEVINFO);

impl Drop for DevInfoSet {
    fn drop(&mut self) {
        unsafe {
            let _ = SetupDiDestroyDeviceInfoList(self.0);
        }
    }
}

struct RegKeyGuard(HKEY);

impl Drop for RegKeyGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = RegCloseKey(self.0);
        }
    }
}

/// Queries present Windows display adapters for PCIe link, PCI bus ID, VBIOS, and driver version.
pub(crate) fn query_pnp_display_info() -> Vec<PnpDisplayInfo> {
    let Ok(handle) = (unsafe {
        SetupDiGetClassDevsW(
            Some(&GUID_DEVCLASS_DISPLAY),
            PCWSTR::null(),
            None,
            DIGCF_PRESENT,
        )
    }) else {
        return Vec::new();
    };
    let set = DevInfoSet(handle);
    let mut results = Vec::new();

    let mut index = 0u32;
    loop {
        let mut dev_info = SP_DEVINFO_DATA {
            cbSize: std::mem::size_of::<SP_DEVINFO_DATA>() as u32,
            ..Default::default()
        };
        if unsafe { SetupDiEnumDeviceInfo(set.0, index, &mut dev_info) }.is_err() {
            break;
        }
        index += 1;

        let Some(instance_id) = device_instance_id(set.0, &dev_info) else {
            continue;
        };
        let Some((vendor_id, device_id, subsys_id)) = parse_pci_ids(&instance_id) else {
            continue;
        };

        let pcie_gen = prop_u32(set.0, &dev_info, &DEVPKEY_PCI_CURRENT_LINK_SPEED)
            .filter(|&v| (1..=8).contains(&v));
        let pcie_gen_max = prop_u32(set.0, &dev_info, &DEVPKEY_PCI_MAX_LINK_SPEED)
            .filter(|&v| (1..=8).contains(&v));
        let pcie_width = prop_u32(set.0, &dev_info, &DEVPKEY_PCI_CURRENT_LINK_WIDTH)
            .filter(|&v| (1..=32).contains(&v));
        let pcie_width_max = prop_u32(set.0, &dev_info, &DEVPKEY_PCI_MAX_LINK_WIDTH)
            .filter(|&v| (1..=32).contains(&v));

        let pci_bus_id = match (
            prop_u32(set.0, &dev_info, &DEVPKEY_Device_BusNumber),
            prop_u32(set.0, &dev_info, &DEVPKEY_Device_Address),
        ) {
            (Some(bus), Some(addr)) => {
                let dev = (addr >> 16) & 0xFFFF;
                let func = addr & 0xFFFF;
                Some(format!("0000:{bus:02x}:{dev:02x}.{func}"))
            }
            _ => None,
        };

        let (driver_version, firmware_version) =
            read_driver_reg_info(set.0, &dev_info).unwrap_or((None, None));

        results.push(PnpDisplayInfo {
            vendor_id,
            device_id,
            subsys_id,
            pcie_gen,
            pcie_gen_max,
            pcie_width,
            pcie_width_max,
            pci_bus_id,
            driver_version,
            firmware_version,
        });
    }

    results
}

fn device_instance_id(set: HDEVINFO, dev_info: &SP_DEVINFO_DATA) -> Option<String> {
    let mut buf = vec![0u16; 512];
    let mut required = 0u32;
    unsafe {
        SetupDiGetDeviceInstanceIdW(set, dev_info, Some(&mut buf), Some(&mut required)).ok()?;
    }
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    Some(String::from_utf16_lossy(&buf[..len]))
}

fn prop_u32(
    set: HDEVINFO,
    dev_info: &SP_DEVINFO_DATA,
    key: &windows::Win32::Foundation::DEVPROPKEY,
) -> Option<u32> {
    let mut prop_type = DEVPROPTYPE(0);
    let mut buf = [0u8; 4];
    let mut required = 0u32;
    unsafe {
        SetupDiGetDevicePropertyW(
            set,
            dev_info,
            key,
            &mut prop_type,
            Some(&mut buf),
            Some(&mut required),
            0,
        )
        .ok()?;
    }
    if prop_type == DEVPROP_TYPE_UINT32 && required == 4 {
        Some(u32::from_le_bytes(buf))
    } else {
        None
    }
}

fn read_driver_reg_info(
    set: HDEVINFO,
    dev_info: &SP_DEVINFO_DATA,
) -> Option<(Option<String>, Option<String>)> {
    let hkey = unsafe {
        SetupDiOpenDevRegKey(set, dev_info, DICS_FLAG_GLOBAL.0, 0, DIREG_DRV, KEY_READ.0).ok()?
    };
    let guard = RegKeyGuard(hkey);
    let driver = read_reg_text(guard.0, w!("DriverVersion"));
    let bios = read_reg_text(guard.0, w!("HardwareInformation.BiosString"));
    Some((driver, bios))
}

fn read_reg_text(hkey: HKEY, name: PCWSTR) -> Option<String> {
    let mut value_type = REG_VALUE_TYPE(0);
    let mut size = 0u32;
    let status = unsafe {
        RegQueryValueExW(
            hkey,
            name,
            None,
            Some(&mut value_type),
            None,
            Some(&mut size),
        )
    };
    if status != ERROR_SUCCESS || size == 0 || size > 4096 {
        return None;
    }
    let mut buf = vec![0u8; size as usize];
    let status = unsafe {
        RegQueryValueExW(
            hkey,
            name,
            None,
            Some(&mut value_type),
            Some(buf.as_mut_ptr()),
            Some(&mut size),
        )
    };
    if status != ERROR_SUCCESS {
        return None;
    }
    buf.truncate(size as usize);
    if value_type == REG_SZ || value_type == REG_MULTI_SZ {
        decode_reg_utf16(&buf)
    } else if value_type == REG_BINARY {
        decode_reg_utf16_or_ascii(&buf)
    } else {
        None
    }
}

/// Persistent PDH query measuring WDDM 2.0+ GPU engine utilization per adapter LUID.
pub(crate) struct PdhGpuUtilization {
    query: PDH_HQUERY,
    counter: PDH_HCOUNTER,
    primed: bool,
}

// PDH query handles are thread-safe when synchronized externally (guarded by HardwareMonitor's Mutex).
unsafe impl Send for PdhGpuUtilization {}

impl Drop for PdhGpuUtilization {
    fn drop(&mut self) {
        unsafe {
            let _ = PdhCloseQuery(self.query);
        }
    }
}

impl PdhGpuUtilization {
    pub(crate) fn new() -> Option<Self> {
        let mut query = PDH_HQUERY::default();
        if unsafe { PdhOpenQueryW(PCWSTR::null(), 0, &mut query) } != 0 {
            return None;
        }
        let mut counter = PDH_HCOUNTER::default();
        let path = w!("\\GPU Engine(*)\\Utilization Percentage");
        if unsafe { PdhAddEnglishCounterW(query, path, 0, &mut counter) } != 0 {
            unsafe {
                let _ = PdhCloseQuery(query);
            }
            return None;
        }
        // Take the initial baseline so the next snapshot can compute a rate delta immediately.
        let primed = unsafe { PdhCollectQueryData(query) } == 0;
        Some(Self {
            query,
            counter,
            primed,
        })
    }

    /// Samples current GPU utilization (0–100%) per adapter LUID.
    ///
    /// Matches Windows Task Manager's aggregation: sums utilization across all processes for
    /// each `(adapter LUID, engine type)` and takes the busiest engine per adapter.
    pub(crate) fn sample(&mut self) -> HashMap<AdapterLuid, f32> {
        let mut out = HashMap::new();
        if unsafe { PdhCollectQueryData(self.query) } != 0 {
            return out;
        }
        if !self.primed {
            self.primed = true;
            return out;
        }

        let mut buf_size = 0u32;
        let mut item_count = 0u32;
        let status = unsafe {
            PdhGetFormattedCounterArrayW(
                self.counter,
                PDH_FMT_DOUBLE,
                &mut buf_size,
                &mut item_count,
                None,
            )
        };
        if status != PDH_MORE_DATA || buf_size == 0 {
            return out;
        }

        // Allocate aligned buffer for PDH_FMT_COUNTERVALUE_ITEM_W array + trailing strings.
        let elem_size = std::mem::size_of::<PDH_FMT_COUNTERVALUE_ITEM_W>();
        let slots = (buf_size as usize).div_ceil(elem_size);
        let mut raw: Vec<PDH_FMT_COUNTERVALUE_ITEM_W> =
            vec![PDH_FMT_COUNTERVALUE_ITEM_W::default(); slots];
        let mut actual_size = (slots * elem_size) as u32;
        let status = unsafe {
            PdhGetFormattedCounterArrayW(
                self.counter,
                PDH_FMT_DOUBLE,
                &mut actual_size,
                &mut item_count,
                Some(raw.as_mut_ptr()),
            )
        };
        if status != 0 {
            return out;
        }

        let mut by_engine: HashMap<(AdapterLuid, String), f64> = HashMap::new();
        let count = (item_count as usize).min(raw.len());
        for item in &raw[..count] {
            if item.FmtValue.CStatus != 0 || item.szName.is_null() {
                continue;
            }
            let val = unsafe { item.FmtValue.Anonymous.doubleValue };
            if !val.is_finite() || val < 0.0 {
                continue;
            }
            let name = unsafe { item.szName.to_string() }.unwrap_or_default();
            if let Some((luid, engtype)) = parse_pdh_gpu_engine(&name) {
                *by_engine
                    .entry((luid, engtype.to_ascii_lowercase()))
                    .or_insert(0.0) += val;
            }
        }

        for ((luid, _eng), sum) in by_engine {
            let pct = (sum as f32).clamp(0.0, 100.0);
            out.entry(luid)
                .and_modify(|cur: &mut f32| *cur = cur.max(pct))
                .or_insert(pct);
        }

        out
    }
}

/// Parses `PCI\VEN_1002&DEV_7550&SUBSYS_54141849&REV_C0\...` into `(vendor, device, subsys)`.
pub(crate) fn parse_pci_ids(instance_id: &str) -> Option<(u32, u32, Option<u32>)> {
    let upper = instance_id.to_ascii_uppercase();
    let hex_after = |tag: &str| -> Option<u32> {
        let start = upper.find(tag)? + tag.len();
        let hex: String = upper[start..]
            .chars()
            .take_while(|c| c.is_ascii_hexdigit())
            .collect();
        u32::from_str_radix(&hex, 16).ok()
    };
    let vendor = hex_after("VEN_")?;
    let device = hex_after("DEV_")?;
    let subsys = hex_after("SUBSYS_");
    Some((vendor, device, subsys))
}

/// Parses a PDH GPU Engine instance name such as
/// `pid_1234_luid_0x00000000_0x000132B1_phys_0_eng_0_engtype_3D`
/// into `((high, low), engine_type)`.
pub(crate) fn parse_pdh_gpu_engine(instance: &str) -> Option<(AdapterLuid, &str)> {
    let lower = instance.to_ascii_lowercase();
    let luid_pos = lower.find("luid_0x")?;
    let rest = &instance[luid_pos + "luid_0x".len()..];
    let (high_hex, after_high) = rest.split_once("_0x")?;
    let (low_hex, after_low) = after_high.split_once('_')?;
    let high = u32::from_str_radix(high_hex, 16).ok()? as i32;
    let low = u32::from_str_radix(low_hex, 16).ok()?;

    let eng_marker = "engtype_";
    let eng_pos = after_low.to_ascii_lowercase().find(eng_marker)?;
    let engtype = &after_low[eng_pos + eng_marker.len()..];
    if engtype.is_empty() {
        return None;
    }
    Some(((high, low), engtype))
}

fn decode_reg_utf16(bytes: &[u8]) -> Option<String> {
    if bytes.len() < 2 {
        return None;
    }
    let words: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    let end = words.iter().position(|&w| w == 0).unwrap_or(words.len());
    let s = String::from_utf16_lossy(&words[..end]).trim().to_string();
    (!s.is_empty()).then_some(s)
}

/// Decodes a Windows registry `REG_BINARY` string (`HardwareInformation.BiosString`), which
/// drivers write as UTF-16LE (AMD/Intel) or ASCII.
pub(crate) fn decode_reg_utf16_or_ascii(bytes: &[u8]) -> Option<String> {
    if bytes.len() >= 2 && bytes.len().is_multiple_of(2) && bytes[0] != 0 && bytes[1] == 0 {
        return decode_reg_utf16(bytes);
    }
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let s = String::from_utf8_lossy(&bytes[..end]).trim().to_string();
    (!s.is_empty()).then_some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pci_device_instance_ids() {
        assert_eq!(
            parse_pci_ids(r"PCI\VEN_1002&DEV_7550&SUBSYS_54141849&REV_C0\6&1F822B4F&0&00000009"),
            Some((0x1002, 0x7550, Some(0x54141849)))
        );
        assert_eq!(parse_pci_ids("ROOT\\BASICDISPLAY\\0000"), None);
    }

    #[test]
    fn parses_pdh_gpu_engine_instance() {
        let name = "pid_103192_luid_0x00000000_0x000132B1_phys_0_eng_2_engtype_Compute 0";
        assert_eq!(
            parse_pdh_gpu_engine(name),
            Some(((0, 0x000132B1), "Compute 0"))
        );
        assert_eq!(parse_pdh_gpu_engine("invalid"), None);
    }

    #[test]
    fn decodes_utf16_bios_bytes() {
        let utf16: Vec<u8> = "113-APM7604SL-104\0"
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(
            decode_reg_utf16_or_ascii(&utf16).as_deref(),
            Some("113-APM7604SL-104")
        );
        assert_eq!(
            decode_reg_utf16_or_ascii(b"94.02.42.00\0").as_deref(),
            Some("94.02.42.00")
        );
    }
}

use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(windows)]
use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE, INVALID_HANDLE_VALUE, MAX_PATH};
#[cfg(windows)]
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W, TH32CS_SNAPPROCESS,
};
#[cfg(windows)]
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
#[cfg(windows)]
use windows_sys::Win32::System::ProcessStatus::{
    K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX,
};
#[cfg(windows)]
use windows_sys::Win32::System::SystemInformation::{
    GetSystemInfo, GlobalMemoryStatusEx, MEMORYSTATUSEX, SYSTEM_INFO,
};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::{
    GetProcessTimes, GetSystemTimes, OpenProcess, QueryFullProcessImageNameW,
    PROCESS_QUERY_LIMITED_INFORMATION,
};

const MIB: f64 = 1024.0 * 1024.0;
const MAX_RING_SAMPLES: usize = 1800; // 30 minutes at 1s interval

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemMemoryMetrics {
    pub ram_total_mb: f64,
    pub ram_used_mb: f64,
    pub ram_available_mb: f64,
    pub ram_load_pct: u32,
    pub commit_total_mb: f64,
    pub commit_used_mb: f64,
    pub commit_available_mb: f64,
    pub commit_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuTelemetry {
    pub adapter_name: String,
    pub nvml_active: bool,
    pub wddm_active: bool,
    pub dedicated_vram_total_mb: f64,
    pub dedicated_vram_used_mb: f64,
    pub dedicated_vram_free_mb: f64,
    pub dedicated_vram_pct: f64,
    pub wddm_dedicated_committed_mb: f64,
    pub wddm_dedicated_resident_mb: f64,
    pub wddm_shared_committed_mb: f64,
    pub wddm_shared_resident_mb: f64,
    pub shared_gpu_limit_mb: f64,
    pub gpu_util_pct: Option<u32>,
    pub mem_util_pct: Option<u32>,
    pub temperature_c: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackedProcessRow {
    pub pid: u32,
    pub parent_pid: u32,
    pub name: String,
    pub role: String,
    pub label: String,
    pub category: String, // cassandra | monitor | ide | other_gpu
    pub verified: bool,
    pub exe_path: String,
    pub cpu_pct: f64,
    pub working_set_mb: f64,
    pub private_commit_mb: f64,
    pub peak_ws_mb: f64,
    pub gpu_vram_mb: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoryTotals {
    pub cassandra_ram_ws_mb: f64,
    pub cassandra_private_mb: f64,
    pub cassandra_vram_mb: f64,
    pub cassandra_cpu_pct: f64,
    pub cassandra_ui_ws_mb: f64,
    pub cassandra_core_ws_mb: f64,
    pub llama_server_ws_mb: f64,
    pub embedding_server_ws_mb: f64,
    pub monitor_self_ws_mb: f64,
    pub monitor_self_private_mb: f64,
    pub monitor_self_cpu_pct: f64,
    pub antigravity_ide_ws_mb: f64,
    pub antigravity_ide_private_mb: f64,
    pub antigravity_ide_procs: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlertItem {
    pub code: String,
    pub severity: String, // info | warning | critical
    pub title: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CassandraSessionView {
    pub registry_found: bool,
    pub registry_path: String,
    pub session_id: Option<String>,
    pub launch_origin: String,
    pub parent_chain: Option<String>,
    pub active_model_id: Option<String>,
    pub active_model_name: Option<String>,
    pub residency_mode: String,
    pub vision_enabled: bool,
    pub ram_before_load_mb: Option<f64>,
    pub ram_after_load_mb: Option<f64>,
    pub peak_vram_used_mb: Option<f64>,
    pub rag_count: u64,
    pub embedding_count: u64,
    pub inference_count: u64,
    pub events: Vec<RegistryEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegistryEvent {
    pub ts_utc: String,
    #[serde(rename = "type")]
    pub event_type: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryPoint {
    pub ts_unix: f64,
    pub ts_label: String,
    pub ram_used_mb: f64,
    pub ram_avail_mb: f64,
    pub dedicated_vram_mb: f64,
    pub shared_gpu_mb: f64,
    pub cassandra_ws_mb: f64,
    pub ide_ws_mb: f64,
    pub cpu_pct: f64,
    pub gpu_util_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub ts_utc: String,
    pub ts_unix: f64,
    pub sample_interval_ms: u64,
    pub system_cpu_pct: f64,
    pub logical_cpus: u32,
    pub memory: SystemMemoryMetrics,
    pub gpu: GpuTelemetry,
    pub totals: CategoryTotals,
    pub session: CassandraSessionView,
    pub processes: Vec<TrackedProcessRow>,
    pub alerts: Vec<AlertItem>,
    pub history_len: usize,
}

#[derive(Debug, Deserialize)]
struct PidRegistryFile {
    session_id: Option<String>,
    launch_origin: Option<String>,
    parent_chain: Option<String>,
    active_model_id: Option<String>,
    active_model_name: Option<String>,
    residency_mode: Option<String>,
    vision_enabled: Option<bool>,
    #[serde(default)]
    processes: HashMap<String, PidRegistryProc>,
    #[serde(default)]
    session_metrics: PidRegistryMetrics,
    #[serde(default)]
    events: Vec<RegistryEvent>,
}

#[derive(Debug, Deserialize)]
struct PidRegistryProc {
    role: Option<String>,
    label: Option<String>,
    pid: u32,
    exe_path: Option<String>,
    create_time_unix: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
struct PidRegistryMetrics {
    ram_before_load_mb: Option<f64>,
    ram_after_load_mb: Option<f64>,
    peak_vram_used_mb: Option<f64>,
    #[serde(default)]
    rag_count: u64,
    #[serde(default)]
    embedding_count: u64,
    #[serde(default)]
    inference_count: u64,
}

#[derive(Debug, Deserialize)]
struct LauncherConfig {
    project_root: String,
}

pub fn resolve_cassandra_data_dir() -> PathBuf {
    if let Ok(env_root) = std::env::var("CASSANDRA_ROOT") {
        let p = PathBuf::from(env_root.trim()).join("data");
        if p.is_dir() {
            return p;
        }
    }
    let mut cfgs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            cfgs.push(d.join("cassandra_launcher.json"));
        }
    }
    if let Ok(la) = std::env::var("LOCALAPPDATA") {
        cfgs.push(PathBuf::from(&la).join("CASSANDRA").join("cassandra_launcher.json"));
        cfgs.push(
            PathBuf::from(&la)
                .join("CASSANDRA Resource Monitor")
                .join("cassandra_launcher.json"),
        );
    }
    for cfg in cfgs {
        if let Ok(raw) = std::fs::read_to_string(&cfg) {
            if let Ok(parsed) = serde_json::from_str::<LauncherConfig>(&raw) {
                let p = PathBuf::from(parsed.project_root.trim()).join("data");
                if p.is_dir() {
                    return p;
                }
            }
        }
    }
    for start in [
        std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())),
        std::env::current_dir().ok(),
    ]
    .into_iter()
    .flatten()
    {
        let mut cur = Some(start.as_path());
        for _ in 0..8 {
            if let Some(d) = cur {
                if d.join("core").join("process_registry.py").is_file() {
                    return d.join("data");
                }
                cur = d.parent();
            }
        }
    }
    let known = PathBuf::from(r"D:\Experiment Area\Project\CASSANDRA\data");
    if known.is_dir() {
        return known;
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")).join("data")
}

// =========================================================================
// Native Windows WDDM (DXGI + D3DKMTQueryStatistics) & Dynamic NVML Client
// =========================================================================

#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Luid {
    low_part: u32,
    high_part: i32,
}

#[cfg(windows)]
#[repr(C)]
struct DxgiAdapterDesc1 {
    description: [u16; 128],
    vendor_id: u32,
    device_id: u32,
    sub_sys_id: u32,
    revision: u32,
    dedicated_video_memory: usize,
    dedicated_system_memory: usize,
    shared_system_memory: usize,
    adapter_luid: Luid,
    flags: u32,
}

#[cfg(windows)]
type FnCreateDxgiFactory1 = unsafe extern "system" fn(*const [u8; 16], *mut *mut c_void) -> i32;
#[cfg(windows)]
type FnD3dKmtQueryStats = unsafe extern "system" fn(*mut c_void) -> i32;

#[cfg(windows)]
struct WddmClient {
    adapter_name: String,
    luid: Luid,
    dedicated_vram_bytes: u64,
    shared_gpu_limit_bytes: u64,
    d3dkmt_query: Option<FnD3dKmtQueryStats>,
}

#[cfg(windows)]
impl WddmClient {
    fn new() -> Self {
        let mut out = Self {
            adapter_name: "NVIDIA GPU".to_string(),
            luid: Luid::default(),
            dedicated_vram_bytes: 0,
            shared_gpu_limit_bytes: 0,
            d3dkmt_query: None,
        };
        unsafe {
            let gdi = LoadLibraryW(wide_null("gdi32.dll").as_ptr());
            if !gdi.is_null() {
                if let Some(p) = GetProcAddress(gdi, b"D3DKMTQueryStatistics\0".as_ptr()) {
                    out.d3dkmt_query = Some(std::mem::transmute::<_, FnD3dKmtQueryStats>(p));
                }
            }
            let dxgi = LoadLibraryW(wide_null("dxgi.dll").as_ptr());
            if dxgi.is_null() {
                return out;
            }
            let Some(create_fn_raw) = GetProcAddress(dxgi, b"CreateDXGIFactory1\0".as_ptr()) else {
                return out;
            };
            let create_factory: FnCreateDxgiFactory1 = std::mem::transmute(create_fn_raw);
            // IID_IDXGIFactory1 = {770aae78-f26f-4dba-a829-253c83d1b387}
            let iid: [u8; 16] = [
                0x78, 0xae, 0x0a, 0x77, 0x6f, 0xf2, 0xba, 0x4d, 0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1,
                0xb3, 0x87,
            ];
            let mut factory: *mut c_void = std::ptr::null_mut();
            if create_factory(&iid, &mut factory) != 0 || factory.is_null() {
                return out;
            }
            let f_vtable = *(factory as *const *const *const c_void);
            let enum_adapters1: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                std::mem::transmute(*f_vtable.add(12));
            let f_release: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*f_vtable.add(2));

            let mut best_found = false;
            for idx in 0..8u32 {
                let mut adapter: *mut c_void = std::ptr::null_mut();
                if enum_adapters1(factory, idx, &mut adapter) != 0 || adapter.is_null() {
                    break;
                }
                let a_vtable = *(adapter as *const *const *const c_void);
                let get_desc1: unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32 =
                    std::mem::transmute(*a_vtable.add(10));
                let a_release: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(*a_vtable.add(2));

                let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
                if get_desc1(adapter, &mut desc) == 0 {
                    let is_nvidia = desc.vendor_id == 0x10DE;
                    if is_nvidia || (!best_found && desc.dedicated_video_memory > 0) {
                        let name_end = desc
                            .description
                            .iter()
                            .position(|&c| c == 0)
                            .unwrap_or(desc.description.len());
                        out.adapter_name = String::from_utf16_lossy(&desc.description[..name_end]);
                        out.luid = desc.adapter_luid;
                        out.dedicated_vram_bytes = desc.dedicated_video_memory as u64;
                        out.shared_gpu_limit_bytes = desc.shared_system_memory as u64;
                        best_found = true;
                        if is_nvidia {
                            a_release(adapter);
                            break;
                        }
                    }
                }
                a_release(adapter);
            }
            f_release(factory);
        }
        out
    }

    fn query_process_dedicated_mb(&self, pid: u32) -> Option<f64> {
        let query_fn = self.d3dkmt_query?;
        if (self.luid.low_part == 0 && self.luid.high_part == 0) || self.dedicated_vram_bytes == 0 {
            return None;
        }
        let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if h.is_null() {
            return None;
        }
        let mut total_bytes = 0u64;
        let mut any_ok = false;
        // Identify which segments are dedicated via adapter segment scan, then query Type 4 (PROCESS_SEGMENT)
        for seg_id in 0..8u32 {
            let mut sbuf = [0u8; 1024];
            sbuf[0..4].copy_from_slice(&3u32.to_le_bytes());
            sbuf[4..8].copy_from_slice(&self.luid.low_part.to_le_bytes());
            sbuf[8..12].copy_from_slice(&self.luid.high_part.to_le_bytes());
            sbuf[800..804].copy_from_slice(&seg_id.to_le_bytes());
            if unsafe { query_fn(sbuf.as_mut_ptr() as *mut c_void) } != 0 {
                break;
            }
            let commit_limit = u64::from_le_bytes(sbuf[24..32].try_into().unwrap());
            let ded_ref = self.dedicated_vram_bytes.max(1) as f64;
            let is_dedicated = ((commit_limit as f64 - ded_ref).abs() / ded_ref) < 0.22;
            if !is_dedicated {
                continue;
            }
            let mut pbuf = [0u8; 1024];
            pbuf[0..4].copy_from_slice(&4u32.to_le_bytes()); // D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT
            pbuf[4..8].copy_from_slice(&self.luid.low_part.to_le_bytes());
            pbuf[8..12].copy_from_slice(&self.luid.high_part.to_le_bytes());
            pbuf[16..24].copy_from_slice(&(h as usize as u64).to_le_bytes());
            pbuf[800..804].copy_from_slice(&seg_id.to_le_bytes());
            if unsafe { query_fn(pbuf.as_mut_ptr() as *mut c_void) } == 0 {
                any_ok = true;
                let committed = u64::from_le_bytes(pbuf[24..32].try_into().unwrap());
                total_bytes = total_bytes.saturating_add(committed);
            }
        }
        unsafe {
            CloseHandle(h);
        }
        if any_ok && total_bytes > 0 {
            Some(total_bytes as f64 / MIB)
        } else {
            None
        }
    }

    fn query_segments(&self) -> (bool, f64, f64, f64, f64) {
        let Some(query_fn) = self.d3dkmt_query else {
            return (false, 0.0, 0.0, 0.0, 0.0);
        };
        if self.luid.low_part == 0 && self.luid.high_part == 0 {
            return (false, 0.0, 0.0, 0.0, 0.0);
        }
        let mut ded_comm = 0u64;
        let mut ded_res = 0u64;
        let mut sh_comm = 0u64;
        let mut sh_res = 0u64;
        let mut any_ok = false;

        for seg_id in 0..8u32 {
            let mut buf = [0u8; 1024];
            buf[0..4].copy_from_slice(&3u32.to_le_bytes()); // D3DKMT_QUERYSTATISTICS_SEGMENT
            buf[4..8].copy_from_slice(&self.luid.low_part.to_le_bytes());
            buf[8..12].copy_from_slice(&self.luid.high_part.to_le_bytes());
            buf[800..804].copy_from_slice(&seg_id.to_le_bytes());
            let status = unsafe { query_fn(buf.as_mut_ptr() as *mut c_void) };
            if status != 0 {
                break;
            }
            any_ok = true;
            let commit_limit = u64::from_le_bytes(buf[24..32].try_into().unwrap());
            let bytes_committed = u64::from_le_bytes(buf[32..40].try_into().unwrap());
            let bytes_resident = u64::from_le_bytes(buf[40..48].try_into().unwrap());
            if commit_limit == 0 && bytes_committed == 0 {
                continue;
            }
            let ded_ref = self.dedicated_vram_bytes.max(1) as f64;
            let is_dedicated = self.dedicated_vram_bytes > 0
                && ((commit_limit as f64 - ded_ref).abs() / ded_ref) < 0.22;
            if is_dedicated {
                ded_comm += bytes_committed;
                ded_res += bytes_resident;
            } else {
                sh_comm += bytes_committed;
                sh_res += bytes_resident;
            }
        }
        (
            any_ok,
            ded_comm as f64 / MIB,
            ded_res as f64 / MIB,
            sh_comm as f64 / MIB,
            sh_res as f64 / MIB,
        )
    }
}

#[cfg(windows)]
#[repr(C)]
#[derive(Default)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

#[cfg(windows)]
#[repr(C)]
#[derive(Default)]
struct NvmlUtilization {
    gpu: u32,
    memory: u32,
}

#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvmlProcessInfoV2 {
    pid: u32,
    _pad: u32,
    used_gpu_memory: u64,
    gpu_instance_id: u32,
    compute_instance_id: u32,
}

#[cfg(windows)]
struct NvmlClient {
    active: bool,
    device: *mut c_void,
    fn_name: Option<unsafe extern "C" fn(*mut c_void, *mut i8, u32) -> i32>,
    fn_mem: Option<unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> i32>,
    fn_util: Option<unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> i32>,
    fn_temp: Option<unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32>,
    fn_comp_v3: Option<unsafe extern "C" fn(*mut c_void, *mut u32, *mut NvmlProcessInfoV2) -> i32>,
    fn_gfx_v3: Option<unsafe extern "C" fn(*mut c_void, *mut u32, *mut NvmlProcessInfoV2) -> i32>,
}

#[cfg(windows)]
unsafe impl Send for NvmlClient {}
#[cfg(windows)]
unsafe impl Sync for NvmlClient {}

#[cfg(windows)]
impl NvmlClient {
    fn new() -> Self {
        let mut out = Self {
            active: false,
            device: std::ptr::null_mut(),
            fn_name: None,
            fn_mem: None,
            fn_util: None,
            fn_temp: None,
            fn_comp_v3: None,
            fn_gfx_v3: None,
        };
        let candidates = [
            "nvml.dll",
            r"C:\Windows\System32\nvml.dll",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
        ];
        unsafe {
            let mut lib = std::ptr::null_mut();
            for path in candidates {
                lib = LoadLibraryW(wide_null(path).as_ptr());
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                return out;
            }
            let Some(init_raw) = GetProcAddress(lib, b"nvmlInit_v2\0".as_ptr()) else {
                return out;
            };
            let init_fn: unsafe extern "C" fn() -> i32 = std::mem::transmute(init_raw);
            if init_fn() != 0 {
                return out;
            }
            let Some(handle_raw) = GetProcAddress(lib, b"nvmlDeviceGetHandleByIndex_v2\0".as_ptr())
            else {
                return out;
            };
            let handle_fn: unsafe extern "C" fn(u32, *mut *mut c_void) -> i32 =
                std::mem::transmute(handle_raw);
            let mut dev: *mut c_void = std::ptr::null_mut();
            if handle_fn(0, &mut dev) != 0 || dev.is_null() {
                return out;
            }
            out.device = dev;
            out.active = true;
            if let Some(p) = GetProcAddress(lib, b"nvmlDeviceGetName\0".as_ptr()) {
                out.fn_name = Some(std::mem::transmute(p));
            }
            if let Some(p) = GetProcAddress(lib, b"nvmlDeviceGetMemoryInfo\0".as_ptr()) {
                out.fn_mem = Some(std::mem::transmute(p));
            }
            if let Some(p) = GetProcAddress(lib, b"nvmlDeviceGetUtilizationRates\0".as_ptr()) {
                out.fn_util = Some(std::mem::transmute(p));
            }
            if let Some(p) = GetProcAddress(lib, b"nvmlDeviceGetTemperature\0".as_ptr()) {
                out.fn_temp = Some(std::mem::transmute(p));
            }
            if let Some(p) =
                GetProcAddress(lib, b"nvmlDeviceGetComputeRunningProcesses_v3\0".as_ptr())
            {
                out.fn_comp_v3 = Some(std::mem::transmute(p));
            }
            if let Some(p) =
                GetProcAddress(lib, b"nvmlDeviceGetGraphicsRunningProcesses_v3\0".as_ptr())
            {
                out.fn_gfx_v3 = Some(std::mem::transmute(p));
            }
        }
        out
    }

    fn query(
        &self,
    ) -> (
        Option<String>,
        Option<(f64, f64, f64)>,
        Option<(u32, u32)>,
        Option<u32>,
        HashMap<u32, f64>,
        HashSet<u32>,
    ) {
        if !self.active || self.device.is_null() {
            return (None, None, None, None, HashMap::new(), HashSet::new());
        }
        let mut name_opt = None;
        let mut mem_opt = None;
        let mut util_opt = None;
        let mut temp_opt = None;
        let mut per_pid: HashMap<u32, f64> = HashMap::new();
        let mut compute_pids: HashSet<u32> = HashSet::new();

        unsafe {
            if let Some(f) = self.fn_name {
                let mut buf = [0i8; 96];
                if f(self.device, buf.as_mut_ptr(), 96) == 0 {
                    let bytes: Vec<u8> = buf
                        .iter()
                        .take_while(|&&c| c != 0)
                        .map(|&c| c as u8)
                        .collect();
                    if let Ok(s) = String::from_utf8(bytes) {
                        if !s.is_empty() {
                            name_opt = Some(s);
                        }
                    }
                }
            }
            if let Some(f) = self.fn_mem {
                let mut m = NvmlMemory::default();
                if f(self.device, &mut m) == 0 && m.total > 0 {
                    mem_opt = Some((
                        m.total as f64 / MIB,
                        m.used as f64 / MIB,
                        m.free as f64 / MIB,
                    ));
                }
            }
            if let Some(f) = self.fn_util {
                let mut u = NvmlUtilization::default();
                if f(self.device, &mut u) == 0 {
                    util_opt = Some((u.gpu, u.memory));
                }
            }
            if let Some(f) = self.fn_temp {
                let mut t = 0u32;
                if f(self.device, 0, &mut t) == 0 {
                    temp_opt = Some(t);
                }
            }
            for (idx, proc_fn) in [self.fn_comp_v3, self.fn_gfx_v3].into_iter().enumerate() {
                let Some(proc_fn) = proc_fn else { continue };
                let mut count = 64u32;
                let mut infos = vec![NvmlProcessInfoV2::default(); 64];
                let rc = proc_fn(self.device, &mut count, infos.as_mut_ptr());
                if rc == 0 || rc == 7 {
                    for item in infos.into_iter().take((count as usize).min(64)) {
                        if item.pid > 0 {
                            if idx == 0 {
                                compute_pids.insert(item.pid);
                            }
                            if item.used_gpu_memory < (64 * 1024 * 1024 * 1024) {
                                let mb = item.used_gpu_memory as f64 / MIB;
                                per_pid
                                    .entry(item.pid)
                                    .and_modify(|prev| {
                                        if mb > *prev {
                                            *prev = mb;
                                        }
                                    })
                                    .or_insert(mb);
                            }
                        }
                    }
                }
            }
        }
        (name_opt, mem_opt, util_opt, temp_opt, per_pid, compute_pids)
    }
}

#[cfg(windows)]
fn wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
fn filetime_to_u64(ft: FILETIME) -> u64 {
    ((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64)
}

#[cfg(windows)]
fn filetime_to_unix_secs(ft: FILETIME) -> f64 {
    const EPOCH_DIFF_100NS: u64 = 116_444_736_000_000_000;
    let t = filetime_to_u64(ft);
    if t > EPOCH_DIFF_100NS {
        (t - EPOCH_DIFF_100NS) as f64 / 10_000_000.0
    } else {
        0.0
    }
}

#[cfg(windows)]
fn query_system_memory() -> SystemMemoryMetrics {
    unsafe {
        let mut ms: MEMORYSTATUSEX = std::mem::zeroed();
        ms.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut ms) != 0 {
            let total = ms.ullTotalPhys as f64 / MIB;
            let avail = ms.ullAvailPhys as f64 / MIB;
            let used = (total - avail).max(0.0);
            let c_total = ms.ullTotalPageFile as f64 / MIB;
            let c_avail = ms.ullAvailPageFile as f64 / MIB;
            let c_used = (c_total - c_avail).max(0.0);
            let c_pct = if c_total > 0.0 {
                (c_used / c_total) * 100.0
            } else {
                0.0
            };
            return SystemMemoryMetrics {
                ram_total_mb: round1(total),
                ram_used_mb: round1(used),
                ram_available_mb: round1(avail),
                ram_load_pct: ms.dwMemoryLoad,
                commit_total_mb: round1(c_total),
                commit_used_mb: round1(c_used),
                commit_available_mb: round1(c_avail),
                commit_pct: round1(c_pct),
            };
        }
    }
    SystemMemoryMetrics {
        ram_total_mb: 0.0,
        ram_used_mb: 0.0,
        ram_available_mb: 0.0,
        ram_load_pct: 0,
        commit_total_mb: 0.0,
        commit_used_mb: 0.0,
        commit_available_mb: 0.0,
        commit_pct: 0.0,
    }
}

#[cfg(windows)]
fn query_logical_cpus() -> u32 {
    unsafe {
        let mut info: SYSTEM_INFO = std::mem::zeroed();
        GetSystemInfo(&mut info);
        info.dwNumberOfProcessors.max(1)
    }
}

#[cfg(windows)]
fn query_system_cpu_times() -> (u64, u64) {
    unsafe {
        let mut idle = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let mut kernel = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let mut user = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        if GetSystemTimes(&mut idle, &mut kernel, &mut user) != 0 {
            let idle_v = filetime_to_u64(idle);
            let total_v = filetime_to_u64(kernel) + filetime_to_u64(user);
            return (idle_v, total_v);
        }
    }
    (0, 0)
}

#[derive(Clone)]
struct RawProcInfo {
    pid: u32,
    parent_pid: u32,
    name: String,
    exe_path: String,
    create_time_unix: f64,
    cpu_100ns: u64,
    ws_mb: f64,
    private_mb: f64,
    peak_ws_mb: f64,
}

#[cfg(windows)]
fn enumerate_processes() -> Vec<RawProcInfo> {
    let mut list = Vec::with_capacity(256);
    unsafe {
        let snap: HANDLE = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snap == INVALID_HANDLE_VALUE || snap.is_null() {
            return list;
        }
        let mut entry: PROCESSENTRY32W = std::mem::zeroed();
        entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
        if Process32FirstW(snap, &mut entry) != 0 {
            loop {
                let end = entry
                    .szExeFile
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(entry.szExeFile.len());
                let name = String::from_utf16_lossy(&entry.szExeFile[..end]);
                let pid = entry.th32ProcessID;
                let ppid = entry.th32ParentProcessID;

                let mut info = RawProcInfo {
                    pid,
                    parent_pid: ppid,
                    name,
                    exe_path: String::new(),
                    create_time_unix: 0.0,
                    cpu_100ns: 0,
                    ws_mb: 0.0,
                    private_mb: 0.0,
                    peak_ws_mb: 0.0,
                };

                if pid > 4 {
                    let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
                    if !h.is_null() {
                        let mut pmc: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
                        pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
                        if K32GetProcessMemoryInfo(h, &mut pmc as *mut _ as *mut _, pmc.cb) != 0 {
                            info.ws_mb = pmc.WorkingSetSize as f64 / MIB;
                            info.private_mb = pmc.PrivateUsage as f64 / MIB;
                            info.peak_ws_mb = pmc.PeakWorkingSetSize as f64 / MIB;
                        }
                        let mut create_ft = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
                        let mut exit_ft = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
                        let mut kernel_ft = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
                        let mut user_ft = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
                        if GetProcessTimes(h, &mut create_ft, &mut exit_ft, &mut kernel_ft, &mut user_ft) != 0 {
                            info.create_time_unix = filetime_to_unix_secs(create_ft);
                            info.cpu_100ns = filetime_to_u64(kernel_ft) + filetime_to_u64(user_ft);
                        }
                        let mut path_buf = [0u16; MAX_PATH as usize * 2];
                        let mut path_len = path_buf.len() as u32;
                        if QueryFullProcessImageNameW(h, 0, path_buf.as_mut_ptr(), &mut path_len) != 0 {
                            info.exe_path = String::from_utf16_lossy(&path_buf[..path_len as usize]);
                        }
                        CloseHandle(h);
                    }
                }
                list.push(info);
                if Process32NextW(snap, &mut entry) == 0 {
                    break;
                }
            }
        }
        CloseHandle(snap);
    }
    list
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn is_descendant_of(pid: u32, roots: &HashSet<u32>, parent_map: &HashMap<u32, u32>) -> bool {
    let mut cur = pid;
    for _ in 0..8 {
        if roots.contains(&cur) {
            return true;
        }
        match parent_map.get(&cur) {
            Some(&p) if p > 0 && p != cur => cur = p,
            _ => break,
        }
    }
    false
}

pub struct MonitorEngine {
    data_dir: PathBuf,
    logical_cpus: u32,
    #[cfg(windows)]
    wddm: WddmClient,
    #[cfg(windows)]
    nvml: NvmlClient,
    prev_sys_times: Option<(u64, u64)>,
    prev_proc_times: HashMap<u32, (u64, Instant)>,
    sample_interval_ms: u64,
    jsonl_logging: bool,
    ring: VecDeque<HistoryPoint>,
    latest: Option<TelemetrySnapshot>,
}

impl MonitorEngine {
    pub fn new() -> Self {
        let data_dir = resolve_cassandra_data_dir();
        Self {
            data_dir,
            logical_cpus: query_logical_cpus(),
            #[cfg(windows)]
            wddm: WddmClient::new(),
            #[cfg(windows)]
            nvml: NvmlClient::new(),
            prev_sys_times: Some(query_system_cpu_times()),
            prev_proc_times: HashMap::new(),
            sample_interval_ms: 1000,
            jsonl_logging: true,
            ring: VecDeque::with_capacity(MAX_RING_SAMPLES + 16),
            latest: None,
        }
    }

    pub fn set_interval_ms(&mut self, ms: u64) {
        self.sample_interval_ms = ms.clamp(500, 5000);
    }

    pub fn interval_ms(&self) -> u64 {
        self.sample_interval_ms
    }

    pub fn set_jsonl_logging(&mut self, enabled: bool) {
        self.jsonl_logging = enabled;
    }

    pub fn latest_snapshot(&self) -> Option<TelemetrySnapshot> {
        self.latest.clone()
    }

    pub fn history_slice(&self, window_secs: u64) -> Vec<HistoryPoint> {
        let now_unix = Utc::now().timestamp_millis() as f64 / 1000.0;
        let cutoff = now_unix - (window_secs as f64);
        self.ring
            .iter()
            .filter(|pt| pt.ts_unix >= cutoff)
            .cloned()
            .collect()
    }

    pub fn sample_once(&mut self) -> TelemetrySnapshot {
        let now = Utc::now();
        let now_inst = Instant::now();
        let ts_unix = now.timestamp_millis() as f64 / 1000.0;

        // 1. System CPU %
        let cur_sys = query_system_cpu_times();
        let sys_cpu_pct = if let Some((prev_idle, prev_total)) = self.prev_sys_times {
            let d_idle = cur_sys.0.saturating_sub(prev_idle);
            let d_total = cur_sys.1.saturating_sub(prev_total);
            if d_total > 0 {
                round1(((d_total.saturating_sub(d_idle)) as f64 / d_total as f64) * 100.0)
            } else {
                0.0
            }
        } else {
            0.0
        };
        self.prev_sys_times = Some(cur_sys);

        // 2. Physical RAM & Commit (strictly separated)
        let mem = query_system_memory();

        // 3. WDDM + Dynamic NVML GPU telemetry
        let (wddm_ok, wddm_ded_comm, wddm_ded_res, wddm_sh_comm, wddm_sh_res) =
            self.wddm.query_segments();
        let (nvml_name, nvml_mem, nvml_util, nvml_temp, mut per_pid_vram, compute_pids) =
            self.nvml.query();

        let (ded_total, ded_used, ded_free) = if let Some((tot, used, free)) = nvml_mem {
            (tot, used, free)
        } else {
            let tot = self.wddm.dedicated_vram_bytes as f64 / MIB;
            let used = wddm_ded_comm;
            (tot, used, (tot - used).max(0.0))
        };
        let ded_pct = if ded_total > 0.0 {
            round1((ded_used / ded_total) * 100.0)
        } else {
            0.0
        };

        let gpu = GpuTelemetry {
            adapter_name: nvml_name.unwrap_or_else(|| self.wddm.adapter_name.clone()),
            nvml_active: self.nvml.active,
            wddm_active: wddm_ok,
            dedicated_vram_total_mb: round1(ded_total),
            dedicated_vram_used_mb: round1(ded_used),
            dedicated_vram_free_mb: round1(ded_free),
            dedicated_vram_pct: ded_pct,
            wddm_dedicated_committed_mb: round1(wddm_ded_comm),
            wddm_dedicated_resident_mb: round1(wddm_ded_res),
            wddm_shared_committed_mb: round1(wddm_sh_comm),
            wddm_shared_resident_mb: round1(wddm_sh_res),
            shared_gpu_limit_mb: round1(self.wddm.shared_gpu_limit_bytes as f64 / MIB),
            gpu_util_pct: nvml_util.map(|u| u.0),
            mem_util_pct: nvml_util.map(|u| u.1),
            temperature_c: nvml_temp,
        };

        // 4. Read CASSANDRA PID Registry (PID-reuse validated)
        let reg_path = self.data_dir.join("runtime_pids.json");
        let reg_parsed: Option<PidRegistryFile> = std::fs::read_to_string(&reg_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());

        let raw_procs = enumerate_processes();
        let parent_map: HashMap<u32, u32> = raw_procs.iter().map(|p| (p.pid, p.parent_pid)).collect();
        let self_pid = std::process::id();
        let self_roots: HashSet<u32> = HashSet::from([self_pid]);

        // Verified registered PIDs map: pid -> (role, label)
        let mut verified_reg: HashMap<u32, (String, String)> = HashMap::new();
        let mut cassandra_ui_roots: HashSet<u32> = HashSet::new();

        if let Some(ref reg) = reg_parsed {
            for (role_key, entry) in &reg.processes {
                if let Some(live) = raw_procs.iter().find(|p| p.pid == entry.pid) {
                    let ctime_ok = match entry.create_time_unix {
                        Some(ct) if ct > 1.0 && live.create_time_unix > 1.0 => {
                            (live.create_time_unix - ct).abs() <= 3.0
                        }
                        _ => true,
                    };
                    let exe_ok = match entry.exe_path.as_deref() {
                        Some(ep) if !ep.is_empty() && !live.exe_path.is_empty() => {
                            live.exe_path.eq_ignore_ascii_case(ep)
                        }
                        _ => true,
                    };
                    if ctime_ok && exe_ok {
                        let role = entry.role.clone().unwrap_or_else(|| role_key.clone());
                        let label = entry.label.clone().unwrap_or_else(|| role.clone());
                        if role == "cassandra_ui" {
                            cassandra_ui_roots.insert(entry.pid);
                        }
                        verified_reg.insert(entry.pid, (role, label));
                    }
                }
            }
        }

        // Also detect standalone CASSANDRA UI binary even before core registers it
        for p in &raw_procs {
            let nl = p.name.to_ascii_lowercase();
            if nl == "cassandra-desktop.exe" || nl == "cassandra.exe" {
                cassandra_ui_roots.insert(p.pid);
            }
        }

        // Resolve WDDM per-process Dedicated VRAM when NVML returns N/A (standard on Windows 11 WDDM)
        let llama_pids: Vec<u32> = raw_procs
            .iter()
            .filter(|p| {
                p.name.eq_ignore_ascii_case("llama-server.exe")
                    && (verified_reg.contains_key(&p.pid)
                        || p.exe_path.to_ascii_lowercase().contains("cassandra")
                        || compute_pids.contains(&p.pid))
            })
            .map(|p| p.pid)
            .collect();
        for &lpid in &llama_pids {
            if !per_pid_vram.contains_key(&lpid) {
                if let Some(w_mb) = self.wddm.query_process_dedicated_mb(lpid) {
                    per_pid_vram.insert(lpid, w_mb);
                } else if llama_pids.len() == 1 && wddm_ded_comm >= 200.0 {
                    // Single active CASSANDRA llama-server on WDDM when NVML hides per-PID bytes:
                    // attribute WDDM dedicated committed segment (strictly Dedicated VRAM, never Shared).
                    per_pid_vram.insert(lpid, wddm_ded_comm);
                }
            }
        }

        let mut next_proc_times: HashMap<u32, (u64, Instant)> = HashMap::with_capacity(raw_procs.len());
        let mut rows: Vec<TrackedProcessRow> = Vec::new();

        let mut totals = CategoryTotals {
            cassandra_ram_ws_mb: 0.0,
            cassandra_private_mb: 0.0,
            cassandra_vram_mb: 0.0,
            cassandra_cpu_pct: 0.0,
            cassandra_ui_ws_mb: 0.0,
            cassandra_core_ws_mb: 0.0,
            llama_server_ws_mb: 0.0,
            embedding_server_ws_mb: 0.0,
            monitor_self_ws_mb: 0.0,
            monitor_self_private_mb: 0.0,
            monitor_self_cpu_pct: 0.0,
            antigravity_ide_ws_mb: 0.0,
            antigravity_ide_private_mb: 0.0,
            antigravity_ide_procs: 0,
        };

        let mut any_llama_unregistered = false;
        let mut cassandra_alive = false;

        for p in &raw_procs {
            let cpu_pct = if let Some(&(prev_cpu, prev_t)) = self.prev_proc_times.get(&p.pid) {
                let dt_secs = now_inst.duration_since(prev_t).as_secs_f64();
                let d_cpu_secs = p.cpu_100ns.saturating_sub(prev_cpu) as f64 / 10_000_000.0;
                if dt_secs > 0.05 {
                    round1((d_cpu_secs / (dt_secs * self.logical_cpus as f64)) * 100.0).min(100.0)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            next_proc_times.insert(p.pid, (p.cpu_100ns, now_inst));

            let name_low = p.name.to_ascii_lowercase();
            let exe_low = p.exe_path.to_ascii_lowercase();
            let vram_mb = per_pid_vram.get(&p.pid).copied();

            let classified: Option<(String, String, String, bool)> =
                if let Some((role, label)) = verified_reg.get(&p.pid) {
                    cassandra_alive = true;
                    Some((role.clone(), label.clone(), "cassandra".to_string(), true))
                } else if p.pid == self_pid {
                    Some((
                        "resource_monitor".to_string(),
                        "CASSANDRA Resource Monitor (Self)".to_string(),
                        "monitor".to_string(),
                        true,
                    ))
                } else if is_descendant_of(p.pid, &self_roots, &parent_map)
                    && name_low.contains("webview2")
                {
                    Some((
                        "resource_monitor_webview".to_string(),
                        "Resource Monitor WebView2".to_string(),
                        "monitor".to_string(),
                        true,
                    ))
                } else if is_descendant_of(p.pid, &cassandra_ui_roots, &parent_map) {
                    cassandra_alive = true;
                    let role = if name_low.contains("webview2") {
                        "cassandra_ui_webview"
                    } else {
                        "cassandra_ui"
                    };
                    let label = if name_low.contains("webview2") {
                        "CASSANDRA UI WebView2 Renderer"
                    } else {
                        "CASSANDRA Desktop UI"
                    };
                    Some((role.to_string(), label.to_string(), "cassandra".to_string(), true))
                } else if name_low == "llama-server.exe" && exe_low.contains("cassandra") {
                    any_llama_unregistered = true;
                    Some((
                        "llama_server_unregistered".to_string(),
                        "llama-server.exe (CASSANDRA dir)".to_string(),
                        "cassandra".to_string(),
                        false,
                    ))
                } else if exe_low.contains("antigravity") || name_low.contains("antigravity") {
                    Some((
                        "antigravity_ide".to_string(),
                        format!("Antigravity IDE ({})", p.name),
                        "ide".to_string(),
                        true,
                    ))
                } else if let Some(v) = vram_mb {
                    if v >= 5.0 {
                        Some((
                            "other_gpu".to_string(),
                            format!("GPU App ({})", p.name),
                            "other_gpu".to_string(),
                            false,
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                };

            if let Some((role, label, category, verified)) = classified {
                match category.as_str() {
                    "cassandra" => {
                        totals.cassandra_ram_ws_mb += p.ws_mb;
                        totals.cassandra_private_mb += p.private_mb;
                        totals.cassandra_cpu_pct += cpu_pct;
                        if let Some(v) = vram_mb {
                            totals.cassandra_vram_mb += v;
                        }
                        if role.starts_with("cassandra_ui") {
                            totals.cassandra_ui_ws_mb += p.ws_mb;
                        } else if role == "cassandra_core" {
                            totals.cassandra_core_ws_mb += p.ws_mb;
                        } else if role.starts_with("llama_server") {
                            totals.llama_server_ws_mb += p.ws_mb;
                        } else if role == "embedding_server" {
                            totals.embedding_server_ws_mb += p.ws_mb;
                        }
                    }
                    "monitor" => {
                        totals.monitor_self_ws_mb += p.ws_mb;
                        totals.monitor_self_private_mb += p.private_mb;
                        totals.monitor_self_cpu_pct += cpu_pct;
                    }
                    "ide" => {
                        totals.antigravity_ide_ws_mb += p.ws_mb;
                        totals.antigravity_ide_private_mb += p.private_mb;
                        totals.antigravity_ide_procs += 1;
                    }
                    _ => {}
                }

                // Keep process table focused (aggregate IDE summary + include top processes)
                if category != "ide" || p.ws_mb >= 40.0 {
                    rows.push(TrackedProcessRow {
                        pid: p.pid,
                        parent_pid: p.parent_pid,
                        name: p.name.clone(),
                        role,
                        label,
                        category,
                        verified,
                        exe_path: p.exe_path.clone(),
                        cpu_pct,
                        working_set_mb: round1(p.ws_mb),
                        private_commit_mb: round1(p.private_mb),
                        peak_ws_mb: round1(p.peak_ws_mb),
                        gpu_vram_mb: vram_mb.map(round1),
                    });
                }
            }
        }
        self.prev_proc_times = next_proc_times;

        // Round totals
        totals.cassandra_ram_ws_mb = round1(totals.cassandra_ram_ws_mb);
        totals.cassandra_private_mb = round1(totals.cassandra_private_mb);
        totals.cassandra_vram_mb = round1(totals.cassandra_vram_mb);
        totals.cassandra_cpu_pct = round1(totals.cassandra_cpu_pct);
        totals.cassandra_ui_ws_mb = round1(totals.cassandra_ui_ws_mb);
        totals.cassandra_core_ws_mb = round1(totals.cassandra_core_ws_mb);
        totals.llama_server_ws_mb = round1(totals.llama_server_ws_mb);
        totals.embedding_server_ws_mb = round1(totals.embedding_server_ws_mb);
        totals.monitor_self_ws_mb = round1(totals.monitor_self_ws_mb);
        totals.monitor_self_private_mb = round1(totals.monitor_self_private_mb);
        totals.monitor_self_cpu_pct = round1(totals.monitor_self_cpu_pct);
        totals.antigravity_ide_ws_mb = round1(totals.antigravity_ide_ws_mb);
        totals.antigravity_ide_private_mb = round1(totals.antigravity_ide_private_mb);

        rows.sort_by(|a, b| {
            let ord_cat = |c: &str| match c {
                "cassandra" => 0,
                "monitor" => 1,
                "ide" => 2,
                _ => 3,
            };
            ord_cat(&a.category)
                .cmp(&ord_cat(&b.category))
                .then_with(|| {
                    b.working_set_mb
                        .partial_cmp(&a.working_set_mb)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });

        // 5. Session view
        let session = if let Some(reg) = reg_parsed {
            CassandraSessionView {
                registry_found: true,
                registry_path: reg_path.display().to_string(),
                session_id: reg.session_id,
                launch_origin: reg.launch_origin.unwrap_or_else(|| "unknown".to_string()),
                parent_chain: reg.parent_chain,
                active_model_id: reg.active_model_id,
                active_model_name: reg.active_model_name,
                residency_mode: reg.residency_mode.unwrap_or_else(|| "unloaded".to_string()),
                vision_enabled: reg.vision_enabled.unwrap_or(false),
                ram_before_load_mb: reg.session_metrics.ram_before_load_mb,
                ram_after_load_mb: reg.session_metrics.ram_after_load_mb,
                peak_vram_used_mb: reg.session_metrics.peak_vram_used_mb,
                rag_count: reg.session_metrics.rag_count,
                embedding_count: reg.session_metrics.embedding_count,
                inference_count: reg.session_metrics.inference_count,
                events: reg.events.into_iter().rev().take(25).collect(),
            }
        } else {
            CassandraSessionView {
                registry_found: false,
                registry_path: reg_path.display().to_string(),
                session_id: None,
                launch_origin: "not_running".to_string(),
                parent_chain: None,
                active_model_id: None,
                active_model_name: None,
                residency_mode: "unloaded".to_string(),
                vision_enabled: false,
                ram_before_load_mb: None,
                ram_after_load_mb: None,
                peak_vram_used_mb: None,
                rag_count: 0,
                embedding_count: 0,
                inference_count: 0,
                events: Vec::new(),
            }
        };

        // 6. Non-destructive informational alerts
        let mut alerts = Vec::new();
        if mem.ram_available_mb < 900.0 {
            alerts.push(AlertItem {
                code: "low_ram_critical".to_string(),
                severity: "critical".to_string(),
                title: "RAM Bebas Kritis".to_string(),
                detail: format!(
                    "RAM fisik bebas tinggal {:.0} MiB. Pertimbangkan menutup aplikasi lain atau melepas model Vision.",
                    mem.ram_available_mb
                ),
            });
        } else if mem.ram_available_mb < 1500.0 {
            alerts.push(AlertItem {
                code: "low_ram_warning".to_string(),
                severity: "warning".to_string(),
                title: "RAM Bebas Menipis".to_string(),
                detail: format!(
                    "RAM fisik bebas {:.0} MiB (terpisah dari Commit {:.0} / {:.0} MiB).",
                    mem.ram_available_mb, mem.commit_used_mb, mem.commit_total_mb
                ),
            });
        }
        if gpu.dedicated_vram_pct >= 92.0 {
            alerts.push(AlertItem {
                code: "high_vram_warning".to_string(),
                severity: "warning".to_string(),
                title: "Dedicated VRAM Mendekati Kapasitas".to_string(),
                detail: format!(
                    "Dedicated VRAM {:.0} / {:.0} MiB ({:.1}%).",
                    gpu.dedicated_vram_used_mb, gpu.dedicated_vram_total_mb, gpu.dedicated_vram_pct
                ),
            });
        }
        if gpu.wddm_shared_committed_mb >= 500.0 {
            alerts.push(AlertItem {
                code: "shared_gpu_spill".to_string(),
                severity: "warning".to_string(),
                title: "Deteksi Spill ke Windows Shared GPU Memory".to_string(),
                detail: format!(
                    "WDDM Shared GPU committed {:.0} MiB (resident {:.0} MiB). Ini menggunakan RAM sistem, bukan Dedicated VRAM.",
                    gpu.wddm_shared_committed_mb, gpu.wddm_shared_resident_mb
                ),
            });
        }
        if mem.commit_pct >= 88.0 {
            alerts.push(AlertItem {
                code: "commit_pressure".to_string(),
                severity: "warning".to_string(),
                title: "Tekanan Windows Commit / Pagefile Tinggi".to_string(),
                detail: format!(
                    "Commit charge {:.0} / {:.0} MiB ({:.1}%).",
                    mem.commit_used_mb, mem.commit_total_mb, mem.commit_pct
                ),
            });
        }
        if any_llama_unregistered && !cassandra_alive {
            alerts.push(AlertItem {
                code: "orphan_llama_detected".to_string(),
                severity: "warning".to_string(),
                title: "Terdeteksi llama-server.exe Tanpa Sesi CASSANDRA Aktif".to_string(),
                detail: "Monitor hanya memberi peringatan (non-destruktif) dan tidak menghentikan proses otomatis.".to_string(),
            });
        }

        // 7. Append to ring buffer
        let pt = HistoryPoint {
            ts_unix,
            ts_label: now.format("%H:%M:%S").to_string(),
            ram_used_mb: mem.ram_used_mb,
            ram_avail_mb: mem.ram_available_mb,
            dedicated_vram_mb: gpu.dedicated_vram_used_mb,
            shared_gpu_mb: gpu.wddm_shared_committed_mb,
            cassandra_ws_mb: totals.cassandra_ram_ws_mb,
            ide_ws_mb: totals.antigravity_ide_ws_mb,
            cpu_pct: sys_cpu_pct,
            gpu_util_pct: gpu.gpu_util_pct.unwrap_or(0) as f64,
        };
        self.ring.push_back(pt.clone());
        while self.ring.len() > MAX_RING_SAMPLES {
            self.ring.pop_front();
        }

        // 8. Lightweight metadata-only JSONL logging (1 compact line per 5s to keep disk I/O tiny)
        if self.jsonl_logging && (self.ring.len() % 5 == 1) {
            self.append_jsonl(&pt, &session);
        }

        let snap = TelemetrySnapshot {
            ts_utc: now.to_rfc3339(),
            ts_unix,
            sample_interval_ms: self.sample_interval_ms,
            system_cpu_pct: sys_cpu_pct,
            logical_cpus: self.logical_cpus,
            memory: mem,
            gpu,
            totals,
            session,
            processes: rows,
            alerts,
            history_len: self.ring.len(),
        };
        self.latest = Some(snap.clone());
        snap
    }

    fn append_jsonl(&self, pt: &HistoryPoint, session: &CassandraSessionView) {
        let log_dir = self.data_dir.join("monitor_logs");
        if std::fs::create_dir_all(&log_dir).is_err() {
            return;
        }
        let fname = format!("monitor_{}.jsonl", Utc::now().format("%Y%m%d"));
        let path = log_dir.join(fname);
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
            let line = serde_json::json!({
                "ts": Utc::now().to_rfc3339(),
                "ram_avail_mb": pt.ram_avail_mb,
                "dedicated_vram_mb": pt.dedicated_vram_mb,
                "shared_gpu_mb": pt.shared_gpu_mb,
                "cassandra_ws_mb": pt.cassandra_ws_mb,
                "ide_ws_mb": pt.ide_ws_mb,
                "cpu_pct": pt.cpu_pct,
                "model": session.active_model_id,
                "residency": session.residency_mode,
                "origin": session.launch_origin
            });
            let _ = writeln!(f, "{line}");
        }
    }

    pub fn export_history(&self, format: &str, path: &Path) -> Result<usize, String> {
        if format.eq_ignore_ascii_case("json") {
            let payload = serde_json::json!({
                "exported_at_utc": Utc::now().to_rfc3339(),
                "latest": self.latest,
                "history": self.ring,
            });
            let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
            std::fs::write(path, text).map_err(|e| e.to_string())?;
            return Ok(self.ring.len());
        }
        let mut csv = String::from(
            "ts_unix,ts_label,ram_used_mb,ram_avail_mb,dedicated_vram_mb,shared_gpu_mb,cassandra_ws_mb,ide_ws_mb,cpu_pct,gpu_util_pct\n",
        );
        for p in &self.ring {
            csv.push_str(&format!(
                "{:.3},{},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1},{:.1}\n",
                p.ts_unix,
                p.ts_label,
                p.ram_used_mb,
                p.ram_avail_mb,
                p.dedicated_vram_mb,
                p.shared_gpu_mb,
                p.cassandra_ws_mb,
                p.ide_ws_mb,
                p.cpu_pct,
                p.gpu_util_pct
            ));
        }
        std::fs::write(path, csv).map_err(|e| e.to_string())?;
        Ok(self.ring.len())
    }
}

pub type SharedMonitor = Arc<Mutex<MonitorEngine>>;

pub fn spawn_sampler_thread(shared: SharedMonitor) {
    std::thread::spawn(move || loop {
        let sleep_ms = {
            let mut eng = shared.lock().unwrap();
            let _ = eng.sample_once();
            eng.interval_ms()
        };
        std::thread::sleep(Duration::from_millis(sleep_ms));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_telemetry_sample_and_export_work() {
        let mut eng = MonitorEngine::new();
        eng.set_jsonl_logging(false);
        let snap = eng.sample_once();
        assert!(snap.memory.ram_total_mb > 1000.0, "RAM total should be detected");
        assert!(snap.memory.commit_total_mb >= snap.memory.ram_total_mb);
        assert!(snap.gpu.wddm_active || snap.gpu.nvml_active, "GPU telemetry must be active");
        assert!(snap.gpu.dedicated_vram_total_mb > 1000.0, "Dedicated VRAM should be detected");
        assert!(snap.totals.monitor_self_ws_mb > 0.0, "Self footprint should be measured");
        assert!(snap.processes.iter().any(|p| p.category == "monitor"));
        let tmp_csv = std::env::temp_dir().join("cassandra_mon_unit_test.csv");
        let tmp_json = std::env::temp_dir().join("cassandra_mon_unit_test.json");
        assert_eq!(eng.export_history("csv", &tmp_csv).unwrap(), 1);
        assert_eq!(eng.export_history("json", &tmp_json).unwrap(), 1);
        let _ = std::fs::remove_file(&tmp_csv);
        let _ = std::fs::remove_file(&tmp_json);
        println!(
            "MONITOR_TEST_OK adapter={} nvml={} wddm={} ram_avail={:.1} ded_vram={:.1}/{:.1} wddm_shared={:.1} self_ws={:.1} ide_ws={:.1} ide_procs={}",
            snap.gpu.adapter_name,
            snap.gpu.nvml_active,
            snap.gpu.wddm_active,
            snap.memory.ram_available_mb,
            snap.gpu.dedicated_vram_used_mb,
            snap.gpu.dedicated_vram_total_mb,
            snap.gpu.wddm_shared_committed_mb,
            snap.totals.monitor_self_ws_mb,
            snap.totals.antigravity_ide_ws_mb,
            snap.totals.antigravity_ide_procs,
        );
    }
}


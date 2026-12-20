use futures_util::StreamExt;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{Emitter, LogicalPosition, LogicalSize, Manager, Position, RunEvent, Size, State};

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[cfg(windows)]
mod win_job {
    use std::ffi::c_void;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *mut c_void, lp_name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            h_job: *mut c_void,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub struct KillOnCloseJob(*mut c_void);

    unsafe impl Send for KillOnCloseJob {}
    unsafe impl Sync for KillOnCloseJob {}

    impl KillOnCloseJob {
        pub fn create_and_assign(process_handle: *mut c_void) -> Option<Self> {
            unsafe {
                let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
                if job.is_null() {
                    return None;
                }
                let mut info = JobObjectExtendedLimitInformation::default();
                info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    &info as *const _ as *const c_void,
                    std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                );
                if ok == 0 {
                    CloseHandle(job);
                    return None;
                }
                if AssignProcessToJobObject(job, process_handle) == 0 {
                    CloseHandle(job);
                    return None;
                }
                Some(Self(job))
            }
        }
    }

    impl Drop for KillOnCloseJob {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
                self.0 = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(windows)]
mod win_hotkey {
    use std::ffi::c_void;
    use tauri::Emitter;

    const MOD_CONTROL: u32 = 0x0002;
    const MOD_SHIFT: u32 = 0x0004;
    const MOD_NOREPEAT: u32 = 0x4000;
    const VK_V: u32 = 0x56;
    const WM_HOTKEY: u32 = 0x0312;
    const HANDSFREE_HOTKEY_ID: i32 = 1;

    #[repr(C)]
    #[derive(Default)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct Msg {
        hwnd: *mut c_void,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        pt: Point,
        l_private: u32,
    }

    extern "system" {
        fn RegisterHotKey(h_wnd: *mut c_void, id: i32, fs_modifiers: u32, vk: u32) -> i32;
        fn UnregisterHotKey(h_wnd: *mut c_void, id: i32) -> i32;
        fn GetMessageW(lp_msg: *mut Msg, h_wnd: *mut c_void, w_msg_filter_min: u32, w_msg_filter_max: u32) -> i32;
    }

    /// Spawn a lightweight Win32 message thread listening globally for Ctrl+Shift+V.
    pub fn spawn_handsfree_hotkey_listener(app_handle: tauri::AppHandle) {
        std::thread::spawn(move || unsafe {
            let ok = RegisterHotKey(
                std::ptr::null_mut(),
                HANDSFREE_HOTKEY_ID,
                MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
                VK_V,
            );
            if ok == 0 {
                // Retry without MOD_NOREPEAT on older configurations if needed
                let ok2 = RegisterHotKey(
                    std::ptr::null_mut(),
                    HANDSFREE_HOTKEY_ID,
                    MOD_CONTROL | MOD_SHIFT,
                    VK_V,
                );
                if ok2 == 0 {
                    return;
                }
            }
            let mut msg = Msg::default();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                if msg.message == WM_HOTKEY && msg.w_param == (HANDSFREE_HOTKEY_ID as usize) {
                    let _ = app_handle.emit(
                        "cassandra://handsfree-shortcut",
                        serde_json::json!({ "shortcut": "Ctrl+Shift+V" }),
                    );
                }
            }
            let _ = UnregisterHotKey(std::ptr::null_mut(), HANDSFREE_HOTKEY_ID);
        });
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LauncherConfig {
    project_root: String,
    python_exe: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CoreReadyPayload {
    host: String,
    port: u16,
    pid: u32,
}

#[derive(Debug, Clone, Serialize)]
struct CoreBridgeStatus {
    connected: bool,
    starting: bool,
    port: Option<u16>,
    core_pid: Option<u32>,
    project_root: Option<String>,
    error: Option<String>,
}

struct CoreRuntimeInner {
    token: String,
    port: Option<u16>,
    core_pid: Option<u32>,
    project_root: Option<PathBuf>,
    starting: bool,
    error: Option<String>,
    child: Option<Child>,
    #[cfg(windows)]
    job_guard: Option<win_job::KillOnCloseJob>,
    shutting_down: bool,
}

#[derive(Clone)]
struct CoreBridgeState {
    inner: Arc<Mutex<CoreRuntimeInner>>,
    http: reqwest::Client,
}

impl CoreBridgeState {
    fn new() -> Self {
        let mut bytes = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut bytes);
        let token = hex::encode(bytes);
        let http = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .expect("failed to build loopback HTTP client");
        Self {
            inner: Arc::new(Mutex::new(CoreRuntimeInner {
                token,
                port: None,
                core_pid: None,
                project_root: None,
                starting: true,
                error: None,
                child: None,
                #[cfg(windows)]
                job_guard: None,
                shutting_down: false,
            })),
            http,
        }
    }

    fn status(&self) -> CoreBridgeStatus {
        let g = self.inner.lock().unwrap();
        CoreBridgeStatus {
            connected: g.port.is_some() && !g.shutting_down,
            starting: g.starting,
            port: g.port,
            core_pid: g.core_pid,
            project_root: g.project_root.as_ref().map(|p| p.display().to_string()),
            error: g.error.clone(),
        }
    }

    fn base_url_and_token(&self) -> Result<(String, String), String> {
        let g = self.inner.lock().unwrap();
        if let Some(err) = &g.error {
            return Err(err.clone());
        }
        match g.port {
            Some(port) => Ok((format!("http://127.0.0.1:{port}"), g.token.clone())),
            None => Err("CASSANDRA Core masih memulai layanan lokal...".to_string()),
        }
    }

    fn shutdown_sync(&self) {
        let (url_opt, token, mut child_opt, _job_opt) = {
            let mut g = self.inner.lock().unwrap();
            if g.shutting_down {
                return;
            }
            g.shutting_down = true;
            let url = g.port.map(|p| format!("http://127.0.0.1:{p}/v1/runtime/shutdown"));
            #[cfg(windows)]
            let j = g.job_guard.take();
            #[cfg(not(windows))]
            let j: Option<()> = None;
            (url, g.token.clone(), g.child.take(), j)
        };

        if let Some(url) = url_opt {
            // Fire authenticated graceful shutdown over loopback so llama-server & EmbeddingGemma unload cleanly
            let client = self.http.clone();
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build();
            if let Ok(rt) = rt {
                let _ = rt.block_on(async {
                    let _ = client
                        .post(&url)
                        .bearer_auth(&token)
                        .timeout(Duration::from_secs(4))
                        .json(&json!({}))
                        .send()
                        .await;
                });
            }
        }

        if let Some(ref mut child) = child_opt {
            // Wait up to 4.5s for orderly Python + llama-server exit
            for _ in 0..45 {
                if let Ok(Some(_)) = child.try_wait() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn is_valid_cassandra_root(p: &Path) -> bool {
    p.join("core").join("local_api_server.py").is_file()
}

fn resolve_cassandra_root() -> Result<(PathBuf, PathBuf), String> {
    // 1. Explicit env override
    if let Ok(env_root) = std::env::var("CASSANDRA_ROOT") {
        let cand = PathBuf::from(env_root.trim());
        if is_valid_cassandra_root(&cand) {
            return Ok((cand.clone(), resolve_python_exe(&cand, None)?));
        }
    }

    // 2. Launcher config next to exe or in %LOCALAPPDATA%\CASSANDRA\cassandra_launcher.json
    let mut cfg_candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            cfg_candidates.push(dir.join("cassandra_launcher.json"));
        }
    }
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        cfg_candidates.push(
            PathBuf::from(local_app)
                .join("CASSANDRA")
                .join("cassandra_launcher.json"),
        );
    }
    for cfg_path in cfg_candidates {
        if cfg_path.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
                if let Ok(parsed) = serde_json::from_str::<LauncherConfig>(&raw) {
                    let cand = PathBuf::from(parsed.project_root.trim());
                    if is_valid_cassandra_root(&cand) {
                        let py = resolve_python_exe(&cand, parsed.python_exe.as_deref())?;
                        return Ok((cand, py));
                    }
                }
            }
        }
    }

    // 3. Walk ancestors of current_exe and current_dir (dev & portable target/release)
    for start in [
        std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())),
        std::env::current_dir().ok(),
    ]
    .into_iter()
    .flatten()
    {
        let mut cur = Some(start.as_path());
        for _ in 0..8 {
            if let Some(dir) = cur {
                if is_valid_cassandra_root(dir) {
                    return Ok((dir.to_path_buf(), resolve_python_exe(dir, None)?));
                }
                cur = dir.parent();
            }
        }
    }

    // 4. Known workspace fallback
    let known = PathBuf::from(r"D:\Experiment Area\Project\CASSANDRA");
    if is_valid_cassandra_root(&known) {
        return Ok((known.clone(), resolve_python_exe(&known, None)?));
    }

    Err(
        "Direktori workspace CASSANDRA (core/local_api_server.py) tidak ditemukan. Pastikan cassandra_launcher.json atau variabel CASSANDRA_ROOT terpasang."
            .to_string(),
    )
}

fn resolve_python_exe(root: &Path, explicit: Option<&str>) -> Result<PathBuf, String> {
    if let Some(py) = explicit {
        let p = PathBuf::from(py);
        if p.is_file() {
            return Ok(p);
        }
    }
    let venv_py = root.join(".venv").join("Scripts").join("python.exe");
    if venv_py.is_file() {
        return Ok(venv_py);
    }
    let sdk_py = PathBuf::from(r"D:\Experiment Area\sdks\Python\Python313\python.exe");
    if sdk_py.is_file() {
        return Ok(sdk_py);
    }
    Err(format!(
        "Python virtual environment tidak ditemukan di {}.",
        venv_py.display()
    ))
}

fn spawn_core_backend(state: CoreBridgeState, app_handle: tauri::AppHandle) {
    std::thread::spawn(move || {
        let (root, py_exe) = match resolve_cassandra_root() {
            Ok(pair) => pair,
            Err(err) => {
                let mut g = state.inner.lock().unwrap();
                g.starting = false;
                g.error = Some(err.clone());
                let _ = app_handle.emit("cassandra://core-status", json!({ "error": err }));
                return;
            }
        };

        let token = {
            let mut g = state.inner.lock().unwrap();
            g.project_root = Some(root.clone());
            g.token.clone()
        };

        let api_script = root.join("core").join("local_api_server.py");
        let mut cmd = Command::new(&py_exe);
        cmd.arg(&api_script)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg("0")
            .current_dir(&root)
            .env("CASSANDRA_IPC_TOKEN", &token)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let msg = format!("Gagal menjalankan CASSANDRA Core Python ({}): {e}", py_exe.display());
                let mut g = state.inner.lock().unwrap();
                g.starting = false;
                g.error = Some(msg.clone());
                let _ = app_handle.emit("cassandra://core-status", json!({ "error": msg }));
                return;
            }
        };

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        #[cfg(windows)]
        let job_guard = win_job::KillOnCloseJob::create_and_assign(child.as_raw_handle() as *mut std::ffi::c_void);

        {
            let mut g = state.inner.lock().unwrap();
            g.child = Some(child);
            #[cfg(windows)]
            {
                g.job_guard = job_guard;
            }
        }

        // Drain stderr continuously in a daemon thread so pipes never deadlock
        let last_err_buf: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        if let Some(err_pipe) = stderr {
            let err_store = last_err_buf.clone();
            std::thread::spawn(move || {
                let reader = BufReader::new(err_pipe);
                for line in reader.lines().map_while(Result::ok) {
                    if let Ok(mut buf) = err_store.lock() {
                        buf.push(line);
                        if buf.len() > 24 {
                            let overflow = buf.len() - 24;
                            buf.drain(0..overflow);
                        }
                    }
                }
            });
        }

        let mut ready_info: Option<CoreReadyPayload> = None;
        if let Some(out_pipe) = stdout {
            let mut reader = BufReader::new(out_pipe);
            let mut line = String::new();
            while let Ok(n) = reader.read_line(&mut line) {
                if n == 0 {
                    break;
                }
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix("CASSANDRA_CORE_READY ") {
                    if let Ok(parsed) = serde_json::from_str::<CoreReadyPayload>(rest) {
                        ready_info = Some(parsed.clone());
                        {
                            let mut g = state.inner.lock().unwrap();
                            g.port = Some(parsed.port);
                            g.core_pid = Some(parsed.pid);
                            g.starting = false;
                            g.error = None;
                        }
                        // Register Tauri UI PID with CASSANDRA's RuntimeProcessRegistry
                        let reg_url = format!("http://127.0.0.1:{}/v1/runtime/register_ui", parsed.port);
                        let ui_pid = std::process::id();
                        let http = state.http.clone();
                        let tok = token.clone();
                        tauri::async_runtime::spawn(async move {
                            let _ = http
                                .post(&reg_url)
                                .bearer_auth(&tok)
                                .json(&json!({
                                    "pid": ui_pid,
                                    "label": "CASSANDRA Desktop UI (Tauri)"
                                }))
                                .send()
                                .await;
                        });
                        let _ = app_handle.emit("cassandra://core-status", json!({ "connected": true, "port": parsed.port }));
                        // Keep draining stdout in background
                        std::thread::spawn(move || {
                            let mut sink = String::new();
                            while let Ok(k) = reader.read_line(&mut sink) {
                                if k == 0 {
                                    break;
                                }
                                sink.clear();
                            }
                        });
                        break;
                    }
                }
                line.clear();
            }
        }

        if ready_info.is_none() {
            let tail = last_err_buf
                .lock()
                .map(|b| b.join("\n"))
                .unwrap_or_default();
            let msg = if tail.is_empty() {
                "CASSANDRA Core berhenti sebelum siap menerima koneksi lokal.".to_string()
            } else {
                format!("CASSANDRA Core gagal dimulai:\n{tail}")
            };
            let mut g = state.inner.lock().unwrap();
            if !g.shutting_down {
                g.starting = false;
                g.error = Some(msg.clone());
                let _ = app_handle.emit("cassandra://core-status", json!({ "error": msg }));
            }
        }
    });
}

#[tauri::command]
fn get_core_status(state: State<'_, CoreBridgeState>) -> CoreBridgeStatus {
    state.status()
}

#[tauri::command]
async fn api_request(
    state: State<'_, CoreBridgeState>,
    method: String,
    path: String,
    body: Option<Value>,
) -> Result<Value, String> {
    if !path.starts_with("/v1/") {
        return Err("IPC path tidak valid (harus dimulai dengan /v1/).".to_string());
    }
    let (base, token) = state.base_url_and_token()?;
    let url = format!("{base}{path}");
    let method_upper = method.to_uppercase();

    let req = match method_upper.as_str() {
        "GET" => state.http.get(&url),
        "POST" => state.http.post(&url).json(&body.unwrap_or_else(|| json!({}))),
        "PATCH" => state.http.patch(&url).json(&body.unwrap_or_else(|| json!({}))),
        "DELETE" => state.http.delete(&url),
        other => return Err(format!("HTTP method tidak didukung: {other}")),
    };

    let timeout_secs = if path.contains("/switch")
        || path.contains("/vision")
        || path.contains("/ingest")
        || path.contains("/research/")
        || path.contains("/voice/input")
    {
        180
    } else {
        30
    };

    let resp = req
        .bearer_auth(&token)
        .timeout(Duration::from_secs(timeout_secs))
        .send()
        .await
        .map_err(|e| format!("Gagal menghubungi CASSANDRA Core: {e}"))?;

    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("Gagal membaca respons Core: {e}"))?;

    let parsed: Value = serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text }));
    if !status.is_success() {
        let msg = parsed
            .get("message")
            .and_then(|v| v.as_str())
            .or_else(|| parsed.get("error").and_then(|v| v.as_str()))
            .unwrap_or("Permintaan ke CASSANDRA Core gagal.");
        return Err(format!("HTTP {} — {}", status.as_u16(), msg));
    }
    Ok(parsed)
}

#[tauri::command]
async fn chat_stream(
    window: tauri::Window,
    state: State<'_, CoreBridgeState>,
    payload: Value,
) -> Result<(), String> {
    let (base, token) = state.base_url_and_token()?;
    let url = format!("{base}/v1/chat/stream");

    let resp = state
        .http
        .post(&url)
        .bearer_auth(&token)
        .json(&payload)
        .timeout(Duration::from_secs(300))
        .send()
        .await
        .map_err(|e| format!("Koneksi stream chat gagal: {e}"))?;

    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        return Err(format!("HTTP {status}: {text}"));
    }

    let mut stream = resp.bytes_stream();
    let mut buffer = String::new();

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|e| format!("Stream terputus: {e}"))?;
        let text = String::from_utf8_lossy(&chunk);
        buffer.push_str(&text);

        // Parse complete SSE frames separated by "\n\n"
        while let Some(sep_idx) = buffer.find("\n\n") {
            let frame = buffer[..sep_idx].to_string();
            buffer.drain(..sep_idx + 2);

            let mut ev_name = "message".to_string();
            let mut data_lines: Vec<String> = Vec::new();
            for raw_line in frame.lines() {
                let line = raw_line.trim_end_matches('\r');
                if let Some(v) = line.strip_prefix("event:") {
                    ev_name = v.trim().to_string();
                } else if let Some(v) = line.strip_prefix("data:") {
                    data_lines.push(v.trim().to_string());
                }
            }
            if !data_lines.is_empty() {
                let data_str = data_lines.join("\n");
                let parsed: Value =
                    serde_json::from_str(&data_str).unwrap_or_else(|_| json!({ "raw": data_str }));
                let _ = window.emit(
                    "cassandra://chat-event",
                    json!({ "event": ev_name, "data": parsed }),
                );
            }
        }
    }

    Ok(())
}

#[derive(Debug, Clone, Serialize)]
struct WindowUiState {
    mode: String, // bubble | bubble_chat | panel | workspace
    pinned: bool,
}

struct WindowLayoutInner {
    mode: String,
    pinned: bool,
    last_bubble_pos: Option<(f64, f64)>,
}

#[derive(Clone)]
struct WindowLayoutState {
    inner: Arc<Mutex<WindowLayoutInner>>,
}

impl WindowLayoutState {
    fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(WindowLayoutInner {
                mode: "bubble".to_string(),
                pinned: true,
                last_bubble_pos: None,
            })),
        }
    }

    fn snapshot(&self) -> WindowUiState {
        let g = self.inner.lock().unwrap();
        WindowUiState {
            mode: g.mode.clone(),
            pinned: g.pinned,
        }
    }
}

fn position_bubble_bottom_right(window: &tauri::WebviewWindow) -> Option<(f64, f64)> {
    if let Ok(Some(mon)) = window.primary_monitor() {
        let sf = mon.scale_factor();
        let mw = mon.size().width as f64 / sf;
        let mh = mon.size().height as f64 / sf;
        let mx = mon.position().x as f64 / sf;
        let my = mon.position().y as f64 / sf;
        let x = (mx + mw - 112.0).max(mx + 16.0);
        let y = (my + mh - 156.0).max(my + 16.0);
        let _ = window.set_position(Position::Logical(LogicalPosition::new(x, y)));
        return Some((x, y));
    }
    None
}

#[tauri::command]
fn get_window_ui_state(layout: State<'_, WindowLayoutState>) -> WindowUiState {
    layout.snapshot()
}

#[tauri::command]
fn set_window_mode(
    window: tauri::WebviewWindow,
    layout: State<'_, WindowLayoutState>,
    mode: String,
) -> Result<WindowUiState, String> {
    let target = match mode.as_str() {
        "bubble" | "bubble_chat" | "panel" | "workspace" => mode,
        other => return Err(format!("Mode jendela tidak dikenal: {other}")),
    };

    let sf = window.scale_factor().unwrap_or(1.0);
    let cur_pos_logical = window
        .outer_position()
        .ok()
        .map(|p| (p.x as f64 / sf, p.y as f64 / sf));

    const BUBBLE_CHAT_W: f64 = 420.0;
    const BUBBLE_CHAT_H: f64 = 264.0;

    let (prev_mode, saved_bubble, mut pinned) = {
        let mut g = layout.inner.lock().unwrap();
        if g.mode == "bubble" {
            if let Some(pos) = cur_pos_logical {
                g.last_bubble_pos = Some(pos);
            }
        } else if g.mode == "bubble_chat" {
            if let Some((cx, cy)) = cur_pos_logical {
                // Keep orb anchor aligned to the right edge of the bubble_chat overlay
                g.last_bubble_pos = Some((cx + BUBBLE_CHAT_W - 88.0, cy));
            }
        }
        (g.mode.clone(), g.last_bubble_pos, g.pinned)
    };

    let mon_bounds = window
        .current_monitor()
        .ok()
        .flatten()
        .or_else(|| window.primary_monitor().ok().flatten())
        .map(|m| {
            let msf = m.scale_factor();
            (
                m.position().x as f64 / msf,
                m.position().y as f64 / msf,
                m.size().width as f64 / msf,
                m.size().height as f64 / msf,
            )
        });

    match target.as_str() {
        "bubble" => {
            pinned = true;
            let _ = window.set_resizable(false);
            let _ = window.set_min_size(Some(Size::Logical(LogicalSize::new(72.0, 72.0))));
            let _ = window.set_size(Size::Logical(LogicalSize::new(88.0, 88.0)));
            let _ = window.set_always_on_top(true);
            if let Some((bx, by)) = saved_bubble {
                let _ = window.set_position(Position::Logical(LogicalPosition::new(bx, by)));
            } else {
                let _ = position_bubble_bottom_right(&window);
            }
        }
        "bubble_chat" => {
            pinned = true;
            let _ = window.set_resizable(false);
            let _ = window.set_min_size(Some(Size::Logical(LogicalSize::new(320.0, 140.0))));
            let _ = window.set_size(Size::Logical(LogicalSize::new(BUBBLE_CHAT_W, BUBBLE_CHAT_H)));
            let _ = window.set_always_on_top(true);
            if let Some((mx, my, mw, mh)) = mon_bounds {
                let (anchor_x, anchor_y) = saved_bubble.unwrap_or((mx + mw - 112.0, my + mh - 156.0));
                let target_x = (anchor_x + 88.0 - BUBBLE_CHAT_W)
                    .clamp(mx + 12.0, (mx + mw - BUBBLE_CHAT_W - 12.0).max(mx + 12.0));
                let target_y = anchor_y.clamp(my + 12.0, (my + mh - BUBBLE_CHAT_H - 52.0).max(my + 12.0));
                let _ = window.set_position(Position::Logical(LogicalPosition::new(target_x, target_y)));
            }
        }
        "panel" => {
            if prev_mode == "workspace" {
                pinned = true;
            }
            let pw = 430.0;
            let ph = 680.0;
            let _ = window.set_min_size(Some(Size::Logical(LogicalSize::new(360.0, 520.0))));
            let _ = window.set_resizable(true);
            let _ = window.set_size(Size::Logical(LogicalSize::new(pw, ph)));
            let _ = window.set_always_on_top(pinned);
            if let Some((mx, my, mw, mh)) = mon_bounds {
                let (anchor_x, anchor_y) = saved_bubble.unwrap_or((mx + mw - 112.0, my + mh - 156.0));
                let target_x = (anchor_x + 88.0 - pw).clamp(mx + 16.0, (mx + mw - pw - 16.0).max(mx + 16.0));
                let target_y = (anchor_y + 88.0 - ph).clamp(my + 16.0, (my + mh - ph - 56.0).max(my + 16.0));
                let _ = window.set_position(Position::Logical(LogicalPosition::new(target_x, target_y)));
            }
        }
        "workspace" => {
            pinned = false;
            let ww = 1220.0;
            let wh = 820.0;
            let _ = window.set_min_size(Some(Size::Logical(LogicalSize::new(900.0, 620.0))));
            let _ = window.set_resizable(true);
            let _ = window.set_size(Size::Logical(LogicalSize::new(ww, wh)));
            let _ = window.set_always_on_top(false);
            let _ = window.center();
        }
        _ => {}
    }

    {
        let mut g = layout.inner.lock().unwrap();
        g.mode = target;
        g.pinned = pinned;
    }
    Ok(layout.snapshot())
}

#[tauri::command]
fn set_always_on_top(
    window: tauri::WebviewWindow,
    layout: State<'_, WindowLayoutState>,
    pinned: bool,
) -> Result<WindowUiState, String> {
    window
        .set_always_on_top(pinned)
        .map_err(|e| format!("Gagal mengubah Always-on-Top: {e}"))?;
    {
        let mut g = layout.inner.lock().unwrap();
        g.pinned = pinned;
    }
    Ok(layout.snapshot())
}

#[tauri::command]
fn start_window_drag(window: tauri::WebviewWindow) -> Result<(), String> {
    window
        .start_dragging()
        .map_err(|e| format!("Gagal menggeser jendela: {e}"))
}

#[tauri::command]
fn minimize_window(window: tauri::WebviewWindow) -> Result<(), String> {
    window
        .minimize()
        .map_err(|e| format!("Gagal minimize: {e}"))
}

#[tauri::command]
fn close_window(window: tauri::WebviewWindow) -> Result<(), String> {
    window
        .close()
        .map_err(|e| format!("Gagal menutup jendela: {e}"))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let bridge = CoreBridgeState::new();
    let layout = WindowLayoutState::new();
    let bridge_for_setup = bridge.clone();
    let bridge_for_exit = bridge.clone();
    let layout_for_setup = layout.clone();

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(bridge)
        .manage(layout)
        .invoke_handler(tauri::generate_handler![
            get_core_status,
            api_request,
            chat_stream,
            get_window_ui_state,
            set_window_mode,
            set_always_on_top,
            start_window_drag,
            minimize_window,
            close_window
        ])
        .setup(move |app| {
            if let Some(win) = app.get_webview_window("main") {
                if let Some(pos) = position_bubble_bottom_right(&win) {
                    if let Ok(mut g) = layout_for_setup.inner.lock() {
                        g.last_bubble_pos = Some(pos);
                    }
                }
            }
            #[cfg(windows)]
            win_hotkey::spawn_handsfree_hotkey_listener(app.handle().clone());
            spawn_core_backend(bridge_for_setup.clone(), app.handle().clone());
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building CASSANDRA Desktop application");

    app.run(move |_app_handle, event| match event {
        RunEvent::ExitRequested { .. } | RunEvent::Exit => {
            bridge_for_exit.shutdown_sync();
        }
        _ => {}
    });
}

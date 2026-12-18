mod monitor;

use monitor::{
    spawn_sampler_thread, HistoryPoint, MonitorEngine, SharedMonitor, TelemetrySnapshot,
};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tauri::State;

#[tauri::command]
fn get_snapshot(state: State<'_, SharedMonitor>) -> TelemetrySnapshot {
    let mut eng = state.lock().unwrap();
    if let Some(snap) = eng.latest_snapshot() {
        snap
    } else {
        eng.sample_once()
    }
}

#[tauri::command]
fn get_history(state: State<'_, SharedMonitor>, window_secs: u64) -> Vec<HistoryPoint> {
    let eng = state.lock().unwrap();
    eng.history_slice(window_secs.clamp(60, 1800))
}

#[tauri::command]
fn set_sampling_interval(state: State<'_, SharedMonitor>, interval_ms: u64) -> u64 {
    let mut eng = state.lock().unwrap();
    eng.set_interval_ms(interval_ms);
    eng.interval_ms()
}

#[tauri::command]
fn set_jsonl_logging(state: State<'_, SharedMonitor>, enabled: bool) -> bool {
    let mut eng = state.lock().unwrap();
    eng.set_jsonl_logging(enabled);
    enabled
}

#[tauri::command]
fn export_telemetry(
    state: State<'_, SharedMonitor>,
    format: String,
    file_path: String,
) -> Result<usize, String> {
    let eng = state.lock().unwrap();
    eng.export_history(&format, &PathBuf::from(file_path))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let engine: SharedMonitor = Arc::new(Mutex::new(MonitorEngine::new()));
    // Collect initial sample synchronously so first render is instant
    {
        let mut g = engine.lock().unwrap();
        let _ = g.sample_once();
    }
    spawn_sampler_thread(engine.clone());

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(engine)
        .invoke_handler(tauri::generate_handler![
            get_snapshot,
            get_history,
            set_sampling_interval,
            set_jsonl_logging,
            export_telemetry
        ])
        .run(tauri::generate_context!())
        .expect("error while running CASSANDRA Resource Monitor");
}

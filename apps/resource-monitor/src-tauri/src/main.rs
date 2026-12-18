#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    cassandra_resource_monitor_lib::run()
}

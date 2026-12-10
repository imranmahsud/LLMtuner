use serde::{Deserialize, Serialize};
use std::mem::{size_of, zeroed};
use windows_sys::Win32::Foundation::{CloseHandle, SetHandleInformation, HANDLE, HANDLE_FLAG_INHERIT};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, OpenProcess, ProcessPowerThrottling, SetPriorityClass,
    SetProcessInformation, HIGH_PRIORITY_CLASS, PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
    PROCESS_POWER_THROTTLING_STATE, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
    PROCESS_SET_INFORMATION, PROCESS_TERMINATE, PROCESS_QUERY_LIMITED_INFORMATION,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SystemMemoryStats {
    pub os_total_gib: f64,
    pub os_free_gib: f64,
    pub os_used_percent: u32,
    pub uma_vram_dedicated_gib: f64,
    pub uma_vram_shared_gib: f64,
    pub physical_total_gib: f64,
}

pub fn query_memory_stats() -> SystemMemoryStats {
    unsafe {
        let mut mem: MEMORYSTATUSEX = zeroed();
        mem.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut mem) != 0 {
            let gib = 1024.0 * 1024.0 * 1024.0;
            let os_tot = (mem.ullTotalPhys as f64) / gib;
            let os_free = (mem.ullAvailPhys as f64) / gib;
            // Round up to nearest standard physical RAM tier (8, 16, 24, 32, 48, 64, 96, 128)
            let tiers = [8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0];
            let phys_tot = tiers
                .iter()
                .copied()
                .find(|&t| t >= os_tot - 0.1)
                .unwrap_or((os_tot.ceil()).max(8.0));
            let dedicated_uma = ((phys_tot - os_tot).max(0.25) * 100.0).round() / 100.0;
            let shared_uma = ((os_tot * 0.50) * 100.0).round() / 100.0;
            SystemMemoryStats {
                os_total_gib: (os_tot * 100.0).round() / 100.0,
                os_free_gib: (os_free * 100.0).round() / 100.0,
                os_used_percent: mem.dwMemoryLoad,
                uma_vram_dedicated_gib: dedicated_uma,
                uma_vram_shared_gib: shared_uma,
                physical_total_gib: phys_tot,
            }
        } else {
            SystemMemoryStats {
                os_total_gib: 23.83,
                os_free_gib: 16.0,
                os_used_percent: 32,
                uma_vram_dedicated_gib: 7.75,
                uma_vram_shared_gib: 11.66,
                physical_total_gib: 32.0,
            }
        }
    }
}

unsafe fn disable_eco_qos_on_handle(handle: HANDLE) {
    let state = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: 0,
    };
    let _ = SetProcessInformation(
        handle,
        ProcessPowerThrottling,
        &state as *const _ as *const _,
        size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
    );
}

pub fn tune_current_process() {
    unsafe {
        let cur = GetCurrentProcess();
        let _ = SetPriorityClass(cur, HIGH_PRIORITY_CLASS);
        disable_eco_qos_on_handle(cur);
    }
}

pub fn make_socket_non_inheritable(raw_sock: u64) {
    unsafe {
        let _ = SetHandleInformation(raw_sock as HANDLE, HANDLE_FLAG_INHERIT, 0);
    }
}

pub struct ProcessJobGuard {
    job: HANDLE,
}

unsafe impl Send for ProcessJobGuard {}
unsafe impl Sync for ProcessJobGuard {}

impl ProcessJobGuard {
    pub fn new() -> Option<Self> {
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const _,
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                CloseHandle(job);
                return None;
            }
            Some(Self { job })
        }
    }

    pub fn tune_and_attach_pid(&self, pid: u32) {
        unsafe {
            let access =
                PROCESS_SET_INFORMATION | PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION;
            let h = OpenProcess(access, 0, pid);
            if !h.is_null() {
                let _ = SetPriorityClass(h, HIGH_PRIORITY_CLASS);
                disable_eco_qos_on_handle(h);
                let _ = AssignProcessToJobObject(self.job, h);
                CloseHandle(h);
            }
        }
    }
}

impl Drop for ProcessJobGuard {
    fn drop(&mut self) {
        unsafe {
            if !self.job.is_null() {
                CloseHandle(self.job);
            }
        }
    }
}

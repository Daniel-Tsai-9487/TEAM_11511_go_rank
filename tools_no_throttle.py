"""讓本專案的背景行程不被 Windows 的背景省電限速（EcoQoS）拖慢。

11/17 凌晨發現：電源模式為「平衡」、使用者離開時，Windows 會把沒有視窗的背景行程降到低速，
純 CPU 計算在幾秒內從每秒約 1,000 輪掉到約 60 輪，KataGo 主幹抽取因此只剩預估的四分之一。
行程可以替自己（或同一使用者的其他行程）聲明「不要省電限速」（SetProcessInformation 的 ProcessPowerThrottling），
只影響該行程，不改系統的電源設定。

用法：
  在程式裡：from tools_no_throttle import no_throttle; no_throttle()           # 本行程
  從外部：python tools_no_throttle.py <關鍵字 ...>                             # 命令列含任一關鍵字的 python 行程
"""
import ctypes
import sys

if sys.platform == "win32":  # 其他系統上 no_throttle() 直接回傳 False，不需要這些型別
    from ctypes import wintypes

    class _PPT(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]


def _set(handle):
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.SetProcessInformation.restype = wintypes.BOOL
    s = _PPT(1, 0x1, 0)  # PROCESS_POWER_THROTTLING_EXECUTION_SPEED：ControlMask 打開、StateMask 0 = 不限速
    return bool(k.SetProcessInformation(handle, 4, ctypes.byref(s), ctypes.sizeof(s))), ctypes.get_last_error()


def no_throttle():
    """本行程不要省電限速；不是 Windows 或失敗時安靜略過。"""
    if sys.platform != "win32":
        return False
    try:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        return _set(k.GetCurrentProcess())[0]
    except Exception:  # noqa: BLE001  只是加速用，失敗不影響結果
        return False


def no_throttle_pid(pid):
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.OpenProcess.restype = wintypes.HANDLE
    h = k.OpenProcess(0x0200, False, pid)  # PROCESS_SET_INFORMATION
    if not h:
        return False, ctypes.get_last_error()
    try:
        return _set(h)
    finally:
        k.CloseHandle(h)


if __name__ == "__main__":
    import subprocess
    sys.stdout.reconfigure(encoding="utf-8")
    words = sys.argv[1:]
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' } | "
                          "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    for line in out.splitlines():
        if "\t" not in line:
            continue
        pid, cmd = line.split("\t", 1)
        if any(w in cmd for w in words):
            print(pid, no_throttle_pid(int(pid)), cmd[:90])

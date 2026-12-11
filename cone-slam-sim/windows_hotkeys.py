import ctypes
from contextlib import ExitStack, contextmanager, suppress
from ctypes import wintypes
from threading import Thread


RECORDING_KEYS = {0x76: 'F7', 0x78: 'F9'}
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001


@contextmanager
def recording_hotkeys():
    # Register and poll on the same thread because no window owns the hotkeys.
    user32 = ctypes.WinDLL('user32', use_last_error=True)
    user32.RegisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT)
    user32.UnregisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int)
    user32.PeekMessageW.argtypes = (
        ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT,
    )
    message = wintypes.MSG()

    def poll_key():
        if user32.PeekMessageW(ctypes.byref(message), None, WM_HOTKEY, WM_HOTKEY, PM_REMOVE):
            return RECORDING_KEYS.get(message.wParam)
        return None

    with ExitStack() as registered:
        for virtual_key, name in RECORDING_KEYS.items():
            if not user32.RegisterHotKey(None, virtual_key, MOD_NOREPEAT, virtual_key):
                error = ctypes.WinError(ctypes.get_last_error())
                raise SystemExit(f'Could not register {name} for FSDS recording. {error}')
            registered.callback(user32.UnregisterHotKey, None, virtual_key)
        yield poll_key


def play_tone(event):
    import winsound

    frequency = {'start': 880, 'save': 1175, 'cancel': 330, 'reset': 520}[event]

    def beep():
        with suppress(RuntimeError):
            winsound.Beep(frequency, 140)

    Thread(target=beep, daemon=True).start()

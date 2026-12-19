# Inspecting the App on This Machine

Notes from a visual inspection of the GTK4 app in the current KDE Wayland session.
These are machine-specific practices, not a replacement for the unit tests.

## 1. Use a disposable configuration

Always point the app at a throwaway config directory so profiles, restored settings,
and API-key metadata cannot touch your real setup:

```bash
cfg=$(mktemp -d)
XDG_CONFIG_HOME="$cfg" python3 -m llm_model_tester
```

Use fake keys and seeded state for visual checks. Avoid real endpoints, real keys,
and triggering the fingerprint-library update.

For a local debug profile, seed `$XDG_CONFIG_HOME/llm-model-tester/profiles.json`
and `config.json` (mode 600) before launch. Point the profile at a throwaway local
endpoint such as `tests/mock_server.py`, and pick `"test_type": "latency"` in
`config.json` so the first screen is Speed comparison instead of requiring an API
key. The stock mock server serves `/v1/models` without auth but requires
`Authorization: Bearer test-key` for `/v1/chat/completions`; either use a throwaway
mock that accepts any/no auth or avoid entering a key when Secret Service should
stay untouched.

## 2. Check for a single-instance process first

The app uses the fixed application ID `com.devbulk.LlmModelTester`. If an instance
is already running, a second `python3 -m llm_model_tester` exits with status 0 and
prints nothing — it does not open a window.

```bash
pgrep -af 'python3 -m llm_model_tester'
pkill -f '^python3 -m llm_model_tester$'
```

For a temporary state harness, give `Gtk.Application` a unique `application_id` so it
cannot collide with the real app.

## 3. Run on X11 inside the Wayland session

The current session is KWin Wayland with Xwayland on `DISPLAY=:1`. The Xauthority
path changes per session; read it from the Xwayland process rather than hard-coding:

```bash
pgrep -af Xwayland
# Example: -auth /run/user/1000/xauth_lnXnyY
```

Launch for inspection with Wayland disabled for the toolkit:

```bash
env -u WAYLAND_DISPLAY GDK_BACKEND=x11 \
  DISPLAY=:1 XAUTHORITY=/run/user/1000/xauth_lnXnyY \
  XDG_CONFIG_HOME="$cfg" \
  python3 -m llm_model_tester &
```

Do not diagnose a launch with `timeout 5 python3 -m llm_model_tester` in the
foreground: a running single-instance app makes it exit 0 immediately, and a
successful GUI run blocks until closed.

GTK can render on this X11 display. Standalone `Gdk.Display.get_default()` calls
return `None` until `Gtk.init()` (or a `Gtk.Application`) has initialized GTK.

## 4. The window may open behind the terminal

Wayland focus-stealing prevention often leaves the terminal on top. There is no
`xdotool`/`wmctrl`, so list X11 windows and raise the app with `libX11` through
Python `ctypes` (`XQueryTree`/`XFetchName` to find `"LLM Model Tester"`, then
`XRaiseWindow` + `XFlush`). Dialogs have their own titles, such as
`"Review current setup"`, `"Close LLM Model Tester?"`, and the delete
confirmation is a native alert dialog.

Only call `XSetInputFocus` on viewable windows; calling it on an unmapped or
non-viewable window produces `BadMatch`. Use `XGetGeometry` and
`XTranslateCoordinates` if you need the window's screen rectangle.

Clicking an inactive app window can consume the first click just to activate it.
Raise the main window, click, and verify the result; click again if the first
click only focused the window. Once a modal dialog is open and active, click its
buttons directly without raising the main window first, since raising the main
window can steal focus and make the first dialog click only re-activate the
dialog.

## 5. Take screenshots through KWin, not the X11 root

What did **not** work:

- `magick import -window root` / `import -screen` hung or failed.
- `ffmpeg -f x11grab` captured a black X11 root window, because Xwayland is
  rootless and the compositor owns the desktop.

What worked: KWin's ScreenShot2 D-Bus API on the session bus, using a Unix file
descriptor. `CaptureWorkspace` returns the composited desktop (including any
overlapping terminal); it writes a raw BGRA frame, not a PNG. Capture it, convert
with ImageMagick, and resize before viewing:

```python
# /tmp/kwin_shot.py <outfile>
import os, sys
from gi.repository import Gio, GLib

out = sys.argv[1]
bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
fd_list = Gio.UnixFDList.new()
idx = fd_list.append(fd)
os.close(fd)
params = GLib.Variant('(a{sv}h)', ({'include-cursor': GLib.Variant('b', False)}, idx))
bus.call_with_unix_fd_list_sync(
    'org.kde.KWin', '/org/kde/KWin/ScreenShot2', 'org.kde.KWin.ScreenShot2',
    'CaptureWorkspace', params, None, Gio.DBusCallFlags.NONE, 5000, fd_list, None,
)
```

```bash
python3 /tmp/kwin_shot.py /tmp/raw-frame
# Desktop is 1920x1080; raw BGRA is 1920*1080*4 = 8294400 bytes.
magick -size 1920x1080 -depth 8 bgra:/tmp/raw-frame -resize 1400x /tmp/shot.png
rm /tmp/raw-frame
```

Resize screenshots before opening them; the full raw frame is too large to read
directly. The default window is about 1000x760 logical pixels (1046x806 including
frame in this session).

## 6. Drive the real UI with pointer events

Synthetic pointer input works once KDE's **Remote Control** prompt (`python3 is
asking to control input devices`) is allowed. Before Allow, `XTestFakeButtonEvent`
and `XSendEvent` return success but GTK never receives the clicks.

Use `XWarpPointer` to move the pointer; `XTestFakeMotionEvent` and relative motion
did not move it under Xwayland. Then press and release button 1 with
`XTestFakeButtonEvent` and `XSync`, with short delays. Button 4/5 scrolls with the
wheel. This works for buttons, checkboxes, expanders, tabs, combo popup options,
the window Close button, and dialog buttons. Set `ctypes` `argtypes`/`restype` for
points/display values, or Xlib calls can crash on truncated 64-bit pointers.

```python
# /tmp/xclick.py <screen-x> <screen-y>
import ctypes, sys, time
X = ctypes.CDLL("libX11.so.6")
T = ctypes.CDLL("libXtst.so.6")
X.XOpenDisplay.argtypes = [ctypes.c_char_p]
X.XOpenDisplay.restype = ctypes.c_void_p
X.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
X.XDefaultRootWindow.restype = ctypes.c_ulong
X.XWarpPointer.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong,
                           ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint,
                           ctypes.c_int, ctypes.c_int]
X.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
T.XTestFakeButtonEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int,
                                   ctypes.c_ulong]
d = X.XOpenDisplay(None)
root = X.XDefaultRootWindow(d)
x, y = map(int, sys.argv[1:3])
X.XWarpPointer(d, 0, root, 0, 0, 0, 0, x, y)
X.XSync(d, 0); time.sleep(0.15)
T.XTestFakeButtonEvent(d, 1, 1, 0); X.XSync(d, 0); time.sleep(0.06)
T.XTestFakeButtonEvent(d, 1, 0, 0); X.XSync(d, 0); time.sleep(0.15)
```

Click coordinates are root-screen pixels relative to the window rectangle from
`XGetGeometry`/`XTranslateCoordinates` (not the resized screenshot). Do not trust
eyeballed coordinates from a resized screenshot; crop the raw 1920x1080 frame or
overlay a grid with screen-coordinate labels before clicking. Re-query the window
origin each session.

AT-SPI is a useful fallback and for assertions: `Atspi.Action` can invoke buttons
and tabs, and `Selection` can select result rows. However GTK4 on X11 reports
zero component extents, and combo popup items only expose `listitem.scroll-to`, so
real pointer clicks are still needed to choose dropdown options. AT-SPI keyboard
and mouse event synthesis calls can return `True` without visibly driving the app.

## 7. Seed states with a throwaway harness

For deterministic states, write a temporary Python script that starts a
`Gtk.Application` with a unique ID, creates `MainWindow`, and sets widget state
directly through its attributes/methods, then present it:

- Task: `_test_type.set_selected(0|1)` and `_on_test_type_selected(...)`
- Connection: set `_base_entry`, `_key_entry`; call `_show_key_status()`,
  `_refresh_connection_summary()`, `_set_connection_status(...)`, and toggle
  `_connection_expander` / `_advanced_connection`
- Models: `_rebuild_models([...])`, `_model_checkboxes[i].set_active(True)`,
  `_search.set_text(...)`, `_apply_model_filter()`, `_update_controls()`
- Library: set `_bank_installed = InstalledBank(...)`, `_bank_status_message`,
  `_bank_progress`, then `_refresh_bank_status()`; cancel `_bank_check_source` if
  the real startup check would overwrite the seeded state
- Dialogs: `_on_delete(self._delete_button)`; for `Review current setup`, seed
  `_snapshots[...]` and call `_open_replacement(...)`
- Footer/states: call `_update_controls()` after mutations; set
  `keys_loaded = True` when testing readiness without waiting on Secret Service

Delete the harness script afterward. Do not add inspection-only code or state to
the app itself.

## 8. Clean up and verify carefully

- Launch from the project directory; `python3 -m llm_model_tester` fails with
  `No module named llm_model_tester` from another working directory.
- Keep the app and any temporary mock server in tracked background jobs; kill both
  when done so the app does not block the next launch through the single-instance ID.
- Remove temporary configs, mock servers, harnesses, and screenshots after the inspection.
- Visual inspection proves rendering and layout only. Use the app's tests for logic
  (`python3 -m unittest ...`); GTK tests need a display, and isolated config/loopback
  env vars are described in `README.md`.

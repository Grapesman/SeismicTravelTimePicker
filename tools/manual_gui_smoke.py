"""Manual/headless Tk integration smoke for a real SEG-Y.

Usage on Linux:  xvfb-run -a python tools/manual_gui_smoke.py /path/to/shot.sgy
On Windows/macOS: python tools/manual_gui_smoke.py /path/to/shot.sgy
Does NOT alter the source SEG-Y file.
"""
from __future__ import annotations

import sys
import shutil
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from matplotlib.backend_bases import MouseEvent
from seismic_picker.gui import PickerApp
from seismic_picker.waves import WaveType


def mouse(canvas, kind, x, y, button=1):
    return MouseEvent(kind, canvas, x=x, y=y, button=button)


def run(source: str):
    app = PickerApp()
    app.geometry('1550x930')
    app.update_idletasks()
    try:
        assert app.load_file(source)
        app.auto_interp_var.set(False)
        app.phase_warning_var.set(False)
        app.state_model.set_pick(3, 120)
        app.state_model.set_pick(4, 125)
        app._changes('GUI smoke')
        path = Path(source).resolve()
        assert len(app._hodo_series) == 1

        # Clicking an EXISTING seismic pick selects that exact (file,wave,trace).
        app.canvas.draw()
        r = app.record
        i, s = 3, 120
        xx = float(app.display_x[i, s])
        yy = r.time_ms(i, s)
        px, py = app.ax.transData.transform((xx, yy))
        app.on_click(mouse(app.canvas, 'button_press_event', px, py))
        assert app._selected_pick == (path, '0', i)
        app.on_release(mouse(app.canvas, 'button_release_event', px, py))
        app.on_motion(mouse(app.canvas, 'motion_notify_event', px, py))
        assert 'ПИК' in app.seismic_coord_var.get()
        assert 'Wave=0' in app.seismic_coord_var.get()
        app.canvas.draw()
        app.hodo_mini_canvas.draw()
        app.hodo_full_canvas.draw()
        assert app._selected_pick == (path, '0', i)

        # Middle button pans HORIZONTALLY while keeping time limits unchanged.
        px, py = app.ax.transData.transform((float(r.receiver_x[20]), 150.0))
        before_x, before_y = app.ax.get_xlim(), app.ax.get_ylim()
        app.on_click(mouse(app.canvas, 'button_press_event', px, py, button=2))
        assert app._pan_button == 2
        app.on_motion(mouse(app.canvas, 'motion_notify_event', px+80, py, button=2))
        assert app.ax.get_xlim() != before_x
        assert app.ax.get_ylim() == before_y
        app.on_release(mouse(app.canvas, 'button_release_event', px+80, py, button=2))
        assert app._pan_origin is None

        # Click in MINI hodograph: selected point must be the same.
        app.hodo_mini_canvas.draw()
        app._select_pick(path,'0',4)
        app.hodo_mini_canvas.draw()
        px, py = app.hodo_mini_ax.transData.transform((r.receiver_x[3], r.time_ms(3,120)))
        app.hodo_motion(mouse(app.hodo_mini_canvas,'motion_notify_event',px,py),
                        app.hodo_mini_canvas,app.hodo_mini_ax)
        assert 'ПИК' in app.hodo_mini_coord_var.get()
        app.hodo_press(mouse(app.hodo_mini_canvas,'button_press_event',px,py),
                       app.hodo_mini_canvas,app.hodo_mini_ax)
        app.hodo_release(mouse(app.hodo_mini_canvas,'button_release_event',px,py),
                         app.hodo_mini_canvas,app.hodo_mini_ax)
        assert app._selected_pick == (path,'0',3)

        # Separate result table and direct sample-accurate time edit.
        app.show_results()
        assert app.result_window.winfo_exists()
        assert app._edit_pick_time('0',3,41.25)
        assert app.record.time_ms(3,app.state_model.picks[3]) == 41.25
        app.undo()
        assert app.record.time_ms(3,app.state_model.picks[3]) == 30.0

        # Multi-wave selection must not confuse two points at the same receiver.
        app.sessions.wave_types['P'] = WaveType(code='P', name='Продольная')
        app.switch_wave('P')
        app.state_model.set_pick(3,140)
        app._changes('Wave P test')
        app._select_pick(path,'P',3)
        assert app._selected_pick == (path,'P',3)
        app.switch_wave('0')
        assert app.state_model.picks[3] == 120

        # A detached results window is safely destroyed when another SEG-Y
        # becomes active. This exercised the reported intermittent GUI route.
        with tempfile.TemporaryDirectory(prefix='pe-smoke-') as tmp:
            second=Path(tmp)/'another.sgy'
            shutil.copyfile(source,second)
            app.sessions.add([second])
            app.show_results()
            assert app.result_window.winfo_exists()
            assert app.activate_file(second)
            assert app.result_window is None
            assert app.activate_file(path)
            assert app.state_model.picks[3] == 120

        # User-defined colours, invert, repeat; neither changes the saved picks.
        original=app.sessions.display_palette.copy()
        app.reverse_signal_palette()
        assert app.sessions.display_palette['positive'] == original['negative']
        app.reverse_signal_palette()
        assert app.sessions.display_palette == original
        assert app.state_model.picks[3] == 120

        print('GUI INTEGRATION PASSED: SEG-Y, pick selection, hodographs, middle pan,')
        print('results, precise time editing + undo, multiple waves, palette inversion')
    finally:
        app.unsaved_changes = False
        for session in app.sessions.entries.values():
            session.dirty = False
        app.destroy()


if __name__ == '__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Usage: python tools/manual_gui_smoke.py /path/to/shot.sgy')
    run(sys.argv[1])

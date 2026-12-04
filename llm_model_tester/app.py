from __future__ import annotations

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk  # noqa: E402

from .window import MainWindow  # noqa: E402

APPLICATION_ID = "com.devbulk.LlmModelTester"


class LlmModelTesterApplication(Gtk.Application):
    def __init__(self) -> None:
        super().__init__(application_id=APPLICATION_ID)

    def do_activate(self) -> None:
        window = self.get_active_window()
        if window is None:
            window = MainWindow(application=self)
        window.present()


def main() -> None:
    LlmModelTesterApplication().run(None)

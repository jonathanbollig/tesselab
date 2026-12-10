"""
Dialogs: linking an input to another analysis, the command palette, the list of modules, choosing the procedures,
what to do with unsaved changes before closing.
"""
import os

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from tesselab.analysis import Analysis, Source


class LinkDialog(QtWidgets.QDialog):
    """Choose an output of another analysis as an input (a live link). files: the analysis files to offer (the open
    analyses and the saved ones the explorer lists)."""

    def __init__(self, card, files, analysis, engine):
        super().__init__(card)
        self.setWindowTitle("Link to another analysis")
        self.analysis, self.engine, self.source = analysis, engine, None
        layout = QtWidgets.QFormLayout(self)
        self.files = QtWidgets.QComboBox()
        self.instances = QtWidgets.QComboBox()
        self.outputs = QtWidgets.QComboBox()
        layout.addRow(QtWidgets.QLabel("The input always uses the current result of the other analysis; when it "
                                       "changes, this analysis shows a warning until it is saved again.",
                                       wordWrap=True, objectName="hint"))
        layout.addRow("Analysis", self.files)
        layout.addRow("Node", self.instances)
        layout.addRow("Output", self.outputs)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok |
                                             QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        self.others = {}
        for path in files:
            if analysis.path and os.path.abspath(path) == os.path.abspath(analysis.path):
                continue
            try:
                other = engine.open.get(os.path.abspath(path)) or Analysis.load(path, engine.registry)
            except Exception:
                continue
            self.others[path] = other
            self.files.addItem(other.label, path)
        self.files.currentIndexChanged.connect(self._fill_instances)
        self.instances.currentIndexChanged.connect(self._fill_outputs)
        self._fill_instances()

    def _fill_instances(self):
        self.instances.clear()
        other = self.others.get(self.files.currentData())
        if other is None:
            return
        for name, entry in other.nodes.items():
            try:
                cls = self.engine.registry.node_class(entry["node"])
                text = f"{cls.name} ({name})"
            except Exception:
                text = name
            self.instances.addItem(text, name)

    def _fill_outputs(self):
        self.outputs.clear()
        other = self.others.get(self.files.currentData())
        name = self.instances.currentData()
        if other is None or name is None:
            return
        try:
            cls = self.engine.registry.node_class(other.nodes[name]["node"])
            for output in cls.output_names():
                self.outputs.addItem(output, output)
        except Exception:
            pass

    def _accept(self):
        path, name, output = self.files.currentData(), self.instances.currentData(), self.outputs.currentData()
        if path and name and output:
            self.source = Source(name, output, self.engine.link_path(self.analysis, path))
            self.accept()


class CommandPalette(QtWidgets.QDialog):
    """Every command of the menus, found by typing part of its name (Ctrl+Shift+P)."""

    def __init__(self, window, actions):
        super().__init__(window, Qt.WindowType.Popup)
        self.actions = [a for a in actions if a.text() and not a.isSeparator() and not a.menu()]
        self.resize(520, 380)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)  # the frame inside has round corners
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        frame = QtWidgets.QFrame(objectName="palette")
        outer.addWidget(frame)
        layout = QtWidgets.QVBoxLayout(frame)
        self.filter = QtWidgets.QLineEdit(placeholderText="Type a command …")
        self.list = QtWidgets.QListWidget()
        layout.addWidget(self.filter)
        layout.addWidget(self.list)
        self.filter.textChanged.connect(self._fill)
        self.filter.returnPressed.connect(self._run)
        self.list.itemActivated.connect(lambda item: self._run())
        self._fill("")
        geometry = window.geometry()
        self.move(geometry.center().x() - 260, geometry.top() + 80)

    def _fill(self, text):
        self.list.clear()
        words = text.lower().split()
        for action in self.actions:
            name = action.text().replace("&", "")
            if all(w in name.lower() for w in words) and action.isEnabled():
                item = QtWidgets.QListWidgetItem(name + (f"    {action.shortcut().toString()}"
                                                         if not action.shortcut().isEmpty() else ""))
                item.setData(Qt.ItemDataRole.UserRole, action)
                self.list.addItem(item)
        self.list.setCurrentRow(0)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            self.list.keyPressEvent(event)
        else:
            super().keyPressEvent(event)

    def _run(self):
        item = self.list.currentItem()
        if item is not None:
            action = item.data(Qt.ItemDataRole.UserRole)
            self.close()
            action.trigger()


class ModulesDialog(QtWidgets.QDialog):
    """The modules Tesselab found: where, which version, which nodes, and why one cannot be used."""

    def __init__(self, window, registry):
        super().__init__(window)
        self.setWindowTitle("Modules")
        self.resize(760, 480)
        layout = QtWidgets.QVBoxLayout(self)
        tree = QtWidgets.QTreeWidget()
        tree.setHeaderLabels(["Module / node", "Version", "From", "Notes"])
        tree.setColumnWidth(0, 300)
        for module in sorted(registry.modules.values(), key=lambda m: m.name):
            item = QtWidgets.QTreeWidgetItem([module.name, module.version, module.source,
                                              "; ".join(module.problems) or module.description])
            item.setToolTip(0, module.folder)
            item.setToolTip(3, "; ".join(module.problems) or module.description)
            for node in module.nodes.values():
                QtWidgets.QTreeWidgetItem(item, [node.id, "", "", node.class_spec])
            for procedure in module.procedures.values():
                QtWidgets.QTreeWidgetItem(item, [f"procedure: {procedure.name}", "", "", procedure.help])
            tree.addTopLevelItem(item)
        for error in registry.errors:
            tree.addTopLevelItem(QtWidgets.QTreeWidgetItem(["(could not be read)", "", "", error]))
        layout.addWidget(tree)
        from tesselab.modules import user_module_folder
        hint = QtWidgets.QLabel(f"Your own modules go into {user_module_folder()}. Modules → Reload modules picks up "
                                f"changes without restarting.", wordWrap=True, objectName="hint")
        hint.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(hint)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class ProcedureDialog(QtWidgets.QDialog):
    """The popup at start (and File → Choose procedures…): which procedures to work with, one or more (the explorer
    lists the experiments each recognizes, one section each), or, with views given, a saved view to continue
    instead. Exactly one of the two is chosen: a click on a procedure chooses the procedures, a click on a view that
    view. choice() is ("procedures", [full ids]) or ("view", path). chosen: the full ids checked at first; views:
    the paths of recently used views, the last one first (None: no views section, as from the menu)."""

    def __init__(self, window, registry, chosen=(), views=None):
        super().__init__(window)
        from tesselab.gui import theme
        start = views is not None
        self.registry = registry
        self.setWindowTitle("Tesselab" if start else "Procedures")
        self.setObjectName("nice_dialog")
        self.setStyleSheet(_dialog_style(theme) + self._style(theme))
        self.mode, self.view = "procedures", None
        self.checks, self.view_rows = {}, {}
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)
        layout.addLayout(_dialog_header(
            theme.app_icon().pixmap(QtCore.QSize(38, 38), self.devicePixelRatioF()), "app_badge",
            "Welcome to Tesselab" if start else "Choose the procedures",
            "Choose the procedures to work with, or continue a saved view." if start else
            "The explorer lists the experiments each procedure recognizes in your folders."))

        body = QtWidgets.QWidget(objectName="rows")
        rows = QtWidgets.QVBoxLayout(body)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(6)
        procedures = sorted(registry.procedures().values(), key=lambda p: (p.user, p.name.lower()))
        self.procedure_section = self._section(rows, "Procedures",
                                               "The explorer lists the experiments they recognize in your folders."
                                               if start else "")
        for procedure in procedures:
            rows.addWidget(self._procedure_row(procedure, procedure.full_id in chosen))
        if not procedures:
            rows.addWidget(self._empty("No procedure is installed: Modules → Modules… shows which modules were "
                                       "found."))
        if start:
            rows.addSpacing(8)
            self.view_section = self._section(rows, "Saved views", "A view opens its folders, procedures and tabs "
                                                                    "again.")
            for i, path in enumerate(views):
                rows.addWidget(self._view_row(path, last=i == 0))
            if not views:
                rows.addWidget(self._empty("No view saved yet. ☰ → Save the view (Ctrl+Alt+S) keeps the folders, "
                                           "procedures and tabs, to open them here next time."))
        rows.addStretch()
        scroll = QtWidgets.QScrollArea(objectName="rows_scroll", widgetResizable=True)
        scroll.setWidget(body)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        body.adjustSize()
        scroll.setMinimumHeight(min(body.sizeHint().height(), 480))
        scroll.setMinimumWidth(max(500, body.sizeHint().width()))
        layout.addWidget(scroll, 1)

        bottom = QtWidgets.QHBoxLayout()
        bottom.setSpacing(6)
        if start:
            browse = QtWidgets.QPushButton("Open another view…", objectName="link", flat=True)
            browse.setCursor(Qt.CursorShape.PointingHandCursor)
            browse.clicked.connect(self._browse)
            bottom.addWidget(browse)
        bottom.addStretch()
        cancel = QtWidgets.QPushButton("Not now" if start else "Cancel")
        cancel.clicked.connect(self.reject)
        bottom.addWidget(cancel)
        self.go = QtWidgets.QPushButton(objectName="go")
        self.go.setDefault(True)
        self.go.clicked.connect(self.accept)
        bottom.addWidget(self.go)
        layout.addLayout(bottom)
        self.resize(self.sizeHint().width(), self.sizeHint().height())
        self._update()

    # --- parts ----------------------------------------------------------------------------------------------------
    def _section(self, rows, title, hint):
        section = QtWidgets.QWidget(objectName="section_head")
        lay = QtWidgets.QHBoxLayout(section)
        lay.setContentsMargins(2, 0, 2, 0)
        lay.setSpacing(10)
        lay.addWidget(QtWidgets.QLabel(title.upper(), objectName="section"))
        if hint:
            lay.addWidget(QtWidgets.QLabel(hint, objectName="hint"), 1)
        else:
            lay.addStretch()
        rows.addWidget(section)
        return section

    def _empty(self, text):
        label = QtWidgets.QLabel(text, objectName="empty", wordWrap=True)
        return label

    def _procedure_row(self, procedure, checked):
        row = _ClickRow(objectName="choice_row")
        grid = QtWidgets.QGridLayout(row)
        grid.setContentsMargins(12, 8, 12, 9)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(1)
        check = QtWidgets.QCheckBox()
        check.setChecked(checked)
        check.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        check.toggled.connect(lambda _: self._choose_procedures())
        grid.addWidget(check, 0, 0, Qt.AlignmentFlag.AlignVCenter)
        name = QtWidgets.QLabel(procedure.name, objectName="name")
        grid.addWidget(name, 0, 1)
        source = QtWidgets.QLabel("your own" if procedure.user else procedure.module.name, objectName="tag")
        grid.addWidget(source, 0, 2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if procedure.help:
            text = procedure.help.strip().splitlines()[0]
            help_ = QtWidgets.QLabel(text, objectName="where", wordWrap=True)
            grid.addWidget(help_, 1, 1, 1, 2)
        grid.setColumnStretch(1, 1)
        row.setToolTip(procedure.full_id)
        row.clicked.connect(check.toggle)
        self.checks[procedure.full_id] = (check, row)
        return row

    def _view_row(self, path, last):
        row = _ClickRow(objectName="choice_row")
        grid = QtWidgets.QGridLayout(row)
        grid.setContentsMargins(12, 8, 12, 9)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(1)
        radio = QtWidgets.QLabel(objectName="radio")
        radio.setFixedSize(14, 14)
        grid.addWidget(radio, 0, 0, Qt.AlignmentFlag.AlignVCenter)
        name = os.path.basename(path)
        from tesselab.gui.explorer import VIEW_SUFFIX
        name = name[:-len(VIEW_SUFFIX)] if name.endswith(VIEW_SUFFIX) else name
        grid.addWidget(QtWidgets.QLabel(name, objectName="name"), 0, 1)
        if last:
            grid.addWidget(QtWidgets.QLabel("last used", objectName="pill"), 0, 2,
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        summary, folder = view_summary(path, self.registry)
        grid.addWidget(QtWidgets.QLabel(summary, objectName="summary"), 1, 1, 1, 2)
        where = QtWidgets.QLabel(folder, objectName="where")
        where.setToolTip(path)
        grid.addWidget(where, 2, 1, 1, 2)
        grid.setColumnStretch(1, 1)
        row.setToolTip(path)
        row.clicked.connect(lambda: self._choose_view(path))
        row.double_clicked.connect(lambda: (self._choose_view(path), self.accept()))
        self.view_rows[path] = row
        return row

    # --- the choice ---------------------------------------------------------------------------------------------
    def _browse(self):
        from tesselab.gui.explorer import VIEW_SUFFIX
        start = os.path.dirname(next(iter(self.view_rows), "")) or os.path.expanduser("~")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a view", start, f"Views (*{VIEW_SUFFIX})")
        if path:
            self._choose_view(os.path.abspath(path))
            self.accept()

    def _choose_procedures(self):
        self.mode, self.view = "procedures", None
        self._update()

    def _choose_view(self, path):
        self.mode, self.view = "view", path
        self._update()

    def chosen(self) -> list[str]:
        return [full_id for full_id, (check, _) in self.checks.items() if check.isChecked()]

    def choice(self):
        return ("view", self.view) if self.mode == "view" else ("procedures", self.chosen())

    def _update(self):
        on = self.mode == "procedures"
        for check, row in self.checks.values():
            _set_property(row, "state", ("selected" if check.isChecked() else "") if on else "inactive")
        for path, row in self.view_rows.items():
            _set_property(row, "state", "selected" if path == self.view else ("" if not on else "inactive"))
        if on:
            n = len(self.chosen())
            self.go.setText("Start" if not n else "Start with 1 procedure" if n == 1 else f"Start with {n} procedures")
        else:
            from tesselab.gui.explorer import VIEW_SUFFIX
            name = os.path.basename(self.view)
            self.go.setText(f"Open the view “{name[:-len(VIEW_SUFFIX)] if name.endswith(VIEW_SUFFIX) else name}”")

    @staticmethod
    def _style(theme):
        t = theme.current()
        return f"""
#app_badge {{ background: transparent; }}
#section_head #hint {{ font-size: 11.5px; }}
#choice_row {{ background: {t['tile']}; border: 1px solid {t['border']}; border-radius: {theme.TILE_R}px; }}
#choice_row:hover {{ border-color: {t['plot_axis']}; }}
#choice_row[state="selected"] {{ border-color: {t['accent']}; background: {t['accent_light']}; }}
#choice_row[state="inactive"] {{ background: transparent; }}
#choice_row[state="inactive"] #name, #choice_row[state="inactive"] #summary {{ color: {t['muted']}; }}
#choice_row #name {{ font-size: 14px; font-weight: 600; }}
#choice_row #where {{ color: {t['muted']}; font-size: 11.5px; }}
#choice_row #summary {{ color: {t['ink2']}; }}
#choice_row #tag {{ color: {t['muted']}; font-size: 11.5px; }}
#choice_row #pill {{ color: {t['accent']}; border: 1px solid {t['accent']}; border-radius: 8px; padding: 0 7px;
                     font-size: 11px; }}
#choice_row #radio {{ border: 1px solid {t['field_border']}; border-radius: 7px; background: {t['field']}; }}
#choice_row[state="selected"] #radio {{ border: 4px solid {t['accent']}; background: {t['field']}; }}
#empty {{ color: {t['muted']}; border: 1px dashed {t['border']}; border-radius: {theme.TILE_R}px; padding: 10px; }}
"""


class _ClickRow(QtWidgets.QFrame):
    """A row that acts on a click anywhere in it (its labels pass the mouse on)."""
    clicked = QtCore.Signal()
    double_clicked = QtCore.Signal()

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()
        super().mouseDoubleClickEvent(event)


def view_summary(path, registry=None) -> tuple[str, str]:
    """A saved view in two short lines: what it holds ("2 tabs · 3 experiments · kufner quantum yield") and where it is
    and when it was saved."""
    import json
    import time
    try:
        with open(path, encoding="utf-8") as f:
            view = json.load(f)
        tabs = view.get("tabs", [])
        analyses = sum(len(tab.get("analyses", [])) for tab in tabs)
        folders = len(view.get("folders", []))
        parts = [f"{len(tabs)} tab{'s' * (len(tabs) != 1)}",
                 f"{analyses} experiment{'s' * (analyses != 1)}",
                 f"{folders} folder{'s' * (folders != 1)}"]
        known = registry.procedures() if registry is not None else {}
        procedures = [known[p].name if p in known else p.rpartition("/")[2].replace("-", " ")
                      for p in view.get("procedures", [])]
        if procedures:
            parts.append(", ".join(procedures))
        summary = "  ·  ".join(parts)
    except (OSError, ValueError, AttributeError):
        summary = "cannot be read"
    try:
        stamp = os.path.getmtime(path)
        day = time.strftime("%Y-%m-%d", time.localtime(stamp))
        when = ("today " if day == time.strftime("%Y-%m-%d") else time.strftime("%-d %b %Y, ", time.localtime(stamp))) \
            + time.strftime("%H:%M", time.localtime(stamp))
    except OSError:
        when = ""
    folder = os.path.dirname(path).replace(os.path.expanduser("~"), "~", 1)
    return summary, f"{folder}  ·  saved {when}" if when else folder


def _set_property(widget, name, value):
    """A style property, and the style sheet applied again to the widget and what it holds."""
    if widget.property(name) == value:
        return
    widget.setProperty(name, value)
    for w in [widget, *widget.findChildren(QtWidgets.QWidget)]:
        w.style().unpolish(w)
        w.style().polish(w)


def _dialog_header(pixmap, badge_name, title, text):
    """The top of a dialog in the window's own look: a round badge, a title and a line under it."""
    top = QtWidgets.QHBoxLayout()
    top.setSpacing(12)
    badge = QtWidgets.QLabel(objectName=badge_name)
    badge.setPixmap(pixmap)
    badge.setFixedSize(38, 38)
    badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
    top.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
    heading = QtWidgets.QVBoxLayout()
    heading.setSpacing(2)
    heading.addWidget(QtWidgets.QLabel(title, objectName="label"))
    heading.addWidget(QtWidgets.QLabel(text, objectName="hint", wordWrap=True))
    top.addLayout(heading, 1)
    return top


def _dialog_style(theme) -> str:
    """What the window's own dialogs (start, unsaved changes) share: the card background, see-through scroll areas,
    the main button."""
    t = theme.current()
    return f"""
#nice_dialog {{ background: {t['card']}; }}
#rows, #rows_scroll, #rows_scroll > QWidget > QWidget {{ background: transparent; }}
#badge {{ background: {t['amber']}; border-radius: 19px; }}
#link {{ color: {t['accent']}; padding: 3px 6px; }}
#link:hover {{ text-decoration: underline; background: transparent; }}
#go {{ background: {t['accent']}; color: white; border-color: {t['accent']}; padding: 4px 14px; font-weight: 600; }}
#go:hover {{ background: {t['accent']}; }}
"""


class UnsavedDialog(QtWidgets.QDialog):
    """Before a window or tab closes: every analysis with unsaved changes as a row of its own, with what changed and
    a Save | Discard switch (Save at first); Save all and Discard all set every switch. The main button says what
    will happen ("Save 2, discard 1 and close"). entries: (key, label, where, changes) per analysis; where is a
    short line (procedure and file), changes the lines of analysis.describe_changes."""
    SHOWN = 4  # change lines shown per analysis; the rest in "+ n more" (its tool tip has them all)

    def __init__(self, parent, entries, title="Close the window?"):
        super().__init__(parent)
        from tesselab.gui import theme
        self.setWindowTitle("Unsaved changes")
        self.setObjectName("nice_dialog")
        self.setStyleSheet(_dialog_style(theme) + self._style(theme))
        self.choices, self.rows = {}, {}
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)
        n = len(entries)
        layout.addLayout(_dialog_header(
            theme.icon("save", "#ffffff").pixmap(QtCore.QSize(22, 22), self.devicePixelRatioF()), "badge", title,
            "This experiment has unsaved changes." if n == 1 else f"{n} experiments have unsaved changes. "
            f"Choose for each whether to keep them."))

        rows = QtWidgets.QWidget(objectName="rows")
        rows_layout = QtWidgets.QVBoxLayout(rows)
        rows_layout.setContentsMargins(0, 0, 0, 0)
        rows_layout.setSpacing(8)
        for key, label, where, changes in entries:
            rows_layout.addWidget(self._row(key, label, where, changes))
        rows_layout.addStretch()
        scroll = QtWidgets.QScrollArea(objectName="rows_scroll", widgetResizable=True)
        scroll.setWidget(rows)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        rows.adjustSize()
        scroll.setMinimumHeight(min(rows.sizeHint().height(), 440))
        # as wide as the rows want (the scroll area would cut their switches off), room for the scroll bar if any
        bar = scroll.verticalScrollBar().sizeHint().width() if rows.sizeHint().height() > 440 else 0
        scroll.setMinimumWidth(rows.sizeHint().width() + bar)
        layout.addWidget(scroll, 1)

        bottom = QtWidgets.QHBoxLayout()
        bottom.setSpacing(6)
        if n > 1:
            for text, save in (("Save all", True), ("Discard all", False)):
                button = QtWidgets.QPushButton(text, objectName="link", flat=True)
                button.setCursor(Qt.CursorShape.PointingHandCursor)
                button.clicked.connect(lambda _=False, save=save: self.set_all(save))
                bottom.addWidget(button)
        bottom.addStretch()
        cancel = QtWidgets.QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        bottom.addWidget(cancel)
        self.go = QtWidgets.QPushButton(objectName="go")
        self.go.setDefault(True)
        self.go.clicked.connect(self.accept)
        bottom.addWidget(self.go)
        layout.addLayout(bottom)
        self.resize(max(540, self.sizeHint().width()), self.sizeHint().height())
        self._update()

    def _row(self, key, label, where, changes):
        row = QtWidgets.QFrame(objectName="unsaved_row")
        grid = QtWidgets.QGridLayout(row)
        grid.setContentsMargins(12, 9, 10, 10)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(1)
        dot = QtWidgets.QLabel(objectName="dot")
        dot.setFixedSize(8, 8)
        grid.addWidget(dot, 0, 0, Qt.AlignmentFlag.AlignVCenter)
        name = QtWidgets.QLabel(label, objectName="name")
        grid.addWidget(name, 0, 1)
        switch = QtWidgets.QWidget()
        switch_layout = QtWidgets.QHBoxLayout(switch)
        switch_layout.setContentsMargins(0, 0, 0, 0)
        switch_layout.setSpacing(0)
        group = QtWidgets.QButtonGroup(row)
        for text, side in (("Save", "save"), ("Discard", "discard")):
            button = QtWidgets.QPushButton(text, objectName=side, checkable=True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            group.addButton(button)
            switch_layout.addWidget(button)
        group.buttons()[0].setChecked(True)
        group.buttonToggled.connect(lambda *_: self._update())
        grid.addWidget(switch, 0, 2, 2, 1, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        if where:
            place = QtWidgets.QLabel(where, objectName="where")
            place.setToolTip(where)
            grid.addWidget(place, 1, 1)
        shown = changes[:self.SHOWN] if len(changes) > self.SHOWN + 1 else changes
        text = "".join(f"<div>•&nbsp;{_html(line)}</div>" for line in shown)
        if len(shown) < len(changes):
            text += f"<div><i>+ {len(changes) - len(shown)} more</i></div>"
        lines = QtWidgets.QLabel(text, objectName="changes", wordWrap=True, textFormat=Qt.TextFormat.RichText)
        if len(shown) < len(changes):
            lines.setToolTip("<br>".join(_html(line) for line in changes))
        grid.addWidget(lines, 2, 1, 1, 2)
        grid.setRowMinimumHeight(2, 0)
        grid.setColumnStretch(1, 1)
        self.choices[key], self.rows[key] = group, row
        return row

    def set_all(self, save):
        for group in self.choices.values():
            group.buttons()[0 if save else 1].setChecked(True)

    def result_choices(self) -> dict:
        """{key: True to save, False to discard}."""
        return {key: group.buttons()[0].isChecked() for key, group in self.choices.items()}

    def _update(self):
        choices = self.result_choices()
        saving = sum(choices.values())
        dropping = len(choices) - saving
        for key, row in self.rows.items():
            row.setProperty("discard", not choices[key])
            row.style().unpolish(row)
            row.style().polish(row)
            for child in row.findChildren(QtWidgets.QLabel):
                child.style().unpolish(child)
                child.style().polish(child)
        if not dropping:
            text = "Save and close" if saving == 1 else f"Save {saving} and close"
        elif not saving:
            text = "Discard and close" if dropping == 1 else f"Discard {dropping} and close"
        else:
            text = f"Save {saving}, discard {dropping} and close"
        self.go.setText(text)
        self.go.setProperty("discarding", not saving)
        self.go.style().unpolish(self.go)
        self.go.style().polish(self.go)

    @staticmethod
    def _style(theme):
        t = theme.current()
        red = t["roles"]["error"]
        red_light = "#3d2220" if t["dark"] else "#fbe9e7"
        return f"""
#unsaved_row {{ background: {t['tile']}; border: 1px solid {t['border']}; border-radius: {theme.TILE_R}px; }}
#unsaved_row[discard="true"] {{ background: transparent; border-style: dashed; }}
#unsaved_row #dot {{ background: {t['amber']}; border-radius: 4px; }}
#unsaved_row[discard="true"] #dot {{ background: {red}; }}
#unsaved_row #name {{ font-size: 14px; font-weight: 600; }}
#unsaved_row[discard="true"] #name {{ color: {t['muted']}; text-decoration: line-through; }}
#unsaved_row #where {{ color: {t['muted']}; font-size: 11.5px; }}
#unsaved_row #changes {{ color: {t['ink2']}; padding-top: 5px; }}
#unsaved_row[discard="true"] #changes {{ color: {t['muted']}; }}
#unsaved_row QPushButton {{ padding: 2px 11px; min-width: 50px; }}
#unsaved_row #save {{ border-top-right-radius: 0; border-bottom-right-radius: 0; }}
#unsaved_row #discard {{ border-top-left-radius: 0; border-bottom-left-radius: 0; border-left: none; }}
#unsaved_row #save:checked {{ background: {t['accent_light']}; color: {t['accent']}; border-color: {t['accent']};
                              border-right: 1px solid {t['accent']}; }}
#unsaved_row #discard:checked {{ background: {red_light}; color: {red}; border: 1px solid {red}; }}
#unsaved_row #save:!checked, #unsaved_row #discard:!checked {{ color: {t['muted']}; }}
#go[discarding="true"] {{ background: {red}; border-color: {red}; }}
"""


def _html(text) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def ask_unsaved(parent, entries, title="Close the window?"):
    """The UnsavedDialog: {key: save?}, or None when cancelled (tests replace this function)."""
    dialog = UnsavedDialog(parent, entries, title)
    return dialog.result_choices() if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted else None

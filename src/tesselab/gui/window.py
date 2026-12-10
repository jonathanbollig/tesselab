"""
The window: the explorer on the left, tabs of analyses side by side, menus and a command palette (Ctrl+Shift+P).

A tab holds analyses (cards) next to each other; the linked ones (link button in their header) share the zoom of
each plot kind, cursors and which groups are open. The window owns the module registry, the engine and
the runner, and passes changes between them: a card changed -> the runner computes -> the cards show the results;
an analysis changed -> the analyses that link to it compute again too.

The window lists folders (the explorer scans them for the experiments the chosen procedures recognize) and opens
experiments: an experiment's saved analysis, next to the data (procedures.analysis_path), or a new one made from the
procedure. Nothing is written until the user saves.

Saved views (*.tesselab-view, JSON): the listed folders, the chosen procedures, the tabs with their analyses (each as
its procedure, experiment and analysis file, relative to the view file), tab names, linked analyses, the current tab.
A view holds no values: those are in the analysis files. Closing the window or opening another view asks whether to
save the view when it changed (or was never saved).
"""
import atexit
import json
import os
import traceback
import weakref

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from tesselab import params as params_module, procedures as P, worker
from tesselab.analysis import Analysis, AnalysisError, describe_changes, is_var, short_value, write_json
from tesselab.engine import Engine, provenance
from tesselab.gui import theme
from tesselab.gui.card import AnalysisCard, Shared
from tesselab.gui.dialogs import ask_unsaved
from tesselab.gui.explorer import VIEW_SUFFIX, Explorer
from tesselab.gui.runner import Runner
from tesselab.gui.watch import Follow
from tesselab.gui.widgets import message_box
from tesselab.modules import Registry, user_module_folder


def _as_list(value) -> list:
    """A list kept in QSettings (one item comes back as a string, none as None)."""
    return [value] if isinstance(value, str) else list(value or [])


def experiment_of(path, procedure_id) -> str | None:
    """The experiment an analysis file next to the data belongs to (procedures.analysis_path, read backwards)."""
    name = os.path.basename(path)
    procedure = procedure_id.rpartition("/")[2]
    if name == procedure + P.SUFFIX:
        return os.path.dirname(path)
    ending = f".{procedure}{P.SUFFIX}"
    return path[:-len(ending)] if name.endswith(ending) else None


class Tab(QtWidgets.QScrollArea):
    """Analyses side by side; scrolls vertically (the wheel), and horizontally when they do not fit."""

    def __init__(self, window):
        super().__init__(objectName="tab_page")
        self.window_, self.name = window, None
        self.setWidgetResizable(True)
        # a rounded panel: the scrolled area is inset by the corners' radius at the top and bottom, so that what
        # scrolls by disappears below a calm margin instead of at the tabs, and never covers the round corners
        self.setViewportMargins(0, theme.PANEL_R, 0, theme.PANEL_R)
        self.content = QtWidgets.QWidget(objectName="page")
        self.row = QtWidgets.QHBoxLayout(self.content)
        self.row.setContentsMargins(10, 0, 10, 0)
        self.row.setSpacing(10)
        self.empty = QtWidgets.QLabel("Open an experiment from the explorer on the left (double-click). The explorer "
                                      "lists what the chosen procedures recognize in your folders.", objectName="hint",
                                      alignment=Qt.AlignmentFlag.AlignCenter, wordWrap=True)
        self.row.addWidget(self.empty)
        self.setWidget(self.content)
        self.cards = []
        self.viewport().setAutoFillBackground(True)
        # the cards' headers stay in view when the tab is scrolled down (AnalysisCard.place_header)
        self.verticalScrollBar().valueChanged.connect(lambda: [card.place_header() for card in self.cards])

    def add_card(self, card):
        self.empty.setVisible(False)
        self.cards.append(card)
        self.row.addWidget(card, 1, Qt.AlignmentFlag.AlignTop)

    def remove_card(self, card):
        from tesselab.gui.graph_view import GraphDialog
        self.cards.remove(card)
        self.row.removeWidget(card)
        dialog = GraphDialog._open.pop(id(card), None)
        if dialog is not None:
            dialog.close()  # now, not only when the card is deleted later
        card.setParent(None)
        card.deleteLater()
        self.empty.setVisible(not self.cards)

    def title(self):
        if self.name:
            return self.name
        labels = [c.analysis.label for c in self.cards]
        return ", ".join(labels) if labels else "Empty"

    def linked(self):
        return [c for c in self.cards if c.link_button.isChecked()]


class TabBar(QtWidgets.QTabBar):
    """Never wider than its tabs: Qt's minimum width of a tab bar (room for its scroll buttons) is larger than one
    short tab, which left a gap before the +.

    A dragged tab jumps to its new place once the mouse is far enough over a neighbour, instead of Qt's movable tabs,
    which slide with the mouse: the current tab's feet (Tabs.paintEvent) only know the tab's place, so they jumped
    while the tab slid (the user's review)."""

    _dragged = -1

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        return QtCore.QSize(min(hint.width(), self.sizeHint().width()), hint.height())

    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        self._dragged = self.tabAt(event.position().toPoint()) if event.button() == Qt.MouseButton.LeftButton else -1

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        self._dragged = -1

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        x, i = event.position().x(), self.tabAt(event.position().toPoint())
        if not event.buttons() & Qt.MouseButton.LeftButton or self._dragged < 0 or i < 0 or i == self._dragged:
            return
        width = self.tabRect(self._dragged).width()
        # move only where the moved tab will be under the mouse: tabs of other widths would swap back and forth
        if (x > self.tabRect(i).right() - width) if i > self._dragged else (x < self.tabRect(i).left() + width):
            self.moveTab(self._dragged, i)
            self._dragged = i


class Tabs(QtWidgets.QWidget):
    """The tabs: a strip with the tab bar and + right after the last tab (a QTabWidget puts it in a corner and draws
    a line under its tabs), and the pages below, in a rounded panel. Offers the parts of
    QTabWidget's interface the window uses."""
    currentChanged = QtCore.Signal(int)
    tabCloseRequested = QtCore.Signal(int)

    def __init__(self):
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, theme.GAP, theme.GAP)
        layout.setSpacing(0)
        self.strip = strip = QtWidgets.QWidget(objectName="tab_strip")
        self.row = row = QtWidgets.QHBoxLayout(strip)
        # the tabs' top level with the explorer panel's top; the first tab indented, so that its left foot (paintEvent)
        # stands on the page's straight top edge, past the page's round corner, not in the chrome beside it
        row.setContentsMargins(theme.PANEL_R + theme.CARD_R, theme.GAP, 0, 0)
        row.setSpacing(4)
        self.bar = TabBar(tabsClosable=True, expanding=False, documentMode=True,
                          usesScrollButtons=True)
        self.bar.setDrawBase(False)
        self.bar.setElideMode(Qt.TextElideMode.ElideRight)
        self.bar.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed)
        row.addWidget(self.bar, 0, Qt.AlignmentFlag.AlignBottom)
        self.plus = theme.icon_button("plus", "New tab")
        row.addWidget(self.plus, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addStretch(1)
        layout.addWidget(strip)
        self.stack = QtWidgets.QStackedWidget()
        layout.addWidget(self.stack, 1)
        self.bar.currentChanged.connect(self._current_changed)
        self.bar.tabCloseRequested.connect(self.tabCloseRequested)
        self.bar.tabMoved.connect(self._moved)

    def paintEvent(self, event):
        """The current tab stands on the page panel below and flows into it with concave corners at its foot. Drawn
        here, below the strip and the panel, and reaching a little into the panel: at a fractional screen scale the
        tab's lowest row of pixels is only partly covered by the tab and partly by the panel, which showed a seam."""
        bar = self.bar
        index = bar.currentIndex()
        if index < 0 or not bar.isVisible():
            return
        rect = QtCore.QRectF(bar.tabRect(index).translated(bar.mapTo(self, QtCore.QPoint(0, 0))))
        left, right = rect.left(), rect.right() - 2  # without the tab's margin-right (style sheet)
        bottom, r = float(self.strip.geometry().bottom() + 1), float(theme.CARD_R)
        path = QtGui.QPainterPath()
        path.addRect(QtCore.QRectF(left, bottom - r, right - left, r + 2))
        path.moveTo(left - r, bottom)  # left foot: a quarter circle hollowed out of the corner
        path.arcTo(QtCore.QRectF(left - 2 * r, bottom - 2 * r, 2 * r, 2 * r), 270, 90)
        path.lineTo(left, bottom + 2)
        path.lineTo(left - r, bottom + 2)
        path.closeSubpath()
        path.moveTo(right + r, bottom)
        path.arcTo(QtCore.QRectF(right, bottom - 2 * r, 2 * r, 2 * r), 270, -90)
        path.lineTo(right, bottom + 2)
        path.lineTo(right + r, bottom + 2)
        path.closeSubpath()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        # a tab scrolled out of the bar: no feet
        painter.setClipRect(QtCore.QRectF(bar.geometry().translated(self.strip.pos())).adjusted(-r, 0, r, 4))
        painter.fillPath(path.simplified(), QtGui.QColor(theme.color("page")))
        painter.end()

    def update_strip(self):
        self.update(self.strip.geometry().adjusted(0, 0, 0, 4))

    def set_left_edge(self, gap):
        """The room on the left: none next to the explorer (the splitter's handle is the gap), else the chrome's."""
        margins = self.layout().contentsMargins()
        self.layout().setContentsMargins(gap, margins.top(), margins.right(), margins.bottom())

    def _changed(self):
        """Tell the layout the tab bar's new width. QTabBar does so itself only while it is visible: changes made
        before the window is shown left a stale width (a gap before +, or no tab at all when a saved window was opened
        at start)."""
        self.bar.updateGeometry()
        self.layout().invalidate()
        self.update_strip()

    def showEvent(self, event):
        super().showEvent(event)
        self._changed()

    def _current_changed(self, index):
        if 0 <= index < self.stack.count():
            self.stack.setCurrentIndex(index)
        self.update_strip()
        self.currentChanged.emit(index)

    def _moved(self, start, end):
        widget = self.stack.widget(start)
        self.stack.removeWidget(widget)
        self.stack.insertWidget(end, widget)
        self.stack.setCurrentIndex(self.bar.currentIndex())
        self._changed()

    def addTab(self, widget, text):
        self.stack.addWidget(widget)
        index = self.bar.addTab(text)
        self._changed()
        return index

    def removeTab(self, index):
        widget = self.stack.widget(index)
        self.stack.removeWidget(widget)
        self.bar.removeTab(index)
        self._changed()

    def count(self):
        return self.stack.count()

    def widget(self, index):
        return self.stack.widget(index)

    def indexOf(self, widget):
        return self.stack.indexOf(widget)

    def currentWidget(self):
        return self.stack.currentWidget()

    def currentIndex(self):
        return self.bar.currentIndex()

    def setCurrentIndex(self, index):
        self.bar.setCurrentIndex(index)
        self.stack.setCurrentIndex(index)

    def setCurrentWidget(self, widget):
        self.setCurrentIndex(self.stack.indexOf(widget))

    def setTabText(self, index, text):
        if self.bar.tabText(index) == text:  # (asked at every step of a dragged cursor)
            return
        self.bar.setTabText(index, text)
        self._changed()

    def setTabToolTip(self, index, text):
        self.bar.setTabToolTip(index, text)

    def tabBar(self):
        return self.bar


def _detach(ref):
    """When the window closes, and before Python shuts down (atexit): Qt still passes the events of the widgets it
    deletes at exit through the application's event filters and signals, and calling Python then made shiboken
    allocate memory without end."""
    window = ref()
    app = QtWidgets.QApplication.instance()
    if window is not None and app is not None and not getattr(window, "_detached", False):
        window._detached = True  # (once: on close, and again at exit)
        app.removeEventFilter(window)
        try:
            app.focusChanged.disconnect(window._focus_changed)
        except (RuntimeError, TypeError):
            pass


class Window(QtWidgets.QMainWindow):
    ask_to_save_view = True  # closing or opening another view asks whether to save the view (tests turn it off)

    def __init__(self, path=None, extra_modules=(), inline=False):
        super().__init__()
        self._active_card = None
        self.settings = QtCore.QSettings("tesselab", "tesselab")
        self.extra_modules = list(extra_modules)
        self.advanced = self.settings.value("advanced", False, type=bool)
        self.folders = []          # the folders the explorer lists
        self.chosen = _as_list(self.settings.value("procedures", []))  # the chosen procedures (full ids)
        self.view_path, self.view_saved = None, None  # the view opened or saved last, and its document then
        self.registry = Registry(extra=self.extra_modules)
        self.engine = Engine(self.registry)
        self.runner = Runner(self.engine, inline=inline)  # inline: no worker processes (tests, tools)
        self.runner.updated.connect(self._results_arrived)
        self.shared = {}  # id(analysis) -> Shared: an analysis open in several tabs has one undo history
        self.setWindowTitle("Tesselab")
        self.setWindowIcon(theme.app_icon())
        self.resize(1500, 950)
        self.explorer = Explorer()
        self.explorer.open_experiment.connect(self.open_experiment)
        self.explorer.open_view.connect(self.open_view)
        self.explorer.save_procedure.connect(self._save_edited)
        self.explorer.show_edited.connect(self._show_edited)
        self.explorer.add_folder.connect(self.choose_folder)
        self.explorer.remove_folder.connect(self.remove_folder)
        self.explorer.choose_procedures.connect(lambda: self.choose_procedures())
        self.tabs = Tabs()
        self.tabs.tabCloseRequested.connect(self.close_tab)
        self.tabs.currentChanged.connect(lambda i: (self._tab_changed(), self._update_explorer()))
        app = QtWidgets.QApplication.instance()
        app.installEventFilter(self)
        app.focusChanged.connect(self._focus_changed)
        atexit.register(_detach, weakref.ref(self))
        self.tabs.tabBar().tabBarDoubleClicked.connect(self.rename_tab)
        self.tabs.plus.clicked.connect(lambda: self.new_tab())
        self.splitter = QtWidgets.QSplitter()
        self.splitter.setHandleWidth(theme.GAP)
        self.splitter.addWidget(self.explorer)
        self.splitter.addWidget(self.tabs)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([260, 1240])
        central = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(central)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.rail = self._make_rail()
        row.addWidget(self.rail)
        row.addWidget(self.splitter, 1)
        self.setCentralWidget(central)
        self.statusBar().showMessage("Ready")
        self.follow = Follow(self)
        self._make_menus()
        self.show_explorer(self.explorer_action.isChecked())
        self.follow.set_on(self.follow_action.isChecked())
        self.new_tab()
        self.runner.warm(self.registry)
        self._update_explorer_state()
        if path:
            self.open_path(path)

    # --- the active card ---------------------------------------------------------------------------------------
    @property
    def active_card(self):
        """The card that Save, Undo, Export, ... act on: the one last clicked or typed in, in the current tab."""
        return self._active_card

    @active_card.setter
    def active_card(self, card):
        old, self._active_card = self._active_card, card
        for c in {old, card} - {None}:
            try:
                c.set_active(c is card)
            except RuntimeError:  # already deleted
                pass
        tab = self.tab_of(card) if card is not None else None
        if tab is not None:
            tab.active = card

    def eventFilter(self, obj, event):
        """A click anywhere in a card makes it the active one (its children take the click, the card sees nothing)."""
        if event.type() == QtCore.QEvent.Type.MouseButtonPress and isinstance(obj, QtWidgets.QWidget):
            self._activate_from(obj)
        return False

    def _focus_changed(self, old, new):
        self._activate_from(new)

    def _activate_from(self, widget):
        while widget is not None and not isinstance(widget, AnalysisCard):
            widget = widget.parentWidget()
        if widget is not None and widget is not self._active_card and self.tab_of(widget) is not None:
            self.active_card = widget

    def _tab_changed(self):
        """The current tab's own active card (or its first) becomes the active one."""
        tab = self.tabs.currentWidget()  # not current_tab(): it makes a tab when there is none (while closing all)
        if tab is None:
            return
        remembered = getattr(tab, "active", None)
        self.active_card = remembered if remembered in tab.cards else (tab.cards[0] if tab.cards else None)

    # --- menus --------------------------------------------------------------------------------------------------
    def _make_menus(self):
        """The menus, behind the ☰ button of the rail (_make_rail). Every action is also the window's own, or its
        shortcut would work only while the menu is open."""
        bar = self.menus = QtWidgets.QMenu(self)

        def add(menu, text, slot, shortcut=None, checkable=False, checked=False):
            action = QtGui.QAction(text, self, checkable=checkable)
            if checkable:
                action.setChecked(checked)
                action.toggled.connect(slot)
            else:
                action.triggered.connect(slot)
            if shortcut:  # one, or a tuple of several (the menu shows the first)
                keys = (shortcut,) if isinstance(shortcut, str) else shortcut
                action.setShortcuts([QtGui.QKeySequence(k) for k in keys])
            menu.addAction(action)
            self.addAction(action)
            return action

        file = bar.addMenu("File")
        add(file, "Add a folder…", self.choose_folder, "Ctrl+O")
        self.recent_menu = file.addMenu("Recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        file.addSeparator()
        add(file, "Choose procedures…", lambda: self.choose_procedures(), "Ctrl+Shift+O")
        self.procedure_menu = file.addMenu("Procedures")
        self.procedure_menu.aboutToShow.connect(self._fill_procedures)
        file.addSeparator()
        add(file, "Open an analysis file…", self.choose_analysis)
        add(file, "New analysis without a procedure", self.new_empty, "Ctrl+N")
        add(file, "Save", self.save_active, "Ctrl+S")
        add(file, "Save all", self.save_all, "Ctrl+Shift+S")
        add(file, "Export the analysis (PDF + JSON)…", lambda: self.export_card(self.active_card) if self.active_card
            else None, "Ctrl+E")
        file.addSeparator()
        add(file, "Open a view…", self.choose_view)
        add(file, "Save the view", self.save_view, "Ctrl+Alt+S")
        add(file, "Save the view as…", lambda: self.save_view(choose=True))
        file.addSeparator()
        add(file, "Quit", self.close, "Ctrl+Q")
        edit = bar.addMenu("Edit")
        add(edit, "Undo", self.undo_active, "Ctrl+Z")
        # Ctrl+Shift+Z is the redo of KDE and GNOME, Ctrl+Y that of Windows: both work
        add(edit, "Redo", self.redo_active, ("Ctrl+Shift+Z", "Ctrl+Y"))
        view = bar.addMenu("View")
        self.explorer_action = add(view, "Show the explorer", self.show_explorer, "Ctrl+B", checkable=True,
                                   checked=self.settings.value("explorer", True, type=bool))
        add(view, "Filter the explorer", self.explorer.focus_filter, "Ctrl+F")
        add(view, "Show advanced parameters", self._set_advanced, checkable=True, checked=self.advanced)
        themes = view.addMenu("Theme")
        themes.aboutToShow.connect(lambda: self._fill_themes(themes))
        add(view, "Command palette…", self.command_palette, "Ctrl+Shift+P")
        analysis = bar.addMenu("Analysis")
        add(analysis, "Add a node…", lambda: self.active_card.add_in_graph() if self.active_card else None,
            "Ctrl+Shift+A")
        add(analysis, "Show the graph", lambda: self.active_card._show_graph() if self.active_card else None, "Ctrl+G")
        add(analysis, "Save the steps as a procedure…",
            lambda: self.active_card.save_procedure() if self.active_card else None)
        add(analysis, "Recompute everything", self.recompute_all, "F5")
        add(analysis, "Clear the disk cache", self.clear_cache)
        modules = bar.addMenu("Modules")
        add(modules, "Modules…", self.show_modules)
        add(modules, "Reload modules", self.reload_modules, "Ctrl+Shift+R")
        self.follow_action = add(modules, "Follow changes on disk", self.set_follow, checkable=True,
                                 checked=self.settings.value("follow_disk", True, type=bool))
        add(modules, "Open your module folder", lambda: self._open_folder(user_module_folder()))
        add(modules, "New module…", self.new_module)
        help_ = bar.addMenu("Help")
        add(help_, "The module protocol (AGENTS.md)", self.show_protocol)
        add(help_, "About Tesselab", self.about)

    def _make_rail(self):
        """The narrow bar on the left, as in the kufner viewer (the user's choice; the window's top row is the tabs'):
        ☰ with every menu, the explorer's fold, and the actions used most. A plain column, not a QToolBar: that one
        keeps the same margin on every side, and ☰ is to be level with the tabs."""
        rail = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(rail)
        column.setContentsMargins(4, theme.GAP + 4, 0, theme.GAP)  # ☰ level with the tabs
        column.setSpacing(2)

        def add(name, tooltip, slot, checkable=False):
            button = theme.icon_button(name, tooltip, checkable)
            button.clicked.connect(slot)
            column.addWidget(button)
            return button
        menus = add("menu", "Menus", lambda: self.menus.exec(menus.mapToGlobal(menus.rect().topRight())))
        self.explorer_button = add("sidebar", "Show or fold the explorer (Ctrl+B)", self.show_explorer, checkable=True)
        column.addSpacing(10)
        add("folder", "Add a folder with your data… (Ctrl+O)", lambda: self.choose_folder())
        recent = add("clock", "Recent views and folders",
                     lambda: self.recent_menu.exec(recent.mapToGlobal(recent.rect().topRight())))
        add("graph", "Choose the procedures (Ctrl+Shift+O)", lambda: self.choose_procedures())
        add("save", "Save the active analysis (Ctrl+S)", lambda: self.save_active())
        add("save_all", "Save all (Ctrl+Shift+S)", lambda: self.save_all())
        column.addStretch(1)  # undo and redo are in each card's header: they act on that analysis
        return rail

    def undo_active(self):
        if self.active_card:
            self.active_card.undo()

    def redo_active(self):
        if self.active_card:
            self.active_card.redo()

    def show_explorer(self, on):
        """Show or fold the explorer (the rail's button, Ctrl+B)."""
        self.explorer.setVisible(on)
        self.tabs.set_left_edge(0 if on else theme.GAP)
        self.settings.setValue("explorer", on)
        for widget in (self.explorer_button, getattr(self, "explorer_action", None)):
            if widget is not None and widget.isChecked() != on:
                widget.blockSignals(True)
                widget.setChecked(on)
                widget.blockSignals(False)

    def all_actions(self):
        found = []

        def walk(menu):
            for action in menu.actions():
                if action.menu():
                    walk(action.menu())
                else:
                    found.append(action)
        for action in self.menus.actions():
            if action.menu():
                walk(action.menu())
        return found

    def command_palette(self):
        from tesselab.gui.dialogs import CommandPalette
        CommandPalette(self, self.all_actions()).show()

    def _fill_themes(self, menu):
        menu.clear()
        current = self.settings.value("theme", "light")
        for name in theme.available():
            action = menu.addAction(name, lambda n=name: self.set_theme(n))
            action.setCheckable(True)
            action.setChecked(name == current)

    def set_theme(self, name):
        self.settings.setValue("theme", name)
        theme.apply(QtWidgets.QApplication.instance(), name)
        theme.recolor_icons()
        for card in self.cards():
            for group in card.groups.values():
                group.update_heading()  # its chevron
                for tile in group.tiles.values():
                    tile.view.setBackground(theme.color("tile"))
                    tile.view._structure = None
                group.interactions = []
                for tile in group.tiles.values():
                    tile.view.cursors = []
                group.draw(force=True)
            card._show_details()  # its chevron
            card._shown_unsaved = None  # the save icon drawn anew
            card.update_header()
            card.update_results()
        self.explorer.update_icons()
        self.tabs.update_strip()
        self.explorer.refresh()
        self._update_tab_titles()
        from tesselab.gui.graph_view import GraphDialog
        for dialog in list(GraphDialog._open.values()):
            try:
                if dialog.isVisible():
                    dialog.redraw()  # in the new theme's colors (a hidden one is drawn again when shown)
            except RuntimeError:
                pass  # its card was deleted meanwhile

    def _set_advanced(self, on):
        self.advanced = on
        self.settings.setValue("advanced", on)
        for card in self.cards():
            card.rebuild()

    # --- folders and procedures ---------------------------------------------------------------------------------------
    def recent(self, key):
        return [p for p in _as_list(self.settings.value(key, [])) if os.path.exists(p)]

    def _remember(self, key, path):
        self.settings.setValue(key, ([path] + [p for p in self.recent(key) if p != path])[:10])

    def _fill_recent(self):
        self.recent_menu.clear()
        for path in self.recent("recent_views"):
            self.recent_menu.addAction(f"{os.path.basename(path)[:-len(VIEW_SUFFIX)]}  –  {os.path.dirname(path)}",
                                       lambda p=path: self.open_view(p))
        if self.recent("recent_views") and self.recent("recent_folders"):
            self.recent_menu.addSeparator()
        for path in self.recent("recent_folders"):
            self.recent_menu.addAction(path, lambda p=path: self.add_folder(p))
        if not self.recent_menu.actions():
            self.recent_menu.addAction("(none yet)").setEnabled(False)

    def _fill_procedures(self):
        """File → Procedures: every procedure, checked if chosen (a click chooses it or not)."""
        menu = self.procedure_menu
        menu.clear()
        for procedure in sorted(self.registry.procedures().values(), key=lambda p: (p.user, p.name.lower())):
            action = menu.addAction(procedure.name + ("  (your own)" if procedure.user else ""))
            action.setCheckable(True)
            action.setChecked(procedure.full_id in self.chosen)
            action.setToolTip(procedure.help)
            action.toggled.connect(lambda on, i=procedure.full_id: self.set_chosen(
                self.chosen + [i] if on else [c for c in self.chosen if c != i]))
        if not menu.actions():
            menu.addAction("(no procedure installed)").setEnabled(False)

    def choose_procedures(self, views=None) -> bool:
        """The popup: which procedures to work with (the last choice preselected), or one of the saved views given
        (at start: the recently used ones; None: no views section)."""
        from tesselab.gui.dialogs import ProcedureDialog
        dialog = ProcedureDialog(self, self.registry, self.chosen, views)
        if not dialog.exec():
            return False
        kind, value = dialog.choice()
        if kind == "view":
            self.open_view(value)
        else:
            self.set_chosen(value)
        return True

    def set_chosen(self, chosen):
        self.chosen = list(dict.fromkeys(chosen))
        self.settings.setValue("procedures", self.chosen)
        self._update_explorer_state()

    def choose_folder(self):
        start = self.folders[-1] if self.folders else os.path.expanduser("~")
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Add a folder with your data", start)
        if path:
            self.add_folder(path)

    def add_folder(self, path):
        path = os.path.abspath(path)
        if path not in self.folders:
            self.folders.append(path)
        self._remember("recent_folders", path)
        self._update_explorer_state()
        self.explorer.show() if not self.explorer.isVisible() and self.explorer_action.isChecked() else None

    def remove_folder(self, path):
        self.folders = [f for f in self.folders if f != path]
        self._update_explorer_state()

    def _update_explorer_state(self):
        extra = [os.path.dirname(self.view_path)] if self.view_path else []
        self.explorer.set_state(self.registry, self.folders, self.chosen, extra)
        self._update_explorer()
        problems = [f"{m.name}: {'; '.join(m.problems)}" for m in self.registry.modules.values() if m.problems]
        if self.registry.errors or problems:
            self.statusBar().showMessage("Some modules cannot be used: Modules → Modules… shows why.", 15000)

    def open_path(self, path):
        """A data folder, an analysis file or a saved view (the command line, or a file dropped on the window)."""
        path = os.path.abspath(path)
        if path.endswith(VIEW_SUFFIX):
            self.open_view(path)
        elif path.endswith(".json"):
            self.open_analysis(path)
        elif os.path.isdir(path):
            self.add_folder(path)
        else:
            message_box(self, "Cannot open", f"{path} is no folder, analysis file or view.", icon="warning")

    def start(self, path=None):
        """After the window is shown (app.py): the procedures popup, unless a view or an analysis was opened."""
        if path:
            self.open_path(path)
        if not (path and (path.endswith(VIEW_SUFFIX) or path.endswith(".json"))):
            self.choose_procedures(views=self.recent("recent_views")[:5])

    def open_experiment(self, procedure_id, experiment, tab=None):
        """An experiment worked through a procedure: its saved analysis if there is one, else a new one (unsaved
        until saved, next to the data)."""
        try:
            procedure = self.registry.procedure(procedure_id)
        except KeyError as error:
            message_box(self, "Cannot open", str(error), icon="warning")
            return None
        path = P.analysis_path(procedure, experiment)
        for card in self.cards():  # open already (maybe not saved yet)
            if card.analysis.path and os.path.abspath(card.analysis.path) == path:
                return self.open_analysis(path, tab)
        if os.path.isfile(path):
            return self.open_analysis(path, tab)
        try:
            analysis = P.new_analysis(self.registry, procedure_id, experiment)
        except Exception as error:
            traceback.print_exc()
            message_box(self, "The procedure failed", f"{type(error).__name__}: {error}", icon="warning")
            return None
        card = self.show_analysis(analysis, tab)
        card.undo_steps.clear()
        card.saved_content = None  # new: unsaved until saved
        card.update_header()
        self._update_tab_titles()
        return card

    def new_empty(self):
        """An analysis without a procedure: nodes are added in the graph window; saving asks where."""
        card = self.show_analysis(P.empty_analysis("New analysis"))
        card.saved_content = None
        card.update_header()
        card._show_graph()

    # --- edited procedures ---------------------------------------------------------------------------------------------
    def steps_changed(self, analysis):
        """An edit or an undo may have changed an analysis's steps: the explorer lists the edited ones."""
        self.explorer.set_edited(self._edited())

    def _edited(self):
        found, seen = [], set()
        for card in self.cards():
            analysis = card.analysis
            if id(analysis) in seen or not analysis.procedure:
                continue
            seen.add(id(analysis))
            if analysis.edited:
                found.append((analysis.procedure["id"], analysis.label, str(id(analysis))))
        return found

    def _card_by_key(self, key):
        return next((c for c in self.cards() if str(id(c.analysis)) == key), None)

    def _save_edited(self, key):
        card = self._card_by_key(key)
        if card is not None:
            card.save_procedure()

    def _show_edited(self, key):
        card = self._card_by_key(key)
        if card is not None:
            self.tabs.setCurrentWidget(self.tab_of(card))
            self.active_card = card

    def procedure_saved(self, full_id):
        """A procedure of the user's own was saved: it is chosen, so the explorer lists what it recognizes."""
        procedure = self.registry.procedure(full_id)
        if full_id not in self.chosen:
            self.chosen.append(full_id)
            self.settings.setValue("procedures", self.chosen)
        self._update_explorer_state()
        self.statusBar().showMessage(f"Saved the procedure {procedure.name} ({procedure.path}).", 8000)

    # --- tabs and cards -------------------------------------------------------------------------------------------
    def new_tab(self, name=None) -> Tab:
        tab = Tab(self)
        tab.name = name
        index = self.tabs.addTab(tab, tab.title())
        self.tabs.setCurrentIndex(index)
        return tab

    def current_tab(self) -> Tab:
        tab = self.tabs.currentWidget()
        return tab if tab is not None else self.new_tab()

    def tab_of(self, card) -> Tab | None:
        for i in range(self.tabs.count()):
            tab = self.tabs.widget(i)
            if card in tab.cards:
                return tab
        return None

    def scroll_area_of(self, card):
        return self.tab_of(card)

    def cards(self):
        for i in range(self.tabs.count()):
            yield from self.tabs.widget(i).cards

    def shared_of(self, analysis) -> Shared:
        if id(analysis) not in self.shared:
            self.shared[id(analysis)] = Shared(analysis)
        return self.shared[id(analysis)]

    def cards_of(self, analysis):
        return [c for c in self.cards() if c.analysis is analysis]

    def _update_tab_titles(self):
        for i in range(self.tabs.count()):
            tab = self.tabs.widget(i)
            title = tab.title()
            unsaved = any(c.is_unsaved() for c in tab.cards)
            self.tabs.setTabText(i, title if len(title) < 40 else title[:38] + "…")
            self.tabs.tabBar().setTabTextColor(i, QtGui.QColor(theme.color("amber")) if unsaved else QtGui.QColor())
            self.tabs.setTabToolTip(i, title + ("  (unsaved changes)" if unsaved else ""))

    def rename_tab(self, index):
        tab = self.tabs.widget(index)
        if tab is None:
            return
        text, ok = QtWidgets.QInputDialog.getText(self, "Rename tab", "Name (empty: named after its analyses):",
                                                  text=tab.name or "")
        if ok:
            tab.name = text.strip() or None
            self._update_tab_titles()

    def close_tab(self, index):
        tab = self.tabs.widget(index)
        # one question for the whole tab; an analysis also open in another tab loses nothing
        alone = [c for c in tab.cards if all(self.tab_of(o) is tab for o in c.shared.cards)]
        if not self._confirm_unsaved(alone, f"Close the tab {tab.title()}?"):
            return
        for card in list(tab.cards):
            self._drop_card(card)
        self.tabs.removeTab(index)
        tab.deleteLater()
        if self.tabs.count() == 0:
            self.new_tab()

    def close_all_tabs(self) -> bool:
        if not self._confirm_unsaved(list(self.cards()), "Close all tabs?"):
            return False
        while self.tabs.count():
            tab = self.tabs.widget(0)
            for card in list(tab.cards):
                self._drop_card(card)
            self.tabs.removeTab(0)
            tab.deleteLater()
        self.new_tab()
        return True

    def open_analysis(self, path, tab=None):
        """Open an analysis file in a tab (default: the current one). Open there already: shown; open in another
        tab: a second card of the same analysis (the same in-memory analysis, one undo history)."""
        path = os.path.abspath(path)
        target = tab or self.current_tab()
        existing = None
        for card in self.cards():
            if card.analysis.path and os.path.abspath(card.analysis.path) == path:
                if self.tab_of(card) is target:
                    self.tabs.setCurrentWidget(target)
                    self.active_card = card
                    return card
                existing = card.analysis
        if existing is not None:
            return self.show_analysis(existing, target)
        try:
            analysis = Analysis.load(path, self.registry)
        except (AnalysisError, OSError) as error:
            message_box(self, "Cannot open", str(error), icon="warning")
            return None
        if analysis.version_change and not self._accept_version(analysis):
            return None
        return self.show_analysis(analysis, target)

    def _accept_version(self, analysis) -> bool:
        """A file saved with another version of its procedure: results may change, so ask before opening it."""
        saved, now = analysis.version_change
        try:
            name = self.registry.procedure(analysis.procedure["id"]).name
        except KeyError:
            name = analysis.procedure["id"]
        steps = ("Its steps are its own (edited) and stay as saved, but the nodes are the new version's."
                 if analysis.edited else
                 f"Its steps and default values now come from version {now}; its own values stay.")
        text = (f"{analysis.label} was saved with {name} {saved}; version {now} is installed now.\n\n{steps} "
                f"Its results may differ from the ones saved. Saving it records version {now}.")
        return message_box(self, "Another version of the procedure", text,
                           (f"Open with {now}", "Cancel"), default=0, icon="warning") == 0

    def show_analysis(self, analysis, tab=None):
        card = AnalysisCard(self, analysis)
        card.changed.connect(self._card_changed)
        card.saved_changed.connect(lambda c: self._update_tab_titles())  # every edit, undo
        card.close_requested.connect(self.close_card)
        card.cursor_moved.connect(self._cursor_moved)
        card.fold_changed.connect(self._fold_changed)
        card.link_toggled.connect(lambda c, on: self.link_plots(c))
        self.engine.register(analysis)
        (tab or self.current_tab()).add_card(card)
        self.active_card = card
        self._update_tab_titles()
        self._update_explorer()
        self.runner.request(analysis)
        self.follow.schedule()
        return card

    def close_card(self, card) -> bool:
        if not card.others() and not self._confirm_unsaved([card], f"Close {card.analysis.label}?"):
            # (open in another tab: nothing is lost)
            return False
        self._drop_card(card)
        return True

    def _drop_card(self, card):
        tab = self.tab_of(card)
        card.shared.cards.remove(card)
        if not card.shared.cards:  # its last card: the analysis is closed
            self.shared.pop(id(card.analysis), None)
            self.engine.unregister(card.analysis)
            self.runner.forget(card.analysis)
            self._request_linking(card.analysis)
        if tab is not None:
            tab.remove_card(card)
        if self.active_card is card:
            self._tab_changed()  # another card of the current tab
        self._update_tab_titles()
        self._update_explorer()
        self.follow.schedule()

    def _confirm_unsaved(self, cards, title="Close the window?") -> bool:
        """Before cards close: one dialog for every analysis among them with unsaved changes, showing what changed,
        to save or discard each one (or all). False: cancelled, or a save failed (the rest stays open)."""
        unsaved, seen = [], set()
        for c in cards:  # one card per analysis (it may be open in several tabs)
            if c.is_unsaved() and id(c.analysis) not in seen:
                seen.add(id(c.analysis))
                unsaved.append(c)
        if not unsaved:
            return True
        choices = ask_unsaved(self, [(id(c.analysis), c.analysis.label or "(no name)", self._unsaved_where(c),
                                      self.unsaved_changes(c)) for c in unsaved], title)
        if choices is None:
            return False
        return all(self.save_card(c) for c in unsaved if choices.get(id(c.analysis)))

    def _unsaved_where(self, card) -> str:
        """The line under an analysis's name in the unsaved dialog: its procedure, and the file it is saved in."""
        analysis = card.analysis
        parts = []
        if analysis.procedure:
            try:
                parts.append(self.registry.procedure(analysis.procedure["id"]).name)
            except KeyError:
                parts.append(analysis.procedure["id"])
        if analysis.path:
            folder, name = os.path.split(analysis.path)
            parts.append(os.path.join(os.path.basename(folder), name))
        else:
            parts.append("not saved anywhere yet")
        return "  ·  ".join(parts)

    def unsaved_changes(self, card) -> list[str]:
        """What saving would keep, as the window names it (node titles, parameter labels, values in display units)."""
        analysis = card.analysis

        def param(name, key):
            try:
                return params_module.find(self.engine.node_class(analysis, name).params, key)
            except Exception:
                return None

        def shown(p, value):
            unit = getattr(p, "display", None) or getattr(p, "unit", None) or ""
            unit = {"cm-1": "cm⁻¹"}.get(unit, unit)
            return f"{p.to_text(value)} {unit}".strip()

        def node_title(name, entry):
            group = card.groups.get(name)
            if group is not None and name in analysis.nodes and entry is analysis.nodes[name]:
                return group.title()
            try:
                node_name = self.registry.node_class(entry["node"]).name
            except Exception:
                node_name = entry.get("node", name)
            return f"{node_name}: {entry['label']}" if entry.get("label") else node_name

        def value_text(name, key, value):
            p = param(name, key)
            if p is None:
                return key.replace("_", " "), "–" if value is None else short_value(value)
            label = p.label
            if value is None or is_var(value):
                return label, "–"
            try:
                return label, shown(p, value) or "–"
            except Exception:
                return label, short_value(value)

        def var_text(var, value):
            for name, entry in analysis.nodes.items():
                for key, bound in entry.get("params", {}).items():
                    if is_var(bound) and bound["var"] == var and (p := param(name, key)) is not None:
                        try:
                            return shown(p, value)
                        except Exception:
                            break
            return short_value(value)

        def default(name, key):
            p = param(name, key)
            return p.default_value() if p is not None else None

        return describe_changes(card.saved_content, analysis.state(), node_title, value_text, var_text, default)

    def _update_explorer(self):
        tab = self.tabs.currentWidget()
        self.explorer.set_open([c.analysis.path for c in tab.cards] + [self.view_path] if tab else [])
        self.explorer.set_edited(self._edited())

    def open_files(self) -> list[str]:
        """The analysis files the window knows: the open analyses and the saved ones the explorer lists (a link to
        another analysis chooses from these)."""
        found = [c.analysis.path for c in self.cards() if c.analysis.path and os.path.isfile(c.analysis.path)]
        known = self.registry.procedures()
        for full_id, experiments in self.explorer.found.items():
            if full_id in known:
                found += [p for p in (P.analysis_path(known[full_id], e) for e in experiments) if os.path.isfile(p)]
        return list(dict.fromkeys(os.path.abspath(p) for p in found))

    # --- computing --------------------------------------------------------------------------------------------------
    def _card_changed(self, card):
        self.runner.request(card.analysis, fresh=False)  # an edit changes no file on disk
        self._request_linking(card.analysis)
        self.follow.schedule()  # a path parameter may have changed

    def _request_linking(self, analysis):
        """Recompute the open analyses that link to this one (it changed, or it was closed: its links read the
        file again, which no longer has the unsaved changes)."""
        path = analysis.path and os.path.abspath(analysis.path)
        for other in self.cards():
            if other.analysis is analysis or not path:
                continue
            for _, _, source in other.analysis.links():
                try:
                    if os.path.abspath(os.path.join(self.engine.link_folder(other.analysis), source.file)) == path:
                        self.runner.request(other.analysis, fresh=False)
                        break
                except Exception:
                    pass

    def _results_arrived(self, analysis):
        for card in self.cards_of(analysis):
            try:
                card.update_results()
            except Exception:
                traceback.print_exc()

    def recompute_all(self):
        self.engine.memory.clear()
        for card in self.cards():
            self.runner.request(card.analysis)

    def clear_cache(self):
        from tesselab import cache
        cache.clear(self.engine.cache_folder)
        self.statusBar().showMessage("The disk cache is cleared; results are computed again when needed.", 5000)

    def view_changed(self, card):
        """Open groups and their order: saved with the analysis, but no unsaved change."""

    # --- linking ----------------------------------------------------------------------------------------------------
    def link_plots(self, card):
        """Plots of the same kind (node and plot) in the linked analyses of a tab zoom together."""
        tab = self.tab_of(card)
        if tab is None:
            return
        linked = tab.linked()
        for c in tab.cards:  # unlink everything first; the shared axes inside a plot stay
            for group in c.groups.values():
                for tile in group.tiles.values():
                    for panel in tile.view.panels.values():
                        panel.box.setXLink(None)
                        panel.box.setYLink(None)
                    tile.view.link_internal()
        if len(linked) < 2:
            return
        master = linked[0]
        for other in linked[1:]:
            for name, group in other.groups.items():
                node = other.analysis.nodes[name]["node"]
                twin = next((g for n, g in master.groups.items() if master.analysis.nodes[n]["node"] == node), None)
                if twin is None or group.cls is None:
                    continue
                for plot in group.cls.plots:
                    a, b = group.tiles.get(plot.id), twin.tiles.get(plot.id)
                    if a is None or b is None:
                        continue
                    for panel_name, panel in a.view.panels.items():
                        master_panel = b.view.panels.get(panel_name)
                        if master_panel is not None:
                            panel.box.setXLink(master_panel.box)
                            panel.box.setYLink(master_panel.box)

    def _cursor_moved(self, card, key, value, final):
        tab = self.tab_of(card)
        if tab is None or card not in tab.linked():
            return
        node_id, _, link = key.partition(":")
        for other in tab.linked():
            if other is card:
                continue
            for name, entry in other.analysis.nodes.items():
                if entry["node"] != node_id:
                    continue
                group = other.groups.get(name)
                if group is None or group.cls is None:
                    continue
                for interaction in group.cls.interactions:
                    if getattr(interaction, "link", None) == link:
                        other.set_param(name, interaction.param, value, final,
                                        coalesce=f"cursor:{name}:{interaction.param}", propagate=False)

    def _fold_changed(self, card, node_id, open_):
        tab = self.tab_of(card)
        if tab is None or card not in tab.linked():
            return
        for other in tab.linked():
            if other is not card:
                for name, entry in other.analysis.nodes.items():
                    if entry["node"] == node_id:
                        other.set_open(name, open_, emit=False)

    def others(self, card, node_id):
        """For plots over several analyses: (label, DrawContext) of the linked analyses' node of the same kind."""
        tab = self.tab_of(card)
        found = []
        for other in (tab.linked() if tab else []):
            results = self.runner.results(other.analysis)
            for name, entry in other.analysis.nodes.items():
                if entry["node"] == node_id and results.get(name) is not None and results[name].ok:
                    found.append((other.analysis.label, self.engine.draw_context(other.analysis, name, results[name])))
                    break
        return found

    def choose_analysis(self):
        start = self.folders[-1] if self.folders else os.getcwd()
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open an analysis file", start,
                                                        f"Analyses (*{P.SUFFIX} *.json)")
        if path:
            self.open_path(path)

    # --- saving and export ------------------------------------------------------------------------------------------
    def save_active(self):
        if self.active_card is not None:
            self.save_card(self.active_card)

    def save_all(self):
        saved = set()
        for card in self.cards():
            if card.is_unsaved() and id(card.analysis) not in saved:
                saved.add(id(card.analysis))
                self.save_card(card)

    def save_card(self, card) -> bool:
        analysis = card.analysis
        if analysis.read_only:
            message_box(self, "Read-only", "This analysis was written by a newer Tesselab and cannot be saved here.",
                        icon="warning")
            return False
        if analysis.path is None:  # no procedure: the user says where
            start = os.path.join(self.folders[-1] if self.folders else os.getcwd(),
                                 P.procedure_file_name(analysis.label) + P.SUFFIX)
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the analysis", start, f"Analyses (*{P.SUFFIX})")
            if not path:
                return False
            analysis.path = os.path.abspath(path if path.endswith(P.SUFFIX) else path.removesuffix(".json") + P.SUFFIX)
        if analysis.changed_on_disk():
            files = os.path.basename(analysis.path)
            if message_box(self, "Changed elsewhere", f"{files} was changed outside this window since it was opened "
                           f"or saved here (another Tesselab window or a sync client). Saving overwrites those "
                           f"changes.", ("Overwrite", "Cancel"), default=1, icon="warning") != 0:
                return False
        try:
            self.engine.remember_links(analysis)
            self.engine.store_results(analysis, self.runner.results(analysis))
            analysis.doc["provenance"] = provenance(self.registry, analysis)
            self.follow.saved(analysis.path)
            analysis.save()
        except Exception as error:
            message_box(self, "Not saved", f"{type(error).__name__}: {error}", icon="warning")
            return False
        self.engine.register(analysis)
        card.mark_saved()
        self.runner.request(analysis)  # the link warnings are gone now
        self.explorer.refresh()
        self._update_explorer()
        self.statusBar().showMessage(f"Saved {analysis.path}", 4000)
        return True

    def export_card(self, card):
        if card is None:
            return
        from tesselab import export
        default = os.path.join(card.base_folder or os.getcwd(), "exports", f"{export.file_name(card.analysis.label)}.pdf")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export (PDF, with a JSON of the plotted data next to "
                                                              "it)", default, "PDF (*.pdf)")
        if not path:
            return
        QtWidgets.QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            images = {}
            for name, group in card.groups.items():  # level 2 plots: their picture
                for plot_id, tile in group.tiles.items():
                    if tile.widget is not None:
                        images[(name, plot_id)] = tile.widget.grab().toImage()
            export.export_analysis(self.engine, card.analysis, path, results=self.runner.results(card.analysis),
                                   images=images)
            self.statusBar().showMessage(f"Exported {path}", 5000)
        except Exception as error:
            traceback.print_exc()
            message_box(self, "Export failed", f"{type(error).__name__}: {error}", icon="warning")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    # --- views ---------------------------------------------------------------------------------------------------
    def view_doc(self, path) -> dict:
        """The window as a view file at `path` holds it (paths relative to its folder)."""
        base = os.path.dirname(os.path.abspath(path))

        def rel(p):
            return os.path.relpath(p, base).replace("\\", "/")
        tabs = []
        for i in range(self.tabs.count()):
            tab = self.tabs.widget(i)
            entries = []
            for card in tab.cards:
                analysis = card.analysis
                if not analysis.path:
                    continue  # not saved and made from no procedure: nowhere to find it again
                entry = {"file": rel(analysis.path)}
                if analysis.procedure:
                    entry["procedure"] = analysis.procedure["id"]
                    experiment = experiment_of(analysis.path, analysis.procedure["id"])
                    if experiment:
                        entry["experiment"] = rel(experiment)
                if card.link_button.isChecked():
                    entry["linked"] = True
                entries.append(entry)
            tabs.append({"name": tab.name, "analyses": entries})
        return {"tesselab_view": 1, "folders": [rel(f) for f in self.folders], "procedures": list(self.chosen),
                "tabs": tabs, "current": self.tabs.currentIndex()}

    def view_unsaved(self) -> bool:
        """Whether the window shows something a view would keep and that is not saved as a view."""
        if not any(True for _ in self.cards()):
            return False
        return self.view_path is None or self.view_doc(self.view_path) != self.view_saved

    def save_view(self, choose=False) -> bool:
        path = self.view_path
        if choose or path is None:
            start = path or os.path.join(self.folders[0] if self.folders else os.getcwd(), "view" + VIEW_SUFFIX)
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the view", start,
                                                            f"Views (*{VIEW_SUFFIX})")
            if not path:
                return False
            if not path.endswith(VIEW_SUFFIX):
                path += VIEW_SUFFIX
        try:
            self.write_view(path)
        except OSError as error:
            message_box(self, "Not saved", str(error), icon="warning")
            return False
        self.statusBar().showMessage(f"Saved the view to {path}", 4000)
        return True

    def write_view(self, path):
        path = os.path.abspath(path)
        doc = self.view_doc(path)
        self.follow.saved(path)
        write_json(path, doc)
        self.view_path, self.view_saved = path, doc
        self._remember("recent_views", path)
        self._update_explorer_state()

    def _ask_save_view(self) -> bool:
        """Before the window closes or another view replaces this one: save the view? False: cancelled."""
        if not self.ask_to_save_view or not self.view_unsaved():
            return True
        if self.view_path:
            text = f"The view {os.path.basename(self.view_path)[:-len(VIEW_SUFFIX)]} has changed. Save it?"
            buttons = ("Save the view", "Don't save", "Cancel")
        else:
            text = "Save what this window shows (folders, procedures, tabs) as a view, to open it again later?"
            buttons = ("Save as a view…", "Don't save", "Cancel")
        answer = message_box(self, "Save the view?", text, buttons, default=0, icon="info")
        if answer == 0:
            return self.save_view()
        return answer == 1

    def choose_view(self):
        start = os.path.dirname(self.view_path) if self.view_path else (self.folders[-1] if self.folders
                                                                         else os.getcwd())
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a view", start, f"Views (*{VIEW_SUFFIX})")
        if path:
            self.open_view(path)

    def open_view(self, path):
        path = os.path.abspath(path)
        try:
            with open(path, encoding="utf-8") as f:
                view = json.load(f)
            if not isinstance(view, dict) or "tabs" not in view:
                raise ValueError("not a view file")
        except (OSError, ValueError) as error:
            message_box(self, "Cannot open", f"{path}: {error}", icon="warning")
            return
        if not self._ask_save_view() or not self.close_all_tabs():
            return
        base = os.path.dirname(path)

        def full(p):
            return os.path.normpath(os.path.join(base, p))
        self.view_path = path
        self.folders = [full(f) for f in view.get("folders", [])]
        if view.get("procedures"):
            self.chosen = list(view["procedures"])
            self.settings.setValue("procedures", self.chosen)
        self._update_explorer_state()
        missing, first = [], True
        for entry in view.get("tabs", []):
            tab = self.current_tab() if first else self.new_tab()
            first = False
            tab.name = entry.get("name")
            for item in entry.get("analyses", []):
                file = full(item["file"]) if item.get("file") else None
                card = None
                if file and os.path.isfile(file):
                    card = self.open_analysis(file, tab)
                elif item.get("procedure") and item.get("experiment") and os.path.exists(full(item["experiment"])):
                    card = self.open_experiment(item["procedure"], full(item["experiment"]), tab)
                else:
                    missing.append(item.get("file") or item.get("experiment") or "?")
                if card is not None and item.get("linked"):
                    card.link_button.setChecked(True)
        self.tabs.setCurrentIndex(min(view.get("current", 0), self.tabs.count() - 1))
        self._update_tab_titles()
        self._remember("recent_views", path)
        self.view_saved = self.view_doc(path)
        self._update_explorer()
        if missing:
            message_box(self, "Not found", "These analyses were not found:\n" + "\n".join(missing), icon="warning")

    # --- modules ----------------------------------------------------------------------------------------------------
    def show_modules(self):
        from tesselab.gui.dialogs import ModulesDialog
        ModulesDialog(self, self.registry).exec()

    def reload_modules(self):
        """Start the modules afresh (Ctrl+Shift+R): new worker processes, every module read and imported again, the
        results in memory forgotten. Following changes on disk does less (modules_changed)."""
        worker.shutdown()
        self.runner.drop_pending()
        self.registry.reload()
        self.engine.memory.clear()
        self.runner.warm(self.registry)
        for card in self.cards():
            card.rebuild()
            self.runner.request(card.analysis)
        self._update_explorer_state()
        self.follow.schedule()
        self.statusBar().showMessage("Modules reloaded.", 4000)

    def set_follow(self, on):
        """Modules → Follow changes on disk (watch.py): remembered."""
        self.settings.setValue("follow_disk", on)
        self.follow.set_on(on)

    def modules_changed(self, ids):
        """Modules whose code changed on disk (Registry.refresh has read them again): the cards that use them are
        made again, and every open analysis is requested (one that links to an analysis using them depends on them
        too). The fingerprints hold each module's code hash, so only the nodes of the changed modules run again, and
        what depends on their results if those changed; the rest is found in memory. The workers keep running: they
        import a module again when a task names another version of its code (worker.node_class)."""
        self.runner.stale.clear()
        for card in self.cards():
            if any(entry["node"].rpartition("/")[0] in ids for entry in card.analysis.nodes.values()):
                card.rebuild()
        for analysis in {id(card.analysis): card.analysis for card in self.cards()}.values():
            self.runner.request(analysis)
        self._update_explorer_state()

    def data_changed(self, analyses) -> list:
        """Files that these analyses read changed on disk: they are computed again (the new file stamps give the
        nodes that read them new fingerprints), and so are the analyses that link to them. Returns those still open."""
        open_ = {id(card.analysis) for card in self.cards()}
        analyses = [a for a in analyses if id(a) in open_]
        for analysis in analyses:
            self.runner.request(analysis)
            self._request_linking(analysis)
        return analyses

    def new_module(self):
        from tesselab.scaffold import new_module
        folder = QtWidgets.QFileDialog.getSaveFileName(self, "New module (a folder)", os.path.join(
            user_module_folder(), "my_module"))[0]
        if not folder:
            return
        try:
            new_module(folder)
        except Exception as error:
            message_box(self, "Not created", str(error), icon="warning")
            return
        self.reload_modules()
        message_box(self, "Module created",
                    f"A working minimal module is in {folder}. Edit it (AGENTS.md in it explains how) and run "
                    f"'tesselab check {folder}'. The window follows your edits (Modules → Follow changes on disk; "
                    f"without it: Modules → Reload modules).", icon="info")

    def _open_folder(self, folder):
        os.makedirs(folder, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder))

    def show_protocol(self):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "AGENTS.md")
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))

    def about(self):
        from tesselab import __version__
        message_box(self, "About Tesselab",
                    f"Tesselab {__version__}\nA viewer for scientific data whose analyses are graphs of nodes, "
                    f"supplied by modules.", icon="info")

    # --- closing ----------------------------------------------------------------------------------------------------
    def closeEvent(self, event):
        if not self._confirm_unsaved(list(self.cards())) or not self._ask_save_view():
            event.ignore()
            return
        self.follow.set_on(False)
        worker.shutdown()
        super().closeEvent(event)
        _detach(weakref.ref(self))  # a closed window no longer filters the application's events

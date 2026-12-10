"""
The explorer on the left, as in the kufner viewer: the saved views found in the listed folders, then one section per
chosen procedure with the experiments it recognizes in the listed folders, grouped by series (the folder they lie
in). An experiment without a saved analysis for that procedure is light grey with "(new)"; one open in the current
tab is in the accent color. An experiment that two chosen procedures recognize stands in both sections. An open
analysis whose steps were changed in the graph window stands at the top of its procedure's section as an edited
procedure, with Save as procedure. The listed folders come last.

A double click opens an experiment (its saved analysis, or a new one), a view, or saves an edited procedure; the right
mouse button offers the rest. Ctrl+F filters.
"""
import os

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from tesselab import procedures as P
from tesselab.gui import theme

ROLE_KIND, ROLE_PATH, ROLE_PROCEDURE = (Qt.ItemDataRole.UserRole, Qt.ItemDataRole.UserRole + 1,
                                        Qt.ItemDataRole.UserRole + 2)
VIEW_SUFFIX = ".tesselab-view"


def find_views(folders) -> list[str]:
    """The saved views (*.tesselab-view) in the folders and their subfolders (hidden folders skipped)."""
    found = []
    for root in folders:
        for folder, dirs, files in os.walk(root):
            dirs[:] = sorted((d for d in dirs if d not in P.SKIP and not d.startswith(".")), key=P.natural_key)
            found += [os.path.join(folder, n) for n in sorted(files, key=P.natural_key) if n.endswith(VIEW_SUFFIX)]
    return list(dict.fromkeys(os.path.abspath(f) for f in found))


class Explorer(QtWidgets.QWidget):
    open_experiment = QtCore.Signal(str, str)   # procedure full id, experiment path
    open_view = QtCore.Signal(str)
    save_procedure = QtCore.Signal(str)         # the analysis file (or id) of an analysis with edited steps
    show_edited = QtCore.Signal(str)
    add_folder = QtCore.Signal()
    remove_folder = QtCore.Signal(str)
    choose_procedures = QtCore.Signal()

    def __init__(self):
        super().__init__(objectName="sidebar")
        self.registry, self.folders, self.chosen = None, [], []
        self.open_paths, self.edited, self.extra_views = set(), [], []
        self.found = {}  # procedure full id -> [experiment paths] (refresh)
        self.views = []
        layout = QtWidgets.QVBoxLayout(self)
        # inside the panel (paintEvent), which leaves the chrome around it (theme.GAP); right of it is the splitter
        gap = theme.GAP
        layout.setContentsMargins(gap + 10, gap + 8, 6, gap + 8)
        layout.setSpacing(6)
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(4)
        self.title = QtWidgets.QLabel("EXPERIMENTS", objectName="project_label")
        head.addWidget(self.title, 1)
        for name, tip, signal in (("folder", "Add a folder with your data (Ctrl+O)", self.add_folder),
                                  ("graph", "Choose the procedures", self.choose_procedures)):
            button = theme.icon_button(name, tip)
            button.clicked.connect(signal)
            head.addWidget(button)
        refresh = theme.icon_button("refresh", "Look for new experiments and views")
        refresh.clicked.connect(self.refresh)
        head.addWidget(refresh)
        layout.addLayout(head)
        self.filter = QtWidgets.QLineEdit(placeholderText="Filter (Ctrl+F)")
        self.search_icon = self.filter.addAction(theme.icon("search", theme.color("muted")),
                                                 QtWidgets.QLineEdit.ActionPosition.LeadingPosition)
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._apply_filter)
        layout.addWidget(self.filter)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.tree.itemDoubleClicked.connect(self._activated)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        layout.addWidget(self.tree)
        self.setMinimumWidth(200)

    def paintEvent(self, event):
        """A rounded panel in the page color, its top level with the tabs' tops."""
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(theme.color("page")))
        gap = theme.GAP
        painter.drawRoundedRect(QtCore.QRectF(self.rect()).adjusted(gap, gap, 0, -gap), theme.PANEL_R, theme.PANEL_R)
        painter.end()

    def set_state(self, registry, folders, chosen, extra_views=()):
        """The modules, the listed folders, the chosen procedures (full ids) and views found elsewhere (the folder
        of the view opened last)."""
        self.registry, self.folders, self.chosen = registry, list(folders), list(chosen)
        self.extra_views = list(extra_views)
        self.refresh()

    def set_open(self, paths):
        """The analysis files (and the view) open in the current tab, marked in the accent color."""
        self.open_paths = {os.path.abspath(p) for p in paths if p}
        self._mark_open()

    def set_edited(self, edited):
        """[(procedure full id, label, key)]: open analyses whose steps differ from their procedure's."""
        if edited != self.edited:
            self.edited = list(edited)
            self.refresh(scan=False)

    def update_icons(self):
        """After a change of theme (the buttons are recolored by theme.recolor_icons)."""
        self.search_icon.setIcon(theme.icon("search", theme.color("muted")))

    def procedures(self):
        known = self.registry.procedures() if self.registry else {}
        return [known[i] for i in self.chosen if i in known]

    def refresh(self, scan=True):
        """Build the list again; scan: look into the folders again (else only the edited procedures changed)."""
        chosen = self.procedures()
        if scan:
            registry = self.registry
            self.found = P.find_experiments(
                [f for f in self.folders if os.path.isdir(f)], chosen,
                detect=lambda p, path: registry.function(p.module, p.detect)(path)) if chosen else {}
            self.views = find_views([f for f in self.folders if os.path.isdir(f)] + self.extra_views)
        expanded = {self._key(item): item.isExpanded() for item in self._all_items() if item.childCount()}
        self.tree.clear()
        bold = QtGui.QFont()
        bold.setBold(True)

        def heading(parent, text, key, tip=""):
            item = QtWidgets.QTreeWidgetItem([text])
            item.setFont(0, bold)
            item.setToolTip(0, tip)
            item.setData(0, ROLE_KIND, "heading")
            item.setData(0, ROLE_PATH, key)
            (parent.addChild if parent is not None else self.tree.addTopLevelItem)(item)
            item.setExpanded(expanded.get(key, True))
            return item

        if self.views:
            group = heading(None, "Saved views", "views")
            for path in self.views:
                item = QtWidgets.QTreeWidgetItem([os.path.basename(path)[:-len(VIEW_SUFFIX)]])
                item.setData(0, ROLE_KIND, "view")
                item.setData(0, ROLE_PATH, path)
                item.setToolTip(0, path)
                group.addChild(item)
        if not chosen:
            self._hint("No procedure chosen: the second button above chooses them.")
        for procedure in chosen:
            section = heading(None, procedure.name, "procedure:" + procedure.full_id,
                              (procedure.help + "\n" if procedure.help else "") + procedure.full_id)
            for full_id, label, key in self.edited:
                if full_id == procedure.full_id:
                    item = QtWidgets.QTreeWidgetItem([f"✎ {label}: edited steps"])
                    item.setData(0, ROLE_KIND, "edited")
                    item.setData(0, ROLE_PATH, key)
                    item.setToolTip(0, "The steps of this open analysis differ from the procedure's. Double-click to "
                                       "save them as a procedure of your own.")
                    item.setForeground(0, QtGui.QColor(theme.color("accent")))
                    section.addChild(item)
            experiments = self.found.get(procedure.full_id, [])
            if not experiments:
                empty = QtWidgets.QTreeWidgetItem(["nothing recognized in the listed folders" if self.folders
                                                   else "add a folder with your data"])
                empty.setForeground(0, QtGui.QColor(theme.color("muted")))
                empty.setFlags(Qt.ItemFlag.ItemIsEnabled)
                section.addChild(empty)
            series_items = {}
            for path in experiments:
                series, name = self._series(path)
                if series not in series_items:
                    series_items[series] = heading(section, series, f"series:{procedure.full_id}:{series}")
                saved = os.path.isfile(P.analysis_path(procedure, path))
                item = QtWidgets.QTreeWidgetItem([name if saved else f"{name}  (new)"])
                item.setData(0, ROLE_KIND, "experiment")
                item.setData(0, ROLE_PATH, path)
                item.setData(0, ROLE_PROCEDURE, procedure.full_id)
                item.setToolTip(0, path + ("" if saved else "\nNo analysis saved yet: double-click to start one."))
                item.setData(0, Qt.ItemDataRole.UserRole + 3, saved)
                series_items[series].addChild(item)
        if self.folders:
            group = heading(None, "Folders", "folders")
            for folder in self.folders:
                item = QtWidgets.QTreeWidgetItem([os.path.basename(os.path.normpath(folder)) or folder])
                item.setData(0, ROLE_KIND, "folder")
                item.setData(0, ROLE_PATH, folder)
                item.setToolTip(0, folder + ("" if os.path.isdir(folder) else "\n(not found)"))
                group.addChild(item)
        else:
            self._hint("No folder listed: the folder button above adds one.")
        self._mark_open()
        self._apply_filter(self.filter.text())

    def _hint(self, text):
        item = QtWidgets.QTreeWidgetItem([text])
        item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        item.setForeground(0, QtGui.QColor(theme.color("muted")))
        self.tree.addTopLevelItem(item)

    def _series(self, path):
        """(series, name) of an experiment: the folder it lies in, relative to the listed folder holding it."""
        parent = os.path.dirname(os.path.normpath(path))
        name = os.path.basename(os.path.normpath(path))
        for root in sorted(self.folders, key=len, reverse=True):
            root = os.path.abspath(root)
            if parent == root or parent.startswith(root + os.sep):
                relative = os.path.relpath(parent, os.path.dirname(root))
                return relative.replace(os.sep, "/"), name
        return parent, name

    @staticmethod
    def _key(item):
        return item.data(0, ROLE_PATH) or item.text(0)

    def _all_items(self):
        stack = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while stack:
            item = stack.pop()
            yield item
            stack += [item.child(i) for i in range(item.childCount())]

    def _mark_open(self):
        for item in self._all_items():
            kind = item.data(0, ROLE_KIND)
            if kind not in ("experiment", "view"):
                continue
            path = item.data(0, ROLE_PATH)
            if kind == "experiment":
                procedure = self.registry.procedures().get(item.data(0, ROLE_PROCEDURE)) if self.registry else None
                path = P.analysis_path(procedure, path) if procedure else path
            is_open = os.path.abspath(path) in self.open_paths
            font = item.font(0)
            font.setBold(is_open)
            item.setFont(0, font)
            saved = kind == "view" or item.data(0, Qt.ItemDataRole.UserRole + 3)
            item.setForeground(0, QtGui.QColor(theme.color("accent" if is_open else "ink" if saved else "muted")))

    def _apply_filter(self, text):
        words = text.lower().split()
        for item in self._all_items():
            if item.data(0, ROLE_KIND) in ("experiment", "view", "edited", "folder"):
                item.setHidden(not all(w in item.text(0).lower() for w in words))

    def focus_filter(self):
        self.filter.setFocus()
        self.filter.selectAll()

    def _activated(self, item):
        kind, path = item.data(0, ROLE_KIND), item.data(0, ROLE_PATH)
        if kind == "experiment":
            self.open_experiment.emit(item.data(0, ROLE_PROCEDURE), path)
        elif kind == "view":
            self.open_view.emit(path)
        elif kind == "edited":
            self.save_procedure.emit(path)

    def _menu(self, position):
        item = self.tree.itemAt(position)
        kind = item.data(0, ROLE_KIND) if item is not None else None
        if kind not in ("experiment", "view", "edited", "folder"):
            return
        path = item.data(0, ROLE_PATH)
        menu = QtWidgets.QMenu(self)
        if kind == "experiment":
            menu.addAction("Open", lambda: self.open_experiment.emit(item.data(0, ROLE_PROCEDURE), path))
        elif kind == "view":
            menu.addAction("Open", lambda: self.open_view.emit(path))
        elif kind == "edited":
            menu.addAction("Save as procedure…", lambda: self.save_procedure.emit(path))
            menu.addAction("Show the analysis", lambda: self.show_edited.emit(path))
            menu.exec(self.tree.viewport().mapToGlobal(position))
            return
        elif kind == "folder":
            menu.addAction("Remove from the list", lambda: self.remove_folder.emit(path))
        folder = path if os.path.isdir(path) else os.path.dirname(path)
        menu.addAction("Show in the file manager",
                       lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder)))
        menu.exec(self.tree.viewport().mapToGlobal(position))

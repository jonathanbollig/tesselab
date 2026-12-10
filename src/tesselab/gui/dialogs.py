"""
Dialogs: linking an input to another analysis, the command palette, the list of modules, choosing the procedures.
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
    """Choose the procedures to work with (one or more): the explorer lists the experiments they recognize, one
    section each. chosen: the full ids checked at first."""

    def __init__(self, window, registry, chosen=()):
        super().__init__(window)
        self.setWindowTitle("Procedures")
        self.resize(560, 380)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel("Which procedures do you want to work with? The explorer lists the "
                                          "experiments each of them recognizes in your folders.", wordWrap=True))
        self.list = QtWidgets.QListWidget()
        for procedure in sorted(registry.procedures().values(), key=lambda p: (p.user, p.name.lower())):
            source = "your own" if procedure.user else procedure.module.name
            item = QtWidgets.QListWidgetItem(f"{procedure.name}   ({source})")
            item.setData(Qt.ItemDataRole.UserRole, procedure.full_id)
            item.setToolTip(procedure.help or procedure.full_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if procedure.full_id in chosen else Qt.CheckState.Unchecked)
            self.list.addItem(item)
        self.list.itemDoubleClicked.connect(lambda item: item.setCheckState(
            Qt.CheckState.Unchecked if item.checkState() == Qt.CheckState.Checked else Qt.CheckState.Checked))
        layout.addWidget(self.list, 1)
        if not self.list.count():
            layout.addWidget(QtWidgets.QLabel("No procedure is installed: Modules → Modules… shows which modules were "
                                              "found.", wordWrap=True, objectName="hint"))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok |
                                             QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def chosen(self) -> list[str]:
        return [self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.CheckState.Checked]

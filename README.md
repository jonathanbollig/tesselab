# Tesselab
> **Work in progress, published for testing only.** Tesselab is at version 0.1. Features are missing, things break, and nothing is stable: the module protocol, the file formats and the look of the window can all change without notice. It has been used on Linux only. Please do not rely on it for results you need.

> **No license yet.** The terms are still being clarified with my institute. Until a license is added, all rights are reserved: the code is public to read and to try out, not yet to reuse or redistribute.

> **Install.** `pipx install tesselab` (or `uv tool install tesselab`, or `pip install tesselab`), then `tesselab desktop` puts it into the app menu (Linux). This is a pre-release. Straight from GitHub: `pipx install git+https://github.com/jonathanbollig/tesselab.git`.

A desktop viewer for scientific data in which every analysis is a small graph of nodes that you can see, rewire and save. You choose a procedure (say, a transient absorption global analysis), open a folder of measurements and double-click an experiment: you get its plots and results, and then drag a cursor, change a parameter or rewire a node: only what depends on the change is computed again.

![Tesselab showing a transient absorption analysis in the dark theme](https://raw.githubusercontent.com/jonathanbollig/tesselab/main/docs/images/window_ta_dark.png)
*A transient absorption analysis of synthetic sample data: a map with a crosshair, and the spectrum and the kinetic at the crosshair, with the fitted lifetimes in the header. Tesselab draws it; the nodes behind it come from a module.*
## The idea in one picture
![Modules supply nodes and procedures; a procedure turns an experiment into an analysis, a small graph of nodes; Tesselab runs it and shows one card per analysis in a tab of its window](https://raw.githubusercontent.com/jonathanbollig/tesselab/main/docs/images/big-picture.svg)
- **Data stays data.** You point Tesselab at the folders of your measurements. It only reads your files; when you save an analysis, it writes one small file next to the data (`<procedure>.tesselab.json`), as a notebook entry beside the measurement.
- **An analysis is a graph.** Reading the files, correcting, fitting and showing the results are separate nodes, wired together. The graph is not hidden in a script: you can look at it, rewire it, and it is saved as one small JSON file.
- **Modules bring the science, Tesselab brings the rest.** A module is a folder of Python that supplies nodes for one kind of data. A module author writes plain numpy and never touches Qt or plotting code. The window, the forms for the parameters, the drawing, background processes, cache, undo, links and export are Tesselab's.
## Words used here
| Word | What it is |
|---|---|
| **Procedure** | What to do with one kind of data: the steps (nodes and their connections) from the files to the plots and results. Modules ship procedures; you can change the steps and save them as a procedure of your own. |
| **Experiment** | A data folder (or a single data file) that a procedure recognizes, for example one measurement's folder. |
| **Analysis** | An experiment worked through a procedure, with the values you set. Saved as one small file next to the data. In the window it is simply the experiment you opened. |
| **Explorer** | The sidebar of the window: per chosen procedure, the experiments it finds in your folders, grouped by series; "(new)" in grey where nothing is saved yet. Your saved views stand on top. |
| **View** | A saved window: the folders, the chosen procedures, the tabs and their experiments. Saved only when you say so. |
| **Module** | A folder of Python that supplies nodes and procedures for one kind of data (an instrument, a method). |
| **Node** | One step of an analysis. There are three kinds: **readers** read files, **compute nodes** compute, **views** show results. |
| **Graph** | The steps of an analysis drawn as boxes and wires, in the graph window: to understand what happens, and to change it. |
| **Variable** | A named value, such as a wavelength, that parameters of several nodes are bound to. Drag the cursor in a plot and every node bound to it follows. |
| **Card** | An analysis in the window: a header with its name, key results and buttons, then one section per view with its plots and parameters. |
| **Tab** | A page of the window. It holds one or more cards, for example two experiments next to each other. |
| **Link** | Cards of a tab can be linked (the chain button): zoom, cursors and open sections move together, to compare experiments. A node's input can also be linked to an output of another analysis. |
## The window
![The window with numbered parts](https://raw.githubusercontent.com/jonathanbollig/tesselab/main/docs/images/window_annotated.png)
*A quantum yield analysis of a UV irradiation experiment (the sample of the built-in UV module).*
1. **Rail**: the menu (☰), fold the explorer, add a folder, recent folders and views, the graph, save, save all.
2. **Explorer**: per chosen procedure the experiments in your folders; double-click one to open it.
3. **Tabs**: each holds cards. An analysis can be open in several tabs; they share one state and one undo history.
4. **Card**: one analysis. The one with the blue frame is the active card: Save, Undo and Export act on it.
5. **Card header**: status dot, name, key results, then undo, redo, graph, save, export and link.
6. **View**: a section of the card. Readers and compute nodes sit folded below the views, under "Details".
7. **Plot**: drawn from a description; cursors, picks and ranges in it set parameters of the nodes (drag the red λ line and the quantum yield follows).
## Nodes and the graph
![Three kinds of nodes: readers read files, compute nodes compute, views show results; Datasets travel along the wires and only views have plots](https://raw.githubusercontent.com/jonathanbollig/tesselab/main/docs/images/node-kinds.svg)
Three kinds of node keep apart what a script usually mixes up. **Readers** only read, **compute nodes** only compute, and only **views** have plots. A node says what data it needs and what it gives; Tesselab wires an output to an input where the shape of the data fits, and offers only connections that make sense.

![The graph window of the UV analysis](https://raw.githubusercontent.com/jonathanbollig/tesselab/main/docs/images/graph_uv_light.png)
*The graph window of the same analysis. Blue boxes read files, white boxes compute, the green box is the view that becomes the card's section. Dots on the left of a box are its inputs, dots on the right its outputs, with the size of the data beside them. Colored rows are parameters bound to a variable; the variables are listed at the top right.*

You can change the steps here: drag a wire from an output to an input, drop it on empty space to search for nodes that accept it, add or remove nodes, bind a parameter to a variable. Everything has a right-click menu, and every step can be undone. Changed steps show in the explorer as an edited procedure; Save as procedure keeps them for other experiments.
## Design philosophy
- **Simple and visible.** The structure of an analysis should be something you can look at, not something you have to read out of code. Few concepts, plain files, no database.
- **Everything a node returns is data.** Outputs are labelled arrays with units (xarray Datasets), and plots are descriptions of plots, not widgets. That is what lets Tesselab run nodes in background processes, cache them, export every plot as PDF and as JSON, and one day draw with another library, without any module changing.
- **Wires by shape, not by agreement.** An input says "a matrix and its two axes" or "absorbance by wavelength", and any output that fits can be connected, names first. Nodes from different modules combine without knowing each other.
- **Fast enough to drag.** A viewer is for trying things, so a cursor drag has to feel instant. Every result is stored under a fingerprint of everything it depends on, including the content of its inputs, so only what changed runs again (first picture below).
- **Many experiments, one procedure.** The steps belong to the procedure; each analysis file next to the data keeps only what belongs to that sample (second picture below).
- **Checkable modules.** Nodes are pure functions of their inputs and parameters. `tesselab check` runs a module on its sample data, tests every output and renders every plot to a picture to look at. The UV module reproduces the numbers of the author's earlier program bit for bit.
- **Written by people or by an LLM.** One protocol file, [AGENTS.md](https://github.com/jonathanbollig/tesselab/blob/main/src/tesselab/AGENTS.md), is enough to write a module; `tesselab new module` starts from one that already passes the check.
- **Follows your files.** The window follows changes on disk (Modules → Follow changes on disk, on unless you switch it off): when a file an open analysis reads changes (a measurement still being written, a corrected CSV), that analysis is computed again; when a module's code changes (you or an LLM edit it), the module is reloaded and its nodes run again. Only what a change concerns runs again, and the status bar says what happened. Without it, Modules → Reload modules (Ctrl+Shift+R) does the same by hand.

![Dragging the wavelength line changes one variable; only the nodes that depend on it run again, all others are reused](https://raw.githubusercontent.com/jonathanbollig/tesselab/main/docs/images/drag-and-reuse.svg)

![Your folders of experiments, each analysis saved as a small file next to its data; procedures come from modules or from your own folder; a view is a file you save where you like](https://raw.githubusercontent.com/jonathanbollig/tesselab/main/docs/images/files.svg)
## What is included
| Module | What it does |
|---|---|
| `table` (built in) | A CSV table of series. |
| `chemometrics` (built in) | SVD and MCR-ALS of any matrix. |
| `transient_absorption` (built in) | Pump-probe ΔA measurements (HARPIA `.dat`, Surface Xplorer `.ufs` and `.csv`, text matrices): corrections as a list of steps (background, solvent, chirp, time zero, crops, binning, …) that can be proposed automatically, a map with spectrum and kinetic at a crosshair, SVD and lifetime density, an automatic analysis that chooses the number of lifetimes and reports its checks as traffic lights, a global fit of your own model, a target model from a written mechanism, and a cross-check with KiMoPack where that is installed. The numerics are a copy of the engine of TA Workbench by Arijit Mukherjee, so the numbers are the same as in that program. Its procedure is "Transient absorption". Comes with a synthetic sample. |
| `uv_photochemistry` (built in) | Quantum yields of stepwise UV irradiation from UV-Vis spectra and power meter traces. It carries a copy of the five files it needs from the author's own analysis package `kufner_uv_analysis` (private), so it runs on its own; the author checks its numbers against the original, bit for bit. Its procedure is "kufner quantum yield". Comes with the sample of one experiment. |

![The graph of the transient absorption analysis](https://raw.githubusercontent.com/jonathanbollig/tesselab/main/docs/images/graph_ta_dark.png)
*The graph of the transient absorption analysis: two readers (the measurement and an optional solvent scan), the corrections, the automatic analysis, a global fit and a target model that start from it, and the views. Variables tie nodes together: the wavelength and the delay of the crosshair, the pump wavelength, and the chirp onsets picked in the Chirp view and used by the corrections.*
## Try it
Python 3.11 or newer. The sample data are in this repository, so start from a clone:
```
git clone https://github.com/jonathanbollig/tesselab.git
cd tesselab
pip install -e .          # or: uv sync, then put uv run before each tesselab command
mkdir demo
cp src/tesselab/builtin_modules/transient_absorption/sample/ta_matrix.csv demo/
tesselab demo
```
In the popup choose "Transient absorption". The explorer lists `ta_matrix.csv` under it; double-click it: the procedure makes the analysis, and Ctrl+S saves it as `demo/ta_matrix.csv.ta-analysis.tesselab.json`. Drag the crosshair, then press Run on "Automatic analysis" under Details (it takes about half a minute): the lifetimes appear in the header and the report in the automatic analysis's section. Open the graph with the graph button in the card header (Ctrl+G), change a parameter, press Ctrl+Z. Right-click anything for its menu.

| Command | What |
|---|---|
| `tesselab [path]` | The window: a data folder, an analysis file or a saved view (`.tesselab-view`). `tesselab --help` lists everything, `tesselab --version` the version. |
| `tesselab check <module folder>` | Checks a module on its sample data and renders its plots to `<module>/check/`. |
| `tesselab new module <folder>` | A minimal module that already passes the check, to start from. |
| `tesselab export <analysis.json> [-o out.pdf]` | PDF of every plot and a JSON of the plotted data, without a window. |
| `tesselab modules` | Lists the modules and procedures Tesselab finds. |
| `tesselab desktop [--remove]` | An entry in the app menu with its icon (Linux: KDE, GNOME and other freedesktop desktops). It starts the Tesselab of the environment the command runs in. |

`--modules <folder>` (before the command) adds a folder of modules. Tesselab also finds modules in your user folder (`~/.local/share/tesselab/modules/` on Linux), among its own, in installed packages, and in folders named in `TESSELAB_MODULE_PATH`. Your own procedures are in `~/.local/share/tesselab/procedures/`, the cache in `~/.cache/tesselab/`.
## Status
- **Works:** the window with tabs, cards, undo and redo, saving, linked cards, PDF and JSON export; the graph window; procedures, your own ones too; saved views; the three kinds of node; the four modules above; the command line.
- **Missing or rough:** plot settings (colormap, which spectra are shown); connecting several sources to one input in the window; the look has been checked on one Linux desktop only. Windows and macOS are prepared but untested.
- **Not frozen:** the module protocol (`api = 1`) is frozen only once a third module, written from AGENTS.md alone, works; so far there are two (UV and TA). Until then anything may change.
## Documentation and tests
- [AGENTS.md](https://github.com/jonathanbollig/tesselab/blob/main/src/tesselab/AGENTS.md): the module protocol, for people and LLMs; copied into every new module.
- [CLAUDE.md](https://github.com/jonathanbollig/tesselab/blob/main/CLAUDE.md): how the code is organized, the decisions and their reasons, how to work on it.
- `uv run pytest` (or `pytest` in an environment with Tesselab and pytest) runs the tests: the core, the window (offscreen) and the modules. It takes several minutes; the comparison with the original `kufner_uv_analysis` is skipped where that package is not installed.
- `docs/images/` holds the pictures of this page; `tools/readme_images.py` and `tools/readme_diagrams.py` make them again.
## License
None yet, see the note at the top.

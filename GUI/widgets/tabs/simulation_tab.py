import inspect

from PyQt5.QtCore import QDir, QLocale
from PyQt5.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
)

import src.interactions as interactions
from GUI.widgets.tabs.settings_tab_base import SettingsTab, signals_blocked

TABLE_INTERACTION = "Lithium6DiagonalizerTableInteraction"


class SimulationSettingsTab(SettingsTab):
    """
    Tab for simulation run settings, backed by a FileModel.
    Fields are loaded from the model on setModel(), and changes are
    written back via model.set(...).
    """

    SECTION = "Simulation"

    def _init_ui(self) -> None:
        layout = QFormLayout(self)

        # defaultStepSpin
        self.defaultStepSpin = QDoubleSpinBox()
        self.defaultStepSpin.setRange(0, 100)
        self.defaultStepSpin.setMaximumWidth(284)
        self.defaultStepSpin.setLocale(QLocale(QLocale.C))
        self.defaultStepSpin.setSuffix(" μs")
        self.defaultStepSpin.setDecimals(1)
        self.defaultStepSpin.setSingleStep(0.1)
        layout.addRow("Default Time Step:", self.defaultStepSpin)

        # Field-change sub-step control (0 G = |B| tiers of the field model)
        self.substepCapSpin = QDoubleSpinBox()
        self.substepCapSpin.setRange(0.0, 10.0)
        self.substepCapSpin.setDecimals(3)
        self.substepCapSpin.setSingleStep(0.05)
        self.substepCapSpin.setLocale(QLocale(QLocale.C))
        self.substepCapSpin.setMaximumWidth(284)
        self.substepCapSpin.setSuffix(" G")
        self.substepCapSpin.setSpecialValueText("|B| tiers")
        layout.addRow("Sub-step Field Cap:", self.substepCapSpin)

        self.substepMaxSpin = QDoubleSpinBox()
        self.substepMaxSpin.setRange(1.0, 1000.0)
        self.substepMaxSpin.setDecimals(1)
        self.substepMaxSpin.setLocale(QLocale(QLocale.C))
        self.substepMaxSpin.setMaximumWidth(284)
        self.substepMaxSpin.setSuffix(" μm")
        layout.addRow("Max Sub-step Length:", self.substepMaxSpin)

        # Step resolution
        self.resolutionSpin = QSpinBox()
        self.resolutionSpin.setRange(1, 1_000_000)
        self.resolutionSpin.setMaximumWidth(284)
        layout.addRow("Step Resolution:", self.resolutionSpin)

        # Max live time (ms)
        self.maxTimeSpin = QDoubleSpinBox()
        # force “.” as decimal point:
        self.maxTimeSpin.setLocale(QLocale(QLocale.C))
        self.maxTimeSpin.setRange(0.0, 1e6)
        self.maxTimeSpin.setDecimals(1)
        self.maxTimeSpin.setMaximumWidth(284)
        layout.addRow("Simulated Time (ms):", self.maxTimeSpin)

        # Random Seed
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 1000000)
        self.seed_spin.setMaximumWidth(284)
        layout.addRow("Random Seed", self.seed_spin)

        # Interaction class
        self.interactionCombo = QComboBox()
        names = [
            name
            for name, obj in inspect.getmembers(interactions, inspect.isclass)
        ]
        self.interactionCombo.addItems(names)
        self.interactionCombo.setMaximumWidth(284)
        layout.addRow("Interaction:", self.interactionCombo)

        # Interaction table file (used by Lithium6DiagonalizerTableInteraction).
        # The row is always shown but enabled only when that model is selected.
        self.interactionTableFileEdit = QLineEdit()
        self.interactionTableFileEdit.setMaximumWidth(284)
        self.interactionTableFileBrowse = QPushButton("Browse…")
        table_row = QHBoxLayout()
        table_row.addWidget(self.interactionTableFileEdit)
        table_row.addWidget(self.interactionTableFileBrowse)
        layout.addRow("Interaction Table (.npz):", table_row)

        # Rate Mode Settings Group
        self.rateGroup = QGroupBox("Rate Mode Settings")
        rate_layout = QFormLayout(self.rateGroup)
        self.rateGroup.setMaximumWidth(500)
        # Enable/Disable Rate Mode
        self.rateRadioBtn = QRadioButton("Enable")
        rate_layout.addRow("Rate Mode:", self.rateRadioBtn)

        # Flux Spin Box (10^7 1/s)
        self.fluxSpin = QDoubleSpinBox()
        self.fluxSpin.setRange(0.0, 1e3)  # Represented in 10^7 1/s
        self.fluxSpin.setDecimals(2)
        self.fluxSpin.setSingleStep(0.1)
        self.fluxSpin.setLocale(QLocale(QLocale.C))
        self.fluxSpin.setMaximumWidth(500)
        self.fluxSpin.setSuffix(" ×10⁹ 1/s")
        rate_layout.addRow("Flux:", self.fluxSpin)

        # Macroparticle Factor Spin Box
        self.macroparticleSpin = QSpinBox()
        self.macroparticleSpin.setRange(1, 1_000_000)
        self.macroparticleSpin.setValue(5000)
        self.macroparticleSpin.setMaximumWidth(500)
        rate_layout.addRow("Macroparticle Factor:", self.macroparticleSpin)

        # Injection cutoff: stop injecting atoms at this time (0 = whole sim)
        self.injectionCutoffSpin = QDoubleSpinBox()
        self.injectionCutoffSpin.setRange(0.0, 1e6)
        self.injectionCutoffSpin.setDecimals(1)
        self.injectionCutoffSpin.setLocale(QLocale(QLocale.C))
        self.injectionCutoffSpin.setMaximumWidth(500)
        self.injectionCutoffSpin.setSuffix(" ms")
        self.injectionCutoffSpin.setSpecialValueText("= Simulated Time")
        rate_layout.addRow("Injection Cutoff:", self.injectionCutoffSpin)

        # Estimated number of simulated atoms (read-only)
        self.estimatedAtomsEdit = QLineEdit()
        self.estimatedAtomsEdit.setReadOnly(True)
        self.estimatedAtomsEdit.setPlaceholderText("—")  # or "0"
        self.estimatedAtomsEdit.setMaximumWidth(500)
        rate_layout.addRow(
            "Est. # of Simulated Atoms:", self.estimatedAtomsEdit
        )

        layout.addRow(self.rateGroup)
        # End Rate Settings Group

        self._update_table_file_enabled()

    def _connect_signals(self) -> None:

        # commit changes on edit/value change

        self.defaultStepSpin.valueChanged.connect(
            lambda v: self._update_model("default_time_step", v)
        )
        self.substepCapSpin.valueChanged.connect(
            lambda v: self._update_model("substep_field_cap", v)
        )
        self.substepMaxSpin.valueChanged.connect(
            lambda v: self._update_model("substep_max_length", v)
        )
        # Connect Signal for the Step Resolution SpinBox
        self.resolutionSpin.valueChanged.connect(
            lambda v: self._update_model("step_resolution", v)
        )

        # Connect Signals for the Maximum Simulation Time SpinBox
        self.maxTimeSpin.valueChanged.connect(
            lambda v: self._update_model("simulated_time", v)
        )
        self.maxTimeSpin.valueChanged.connect(self._estimate_atom_count)

        # Connect Signal for the Interaction Selection ComboBox
        self.interactionCombo.currentTextChanged.connect(
            lambda t: self._update_model("interaction", t)
        )

        # Interaction table-file path (Lithium6DiagonalizerTableInteraction)
        self.interactionTableFileEdit.textChanged.connect(
            lambda t: self._update_model("interaction_table_file", t)
        )
        self.interactionTableFileBrowse.clicked.connect(
            self._browse_table_file
        )
        self.interactionCombo.currentTextChanged.connect(
            self._update_table_file_enabled
        )

        # Connect Signal for the Random Seed SpinBox
        self.seed_spin.valueChanged.connect(
            lambda v: self._update_model("random_seed", v)
        )

        # Connect Signal for the Rate Mode RadioButton
        self.rateRadioBtn.toggled.connect(self._on_rate_mode_toggled)
        self.rateRadioBtn.toggled.connect(
            lambda v: self._update_model("rate_mode", v)
        )

        # Connect Signals for the Flux SpinBox
        self.fluxSpin.valueChanged.connect(
            lambda v: self._update_model("flux", v)
        )
        self.fluxSpin.valueChanged.connect(self._estimate_atom_count)

        # Connect Signals for the Macroparticle SpinBox
        self.macroparticleSpin.valueChanged.connect(
            lambda v: self._update_model("macro_particle_weight", v)
        )
        self.macroparticleSpin.valueChanged.connect(self._estimate_atom_count)

        # Connect Signal for the Injection Cutoff SpinBox
        self.injectionCutoffSpin.valueChanged.connect(
            lambda v: self._update_model("injection_cutoff_time", v)
        )

    def setModel(self, model) -> None:
        self._model = model
        widgets = (
            self.resolutionSpin,
            self.maxTimeSpin,
            self.defaultStepSpin,
            self.substepCapSpin,
            self.substepMaxSpin,
            self.seed_spin,
            self.interactionCombo,
            self.interactionTableFileEdit,
            self.rateRadioBtn,
            self.fluxSpin,
            self.macroparticleSpin,
            self.injectionCutoffSpin,
        )
        try:
            with signals_blocked(*widgets):
                self.defaultStepSpin.setValue(
                    model.safe_get(
                        "Simulation", "default_time_step", default=10
                    )
                )
                self.substepCapSpin.setValue(
                    model.safe_get(
                        "Simulation", "substep_field_cap", default=0.2
                    )
                )
                self.substepMaxSpin.setValue(
                    model.safe_get(
                        "Simulation", "substep_max_length", default=50.0
                    )
                )
                self.resolutionSpin.setValue(
                    model.safe_get("Simulation", "step_resolution", default=10)
                )
                self.maxTimeSpin.setValue(
                    model.safe_get("Simulation", "simulated_time", default=3)
                )
                self.seed_spin.setValue(
                    model.safe_get("Simulation", "random_seed", default=0)
                )
                self.rateRadioBtn.setChecked(
                    model.safe_get("Simulation", "rate_mode", default=False)
                )
                self.fluxSpin.setValue(
                    model.safe_get("Simulation", "flux", default=3)
                )
                self.macroparticleSpin.setValue(
                    model.safe_get(
                        "Simulation", "macro_particle_weight", default=5000
                    )
                )
                self.injectionCutoffSpin.setValue(
                    model.safe_get(
                        "Simulation", "injection_cutoff_time", default=0
                    )
                )

                self.interactionTableFileEdit.setText(
                    model.safe_get(
                        "Simulation", "interaction_table_file", default=""
                    )
                )

                interaction = model.safe_get(
                    "Simulation",
                    "interaction",
                    default="Lithium18LevelTableInteraction",
                )
                if interaction:
                    idx = self.interactionCombo.findText(interaction)
                    if idx >= 0:
                        self.interactionCombo.setCurrentIndex(idx)
        except Exception as e:
            # Show a warning and continue with defaults
            QMessageBox.warning(
                self,
                "Load Error",
                f"Some simulation settings failed to load.\n\n{e}",
            )

        self._update_table_file_enabled()
        self._estimate_atom_count()

    def _browse_table_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Interaction Table", filter="NumPy tables (*.npz)"
        )
        if path:
            self.interactionTableFileEdit.setText(
                QDir().relativeFilePath(path)
            )

    def _update_table_file_enabled(self, *_) -> None:
        """Enable the table-file row only for the table diagonalizer model."""
        is_table = self.interactionCombo.currentText() == TABLE_INTERACTION
        self.interactionTableFileEdit.setEnabled(is_table)
        self.interactionTableFileBrowse.setEnabled(is_table)

    def _on_rate_mode_toggled(self, checked) -> None:
        # Enable/disable just the Flux and Macroparticle spin boxes
        self.fluxSpin.setEnabled(checked)
        self.macroparticleSpin.setEnabled(checked)
        self.injectionCutoffSpin.setEnabled(checked)

    def _estimate_atom_count(self) -> None:

        rate = self.fluxSpin.value() * 1e9
        simulation_time = self.maxTimeSpin.value() * 1e-3
        macro_particle_factor = self.macroparticleSpin.value()
        number_of_atoms = round(rate * simulation_time / macro_particle_factor)

        self.estimatedAtomsEdit.setText(str(number_of_atoms))

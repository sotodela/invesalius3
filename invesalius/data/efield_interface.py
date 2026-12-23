"""Generic, synchronous numerical Efield access for optional plugins.

No targeting, calibration, voltage conversion or stimulation policy lives here.
A fresh interface is requested for each operation; requests are rejected if the
loaded model changes. Callers must acquire the calculation lock for transactions.
"""

from types import SimpleNamespace
import numpy as np


class NumericalEfieldInterface:
    def __init__(self, panel):
        self._panel = panel
        for name in (
            "e_field_mesh",
            "coil",
            "coil_set",
            "ci",
            "co",
            "head_model_json",
            "path_meshes",
            "cortex_file",
            "meshes_file",
            "dIperdt_list",
            "lookup_table_path",
        ):
            setattr(self, name, getattr(panel, name, None))
        self.roi_radius_mm = getattr(panel, "efield_roi_radius_mm", 40.0)
        self._reported_dIperdt = getattr(panel, "_reported_dIperdt", None)
        navigation = panel.navigation
        # Restricted numerical capabilities, never the navigation controller itself.
        self.navigation = SimpleNamespace(
            neuronavigation_api=self,
            e_field_calculation_lock=navigation.e_field_calculation_lock,
            SetEfieldDisplayHeld=self.hold_display,
            MarkEfieldParametersChanged=getattr(
                navigation, "MarkEfieldParametersChanged", lambda: None
            ),
            efield_display_held=bool(getattr(navigation, "efield_display_held", False)),
        )

    def _check(self):
        if (
            self.e_field_mesh is not self._panel.e_field_mesh
            or self.coil != self._panel.coil
            or self.coil_set != self._panel.coil_set
            or self.head_model_json != getattr(self._panel, "head_model_json", None)
        ):
            raise ValueError(
                "Loaded Efield model changed; request a fresh numerical interface"
            )

    def hold_display(self, active=True):
        self._check()
        self._panel.navigation.SetEfieldDisplayHeld(active)

    def set_dIperdt(self, *, dIperdt):
        self._check()
        return self._panel.navigation.neuronavigation_api.set_dIperdt(dIperdt=dIperdt)

    def update_efield_vectorROI(self, **kwargs):
        self._check()
        return self._panel.navigation.neuronavigation_api.update_efield_vectorROI(
            **kwargs
        )

    def apply_currents(self, currents):
        """Set numerical A/s currents and keep the generic Efield controls in sync."""
        self._check()
        panel = self._panel
        controls = (
            [panel.input_coil1]
            if not panel.coil_set
            else [
                panel.input_coil1,
                panel.input_coil2,
                panel.input_coil3,
                panel.input_coil4,
                panel.input_coil5,
            ]
        )
        values = np.asarray(currents, float)
        dt = float(panel.input_dt.GetValue())
        if (
            values.shape != (len(controls),)
            or not np.all(np.isfinite(values))
            or not np.isfinite(dt)
            or dt <= 0
        ):
            raise ValueError(
                "One finite current per channel and positive dt in microseconds are required"
            )
        delta = values * dt * 1e-6
        if not np.all(np.isfinite(delta)):
            raise ValueError("Current/time values overflow")
        with panel.navigation.e_field_calculation_lock:
            self._check()
            if not self.set_dIperdt(dIperdt=values.tolist()):
                raise ValueError("Efield service rejected currents")
            for control, value in zip(controls, delta):
                control.ChangeValue(format(float(value), ".17g"))
            panel.input_coils = values.tolist()
            panel.navigation.MarkEfieldParametersChanged()
            panel.Send_dI_per_dt_to_report(values.tolist(), panel.ci, panel.co)

    def report_currents(self, currents):
        self._check()
        self._panel.Send_dI_per_dt_to_report(currents, self.ci, self.co)

# Numerical Efield and visualization interface for plugins

Plugins can calculate and display Efields using the loaded model without
accessing the Efield panel or navigation controller directly. The interface
contains no optimization, calibration, voltage conversion or stimulation logic.

## Numerical access

Request a fresh `NumericalEfieldInterface` using the synchronous pubsub topic
`Get numerical Efield interface`, with a `callback(interface)` argument.
Request it on the GUI thread after the Efield panel and model are loaded.
Do not retain it across `Efield model changed` events. A snapshot rejects calls
when its mesh, coil model, coil-set selection or headmodel path changes.

The snapshot exposes mesh and coil geometry, model file paths, conductivity
metadata, the current ROI radius, the optional lookup-table path and numerical
current settings. `navigation` is a restricted capability namespace rather than
the navigation controller. It provides `e_field_calculation_lock`, a numerical
API proxy and display-hold/revision methods.

- `set_dIperdt(dIperdt=...)` and `update_efield_vectorROI(...)` forward to the
  numerical Efield service. Current derivatives use A/s.
- Hold `navigation.e_field_calculation_lock` across a set/calculate/restore
  transaction. Restore temporary current changes in `finally`.
- `apply_currents(currents)` updates the numerical settings and the existing
  channel controls atomically under that lock. The number of values must match
  the loaded single-coil or coil-set UI. It converts A/s to the panel's delta-I
  using its time interval in microseconds and invalidates queued live results.
- `hold_display(True)` suspends live updates and clears pending live results.
  Send `Return to live Efield`, or call `hold_display(False)`, to resume.

`invesalius.data.efield_numerics` provides channel-vector extraction,
full-mesh combined Efield calculation, unit-channel basis calculation and mesh
connectivity extraction. Basis calculation and temporary combined calculations
restore the previous numerical currents, including on failure. These helpers
must be called within the transaction lock.

## Efield values and surface picking

`Show Efield values` takes `efield_norms`, optional `id_list`, optional
`efield_vectors` and optional `label`. With explicit IDs, rows correspond to
those IDs, including reordered whole-mesh selections. Supplied vectors must
have one finite 3D vector per supplied magnitude. Status is emitted through
`Efield display status` (`message`). Display holding is explicit: acquire it
before presenting an offline result that should remain visible.

`Enable Efield surface picking` (`enabled`) toggles picking. A click on the
painted cortex emits `Efield surface vertex picked` with `point_index`,
`position` and `normal`. IDs refer to the original calculation mesh. The plugin
owns brush traversal, selection policy and ROI construction.

`Show Efield surface selection` takes `layers`: dictionaries containing
`point_ids` and RGB `color` values in 0–255. Empty layers restore Efield colors.
`Efield mesh geometry changed` (`mesh`) notifies consumers to clear old IDs.

## Point overlays and marker presentation

`Show Efield point overlay` takes `points_mm`, `edges` (vertex-index pairs),
`labels` (text/position pairs) and an `overlay_id`. It replaces the existing
overlay. Right-clicking emits `Efield overlay point picked` (`overlay_id`,
`index`). `Highlight Efield overlay point` uses the same arguments; stale IDs
are ignored. `Clear Efield point overlay` removes both geometry and selection.
Plugins construct coordinates, connectivity and labels; the core renders them.

`Highlight marker reference` (`target`) temporarily highlights an existing
marker or nested brain marker identified by its UUID/parent UUID and optional
nested index. Passing `None` restores its appearance without changing saved
color or size. `Set target aim hidden` (`hidden`, optional `owner`) manages
independent visibility requests; the aim is restored after all owners release.

`Marker.plugin_data` is a persisted opaque dictionary, excluded from CSV scalar
columns. Plugins should use a unique top-level namespace. Interpretation and
migration of plugin metadata belong to the plugin.

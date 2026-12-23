"""Numerical helpers for channel Efields and mesh geometry."""

import numpy as np


def extract_channel_fields(efield, roi_ids, mesh_point_count, coil_count):
    """Normalize the current E-field service's full-mesh, coil-major vectors.

    Keep each physical channel as an independent unit-dI/dt basis field.
    The service's summed norms are not used for channel optimization.
    """
    if efield is None or mesh_point_count <= 0 or coil_count <= 0:
        raise ValueError("No E-field vectors were returned for the requested channels")
    columns = []
    expected = mesh_point_count * coil_count
    for name in ("column1", "column2", "column3"):
        values = np.asarray(getattr(efield, name, []), dtype=float)
        if values.shape != (expected,) or not np.all(np.isfinite(values)):
            raise ValueError(
                f"E-field {name}: expected {expected} finite full-mesh values"
            )
        columns.append(values.reshape(coil_count, mesh_point_count))
    roi_ids = np.asarray(roi_ids, dtype=int)
    if np.any(roi_ids < 0) or np.any(roi_ids >= mesh_point_count):
        raise ValueError("ROI index outside the returned E-field mesh")
    vectors = np.stack(columns, axis=-1)[:, roi_ids, :]
    return [
        {
            "column1": channel[:, 0].tolist(),
            "column2": channel[:, 1].tolist(),
            "column3": channel[:, 2].tolist(),
            "enorm": np.linalg.norm(channel, axis=1).tolist(),
        }
        for channel in vectors
    ]


def calculate_combined_field(
    currents, api, mesh_point_count, position, rotation, orientation, restore_currents
):
    """Compute whole-cortex vectors from model dI/dt; restore simulation state."""
    currents = np.asarray(currents, dtype=float)
    restore = np.asarray(restore_currents, dtype=float)
    if (
        currents.ndim != 1
        or currents.size == 0
        or not np.all(np.isfinite(currents))
        or restore.ndim != 1
        or len(restore) not in (len(currents), len(currents) + 1)
        or not np.all(np.isfinite(restore))
        or mesh_point_count <= 0
    ):
        raise ValueError(
            "Finite channel currents and known previous simulation settings are required"
        )
    ids = list(range(mesh_point_count))
    try:
        if not api.set_dIperdt(dIperdt=currents.tolist()):
            raise ValueError("E-field model rejected requested currents")
        response = api.update_efield_vectorROI(
            position=position, orientation=orientation, T_rot=rotation, id_list=ids
        )
        fields = extract_channel_fields(response, ids, mesh_point_count, len(currents))
        vectors = np.sum(
            [
                np.column_stack([field[k] for k in ("column1", "column2", "column3")])
                for field in fields
            ],
            axis=0,
        )
    finally:
        if not api.set_dIperdt(dIperdt=restore.tolist()):
            raise ValueError("Could not restore the previous E-field model currents")
    return {
        "id_list": ids,
        "vectors": vectors.tolist(),
        "norms": np.linalg.norm(vectors, axis=1).tolist(),
    }


def capture_field_export_geometry(mesh):
    """Original mesh vertex IDs and polygon connectivity, without reordering."""
    offsets = [0]
    face_ids = []
    for i in range(mesh.GetNumberOfCells()):
        cell = mesh.GetCell(i)
        if cell.GetCellDimension() != 2:
            continue
        face_ids.extend(
            int(cell.GetPointId(j)) for j in range(cell.GetNumberOfPoints())
        )
        offsets.append(len(face_ids))
    return {
        "mesh_points_mm": [
            list(mesh.GetPoint(i)) for i in range(mesh.GetNumberOfPoints())
        ],
        "mesh_face_offsets": offsets,
        "mesh_face_point_ids": face_ids,
    }


def calculate_channel_basis(
    api, point_count, position, orientation, rotation, restore_currents
):
    """Read all unit-channel Efields, then restore numerical current settings."""
    restore = np.asarray(restore_currents, dtype=float)
    if restore.ndim != 1 or restore.size == 0 or not np.all(np.isfinite(restore)):
        raise ValueError("Known previous currents for each model channel are required")
    if not isinstance(point_count, int) or point_count <= 0:
        raise ValueError("Load the Efield cortex mesh first")
    for value, size in ((position, 3), (orientation, 3), (rotation, 9)):
        array = np.asarray(value, dtype=float)
        if array.shape != (size,) or not np.all(np.isfinite(array)):
            raise ValueError("A finite coil pose is required")
    ids = list(range(point_count))
    try:
        if not api.set_dIperdt(dIperdt=[1.0] * len(restore)):
            raise ValueError("Efield service rejected unit channel currents")
        response = api.update_efield_vectorROI(
            position=list(position),
            orientation=list(orientation),
            T_rot=list(rotation),
            id_list=ids,
        )
        fields = extract_channel_fields(response, ids, point_count, len(restore))
    finally:
        if not api.set_dIperdt(dIperdt=restore.tolist()):
            raise ValueError("Could not restore the previous numerical Efield currents")
    return fields

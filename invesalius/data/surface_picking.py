"""Map a rendered face pick to an original mesh vertex."""

import numpy as np


def picked_surface_point_id(picked_mesh, cell_id, position, original_locator):
    """Seed on the clicked face, rather than a nearby vertex on another bank.

    Display normals can duplicate/reorder vertices, so map the chosen face
    vertex's coordinates back to the original calculation mesh.
    """
    if picked_mesh is None or not 0 <= cell_id < picked_mesh.GetNumberOfCells():
        return -1
    cell = picked_mesh.GetCell(cell_id)
    if cell.GetNumberOfPoints() == 0:
        return -1
    position = np.asarray(position, dtype=float)
    vertex = min(
        (
            picked_mesh.GetPoint(cell.GetPointId(i))
            for i in range(cell.GetNumberOfPoints())
        ),
        key=lambda point: float(np.linalg.norm(np.asarray(point) - position)),
    )
    return int(original_locator.FindClosestPoint(vertex))

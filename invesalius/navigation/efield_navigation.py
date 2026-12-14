# --------------------------------------------------------------------------
# Software:     InVesalius - Software de Reconstrucao 3D de Imagens Medicas
# Copyright:    (C) 2001  Centro de Pesquisas Renato Archer
# Homepage:     http://www.softwarepublico.gov.br
# Contact:      invesalius@cti.gov.br
# License:      GNU - GPL 2 (LICENSE.txt/LICENCA.txt)
# --------------------------------------------------------------------------
#    Este programa e software livre; voce pode redistribui-lo e/ou
#    modifica-lo sob os termos da Licenca Publica Geral GNU, conforme
#    publicada pela Free Software Foundation; de acordo com a versao 2
#    da Licenca.
#
#    Este programa eh distribuido na expectativa de ser util, mas SEM
#    QUALQUER GARANTIA; sem mesmo a garantia implicita de
#    COMERCIALIZACAO ou de ADEQUACAO A QUALQUER PROPOSITO EM
#    PARTICULAR. Consulte a Licenca Publica Geral GNU para obter mais
#    detalhes.
# --------------------------------------------------------------------------

"""E-field navigation integration and surface-mode lifecycle."""

import queue

import numpy as np
import wx
from vtkmodules.vtkCommonCore import mutable, vtkIdList
from vtkmodules.vtkRenderingCore import vtkCellPicker

import invesalius.constants as const
import invesalius.data.transformations as tr
import invesalius.data.vtk_utils as vtku
import invesalius.session as ses
from invesalius.data.coordinates import coil_projection_ray
from invesalius.data.visualization.efield_visualizer import EFieldVisualizer
from invesalius.data.surface_brush import SurfaceDistanceBrush, picked_surface_point_id
from invesalius.data.visualization.surface_painting_visualizer import SurfacePainting
from invesalius.project import Project
from invesalius.pubsub import pub as Publisher


class EFieldNavigation:
    """Own E-field ROI selection, results, targeting data and exports."""

    def __init__(self, scene, interactor, actor_factory, refresh):
        self.plot_vector = None
        self.efield_data_revision = None
        self.position_max_revision = None
        self.position_max = None
        self.center_gravity_position = None
        self.radius_list = vtkIdList()
        self.last_efield_cell_id = None
        self.plot_no_connection = False
        self.efield_mesh = None
        self.e_field_norms = None
        self.efield_threshold = const.EFIELD_MAX_RANGE_SCALE
        self.efield_ROISize = const.EFIELD_ROI_SIZE
        self.efield_painting_token = None
        self.targeting_display_active = False
        self.target_at_cortex = None
        self.save_automatically = False
        self.positions_above_threshold = None
        self.cell_id_indexes_above_threshold = None
        self.Id_list = []
        self.target_radius_list = []
        self.visualizer = EFieldVisualizer(self, scene, interactor, actor_factory, refresh)
        self.efield_targeting_area_enabled = False
        self.efield_targeting_area_radius = const.EFIELD_ROI_SIZE
        self.efield_targeting_area_ids = set()
        self.efield_avoidance_ids = set()
        self.efield_selection_kind = "roi"
        self.efield_avoidance_action = "add"
        self.efield_avoidance_target_key = ""
        self.avoidance_surface_brush = None
        self.efield_targeting_area_picker = vtkCellPicker()
        self.efield_targeting_area_picker.SetTolerance(1e-3)
        self.targeting_interactor = interactor
        self.targeting_pick_observer = interactor.AddObserver("LeftButtonPressEvent", self.OnPickEfieldTargetingArea)
        self.csv_grid_actors=[]
        self.csv_grid_id=None
        self.csv_grid_picker_observer=interactor.AddObserver("RightButtonPressEvent",self.OnPickCsvGrid)
        self._bind_events()

    def dispose(self):
        self.ClearCsvGrid()
        self.targeting_interactor.RemoveObserver(self.csv_grid_picker_observer)
        self.targeting_interactor.RemoveObserver(self.targeting_pick_observer)
        Publisher.unsubscribe_owner(self)
        self.StopEfieldPainting()
        self.visualizer.dispose()

    def ClearCsvGrid(self):
        for actor in self.csv_grid_actors:self.visualizer.ren.renderer.RemoveActor(actor)
        self.csv_grid_actors=[];self.csv_grid_id=None
        if getattr(self,"csv_grid_selection",None) is not None:
            self.visualizer.ren.renderer.RemoveActor(self.csv_grid_selection)
        self.csv_grid_selection=None
        self.visualizer.Refresh()

    def ShowCsvGrid(self,grid,grid_id,show_labels=True):
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkPolyData,vtkCellArray
        from vtkmodules.vtkRenderingCore import vtkActor,vtkPolyDataMapper,vtkPointPicker,vtkBillboardTextActor3D
        self.ClearCsvGrid()
        points=vtkPoints();vertices=vtkCellArray();lines=vtkCellArray()
        lookup={tuple(xy):i for i,(xy,p) in enumerate(grid)}
        xs=sorted({x for x,y in lookup});ys=sorted({y for x,y in lookup})
        dx=min((b-a for a,b in zip(xs,xs[1:])),default=1)
        dy=min((b-a for a,b in zip(ys,ys[1:])),default=1)
        for i,((x,y),point) in enumerate(grid):
            points.InsertNextPoint(point);vertices.InsertNextCell(1);vertices.InsertCellPoint(i)
            for neighbor in ((x+dx,y),(x,y+dy)):
                if neighbor in lookup:
                    lines.InsertNextCell(2);lines.InsertCellPoint(i);lines.InsertCellPoint(lookup[neighbor])
        poly=vtkPolyData();poly.SetPoints(points);poly.SetVerts(vertices);poly.SetLines(lines)
        mapper=vtkPolyDataMapper();mapper.SetInputData(poly)
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyPointOffsetParameter(-10)
        mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0,-10)
        actor=vtkActor();actor.SetMapper(mapper);actor.GetProperty().SetColor(0,1,.8)
        actor.GetProperty().SetPointSize(9);actor.GetProperty().SetLineWidth(2)
        self.visualizer.ren.renderer.AddActor(actor);self.csv_grid_actors.append(actor)
        self.csv_grid_picker=vtkPointPicker();self.csv_grid_picker.SetTolerance(.015)
        self.csv_grid_picker.PickFromListOn();self.csv_grid_picker.AddPickList(actor)
        self.csv_grid_id=grid_id;self.csv_grid_count=len(grid)
        self.csv_grid_points=[point for xy,point in grid]
        if show_labels:
            for (x,y),point in grid:
                if x%6 or y%6:continue
                label=vtkBillboardTextActor3D();label.SetInput(f'({x},{y})');label.SetPosition(point)
                label.GetTextProperty().SetFontSize(14);label.GetTextProperty().SetColor(1,1,0)
                label.PickableOff();self.visualizer.ren.renderer.AddActor(label);self.csv_grid_actors.append(label)
        self.visualizer.Refresh()

    def HighlightCsvGridPoint(self,grid_id,index):
        if grid_id!=self.csv_grid_id or not 0<=index<self.csv_grid_count:return
        from vtkmodules.vtkFiltersSources import vtkSphereSource
        from vtkmodules.vtkRenderingCore import vtkActor,vtkPolyDataMapper
        if getattr(self,"csv_grid_selection",None) is None:
            sphere=vtkSphereSource();sphere.SetRadius(1.2)
            sphere.SetThetaResolution(24);sphere.SetPhiResolution(24)
            mapper=vtkPolyDataMapper();mapper.SetInputConnection(sphere.GetOutputPort())
            actor=vtkActor();actor.SetMapper(mapper);actor.PickableOff()
            actor.GetProperty().SetColor(1,.1,1)
            actor.GetProperty().SetAmbient(.7);actor.GetProperty().SetDiffuse(.3)
            self.csv_grid_selection=actor
            self.visualizer.ren.renderer.AddActor(actor)
        self.csv_grid_selection.SetPosition(self.csv_grid_points[index])
        self.visualizer.Refresh()

    def OnPickCsvGrid(self,obj,event):
        if self.csv_grid_id is None:return
        x,y=self.targeting_interactor.GetEventPosition()
        self.csv_grid_picker.Pick(x,y,0,self.visualizer.ren.renderer)
        index=self.csv_grid_picker.GetPointId()
        if 0<=index<self.csv_grid_count:
            self.HighlightCsvGridPoint(self.csv_grid_id,index)
            Publisher.sendMessage("CSV cortex grid point picked",grid_id=self.csv_grid_id,index=index)

    def _bind_events(self):
        Publisher.subscribe(self.HighlightCsvGridPoint,"Highlight CSV cortex grid point")
        Publisher.subscribe(self.ShowCsvGrid,"Show CSV cortex grid")
        Publisher.subscribe(self.ClearCsvGrid,"Clear CSV cortex grid")
        Publisher.subscribe(self.ClearCsvGrid,"Close project data")
        Publisher.subscribe(self.SetTargetingDisplayMode, "Targeting Efield mode changed")
        Publisher.subscribe(self.SetEfieldAvoidanceArea, "Set Efield avoidance area")
        Publisher.subscribe(
            self.UpdateEfieldPointLocation, "Update point location for e-field calculation"
        )
        Publisher.subscribe(self.GetEnorm, "Get enorm")
        Publisher.subscribe(self.InitEfield, "Initialize E-field brain")
        Publisher.subscribe(self.StopEfieldPainting, "Stop E-field surface painting")
        Publisher.subscribe(self.SaveEfieldData, "Save Efield data")
        Publisher.subscribe(self.SavedAllEfieldData, "Save all Efield data")
        Publisher.subscribe(self.SaveEfieldTargetData, "Save target data")
        Publisher.subscribe(self.ClearSaveEfieldData, "Clear saved efield data")
        Publisher.subscribe(self.ClearSaveEfieldData, "Close project data")
        Publisher.subscribe(self.GetTargetSavedEfieldData, "Get target index efield")
        Publisher.subscribe(self.CheckStatusSavedEfieldData, "Check efield data")
        Publisher.subscribe(self.UpdateEfieldPointLocationOffline, "Update interseccion offline")
        Publisher.subscribe(self.GetScalpEfield, "Send scalp index")
        Publisher.subscribe(self.GetCoilPosition, "Calculate position and rotation")
        Publisher.subscribe(
            self.CreateCortexProjectionOnScalp, "Send efield target position on brain"
        )
        Publisher.subscribe(self.UpdateEfieldThreshold, "Update Efield Threshold")
        Publisher.subscribe(self.UpdateEfieldROISize, "Update Efield ROI size")
        Publisher.subscribe(self.CoGEforCortexMarker, "Get Cortex position")
        Publisher.subscribe(self.GetTargetPositions, "Get targets Ids for mtms")
        Publisher.subscribe(self.GetTargetPathmTMS, "Send targeting file path")
        Publisher.subscribe(self.GetdIsfromCoord, "Send mtms coords")
        Publisher.subscribe(
            self.EnableSaveAutomaticallyEfieldData, "Save automatically efield data"
        )
        Publisher.subscribe(self.Getdiperdtforreport, "Get diperdt used in efield calculation")
        Publisher.subscribe(self.UpdateTractSeedBasedEfield, "Update tract seed based efield")
        Publisher.subscribe(self.Get_meshes_paths_to_report, "Get path meshes")
        Publisher.subscribe(self.EnableEfieldTargetingAreaSelection, "Enable Efield targeting area selection")
        Publisher.subscribe(self.ClearEfieldTargetingAreaSelection, "Clear Efield targeting area")
        Publisher.subscribe(self.SendEfieldTargetingAreaSelection, "Get Efield targeting area")
        Publisher.subscribe(self.SendProjectedCoilRoi,"Get coil projected targeting ROI")
        Publisher.subscribe(self.SendWholeEfieldTargetingArea, "Get whole Efield targeting area")
        Publisher.subscribe(self.ShowTargetingEfieldResult, "Show targeting Efield result")

    def SetTargetingDisplayMode(self, active):
        self.targeting_display_active = bool(active)
        if not active:
            self.last_efield_cell_id = None
            self.radius_list.Reset()
            self.Id_list = []
            self.e_field_norms = None
            self.visualizer.clear()
            self.visualizer.ReturnToDefaultColorActor()

    def EnableEfieldTargetingAreaSelection(self, enable=True, radius=None, selection_kind="roi", avoidance_action="add", avoidance_target_key=""):
        if selection_kind not in ("roi", "avoidance"):
            raise ValueError("Unknown E-field area selection kind")
        if avoidance_action not in ("add", "erase"):
            raise ValueError("Unknown avoidance brush action")
        self.efield_selection_kind = selection_kind
        self.efield_avoidance_action = avoidance_action
        self.efield_avoidance_target_key = avoidance_target_key
        self.efield_targeting_area_enabled = enable
        if radius is not None:
            self.efield_targeting_area_radius = radius
        Publisher.sendMessage(
            "Efield targeting area selection status",
            enabled=enable,
            available=self.efield_mesh is not None,
            selected_ids=sorted(self.efield_targeting_area_ids),
        )

    def SetEfieldAvoidanceArea(self, selected_ids, target_key="", notify=True):
        self.efield_avoidance_target_key = target_key
        self.efield_avoidance_ids = set(int(value) for value in selected_ids)
        if self.efield_mesh is not None:
            self.visualizer.InitializeColorArray()
            self._UpdateEfieldTargetingAreaHighlight()
        if notify:
            if target_key:
                Publisher.sendMessage("Efield avoidance area selected", selected_ids=sorted(self.efield_avoidance_ids), target_key=target_key)
            else:
                Publisher.sendMessage("Efield avoidance area selected", selected_ids=sorted(self.efield_avoidance_ids))

    def ClearEfieldTargetingAreaSelection(self):
        self.efield_targeting_area_ids.clear()
        if self.efield_mesh is not None:
            self.visualizer.InitializeColorArray()
            self.efield_mesh.GetPointData().SetScalars(self.visualizer.colors_init)
            self.visualizer.RecolorEfieldActor()
            self.visualizer.Refresh()
        self.SendEfieldTargetingAreaSelection()

    def SendProjectedCoilRoi(self,coil_position):
        """Select mesh vertices within the Efield-tab radius of the coil projection."""
        try:
            from vtkmodules.vtkCommonCore import vtkPoints
            from vtkmodules.vtkCommonTransforms import vtkTransform
            from vtkmodules.vtkFiltersGeneral import vtkOBBTree
            if self.efield_mesh is None:raise ValueError("Load the Efield cortex mesh first")
            radius=float(self.efield_ROISize)
            if not np.isfinite(radius) or radius<=0:raise ValueError("Efield ROI radius must be positive")
            origin=np.asarray(coil_position['position'],float)*[1,-1,1]
            transform=vtkTransform()
            x,y,z=coil_position['orientation']
            transform.RotateZ(z);transform.RotateY(y);transform.RotateX(x)
            normal=np.asarray(transform.TransformVector([0,0,1]))
            locator=vtkOBBTree();locator.SetDataSet(self.efield_mesh);locator.BuildLocator()
            hits=[]
            for sign in (-1,1):
                points=vtkPoints();locator.IntersectWithLine(origin,(origin+sign*1000*normal),points,None)
                hits.extend(np.asarray(points.GetPoint(i)) for i in range(points.GetNumberOfPoints()))
            if not hits:raise ValueError("Selected coil normal does not intersect the cortex")
            center=min(hits,key=lambda point:np.linalg.norm(point-origin))
            ids=[i for i in range(self.efield_mesh.GetNumberOfPoints())
                 if np.linalg.norm(np.asarray(self.efield_mesh.GetPoint(i))-center)<=radius]
            if not ids:raise ValueError("No cortex vertices inside the coil-projected ROI")
            self.efield_targeting_area_ids=set(ids)
            self.SendEfieldTargetingAreaSelection()
            Publisher.sendMessage("Targeting Efield display status",message=f"Coil-projected ROI: {len(ids)} vertices, radius {radius:g} mm")
        except (ValueError,KeyError,TypeError) as exc:
            Publisher.sendMessage("Targeting Efield display status",message=str(exc))

    def SendEfieldTargetingAreaSelection(self):
        Publisher.sendMessage(
            "Efield targeting area selected",
            selected_ids=sorted(self.efield_targeting_area_ids),
        )

    def SendWholeEfieldTargetingArea(self):
        if self.efield_mesh is None:
            Publisher.sendMessage(
                "Efield targeting area selection status",
                enabled=self.efield_targeting_area_enabled,
                available=False,
                selected_ids=[],
            )
            return

        selected_ids = list(range(self.efield_mesh.GetNumberOfPoints()))
        self.efield_targeting_area_ids = set(selected_ids)
        Publisher.sendMessage(
            "Efield targeting area selected",
            selected_ids=selected_ids,
        )

    def OnPickEfieldTargetingArea(self, obj, evt):
        if not self.efield_targeting_area_enabled:
            return
        if self.efield_mesh is None or self.efield_painting_token is None:
            Publisher.sendMessage(
                "Efield targeting area selection status",
                enabled=True,
                available=False,
                selected_ids=sorted(self.efield_targeting_area_ids),
            )
            return

        x, y = self.targeting_interactor.GetEventPosition()
        picker = self.efield_targeting_area_picker
        surface = SurfacePainting().targets.get("E-field")
        surface_map = surface.display_map if surface is not None else None
        if surface_map is None:
            return
        picker.InitializePickList()
        picker.PickFromListOn()
        # VTK calls require the native renderer, not NavigationRenderer's proxy.
        renderer = self.visualizer.ren.renderer
        actors = renderer.GetActors()
        actors.InitTraversal()
        for _ in range(actors.GetNumberOfItems()):
            actor = actors.GetNextActor()
            mapper = actor.GetMapper()
            if mapper is not None and mapper.GetInput() == surface_map.polydata:
                picker.AddPickList(actor)
        picker.Pick(x, y, 0, renderer)
        if picker.GetCellId() < 0:
            return
        picked_cell_id = picked_surface_point_id(
            picker.GetDataSet(), picker.GetCellId(), picker.GetPickPosition(), self.locator_efield
        )

        if picked_cell_id < 0:
            return

        point = self.efield_mesh.GetPoint(picked_cell_id)
        normal = picker.GetPickNormal()
        Publisher.sendMessage(
            "Efield targeting cortex point picked",
            point_index=picked_cell_id,
            position=list(point),
            normal=list(normal),
        )

        try:
            self.ApplyEfieldAreaBrush(picked_cell_id)
        except ValueError as exc:
            Publisher.sendMessage("Targeting Efield display status", message=str(exc))

    def ApplyEfieldAreaBrush(self, point_id):
        if self.efield_selection_kind == "avoidance":
            if self.avoidance_surface_brush is None or self.avoidance_surface_brush.mesh is not self.efield_mesh:
                self.avoidance_surface_brush = SurfaceDistanceBrush(self.efield_mesh)
            selected_ids = self.avoidance_surface_brush.points_within_radius(point_id, self.efield_targeting_area_radius)
            if self.efield_avoidance_action == "erase":
                self.efield_avoidance_ids.difference_update(selected_ids)
            else:
                self.efield_avoidance_ids.update(selected_ids)
            target_key = getattr(self, "efield_avoidance_target_key", "")
            if target_key:
                Publisher.sendMessage("Efield avoidance area selected", selected_ids=sorted(self.efield_avoidance_ids), target_key=target_key)
            else:
                Publisher.sendMessage("Efield avoidance area selected", selected_ids=sorted(self.efield_avoidance_ids))
        else:
            selected_ids = self._GetEfieldIdsAroundCell(point_id) or [point_id]
            self.efield_targeting_area_ids.update(selected_ids)
            self.SendEfieldTargetingAreaSelection()
        self._UpdateEfieldTargetingAreaHighlight()

    def _GetEfieldIdsAroundCell(self, cell_id):
        if self.locator_efield is None or self.efield_mesh is None:
            return []

        ids = vtkIdList()
        self.locator_efield.FindPointsWithinRadius(
            float(self.efield_targeting_area_radius),
            self.efield_mesh.GetPoint(cell_id),
            ids,
        )
        return [ids.GetId(i) for i in range(ids.GetNumberOfIds())]

    def _UpdateEfieldTargetingAreaHighlight(self):
        if self.efield_mesh is None:
            return
        # Reset the base colors first, otherwise erased patches remain orange.
        self.visualizer.RestoreEfieldBaseColors()
        if self.efield_selection_kind == "roi":
            for selected_id in self.efield_targeting_area_ids:
                if 0 <= selected_id < self.visualizer.colors_init.GetNumberOfTuples():
                    self.visualizer.colors_init.InsertTuple(selected_id, [0, 220, 190])

        for selected_id in self.efield_avoidance_ids:
            if 0 <= selected_id < self.visualizer.colors_init.GetNumberOfTuples():
                self.visualizer.colors_init.InsertTuple(selected_id, [255, 90, 40])

        self.efield_mesh.GetPointData().SetScalars(self.visualizer.colors_init)
        self.visualizer.RecolorEfieldActor()
        self.visualizer.Refresh()

    def ShowTargetingEfieldResult(self, efield_norms, id_list=None, label=None, efield_vectors=None):
        try:
            if self.efield_mesh is None:
                raise ValueError("E-field cortex mesh is not loaded")
            values = np.asarray(efield_norms, dtype=float).reshape(-1)
            if values.size == 0 or not np.all(np.isfinite(values)):
                raise ValueError("result E-field is empty or nonfinite")
            n_points = self.efield_mesh.GetNumberOfPoints()
            ids = list(range(values.size)) if id_list is None or len(id_list) == 0 else [int(i) for i in id_list]
            # Explicit ROI rows remain paired, even if a reordered ROI covers the whole mesh.
            if len(ids) == values.size:
                rows = [(point_id, row) for row, point_id in enumerate(ids) if 0 <= point_id < n_points]
            elif values.size == n_points:
                rows = [(point_id, point_id) for point_id in ids if 0 <= point_id < n_points]
            else:
                raise ValueError(f"{values.size} E-field values for {len(ids)} ROI ids")
            if not rows:
                raise ValueError("ROI ids are outside the E-field mesh")
            ids = [point_id for point_id, _ in rows]
            sample_rows = [row for _, row in rows]
            display_values = values[sample_rows]
            vectors = None
            if efield_vectors is not None:
                vectors = np.asarray(efield_vectors, dtype=float)
                if vectors.shape != (values.size, 3) or not np.all(np.isfinite(vectors)):
                    raise ValueError("one finite 3D field vector is required per E-field value")
                vectors = vectors[sample_rows]
        except (TypeError, ValueError) as exc:
            Publisher.sendMessage("Targeting Efield display status", message=f"Cannot display targeting result: {exc}")
            return

        self.visualizer.RemoveEfieldTargetingActors()
        self.Id_list = ids
        self.radius_list.Reset()
        for point_id in ids:
            self.radius_list.InsertNextId(point_id)
        self.radius_list.Sort()
        self.e_field_norms = display_values.tolist()
        self.e_field_norms_to_save = values.tolist()
        max_index = int(np.argmax(display_values))
        self.Idmax = ids[max_index]
        self.efield_data_revision = None
        self.max_efield_array = None
        self.e_field_col1 = self.e_field_col2 = self.e_field_col3 = []
        if vectors is not None:
            self.e_field_col1 = vectors[:, 0].tolist()
            self.e_field_col2 = vectors[:, 1].tolist()
            self.e_field_col3 = vectors[:, 2].tolist()
            if display_values[max_index] > 0:
                self.max_efield_array = vectors[max_index].tolist()
        self.plot_vector = False
        self.plot_no_connection = False
        self.efield_coords = None
        self.coil_position = None
        self.coil_position_Trot = None
        # Use the same scheduled visualization update as the live E-field path.
        self.GetEfieldMaxMin(self.e_field_norms)
        Publisher.sendMessage(
            "Targeting Efield display status",
            message=f"Displayed targeting result on {len(ids)} cortex points",
        )

    def StopEfieldPainting(self):
        self.efield_painting_token = None
        self.e_field_norms = None
        self.radius_list.Reset()
        self.visualizer.clear()

    def CoGEforCortexMarker(self):
        if self.e_field_norms is not None:
            [cell_id_indexes, positions_above_threshold] = self.GetIndexesAboveThreshold(0.98)
            center_gravity_position_for_marker = self.FindCenterofGravity(
                cell_id_indexes, positions_above_threshold
            )
            center_gravity_orientation_for_marker = [
                self.max_efield_array[0],
                self.max_efield_array[1],
                self.max_efield_array[2],
            ]
            Publisher.sendMessage(
                "Update Cortex Marker",
                CoGposition=center_gravity_position_for_marker,
                CoGorientation=center_gravity_orientation_for_marker,
            )

    def EnableSaveAutomaticallyEfieldData(self, enable, path_meshes, plot_efield_vectors):
        self.save_automatically = enable
        self.path_meshes = path_meshes
        self.plot_efield_vectors = plot_efield_vectors

    def SaveEfieldTargetData(self, target_list_index, position, orientation, plot_efield_vectors):
        if len(self.Id_list) > 0:
            if self.efield_coords is not None:
                import invesalius.data.imagedata_utils as imagedata_utils

                position_world, orientation_world = imagedata_utils.convert_invesalius_to_world(
                    position=[self.efield_coords[0], self.efield_coords[1], self.efield_coords[2]],
                    orientation=[
                        self.efield_coords[3],
                        self.efield_coords[4],
                        self.efield_coords[5],
                    ],
                )
                efield_coords_position = [list(position_world), list(orientation_world)]
            enorms_list = list(self.e_field_norms_to_save)
            if plot_efield_vectors:
                if self.plot_no_connection:
                    e_field_vectors = [
                        [list(self.e_field_col1_to_save)],
                        [list(self.e_field_col2_to_save)],
                        [list(self.e_field_col3_to_save)],
                    ]
                else:
                    e_field_vectors = list(self.max_efield_array)
                self.target_radius_list.append(
                    [
                        target_list_index,
                        self.coil_position_Trot,
                        self.coil_position,
                        efield_coords_position,
                        self.efield_coords,
                        enorms_list,
                        e_field_vectors,
                        self.Id_list,
                        self.Idmax,
                        self.focal_factor_members,
                        self.efield_threshold,
                        self.efield_ROISize,
                        self.mtms_coord,
                        self.diperdt,
                        self.ci,
                        self.co,
                        self.path_meshes,
                        self.meshes_file,
                        self.cortex_file,
                        self.coil_model,
                    ]
                )
            else:
                self.target_radius_list.append(
                    [
                        target_list_index,
                        self.Id_list,
                        enorms_list,
                        self.Idmax,
                        self.coil_position,
                        efield_coords_position,
                        self.efield_coords,
                        self.coil_position_Trot,
                    ]
                )

    def ClearSaveEfieldData(self):
        self.target_radius_list.clear()

    def GetTargetSavedEfieldData(self, target_index_list):
        if len(self.target_radius_list) > 0:
            target_index = 0
            for i in range(len(self.target_radius_list)):
                if target_index_list == self.target_radius_list[i][0]:
                    target_index = i
                    self.saved_target_data = self.target_radius_list[target_index]
                    break

    def GetTargetPathmTMS(self, targeting_file):
        self.targeting_file = targeting_file

    def GetTargetPositions(self, target1_origin, target2):
        if self.visualizer.mTMSCoordTextActor is None:
            self.visualizer.CreateEfieldmTMSCoorlegend()
        self.mtms_coord = None
        x_diff = round(target1_origin[0] - target2[0])
        y_diff = round(target1_origin[1] - target2[1])
        csv_filename = self.targeting_file
        target_numbers = [-x_diff, y_diff, 0]
        self.matching_row = self.find_and_extract_data(csv_filename, target_numbers)
        dIs = self.mTMS_multiplyFactor(1000)
        Publisher.sendMessage("Get dI for mtms", dIs=dIs)
        self.visualizer.mTMSCoordTextActor.SetValue("mTMS coords: " + str(target_numbers))
        self.mtms_coord = target_numbers

    def GetdIsfromCoord(self, mtms_coord):
        if self.visualizer.mTMSCoordTextActor is None:
            self.visualizer.CreateEfieldmTMSCoorlegend()
        self.mtms_coord = None
        self.matching_row = self.find_and_extract_data(self.targeting_file, mtms_coord)
        dIs = self.mTMS_multiplyFactor(1000)
        Publisher.sendMessage("Get dI for mtms", dIs=dIs)
        self.visualizer.mTMSCoordTextActor.SetValue("mTMS coords: " + str(mtms_coord))
        self.mtms_coord = mtms_coord

    def mTMS_multiplyFactor(self, factor):
        result = []
        for row in self.matching_row:
            convert = float(row) * factor
            result.append(convert)
        return result

    def find_and_extract_data(self, csv_filename, target_numbers):
        import csv

        matching_rows = []

        with open(csv_filename) as csvfile:
            csv_reader = csv.reader(csvfile)
            for row in csv_reader:
                # Extract the first three numbers from the current row
                first_three_numbers = list(map(float, row[:3]))

                # Check if the first three numbers match the target numbers
                if first_three_numbers == target_numbers:
                    # If there's a match, append the row (excluding the first three numbers)
                    matching_rows = row[3:8]
                    break

        return matching_rows

    def CheckStatusSavedEfieldData(self):
        indexes_saved_list = []
        if len(self.target_radius_list) > 0:
            efield_data_loaded = True
            for i in range(len(self.target_radius_list)):
                indexes_saved_list.append(self.target_radius_list[i][0])
            indexes_saved_list = np.array(indexes_saved_list)
        else:
            efield_data_loaded = False
        Publisher.sendMessage(
            "Get status of Efield saved data",
            efield_data_loaded=efield_data_loaded,
            indexes_saved_list=indexes_saved_list,
        )

    def GetEfieldMaxMin(self, e_field_norms):
        self.e_field_norms = e_field_norms
        efield_max = np.amax(self.e_field_norms)
        efield_min = np.amin(self.e_field_norms)
        if efield_max <= efield_min:
            efield_max = efield_min + 1.0
        self.efield_min = efield_min
        self.efield_max = efield_max
        # self.Idmax = np.array(self.e_field_norms).argmax()
        wx.CallAfter(self.visualizer.OnUpdateEfieldvis, self.efield_painting_token)

    def GetIndexesAboveThreshold(self, threshold):
        cell_id_indexes = []
        positions = []
        indexes = [
            index
            for index, value in enumerate(self.e_field_norms)
            if value > self.efield_max * threshold
        ]
        for index, value in enumerate(indexes):
            cell_id_indexes.append(self.Id_list[value])
            positions.append(self.efield_mesh.GetPoint(self.Id_list[value]))
        return [cell_id_indexes, positions]

    def UpdateEfieldThreshold(self, data):
        self.efield_threshold = data

    def UpdateEfieldROISize(self, data):
        self.efield_ROISize = data
        self.radius_list.Reset()
        self.last_efield_cell_id = None

    def FindCenterofGravity(self, cell_id_indexes, positions):
        if not cell_id_indexes or not positions:
            return None

        if len(cell_id_indexes) != len(positions):
            return None
        field_by_id = dict(zip(self.Id_list, self.e_field_norms))
        if any(point_id not in field_by_id for point_id in cell_id_indexes):
            return None
        weights = [field_by_id[point_id] for point_id in cell_id_indexes]
        sum_weights = sum(weights)
        if sum_weights == 0:
            return None

        x_weighted = []
        y_weighted = []
        z_weighted = []
        for i, (x, y, z) in enumerate(positions):
            x_weighted.append(x * weights[i])
            y_weighted.append(y * weights[i])
            z_weighted.append(z * weights[i])
        sum_x = sum(x_weighted)
        sum_y = sum(y_weighted)
        sum_z = sum(z_weighted)

        center_gravity_x = sum_x / sum_weights
        center_gravity_y = sum_y / sum_weights
        center_gravity_z = sum_z / sum_weights

        query_point = [center_gravity_x, center_gravity_y, center_gravity_z]
        center_gravity = [0.0, 0.0, 0.0]
        cell_id = mutable(0)
        sub_id = mutable(0)
        distance = mutable(0.0)
        self.locator_efield_cell.FindClosestPoint(
            query_point, center_gravity, cell_id, sub_id, distance
        )
        return center_gravity

    def FindPointsAroundRadiusEfield(self, cellId):
        radius = int(self.efield_ROISize)
        self.locator_efield.FindPointsWithinRadius(
            radius, self.e_field_mesh_centers.GetPoint(cellId), self.radius_list
        )

    def CreateCortexProjectionOnScalp(self, marker_id, position, orientation):
        self.target_at_cortex = None
        self.scalp_mesh = self.scalp_actor.GetMapper().GetInput()
        position_flip = position
        position_flip[1] = -position_flip[1]
        self.target_at_cortex = position_flip
        point_scalp = self.FindClosestPointToMesh(position_flip, self.scalp_mesh)
        self.visualizer.CreateEfieldAtTargetLegend()
        Publisher.sendMessage(
            "Create Marker from tangential", point=point_scalp, orientation=orientation
        )

    def FindClosestPointToMesh(self, point, mesh):
        closest_distance = float("inf")
        closest_point = None
        point = np.array(point)
        for i in range(mesh.GetNumberOfCells()):
            distance_sq = np.linalg.norm(np.array(self.scalp_mesh.GetPoint(i)) - point)
            if distance_sq < closest_distance:
                closest_distance = distance_sq
                closest_point = self.scalp_mesh.GetPoint(i)
        return closest_point

    def GetScalpEfield(self, scalp_actor):
        self.scalp_actor = scalp_actor

    def InitEfield(self, e_field_brain, painting_token):
        if self.efield_mesh is not e_field_brain.e_field_mesh:
            self.efield_avoidance_ids.clear()
            self.avoidance_surface_brush = None
            Publisher.sendMessage("Efield avoidance area selected", selected_ids=[], reset=True)
        self.efield_painting_token = painting_token
        self.e_field_mesh_normals = e_field_brain.e_field_mesh_normals
        self.e_field_mesh_centers = e_field_brain.e_field_mesh_centers
        self.locator_efield = e_field_brain.locator_efield
        self.locator_efield_cell = e_field_brain.locator_efield_Cell
        self.efield_mesh = e_field_brain.e_field_mesh
        self.efield_coords = None
        self.coil_position = None
        self.coil_position_Trot = None
        self.e_field_norms = None
        self.e_field_norms_to_save = None
        self.last_efield_cell_id = None
        self.focal_factor_members = []
        self.distance_efield = None
        self.mtms_coord = []
        # self.diperdt = None

        self.visualizer.RemoveEfieldTargetingActors()
        self.visualizer.RemoveEfieldVectorActor()
        self.visualizer.RemoveEfieldEdges()

        self.radius_list.Reset()
        self.visualizer.efield_lut = self.visualizer.CreateLUTTableForEfield(0, 1)
        self.visualizer.InitializeColorArray()
        self.visualizer.RecolorEfieldActor()

    def ShowEfieldintheintersection(self, intersectingCellIds, p1, coil_norm, coil_dir):
        closestDist = 100
        closestCellId = None
        # if find intersection , calculate angle and add actors
        if intersectingCellIds.GetNumberOfIds() != 0:
            for i in range(intersectingCellIds.GetNumberOfIds()):
                cellId = intersectingCellIds.GetId(i)
                point = np.array(self.e_field_mesh_centers.GetPoint(cellId))
                distance = np.linalg.norm(point - p1)
                if distance < closestDist:
                    closestDist = distance
                    closestCellId = cellId
                    # closestPoint = point
                    # pointnormal = np.array(self.e_field_mesh_normals.GetTuple(cellId))
                    # angle = np.rad2deg(np.arccos(np.dot(pointnormal, coil_norm)))
            if closestCellId is not None and closestCellId != self.last_efield_cell_id:
                self.FindPointsAroundRadiusEfield(closestCellId)
                self.radius_list.Sort()
                self.last_efield_cell_id = closestCellId
        else:
            self.radius_list.Reset()
            self.last_efield_cell_id = None

    def UpdateEfieldPointLocation(self, m_img, coord, queue_IDs):
        if self.targeting_display_active or self.efield_painting_token is None:
            return
        [coil_dir, norm, coil_norm, p1] = coil_projection_ray(m_img, coord)
        intersectingCellIds = vtku.find_cells_along_line(p1, norm, self.locator_efield_cell)
        self.ShowEfieldintheintersection(intersectingCellIds, p1, coil_norm, coil_dir)
        try:
            if self.radius_list.GetNumberOfIds() != 0:
                ids = vtkIdList()
                ids.DeepCopy(self.radius_list)
                queue_IDs.put_nowait(ids)
        except queue.Full:
            pass

    def UpdateTractSeedBasedEfield(
        self, coord_tracts_queue, fallback_m_img=None, current_revision=None
    ):
        if (
            getattr(self, "position_max", None) is None
            or self.position_max_revision != current_revision
        ):
            if fallback_m_img is not None:
                try:
                    m_img_flip = fallback_m_img.copy()
                    m_img_flip[1, -1] = -m_img_flip[1, -1]
                    coord_tracts_queue.clear()
                    coord_tracts_queue.put_nowait(m_img_flip)
                except queue.Full:
                    pass
            return

        if not np.all(np.isfinite(self.position_max)):
            return

        orientation = [0, 0, 0]
        m_img = tr.compose_matrix(angles=np.radians(orientation), translate=self.position_max)
        try:
            coord_tracts_queue.clear()
            coord_tracts_queue.put_nowait(m_img)
        except queue.Full:
            pass

    def UpdateEfieldPointLocationOffline(self, m_img, coord, list_index):
        if self.targeting_display_active:
            return
        [coil_dir, norm, coil_norm, p1] = coil_projection_ray(m_img, coord)
        intersectingCellIds = vtku.find_cells_along_line(p1, norm, self.locator_efield_cell)
        self.ShowEfieldintheintersection(intersectingCellIds, p1, coil_norm, coil_dir)
        id_list = []
        for h in range(self.radius_list.GetNumberOfIds()):
            id_list.append(self.radius_list.GetId(h))
        Publisher.sendMessage("Get ID list", ID_list=id_list)
        self.plot_no_connection = True
        self.list_index_efield_vectors = list_index

    def GetCoilPosition(self, position, orientation):
        m_img = tr.compose_matrix(angles=np.radians(orientation), translate=position)
        m_img_flip = m_img.copy()
        # m_img_flip[1, -1] = -m_img_flip[1, -1]
        cp = m_img_flip[:-1, -1]  # coil center
        cp = cp * 0.001  # convert to meters
        cp = cp.tolist()

        ct1 = m_img_flip[:3, 1]  # is from posterior to anterior direction of the coil
        ct2 = m_img_flip[:3, 0]  # is from left to right direction of the coil
        coil_dir = m_img_flip[:-1, 0]
        coil_face = m_img_flip[:-1, 1]
        cn = np.cross(coil_dir, coil_face)
        T_rot = np.append(-ct1, ct2, axis=0)
        T_rot = np.append(T_rot, cn, axis=0)  # append
        T_rot = T_rot.tolist()  # to list
        Publisher.sendMessage("Send coil position and rotation", T_rot=T_rot, cp=cp, m_img=m_img)

    def GetEnorm(self, enorm_data, plot_vector, current_revision=None):
        if self.targeting_display_active or self.efield_painting_token is None:
            return
        result_revision = enorm_data[5] if len(enorm_data) > 5 else current_revision
        if current_revision is not None and result_revision != current_revision:
            self.visualizer.RemoveEfieldTargetingActors()
            return

        if enorm_data[3] is None:
            self.visualizer.RemoveEfieldTargetingActors()
            return

        self.e_field_col1 = []
        self.e_field_col2 = []
        self.e_field_col3 = []
        session = ses.Session()
        self.plot_vector = plot_vector
        self.efield_data_revision = result_revision
        self.coil_position_Trot = enorm_data[0]
        self.coil_position = enorm_data[1]
        self.efield_coords = enorm_data[2]
        self.Id_list = enorm_data[4]
        if session.GetConfig("debug_efield"):
            self.e_field_norms = enorm_data[3][self.Id_list, 0]
            self.e_field_col1 = enorm_data[3][self.Id_list, 1]
            self.e_field_col2 = enorm_data[3][self.Id_list, 2]  # LUKATODO: is this a typo?
            self.e_field_col3 = enorm_data[3][self.Id_list, 3]
            self.Idmax = np.array(self.Id_list[np.array(self.e_field_norms).argmax()])
            max_idx = np.array(self.e_field_norms).argmax()
            self.max_efield_array = [
                self.e_field_col1[max_idx],
                self.e_field_col2[max_idx],
                self.e_field_col3[max_idx],
            ]
            self.e_field_norms_to_save = enorm_data[3][:, 0]
            self.e_field_col1_to_save = enorm_data[3][:, 1]
            self.e_field_col2_to_save = enorm_data[3][:, 2]
            self.e_field_col3_to_save = enorm_data[3][:, 3]
        else:
            if not hasattr(enorm_data[3], "enorm") or not hasattr(enorm_data[3], "mvector"):
                self.visualizer.RemoveEfieldTargetingActors()
                return

            self.e_field_norms_to_save = enorm_data[3].enorm
            if len(self.e_field_norms_to_save) == 0:
                self.visualizer.RemoveEfieldTargetingActors()
                return
            if self.Id_list and max(self.Id_list) >= len(self.e_field_norms_to_save):
                self.visualizer.RemoveEfieldTargetingActors()
                return

            self.e_field_norms = [self.e_field_norms_to_save[i] for i in self.Id_list]
            self.e_field_col1 = enorm_data[3].column1
            self.e_field_col2 = enorm_data[3].column2
            self.e_field_col3 = enorm_data[3].column3
            self.e_field_col1_to_save = enorm_data[3].column1
            self.e_field_col2_to_save = enorm_data[3].column2
            self.e_field_col3_to_save = enorm_data[3].column3
            if len(self.e_field_col1) > 1:
                K = len(self.e_field_norms_to_save)
                col1 = np.asarray(self.e_field_col1, dtype=float)
                col2 = np.asarray(self.e_field_col2, dtype=float)
                col3 = np.asarray(self.e_field_col3, dtype=float)
                N = col1.size // K
                if N > 1:
                    self.e_field_col1 = col1.reshape(N, -1).sum(axis=0)
                    self.e_field_col2 = col2.reshape(N, -1).sum(axis=0)
                    self.e_field_col3 = col3.reshape(N, -1).sum(axis=0)

                self.e_field_col1 = [self.e_field_col1[i] for i in self.Id_list]
                self.e_field_col2 = [self.e_field_col2[i] for i in self.Id_list]
                self.e_field_col3 = [self.e_field_col3[i] for i in self.Id_list]

            self.max_efield_array = enorm_data[3].mvector
            self.Idmax = enorm_data[3].maxindex
            if self.save_automatically and self.plot_no_connection:
                Publisher.sendMessage(
                    "Request Efield save", marker_id=self.list_index_efield_vectors
                )
        self.GetEfieldMaxMin(self.e_field_norms)

    def SaveEfieldData(self, filename, plot_efield_vectors, marker_id):
        import csv

        import invesalius.data.imagedata_utils as imagedata_utils

        all_data = []

        header = [
            "Marker ID",
            "Rotation matrix for coil coordinates",
            "Coil center",
            "Coil position in world coordinates",
            "InVesalius coordinates",
            "Enorm",
            "Efield vectors",
            "Enorm cell indexes (ROI)",
            "ID cell max",
            "Focal factors",
            "Efield threshold",
            "Efield ROI size",
            "mTMS coordinates",
            "diperdt",
            "ci",
            "co",
            "path meshes",
            "meshes file",
            "cortex file",
            "coil model file",
        ]
        if self.efield_coords is not None:
            position_world, orientation_world = imagedata_utils.convert_invesalius_to_world(
                position=[self.efield_coords[0], self.efield_coords[1], self.efield_coords[2]],
                orientation=[self.efield_coords[3], self.efield_coords[4], self.efield_coords[5]],
            )
            efield_coords_position = [list(position_world), list(orientation_world)]
        if plot_efield_vectors:
            if self.plot_no_connection:
                e_field_vectors = [
                    [list(self.e_field_col1_to_save)],
                    [list(self.e_field_col2_to_save)],
                    [list(self.e_field_col3_to_save)],
                ]
            else:
                e_field_vectors = list(self.max_efield_array)
            all_data.append(
                [
                    marker_id,
                    self.coil_position_Trot,
                    self.coil_position,
                    efield_coords_position,
                    self.efield_coords,
                    list(self.e_field_norms_to_save),
                    e_field_vectors,
                    self.Id_list,
                    self.Idmax,
                    self.focal_factor_members,
                    self.efield_threshold,
                    self.efield_ROISize,
                    self.mtms_coord,
                    self.diperdt,
                    self.ci,
                    self.co,
                    self.path_meshes,
                    self.meshes_file,
                    self.cortex_file,
                    self.coil_model,
                ]
            )

        else:
            all_data.append(
                [
                    marker_id,
                    self.coil_position_Trot,
                    self.coil_position,
                    efield_coords_position,
                    self.efield_coords,
                    list(self.e_field_norms_to_save),
                ]
            )

        with open(filename, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(all_data)

    def SavedAllEfieldData(self, filename):
        import csv

        header = [
            "Marker ID",
            "Rotation matrix for coil coordinates",
            "Coil center",
            "Coil position in world coordinates",
            "InVesalius coordinates",
            "Enorm",
            "Efield vectors",
            "Enorm cell indexes (ROI)",
            "ID cell Max",
            "Focal factors",
            "Efield threshold",
            "Efield ROI size",
            "mTMS coordinates",
            "diperdt",
            "ci",
            "co",
            "path meshes",
            "meshes file",
            "cortex file",
            "coil model file",
        ]
        all_data = list(self.target_radius_list)
        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(all_data)

    def Getdiperdtforreport(self, diperdt, ci, co):
        self.diperdt = diperdt
        self.ci = ci
        self.co = co

    def Get_meshes_paths_to_report(self, path_meshes, cortex_file, meshes_file, coilmodel):
        self.meshes_file = meshes_file
        self.cortex_file = cortex_file
        self.path_meshes = path_meshes
        self.coil_model = coilmodel


class EFieldSurfaceMode:
    name = "E-field"
    requires_navigation = True

    def __init__(self, navigation):
        self.navigation = navigation
        self.brain = None
        self.painting = SurfacePainting()
        self.painting.register(self)
        Publisher.subscribe(self.brain_changed, "Brain surface changed")
        Publisher.subscribe(self.main_coil_changed, "Main coil changed")
        Publisher.subscribe(self.clear, "Close project data")

    @property
    def available(self):
        return self.brain is not None and self.navigation.e_field_enabled

    @available.setter
    def available(self, enabled):
        self.navigation.e_field_enabled = enabled

    def configure(self, brain):
        self.clear()
        self.brain = brain
        Publisher.sendMessage("Clear saved efield data")

    def supports_surface(self, surface):
        return surface is Project().GetBrainSurface()

    def default_surface(self):
        brain = Project().GetBrainSurface()
        return brain if brain is not None and brain.supports_painting else None

    def brain_changed(self, previous, surface):
        target = self.painting.targets.get(self.name)
        if target is not None and target is not surface:
            self.painting.stop(self.name)
            self.painting.targets.pop(self.name, None)

    def start(self, surface, token):
        self.navigation.MarkEfieldParametersChanged()
        Publisher.sendMessage(
            "Initialize E-field brain", e_field_brain=self.brain, painting_token=token
        )
        self.navigation.e_field_loaded = True

    def main_coil_changed(self, coil_name):
        if self.name in self.painting.tokens:
            surface = self.painting.targets[self.name]
            self.painting.stop(self.name)
            self.painting.select(surface, self.name)

    def stop(self):
        self.navigation.e_field_loaded = False
        self.navigation.MarkEfieldParametersChanged()
        self.navigation.efield_queue.clear()
        self.navigation.e_field_norms_queue.clear()
        self.navigation.e_field_IDs_queue.clear()
        Publisher.sendMessage("Stop E-field surface painting")

    def clear(self):
        self.painting.reset(self)
        self.brain = None

    def dispose(self):
        self.painting.unregister(self)
        self.brain = None
        Publisher.unsubscribe_owner(self)

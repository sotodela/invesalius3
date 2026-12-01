from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from vtkmodules.vtkRenderingCore import vtkActor,vtkAssembly
from invesalius.data.visualization.marker_visualizer import MarkerVisualizer

class OptimizationHighlightTests(unittest.TestCase):
    def viewer(self):
        viewer=MarkerVisualizer.__new__(MarkerVisualizer)
        viewer.renderer=Mock();viewer.actor_factory=Mock();viewer.interactor=Mock()
        viewer.actor_factory.CreateArrowUsingDirection.side_effect=lambda *args,**kw:vtkActor()
        viewer._optimization_target=None;viewer._optimization_tint=None;viewer._optimization_fallback=None
        viewer.vector_field_assembly=vtkAssembly();viewer._brain_target_descriptors=[]
        viewer.markers=[];viewer._optimization_markers=lambda:viewer.markers
        return viewer

    def marker(self,uuid,index):
        actor=vtkActor();actor.GetProperty().SetColor(.2,.3,.9);actor.SetScale(3,4,5)
        return SimpleNamespace(marker_uuid=uuid,marker_id=index,visualization={'actor':actor},colour=[.2,.3,.9],brain_target_list=[])

    def test_existing_marker_turns_green_without_new_actor_or_size_change(self):
        viewer=self.viewer();marker=self.marker('a',1);viewer.markers=[marker]
        actor=marker.visualization['actor'];before_scale=actor.GetScale();actor.SetVisibility(False)
        viewer.HighlightOptimizationTarget({'marker_uuid':'a','position':[1,2,3]})
        self.assertEqual(actor.GetProperty().GetColor(),(.1,1.,.25))
        self.assertEqual(actor.GetScale(),before_scale)
        self.assertEqual(actor.GetVisibility(),1)
        self.assertEqual(marker.colour,[.2,.3,.9])
        viewer.renderer.AddActor.assert_not_called()
        viewer.actor_factory.CreateArrowUsingDirection.assert_not_called()
        viewer.HighlightOptimizationTarget(None)
        self.assertEqual(actor.GetProperty().GetColor(),(.2,.3,.9))
        self.assertEqual(actor.GetScale(),before_scale)
        self.assertEqual(actor.GetVisibility(),0)

    def test_switch_restores_previous_and_tints_only_matching_identity(self):
        viewer=self.viewer();a=self.marker('a',1);b=self.marker('b',2);viewer.markers=[a,b]
        viewer.HighlightOptimizationTarget({'marker_uuid':'a'})
        viewer.HighlightOptimizationTarget({'marker_uuid':'b'})
        self.assertEqual(a.visualization['actor'].GetProperty().GetColor(),(.2,.3,.9))
        self.assertEqual(b.visualization['actor'].GetProperty().GetColor(),(.1,1.,.25))
        viewer.HighlightOptimizationTarget(None)
        self.assertEqual(b.visualization['actor'].GetProperty().GetColor(),(.2,.3,.9))

    def test_visible_nested_target_uses_its_existing_assembly_actor(self):
        viewer=self.viewer();parent=self.marker('parent',1)
        parent.brain_target_list=[{'marker_uuid':'child','position':[1,2,3],'orientation':[0,0,0],'size':.05}]
        viewer.markers=[parent];arrow=vtkActor();arrow.GetProperty().SetColor(0,0,1);arrow.SetScale(.5,10,10)
        viewer.vector_field_assembly.AddPart(arrow)
        viewer._brain_target_descriptors=[{'parent_marker_uuid':'parent','marker_uuid':'child','brain_target_index':0}]
        viewer.HighlightOptimizationTarget({'source':'brain_target_list','parent_marker_uuid':'parent','marker_uuid':'child'})
        self.assertEqual(arrow.GetProperty().GetColor(),(.1,1.,.25))
        self.assertEqual(arrow.GetScale(),(.5,10,10))
        viewer.actor_factory.CreateArrowUsingDirection.assert_not_called()
        viewer.HighlightOptimizationTarget(None)
        self.assertEqual(arrow.GetProperty().GetColor(),(0,0,1))

    def test_undisplayed_nested_target_fallback_matches_normal_marker_size(self):
        viewer=self.viewer();parent=self.marker('parent',1)
        parent.brain_target_list=[{'marker_uuid':'child','position':[1,2,3],'orientation':[0,0,0],'size':.05}]
        viewer.markers=[parent]
        viewer.HighlightOptimizationTarget({'source':'brain_target_list','parent_marker_uuid':'parent','marker_uuid':'child'})
        viewer.actor_factory.CreateArrowUsingDirection.assert_called_once_with(position=[1,-2,3],orientation=[0,0,0],colour=(.1,1.,.25),length_multiplier=.05)
        viewer.actor_factory.CreateBall.assert_not_called()
        fallback=viewer._optimization_fallback
        viewer.HighlightOptimizationTarget(None)
        viewer.renderer.RemoveActor.assert_called_with(fallback)

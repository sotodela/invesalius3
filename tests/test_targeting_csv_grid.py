import contextlib,hashlib,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import unittest
import numpy as np
from invesalius.gui import task_efield

class CsvGridCoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        path=Path(self.tmp.name)/'table.csv';path.write_text('0,0,0,1,2,3,4,5\n');self.path=path
        self.mesh=Mock();self.mesh.GetNumberOfPoints.return_value=2
        api=Mock();api.set_dIperdt.return_value=True
        api.update_efield_vectorROI.return_value=SimpleNamespace(column1=[1]*10,column2=[0]*10,column3=[0]*10)
        self.api=api
        nav=SimpleNamespace(neuronavigation_api=api,e_field_calculation_lock=contextlib.nullcontext(),targeting_efield_active=False,SetTargetingEfieldMode=Mock())
        self.state=SimpleNamespace(coil_set=True,coil='coil.bin',e_field_mesh=self.mesh,navigation=nav,_targeting_csv_path=str(path),
            _reported_dIperdt=[7]*5,input_dt=Mock(GetValue=Mock(return_value='60')),ci=[],co=[],Send_dI_per_dt_to_report=Mock())
        for i in range(1,6):setattr(self.state,'input_coil'+str(i),Mock())
        self.request={'_efield_mesh':self.mesh,'coil_model_path':'coil.bin','csv_path':str(path.resolve()),
            'table_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'currents_a_per_s':[1e6,2e6,-3e6,0,5e6],
            'coil_position':{'position':[0]*3,'orientation':[0]*3},'request_id':'id','coordinates':[0,0,0],'intensity_v_per_m':80.}

    def apply(self):
        with patch.object(task_efield,'Publisher') as pub,patch.object(task_efield,'Get_coil_position',return_value=(list(np.eye(3).ravel()),[0]*3)),patch.object(task_efield.imagedata_utils,'convert_invesalius_to_world',return_value=([0]*3,[0]*3)):
            task_efield.InnerTaskPanel.OnApplyCsvSettings(self.state,self.request)
        return pub

    def test_final_currents_update_tab_and_fixed_pose_visualization_without_stimulation(self):
        pub=self.apply()
        np.testing.assert_allclose([float(getattr(self.state,'input_coil'+str(i)).ChangeValue.call_args.args[0]) for i in range(1,6)],[60,120,-180,0,300])
        self.api.set_dIperdt.assert_called_with(dIperdt=self.request['currents_a_per_s'])
        topics=[c.args[0] for c in pub.sendMessage.call_args_list]
        self.assertIn('Show targeting Efield result',topics)
        self.assertIn('Clear targeting result options',topics)
        self.assertEqual([c[0] for c in self.api.method_calls],['set_dIperdt','update_efield_vectorROI','set_dIperdt','set_dIperdt'])

    def test_changed_csv_is_rejected_before_backend_or_tab_updates(self):
        self.path.write_text('changed')
        pub=self.apply()
        self.api.set_dIperdt.assert_not_called()
        self.state.input_coil1.ChangeValue.assert_not_called()
        self.assertNotIn('Show targeting Efield result',[c.args[0] for c in pub.sendMessage.call_args_list])

    def test_calculation_failure_restores_previous_currents_and_display_mode(self):
        self.api.update_efield_vectorROI.side_effect=RuntimeError('failed')
        self.apply()
        self.api.set_dIperdt.assert_called_with(dIperdt=[7.]*5)
        self.state.input_coil1.ChangeValue.assert_not_called()
        self.state.navigation.SetTargetingEfieldMode.assert_called_with(False)

    def test_loaded_headmodel_path_is_returned_without_requesting_another_csv(self):
        with patch.object(task_efield,'Publisher') as pub:
            task_efield.InnerTaskPanel.OnCsvGridContext(self.state,self.request['coil_position'])
        self.assertEqual(pub.sendMessage.call_args.args[0],'CSV grid context ready')
        self.assertEqual(pub.sendMessage.call_args.kwargs['context']['csv_path'],str(self.path.resolve()))

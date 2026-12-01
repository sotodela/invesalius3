import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from invesalius.data.targeting import calculate_direction_basis
from invesalius.gui import task_efield

class DirectionBasisTests(unittest.TestCase):
    def api(self):
        api=Mock();api.set_dIperdt.return_value=True
        api.update_efield_vectorROI.return_value=SimpleNamespace(column1=list(range(20)),column2=[0]*20,column3=[0]*20)
        return api

    def calculate(self,api,previous=None):
        return calculate_direction_basis(api,4,[0]*3,[0]*3,list(np.eye(3).ravel()),previous or [2,-3,4,-5,6])

    def test_unit_channels_full_cortex_and_restore_without_device_calls(self):
        api=self.api();previous=[2,-3,4,-5,6]
        result=self.calculate(api,previous)
        self.assertEqual(len(result),5)
        self.assertEqual(result[1]['column1'],[4,5,6,7])
        self.assertEqual(api.set_dIperdt.call_args_list[0].kwargs['dIperdt'],[1.]*5)
        self.assertEqual(api.set_dIperdt.call_args_list[-1].kwargs['dIperdt'],previous)
        self.assertEqual(api.update_efield_vectorROI.call_args.kwargs['id_list'],[0,1,2,3])
        self.assertEqual([c[0] for c in api.method_calls],['set_dIperdt','update_efield_vectorROI','set_dIperdt'])

    def test_restore_on_bad_vectors_service_error_and_rejected_unit_currents(self):
        for fault in ('vectors','service','rejected'):
            api=self.api()
            if fault=='vectors':api.update_efield_vectorROI.return_value.column1=[1]
            if fault=='service':api.update_efield_vectorROI.side_effect=RuntimeError('offline')
            if fault=='rejected':api.set_dIperdt.side_effect=[False,True]
            with self.assertRaises((ValueError,RuntimeError)):self.calculate(api)
            api.set_dIperdt.assert_called_with(dIperdt=[2.,-3.,4.,-5.,6.])

    def test_unknown_previous_currents_do_not_touch_backend(self):
        api=self.api()
        with self.assertRaises(ValueError):calculate_direction_basis(api,4,[0]*3,[0]*3,[0]*9,None)
        api.set_dIperdt.assert_not_called()

    def test_core_publishes_basis_without_targets_optimization_or_mode_change(self):
        api=self.api();mesh=Mock();mesh.GetNumberOfPoints.return_value=4
        nav=SimpleNamespace(neuronavigation_api=api,e_field_calculation_lock=contextlib.nullcontext(),
                            MarkEfieldParametersChanged=Mock(),SetTargetingEfieldMode=Mock())
        state=SimpleNamespace(coil_set=True,coil='coil.bin',e_field_mesh=mesh,navigation=nav,
                              _reported_dIperdt=[2,-3,4,-5,6])
        pose={'position':[0,0,0],'orientation':[0,0,0],'label':'Coil'}
        with patch.object(task_efield,'Publisher') as pub,patch.object(task_efield,'Get_coil_position',return_value=(list(np.eye(3).ravel()),[0]*3)),patch.object(task_efield.imagedata_utils,'convert_invesalius_to_world',return_value=([0]*3,[0]*3)):
            task_efield.InnerTaskPanel.OnCalculateDirectionBasis(state,pose)
        self.assertEqual(pub.sendMessage.call_args.args[0],'Efield direction basis ready')
        basis=pub.sendMessage.call_args.kwargs['basis']
        self.assertEqual(len(basis['efields']),5)
        self.assertEqual(basis['dIperdt'],[1.]*5)
        self.assertIs(basis['_efield_mesh'],mesh)
        self.assertEqual(state._reported_dIperdt,[2,-3,4,-5,6])
        nav.SetTargetingEfieldMode.assert_not_called()
        self.assertEqual([c[0] for c in api.method_calls],['set_dIperdt','update_efield_vectorROI','set_dIperdt'])

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from invesalius.data.targeting import live_targeting_currents
from invesalius.gui import task_efield

class LiveTargetingTests(unittest.TestCase):
    def setUp(self):
        self.mesh=object()
        self.area={'_efield_mesh':self.mesh,'coil_model_path':'coil.bin','coil_set':True,'dIperdt':[1e6,2e6,3e6,4e6,5e6],
                   'efields':[{'coil_position_index':0,'channel_index':i} for i in [3,0,4,1,2]]}
        self.option={'targeting_area':self.area,'result':{'weights':[-2,1,.5,0,3]}}

    def test_signed_currents_follow_channel_identity_not_entry_order(self):
        self.assertEqual(live_targeting_currents(self.area,self.option['result']['weights']),[1e6,0,9e6,-8e6,2.5e6])

    def test_ambiguous_poses_duplicates_and_nonfinite_inputs_rejected(self):
        from copy import deepcopy
        for fault in ('pose','duplicate','nan','count'):
            area=deepcopy(self.area);weights=list(self.option['result']['weights'])
            if fault=='pose':area['efields'][0]['coil_position_index']=1
            if fault=='duplicate':area['efields'][0]['channel_index']=0
            if fault=='nan':weights[0]=np.nan
            if fault=='count':weights.pop()
            with self.assertRaises(ValueError):live_targeting_currents(area,weights)

    def state(self):
        api=Mock();api.set_dIperdt.return_value=True
        controls=[Mock() for _ in range(5)]
        state=SimpleNamespace(e_field_mesh=self.mesh,coil='coil.bin',coil_set=True,input_dt=Mock(),
              navigation=SimpleNamespace(neuronavigation_api=api,e_field_calculation_lock=contextlib.nullcontext()),
              Send_dI_per_dt_to_report=Mock(),ci=[],co=[])
        state.input_dt.GetValue.return_value='60'
        for i,control in enumerate(controls,1):setattr(state,'input_coil'+str(i),control)
        return state,api,controls

    def test_apply_updates_tab_from_didt_without_any_device_call(self):
        state,api,controls=self.state()
        with patch.object(task_efield,'Publisher') as pub:
            task_efield.InnerTaskPanel.OnApplyLiveTargetingSolution(state,self.option)
        currents=[1e6,0,9e6,-8e6,2.5e6]
        api.set_dIperdt.assert_called_once_with(dIperdt=currents)
        np.testing.assert_allclose([float(c.ChangeValue.call_args.args[0]) for c in controls],[60,0,540,-480,150])
        state.Send_dI_per_dt_to_report.assert_called_once_with(currents,[],[])
        self.assertIn('Return to live Efield',[c.args[0] for c in pub.sendMessage.call_args_list])
        self.assertEqual([c[0] for c in api.method_calls],['set_dIperdt'])

    def test_invalid_dt_stale_mesh_and_rejection_do_not_update_tab_or_resume(self):
        for fault in ('dt','mesh','reject'):
            state,api,controls=self.state()
            if fault=='dt':state.input_dt.GetValue.return_value='0'
            if fault=='mesh':state.e_field_mesh=object()
            if fault=='reject':api.set_dIperdt.return_value=False
            with patch.object(task_efield,'Publisher') as pub:
                task_efield.InnerTaskPanel.OnApplyLiveTargetingSolution(state,self.option)
            for c in controls:c.ChangeValue.assert_not_called()
            self.assertNotIn('Return to live Efield',[c.args[0] for c in pub.sendMessage.call_args_list])

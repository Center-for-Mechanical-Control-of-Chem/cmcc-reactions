"""Force-TS selection, convergence rejection, and stored random-direction regressions."""
import types
import unittest
from unittest import mock
import numpy as np
from Psience.Molecools import Molecule
from Psience.Reactions import Reaction
import cmcc_reactions.optimal_directions as fopt

def molecule():
    return Molecule(['C']*4,np.array([[0.,0.,0.],[0.,2.5,0.],[4.,0.,0.],[4.,2.5,0.]]))


class TSSelectionTests(unittest.TestCase):
    def run_ts(self,guess=None,converged=True):
        mol=molecule();optimizer=fopt.ForceOptimizer(mol,mol,reembed=False,precompute_modes=False)
        scan=np.array([np.asarray(mol.coords)+i*.1 for i in [-1,0,1]])
        selected=1 if guess is None else guess
        expected=scan[selected]+.4

        def generate(*,base_images,**opts):
            self.assertEqual(opts.get('image_guess'),selected)
            images=list(base_images)
            images[selected]=images[selected].modify(coords=expected,meta={'optimized':converged})
            return images

        options={} if guess is None else dict(ts_opt_settings=dict(image_guess=guess))
        with mock.patch.object(Molecule,'get_normal_modes',return_value=types.SimpleNamespace(coords_by_modes=np.eye(12))), \
             mock.patch.object(Molecule,'get_scan_coordinates',return_value=scan), \
             mock.patch.object(Molecule,'calculate_energy',return_value=0.), \
             mock.patch.object(Reaction,'get_profile_generator',return_value=types.SimpleNamespace(generate=generate)):
            _,ts,data=optimizer.reoptimize_with_force(0,magnitude=0,units=None,
                modify_forces=False,reoptimize_reactants=False,run_gc=False,**options)
        np.testing.assert_allclose(ts.coords,expected)
        self.assertTrue(data.optimizer_settings['transition_state_optimization_metadata']['meta']['optimized'])

    def test_selected_central_ts_is_returned_instead_of_first_scan_image(self):
        self.run_ts()

    def test_explicit_ts_image_selection_is_respected(self):
        self.run_ts(guess=2)

    def test_unconverged_ts_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'transition_state optimization has no confirmed convergence'):
            self.run_ts(converged=False)

    def test_reactant_requires_confirmed_convergence(self):
        for status in [False,None,True]:
            with self.subTest(status=status):
                mol=molecule();optimizer=fopt.ForceOptimizer(mol,mol,reembed=False,precompute_modes=False)
                def optimize(molecule,**opts):
                    meta={} if status is None else {'optimized':status}
                    return molecule.modify(meta=meta)
                with mock.patch.object(Molecule,'optimize',optimize), \
                     mock.patch.object(Molecule,'calculate_energy',return_value=0.):
                    call=lambda:optimizer.reoptimize_with_force(0,magnitude=0,units=None,
                        modify_forces=False,reoptimize_ts=False,displacements=np.ones((1,12)),
                        initial_reactants_step=0,run_gc=False)
                    if status is True:
                        _,_,data=call()
                        self.assertEqual(data.optimizer_settings['initial_reactants_step'],0)
                    else:
                        with self.assertRaisesRegex(RuntimeError,'reactant optimization has no confirmed convergence'):
                            call()


class RandomForcePersistenceTests(unittest.TestCase):
    def test_random_coefficients_survive_native_serialization_without_resampling(self):
        mol=molecule().modify(potential_derivatives=[np.zeros(12),np.eye(12)])
        optimal=np.arange(24,dtype=float).reshape(12,2)
        random=optimal[::-1].copy()+.25
        force_data=lambda self,coeffs:((None,np.asarray(coeffs).T),None,np.asarray(coeffs))
        with mock.patch.object(fopt.ForceOptimizer,'get_forces_from_coeffs',force_data), \
             mock.patch.object(fopt.ForceOptimizer,'random_optimize',side_effect=AssertionError('must not resample')):
            original=fopt.ForceOptimizer(mol,mol,reembed=False,precompute_modes=False,
                force_coeffs=optimal,random_coeffs=random)
            stored=original.to_data()
            restored=fopt.ForceOptimizer.from_data(stored,reembed=False,precompute_modes=False)
            np.testing.assert_array_equal(stored.random_coeffs,random)
            np.testing.assert_array_equal(restored.random_coeffs,random)
            np.testing.assert_array_equal(restored.random_dirs,original.random_dirs)



class ModifiedForceOptimizerSettingsTests(unittest.TestCase):
    def exercise(self, modify_forces=True, supplied=None):
        mol=molecule();optimizer=fopt.ForceOptimizer(mol,mol,reembed=False,precompute_modes=False)
        captured={}
        def optimize(molecule,**opts):
            captured.update(opts)
            return molecule.modify(meta={'optimized':True})
        callback=lambda coords,gradient:np.zeros_like(gradient)
        with mock.patch.object(Molecule,'optimize',optimize), \
             mock.patch.object(Molecule,'calculate_energy',return_value=0.), \
             mock.patch.object(optimizer,'mode_force_function',return_value=(callback,np.zeros(12))):
            optimizer.reoptimize_with_force(0,magnitude=0,units=None,
                reoptimize_ts=False,modify_forces=modify_forces,initial_reactants_step=0,
                optimizer_settings=supplied,run_gc=False)
        return captured.get('optimizer_settings')

    def test_added_forces_disable_bare_energy_step_selection(self):
        self.assertEqual(self.exercise(),dict(line_search=False,trust_update=False,gdiis=False,gediis=False))
        self.assertIsNone(self.exercise(modify_forces=False))

    def test_explicit_optimizer_settings_override_force_defaults(self):
        supplied=dict(line_search=True,trust_update=True)
        settings=self.exercise(supplied=supplied)
        self.assertTrue(settings['line_search']);self.assertTrue(settings['trust_update'])
        self.assertEqual(supplied,dict(line_search=True,trust_update=True))


    def test_modified_ts_uses_gradient_only_trust_default_and_honors_override(self):
        for supplied in [None,True]:
            with self.subTest(explicit_trust=supplied):
                mol=molecule();optimizer=fopt.ForceOptimizer(mol,mol,reembed=False,precompute_modes=False)
                scan=np.array([np.asarray(mol.coords)+i*.1 for i in [-1,0,1]])
                def generate(*,base_images,**opts):
                    self.assertIs(opts['optimizer_settings']['trust_update'],False if supplied is None else supplied)
                    images=list(base_images);images[1]=images[1].modify(meta={'optimized':True})
                    return images
                callback=lambda coords,gradient:np.zeros_like(gradient)
                settings={} if supplied is None else dict(optimizer_settings=dict(trust_update=supplied))
                with mock.patch.object(Molecule,'get_normal_modes',return_value=types.SimpleNamespace(coords_by_modes=np.eye(12))), \
                     mock.patch.object(Molecule,'get_scan_coordinates',return_value=scan), \
                     mock.patch.object(Molecule,'calculate_energy',return_value=0.), \
                     mock.patch.object(Reaction,'get_profile_generator',return_value=types.SimpleNamespace(generate=generate)), \
                     mock.patch.object(optimizer,'mode_force_function',return_value=(callback,np.zeros(12))):
                    optimizer.reoptimize_with_force(0,magnitude=0,units=None,reoptimize_reactants=False,
                        ts_opt_settings=settings,run_gc=False)


class ForceCovectorProjectionTests(unittest.TestCase):
    def sample(self,selected=None):
        coords=np.array([[0.,0.,0.],[2.4,.1,0.],[.3,2.1,.4],[.2,.4,2.3],
                         [7.,1.,.2],[7.2,3.,.6],[8.6,.9,1.1],[6.8,.4,2.7]])
        mol=Molecule(['C','H','O','N','C','H','O','N'],coords)
        options={} if selected is None else dict(fragment_indices=selected,
            remove_fragment_transrot=True,remove_local_transrot=True)
        optimizer=fopt.ForceOptimizer(mol,mol,reembed=False,precompute_modes=False,**options)
        direction=np.array([.2,-.7,.3,.9,.1,-.2,-.4,.8,.6,-.3,.2,-.9,
                            .5,.4,-.1,-.6,.3,.7,.2,-.4,.5,.8,.1,-.3])[None]
        callback,_=optimizer.mode_force_function(0,mass_weight=False,displacements=direction,
            remove_transrot=True,remove_orientation=False)
        return mol,callback

    def assert_wrench_free(self,coords,force):
        np.testing.assert_allclose(force.sum(axis=0),0,atol=2e-12)
        np.testing.assert_allclose(np.cross(coords,force).sum(axis=0),0,atol=2e-11)

    def test_force_projection_removes_physical_net_force_and_torque(self):
        mol,callback=self.sample()
        force=-callback(np.asarray(mol.coords).reshape(-1),np.zeros(24)).reshape(-1,3)
        self.assertGreater(np.linalg.norm(force),.01)
        self.assert_wrench_free(mol.coords,force)

    def test_fragment_force_stays_on_selected_atoms_and_is_wrench_free(self):
        selected=[0,1,2,3];mol,callback=self.sample(selected)
        force=-callback(np.asarray(mol.coords).reshape(-1),np.zeros(24)).reshape(-1,3)
        np.testing.assert_array_equal(force[4:],0)
        self.assertGreater(np.linalg.norm(force[:4]),.01)
        self.assert_wrench_free(mol.coords,force)

    def test_force_projection_is_covariant_under_rigid_motion(self):
        mol,callback=self.sample([0,1,2,3])
        angle=.37;rotation=np.array([[np.cos(angle),-np.sin(angle),0.],
                                    [np.sin(angle),np.cos(angle),0.],[0.,0.,1.]])
        force=-callback(np.asarray(mol.coords).reshape(-1),np.zeros(24)).reshape(-1,3)
        moved=np.asarray(mol.coords)@rotation+np.array([1.,-2.,.4])
        moved_force=-callback(moved.reshape(-1),np.zeros(24)).reshape(-1,3)
        np.testing.assert_allclose(moved_force,force@rotation,atol=2e-11)
        self.assert_wrench_free(moved,moved_force)


class ScanMetadataTests(unittest.TestCase):
    def test_signed_scan_keeps_each_optimized_states_metadata(self):
        mol=molecule();optimizer=fopt.ForceOptimizer(mol,mol,reembed=False,precompute_modes=False)
        counters=dict(reactant=0,ts=0)
        def optimize(molecule,**opts):
            counters['reactant']+=1
            return molecule.modify(meta={'optimized':True,'native_cycle_tag':counters['reactant']})
        def scan(molecule,*args,**opts):
            return np.array([np.asarray(molecule.coords)+x*.01 for x in [-1,0,1]])
        def generate(*,base_images,**opts):
            counters['ts']+=1;images=list(base_images)
            images[1]=images[1].modify(meta={'optimized':True,'native_cycle_tag':counters['ts']})
            return images
        with mock.patch.object(Molecule,'get_normal_modes',return_value=types.SimpleNamespace(coords_by_modes=np.eye(12))), \
             mock.patch.object(Molecule,'get_scan_coordinates',scan), \
             mock.patch.object(Molecule,'optimize',optimize), \
             mock.patch.object(Molecule,'calculate_energy',return_value=0.), \
             mock.patch.object(Reaction,'get_profile_generator',return_value=types.SimpleNamespace(generate=generate)):
            values=optimizer.reoptimize_with_force(0,magnitude=[-3,-2,-1,1,2,3],units=None,
                modify_forces=False,initial_reactants_step=0,split_magnitudes=True,run_gc=False)
        self.assertEqual(len(values),6)
        for reactant,ts,data in values:
            for state,state_mol in [('reactant',reactant),('transition_state',ts)]:
                expected=data.optimizer_settings[state+'_optimization_metadata']['meta']
                self.assertTrue(state_mol.metadata['meta']['optimized'])
                self.assertEqual(state_mol.metadata['meta']['native_cycle_tag'],expected['native_cycle_tag'])

if __name__=='__main__':
    unittest.main()

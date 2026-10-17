
import collections
import functools
import os.path
import numpy as np
import glob
import itertools
import multiprocessing
from scipy.optimize import least_squares
from scipy.stats import gaussian_kde

import rdkit.Chem.AllChem as Chem
from McUtils.ExternalPrograms import RDMolecule

from . import utils
from . import trajectory_tools as trajt
from . import pipeline

import McUtils.Devutils as dev
from McUtils.Data import UnitsData, BondData
import McUtils.Coordinerds as coordops
import McUtils.Numputils as nput
import McUtils.Plots as plt
import McUtils.Iterators as itut
import McUtils.Formatters as mfmt
from Psience.Molecools import Molecule

__all__ = [
    "enumerate_distortions",
    "load_distortion",
    "enumerate_result_set",
    "get_reactant_and_ts"
]

COLOR_PALETTE = [
    plt.prep_color(palette='default', index=0),
    plt.prep_color(palette='default', index=1),
    plt.prep_color(palette='pastel', index=3),
    plt.prep_color(palette='default', index=3),
    plt.prep_color(palette='default', index=4)
]

ignored_paths = {'atoms'}
def enumerate_distortions(distortion_data:dict, filter=None, mode='dfs', max_depth=5):
    #DFS walk of the tree
    queue = collections.deque([[{'path':[]}, distortion_data]])
    if mode.lower() == 'dfs':
        pop = queue.pop
        append = queue.append
    elif mode.lower() == 'bfs':
        pop = queue.pop
        append = queue.appendleft
    else:
        raise ValueError(f"bad mode {mode}")
    while queue:
        meta, tree = pop()
        if max_depth is not None and len(meta['path']) >= max_depth:
            yield {'base_data':dict(meta), 'leaf_node':tree}
        if 'results' in tree:
            yield dict(meta, **tree)
        elif not isinstance(tree, dict):
            for k,v in enumerate(tree):
                new_meta = collections.ChainMap({'path':meta['path'] + [k]}, meta)
                if filter is not None and not filter(new_meta):
                    continue
                append([new_meta, v])
        else:
            if 'atoms' in tree:
                meta = collections.ChainMap({'atoms':tree['atoms']}, meta)
            for k,v in tree.items():
                if k in ignored_paths: continue
                new_meta = collections.ChainMap({'path':meta['path'] + [k]}, meta)
                if filter is not None and not filter(new_meta):
                    continue
                append([new_meta, v])

def load_distortion(distortion_data:dict, *path, atoms=None):
    data = distortion_data
    if atoms is None and isinstance(data, dict) and 'atoms' in data:
        atoms = data['atoms']
    for p in path:
        data = data[p]
        if atoms is None and isinstance(data, dict) and 'atoms' in data:
            atoms = data['atoms']
    if atoms is not None:
        data = dict({'atoms':atoms}, **data)
    return data

def enumerate_result_set(results:dict):
    if 'coordinates' in results:
        res2 = results.copy()
        atoms = res2.pop('atoms')
        coords = res2.pop('coordinates')
        yield (atoms, coords), res2
    else:
        atoms = results['atoms']
        zip_keys = [
            k for k,v in results.items()
            if k not in {'results', 'atoms', 'spec', 'path'} and isinstance(v, (list, dict, np.ndarray))
        ]
        rem_dict = {
            k:v
            for k,v in results.items()
            if k not in {'results', 'atoms', 'path'} and k not in zip_keys
        }
        for prod in zip(results['results'], *(results[k] for k in zip_keys)):
            res2 = prod[0].copy()
            # we descend down the tree until we hit a proper structure dict with coordinates
            queue = collections.deque([[{'path':[]}, res2]])
            while queue:
                meta, tree = queue.pop()
                if 'coordinates' in tree:
                    tree = tree.copy()
                    tree.update(meta)
                    tree.update(rem_dict)
                    tree.update(zip(zip_keys, prod[1:]))
                    coords = tree.pop('coordinates')
                    yield (atoms, coords), tree
                elif not isinstance(tree, dict):
                    for k, v in enumerate(tree):
                        new_meta = collections.ChainMap({'path': meta['path'] + [k]}, meta)
                        queue.append([new_meta, v])
                else:
                    for k, v in tree.items():
                        new_meta = collections.ChainMap({'path': meta['path'] + [k]}, meta)
                        queue.append([new_meta, v])

def get_reactant_and_ts(distortion_data):
    reactant = None
    transition_state = None
    for (atoms, coords), meta in enumerate_result_set(distortion_data):
        if 'transition_state' in meta['path']:
            transition_state = (atoms, coords), meta
        elif 'reactant' in meta['path']:
            reactant = (atoms, coords), meta
        if transition_state is not None and reactant is not None:
            return reactant, transition_state
    else:
        if transition_state is None and reactant is None:
            raise ValueError("couldn't load reactant and transition state")
        elif transition_state is None:
            raise ValueError("couldn't load transition state")
        elif reactant is None:
            raise ValueError("couldn't load reactant")

def load_all_structs(distortion_data:dict):
    mols = {}
    for k in enumerate_distortions(distortion_data):
        if k['results'] is not None:
            for (atoms, coords), meta in enumerate_result_set(k):
                full_path = tuple(k['path'] + meta['path'])
                meta['path'] = full_path
                mols[full_path] = (atoms, coords), meta
    return mols

class ForceModifiedReactionAnalyzer:
    def __init__(self,
                 atoms,
                 reactant_geom, transition_state_geom,
                 force_modified_reactant_geom, force_modified_transition_state_geom,
                 reactant_energy, transition_state_energy,
                 force_modified_reactant_energy, force_modified_transition_state_energy,
                 energy_evaluator=None,
                 reactant_hessian=None,
                 transition_state_hessian=None,
                 force_vector=None,
                 force_magnitude=None,
                 force_units=None,
                 mass_weight=None,
                 internals=None,
                 optimizer_settings=None,
                 predistorted_data=None
                 ):
        self.reactant_energy = reactant_energy
        self.transition_state_energy = transition_state_energy
        self.force_modified_reactant_energy = force_modified_reactant_energy
        self.force_modified_transition_state_energy = force_modified_transition_state_energy
        self.reactant = Molecule(atoms, reactant_geom,
                                 energy_evaluator=energy_evaluator,
                                 potential_derivatives=[0, reactant_hessian] if reactant_hessian is not None else None,
                                 spin=1)
        self.force_modified_reactant = Molecule(atoms, force_modified_reactant_geom, energy_evaluator=energy_evaluator,
                                                spin=1)
        self.transition_state = Molecule(atoms, transition_state_geom,
                                         energy_evaluator=energy_evaluator,
                                         potential_derivatives=
                                         [0, np.array(transition_state_hessian)]
                                         if transition_state_hessian is not None else
                                         None,
                                         spin=1)
        self.force_modified_transition_state = Molecule(atoms, force_modified_transition_state_geom,
                                                        energy_evaluator=energy_evaluator,
                                                        spin=1)
        self.force_vector = force_vector
        self.force_magnitude = force_magnitude
        self.force_units = force_units
        self.mass_weight = mass_weight
        self.internals = internals
        self.optimizer_settings = optimizer_settings
        self.predistorted_data = predistorted_data

    @classmethod
    def from_data(cls, data):
        if not isinstance(data, dict):
            data = data._asdict()
        return cls(**data)

    def plot_lines(self,
                   bar_color=('gray', 'blue'),
                   bar_spacing=.2,
                   distance_metric=None,
                   bonds=((0, 2), (1, 3)),
                   baseline=None,
                   product=None,
                   product_energy=None,
                   figure=None,
                   **etc
                   ):
        distance_metric = trajt.resolve_distance_metric(distance_metric)
        coords1 = distance_metric(
            [self.reactant.coords, self.transition_state.coords],
            bonds
        ) * UnitsData.convert("BohrRadius", "Angstroms")
        engs1 = [
            self.reactant_energy,
            self.transition_state_energy
        ]
        if product is not None:
            pd = distance_metric(
                [product.coords],
                bonds
            ) * UnitsData.convert("BohrRadius", "Angstroms")
            coords1 = np.concatenate([coords1, pd], axis=0)
            engs1 = engs1 + [product_energy]

        coords2 = distance_metric(
            [self.force_modified_reactant.coords, self.force_modified_transition_state.coords],
            bonds
        ) * UnitsData.convert("BohrRadius", "Angstroms")
        engs2 = [
            self.force_modified_reactant_energy,
            self.force_modified_transition_state_energy
        ]
        if product is not None:
            coords2 = np.concatenate([coords2, pd], axis=0)
            engs2 = engs2 + [product_energy]

        if baseline is None:
            baseline = self.reactant_energy

        x, X = np.min([coords1, coords2]), np.max([coords1, coords2])
        x = x - (X - x) * .1
        X = X + (X - x) * .1
        figure = trajt.plot_reaction_lines(
            coords1,
            engs1,
            connect=True,
            ticks=False,
            baseline=baseline,
            color=bar_color[0],
            bar_spacing=bar_spacing,
            figure=figure,
            plot_range=[[x, X], None],
            **etc
        )

        trajt.plot_reaction_lines(
            coords2,
            engs2,
            connect=True,
            ticks=False,
            baseline=baseline,
            color=bar_color[1],
            bar_spacing=bar_spacing,
            figure=figure,
            **etc
        )

        return figure

    def animate_reactant_distortion(self, **opts):
        return self.reactant.plot([
            self.reactant.coords,
            self.force_modified_reactant.coords
        ], **opts)

    def animate_ts_distortion(self, **opts):
        return self.transition_state.plot([
            self.transition_state.coords,
            self.force_modified_transition_state.coords
        ], **opts)

class BarrierHeightDataset:
    def __init__(self,
                 reactant_energies,
                 force_modified_reactant_energies,
                 transition_state_energies,
                 force_modified_transition_state_energies,
                 *,
                 atoms=None,
                 reactant_geometries=None,
                 force_modified_reactant_geometries=None,
                 transition_state_geometries=None,
                 force_modified_transition_state_geometries=None,
                 force_magnitudes=None,
                 force_vectors=None,
                 dataset=None,
                 **meta_fields):
        self.reactant_energies = np.asanyarray(reactant_energies)
        self.fm_reactant_energies = np.asanyarray(force_modified_reactant_energies)
        self.transition_state_energies = np.asanyarray(transition_state_energies)
        self.fm_transition_state_energies = np.asanyarray(force_modified_transition_state_energies)
        self.reactant_geometries = reactant_geometries
        self.force_modified_reactant_geometries = force_modified_reactant_geometries
        self.transition_state_geometries = transition_state_geometries
        self.force_modified_transition_state_geometries = force_modified_transition_state_geometries
        if force_magnitudes is not None:
            force_magnitudes = np.asanyarray(force_magnitudes)
        self.force_magnitudes = force_magnitudes
        self.force_vectors = force_vectors
        self.atoms = atoms
        self.meta_fields = {
            k: np.asanyarray(v) if nput.is_numeric_array_like(v) else v
            for k, v in meta_fields.items()
        }

        self.barriers = self.transition_state_energies - self.reactant_energies
        self.delta_r = self.fm_reactant_energies - self.reactant_energies
        self.delta_t = self.fm_transition_state_energies - self.transition_state_energies
        self.fm_barriers = self.fm_transition_state_energies - self.fm_reactant_energies
        self.deltas = self.fm_barriers - self.barriers
        self.dataset = dataset
        for k, v in meta_fields.items():
            setattr(self, k, v)

    def __repr__(self):
        return f"{type(self).__name__}<{len(self)}>"

    def __len__(self):
        return len(self.barriers)
    def __iter__(self):
        for i in range(self.__len__()):
            yield self.load_opt_res(index=i)

    def get_tree_data(self, index):
        if self.dataset is None:
            raise ValueError("No dataset specified")
        id = self.meta_fields['data_ids'][index]
        t = self.dataset
        if nput.is_int(id) or isinstance(id, str): id = [id]
        for tt in id:
            t = t[tt]
        return t
    def get_reduced_dataset(self, reduce_fmrds=False):
        new_ds = {}
        groups, subinds = nput.group_indices(self.meta_fields['data_ids'])[0]
        if reduce_fmrds:
            raise NotImplementedError("reducing partial dataset by fmrd is tedious")
        for s in subinds:
            index = s[0]
            data = self.get_tree_data(index)
            id = self.meta_fields['data_ids'][index]
            subtree = new_ds
            for i in id[:-1]:
                if i not in subtree:
                    subtree[i] = {}
                subtree = subtree[i]
            subtree[id[-1]] = data
        return new_ds
    def load_trajectory(self, index, **etc):
        return trajt.DielsAlderReactionTrajectory.from_trajectory_data(
            self.get_tree_data(index),
            **etc
        )
    def load_fmra(self, index, **etc):
        return ForceModifiedReactionAnalyzer(
            self.atoms[index],
            self.reactant_geometries[index], self.transition_state_geometries[index],
            self.force_modified_reactant_geometries[index], self.force_modified_transition_state_geometries[index],
            self.reactant_energies[index], self.transition_state_energies[index],
            self.fm_reactant_energies[index], self.fm_transition_state_energies[index],
            **etc
        )
    def load_opt_res(self, index, force_indices=None, **etc):
        if force_indices is None:
            force_indices = [self.fmrd_ids[index]]
        res0 = pipeline.OptimizedForceResults.from_intermediate_data(
            self.get_tree_data(index),
            **etc
        )
        if len(force_indices) > 0:
            res0.fmrds = [res0.fmrds[index] for index in force_indices]
        return res0

    # def __getattr__(self, name):
    #     return self.meta_fields[name]

    def filter_by_mask(self, mask):
        mi = np.where(mask)[0]
        return self.filter_by_inds(mi)
    def get_data_fields(self):
        return {
            'reactant_energies': self.reactant_energies,
            'force_modified_reactant_energies': self.fm_reactant_energies,
            'transition_state_energies': self.transition_state_energies,
            'force_modified_transition_state_energies': self.fm_transition_state_energies,
            'atoms': self.atoms,
            'force_magnitudes': self.force_magnitudes,
            'force_vectors': self.force_vectors,
            'reactant_geometries': self.reactant_geometries,
            'transition_state_geometries': self.transition_state_geometries,
            'force_modified_reactant_geometries': self.force_modified_reactant_geometries,
            'force_modified_transition_state_geometries': self.force_modified_transition_state_geometries
        } | self.meta_fields
    def filter_by_inds(self, mi):
        opts = {
            k: [fms[i] for i in mi] if fms is not None else None
            for k, fms in {
                'atoms': self.atoms,
                'force_magnitudes': self.force_magnitudes,
                'force_vectors': self.force_vectors,
                'reactant_geometries': self.reactant_geometries,
                'transition_state_geometries': self.transition_state_geometries,
                'force_modified_reactant_geometries': self.force_modified_reactant_geometries,
                'force_modified_transition_state_geometries': self.force_modified_transition_state_geometries
            }.items()
        } | {
                k:[v[i] for i in mi]
                for k, v in self.meta_fields.items()
            }

        return type(self)(
            self.reactant_energies[mi,],
            self.fm_reactant_energies[mi,],
            self.transition_state_energies[mi,],
            self.fm_transition_state_energies[mi,],
            dataset=self.dataset,
            **opts
        )

    def get_filter_data(self, energy_units="Kilocalories/Mole", force_units="Picojoules/Meters"):
        energy_props = {
            'reactant_energies': self.reactant_energies,
            'force_modified_reactant_energies': self.fm_reactant_energies,
            'transition_state_energies': self.transition_state_energies,
            'force_modified_transition_state_energies': self.fm_transition_state_energies,
            'barrier': self.barriers,
            'force_modified_barrier': self.fm_barriers,
            'delta': self.deltas,
            'delta_reactant': self.delta_r,
            'delta_transition_state': self.delta_t,
        }
        energy_props = {
            k:e * UnitsData.convert("Hartrees", energy_units)
            for k,e in energy_props.items()
        }
        force_props = {
            'force_magnitudes': self.force_magnitudes
        }
        force_props = {
            k: e * UnitsData.convert("Hartrees/BohrRadius", force_units)
            for k, e in force_props.items()
        }
        return energy_props | force_props | {
            'atoms':self.atoms,
            'transition_state_geometries':self.transition_state_geometries,
            'force_modified_transition_state_geometries':self.force_modified_transition_state_geometries,
            'reactant_geometries':self.reactant_geometries,
            'force_modified_reactant_geometries':self.force_modified_reactant_geometries,
            'force_vectors': self.force_vectors
        } | self.meta_fields
    def get_filter_mask(self,
                        filter_map,
                        energy_units="Kilocalories/Mole",
                        force_units="Picojoules/Meters"
                        ):
        filter_data = self.get_filter_data(
            energy_units=energy_units,
            force_units=force_units
        )
        mask = np.arange(len(self.reactant_energies))
        if callable(filter_map): filter_map = [filter_map]
        for filter_function in filter_map:
            new = filter_function(filter_data)
            sub = np.where(new)[0]
            filter_data = {
                k: (
                    v[sub,]
                        if isinstance(v, np.ndarray) else
                    [v[i] for i in sub]
                        if v is not None else
                    None
                )
                for k,v in filter_data.items()
            }
            mask = mask[new]
        _ = np.full(len(self.reactant_energies), False)
        _[mask] = True
        return _, filter_data

    @classmethod
    def aggregate_mask_inds(cls, keys):
        if nput.is_atomic(keys[0]):
            keys = [keys]
        id_groups = [nput.group_indices(k)[0] for k in keys]
        for id_idx_groups in itertools.product(*[zip(*gg) for gg in id_groups]):
            ids = tuple(i.tolist() for i, g in id_idx_groups)
            if len(ids) == 1: ids = ids[0]
            g = id_idx_groups[0][1]
            for _, g2 in id_idx_groups[1:]:
                g = np.intersect1d(g, g2)
            yield ids, g
    @classmethod
    def aggregate_mask_values(cls, values, keys):
        smol = False
        if isinstance(values, dict):
            values = {
                k: np.asanyarray(v) if nput.is_array_like(v) else v
                for k, v in values.items()
            }
        elif nput.is_atomic(values[0]):
            smol = True
            if nput.is_array_like(values): values = np.asanyarray(values)
            values = [values]
        else:
            if nput.is_atomic(keys[0]):
                keys = [keys]
            smol = len(values) == len(keys[0])
            if smol:
                values = [values]
            values = [np.asanyarray(v) if nput.is_array_like(v) else v for v in values]

        for ids, g in cls.aggregate_mask_inds(keys):
            if isinstance(values, dict):
                subvals = {
                    k: v[g,] if isinstance(values, np.ndarray) else [v[i] for i in g]
                    for k, v in values.items()
                }
            else:
                subvals = [
                    v[g,] if isinstance(v, np.ndarray) else [v[i] for i in g]
                    for v in values
                ]
            if smol: subvals = subvals[0]
            yield ids, g, subvals

    @classmethod
    def aggregate_by_groups(cls, values, keys):
        res = {}
        for ids, g, subvals in cls.aggregate_mask_values(values, keys):
            res[ids] = subvals
        return res

    def add_aggregation_fields(self, field_generator=None, input='optimizer', pool=True, **opts):
        base_fields = self.get_data_fields()
        if field_generator is not None:
            subfields = self.dispatch_over_dataset(field_generator, pool=pool, input=input)
            new_agg = {
                f:[v]
                for f,v in subfields[0].items()
            }
            for s in subfields[1:]:
                for f,v in s.items():
                    new_agg[f].append(v)
            opts = opts | new_agg
        opts = base_fields | opts
        return type(self)(
            dataset=self.dataset,
            **(self.meta_fields | opts)
        )

    def merge_datasets(self, other, deduplicate=False):
        if deduplicate:
            raise NotImplementedError("too annoying")

        if self.dataset is not other.dataset:
            raise ValueError("can't merge across datasets")

        base_df = self.get_data_fields() | self.meta_fields
        other_df = other.get_data_fields()| other.meta_fields
        fields = {}
        for k,v in base_df.items():
            if nput.is_array_like(v):
                v = np.concatenate([v, other_df[k]], axis=0)
            else:
                v = list(v) + list(other_df[k])
            fields[k] = v
        return type(self)(
            dataset=self.dataset,
            **fields
        )

    @staticmethod
    def _partial_iter(block, *, generator, **opts):
        return [generator(o, **opts) for o in block]

    def dispatch_over_dataset(self, generator, pool=True, input='optimizer', **opts):
        if self.dataset is None:
            raise ValueError("`dataset` must be supplied")
        managed_pool = False
        if pool is True:
            managed_pool = True
            pool = multiprocessing.Pool()
        elif nput.is_int(pool):
            managed_pool = True
            pool = multiprocessing.Pool(pool)
        use_opt = dev.str_is(input, 'optimizer')
        if pool:
            max_size = len(self)
            nproc = pool._processes
            block_size = max(max_size // nproc, 1)
            num_blocks = int(np.ceil(max_size / block_size))
            blocks = [
                [
                    self.load_opt_res(j) if use_opt else self.get_tree_data(j)
                    for j in range(block_size*i, min([(block_size*i+1), max_size]))
                ]
                for i in range(num_blocks)
            ]
            block_generator = functools.partial(self._partial_iter, generator=generator, **opts)
            if managed_pool:
                with pool:
                    res = pool.map(block_generator, blocks)
            else:
                res = pool.map(block_generator, blocks)

            return sum(res, [])
        else:
            return [
                generator(self.load_opt_res(j) if use_opt else self.get_tree_data(j), **opts)
                for j in range(len(self))
            ]

    @staticmethod
    def compute_default_descriptors(opt, compute_gamma=True, compute_sterics=True,
                                    compute_volumes=False,
                                    compute_rigid=False):
        res = {}
        use_internals = len(opt.fmrds[0].force_vector) < len(opt.optimizer.rs.atoms) * 3
        if compute_gamma:
            res['gammas'] = opt.optimizer.compute_gammas(
                0,
                displacements=opt.fmrds[0].force_vector[np.newaxis],
                use_internals=use_internals
            )
        if compute_sterics:
            res['sterics'] = opt.optimizer.get_distortion_steric_repulsions(
                0,
                displacements=opt.fmrds[0].force_vector[np.newaxis],
                use_internals=use_internals,
                disp_min=0,
                disp_max=1,
                density=2
            )[0]
        if compute_rigid:
            res['rigid'] = opt.optimizer.predicted_delta_from_forces(
                0,
                opt.fmrds[0].force_magnitude,
                units=opt.fmrds[0].force_units,
                displacements=opt.fmrds[0].force_vector[np.newaxis],
                use_internals=use_internals,
                disp_min=-5,
                disp_max=5,
                steps=25
                # density=2
            )
        if compute_volumes:
            res['volumes'] = opt.optimizer.get_distortion_volume_changes(
                displacements=opt.fmrds[0].force_vector[np.newaxis],
                use_internals=use_internals,
                disp_min=-1,
                disp_max=0,
                only_endpoints=True
            )
        return res

    @classmethod
    def group_mask(cls, values, keys, filter, mode='any'):
        mask = np.full(len(keys), False if mode == 'any' else True)
        for ids, g, subvals in cls.aggregate_mask_values(values, keys):
            submask = filter(ids, subvals)
            mask[g[submask],] = True if mode == 'any' else False
        return mask

    @classmethod
    def mask_first(cls, data, n):
        mask = np.full(len(data), False)
        mask[:n] = True
        return mask
    @classmethod
    def mask_last(cls, data, n):
        mask = np.full(len(data), False)
        mask[-n:] = True
        return mask
    @classmethod
    def last_few(cls, keys, n):
        return cls.group_mask(np.zeros(len(keys)), keys,
                              lambda d:cls.mask_last(d, n))
    @classmethod
    def first_few(cls, keys, n):
        return cls.group_mask(np.zeros(len(keys)), keys,
                              lambda d:cls.mask_first(d, n))

    @classmethod
    def match_sets(cls, value_arrays, matches):
        value_arrays = [np.asanyarray(v) if nput.is_array_like(v) else v for v in value_arrays]
        match_arrays = itut.transpose(matches)
        match_unique = [np.unique(m).tolist() for m in match_arrays]
        array_matches_unique = [
            {
                m: a == m if isinstance(a, np.ndarray) else np.array([aa == m for aa in a])
                for m in match_list
            }
            for a, match_list in zip(value_arrays, match_unique)
        ]
        mask = np.full(len(value_arrays[0]), False)
        for match in matches:
            submask = array_matches_unique[0][match[0]]
            for a, m in zip(array_matches_unique[1:], match[1:]):
                submask = submask & a[m]
            mask = mask | submask
        return mask

    def filter_by_props(self,
                        filter_map,
                        energy_units="Kilocalories/Mole",
                        force_units="Picojoules/Meters"
                        ):
        mask, _ = self.get_filter_mask(filter_map, energy_units=energy_units, force_units=force_units)
        return self.filter_by_mask(mask)

    def __getitem__(self, item):
        if callable(item):
            item = [item]
        if nput.is_int(item):
            return self.load_opt_res(item)
        elif isinstance(item, slice) or nput.is_int(item[0]) or (item[0] is True or item[0] is False):
            inds = np.arange(len(self.reactant_energies))
            if isinstance(item, slice) or item[0] is True or item[0] is False:
                inds = inds[item]
            else:
                inds = inds[item,]
            return self.filter_by_inds(inds)
        else:
            return self.filter_by_props(item)

    def sample(self, n):
        if len(self) < n:
            return self
        else:
            choice = np.random.choice(len(self), size=n, replace=False)
            return self.filter_by_inds(choice)

    def aggregate_by_props(self, value_keys, aggregation_keys,
                           energy_units="Kilocalories/Mole",
                           force_units="Picojoules/Meters"):
        filter_data = self.get_filter_data(
            energy_units=energy_units,
            force_units=force_units
        )
        if isinstance(aggregation_keys, str): aggregation_keys = [aggregation_keys]
        if isinstance(value_keys, str): value_keys = [value_keys]
        return self.aggregate_by_groups(tuple(filter_data[v] for v in value_keys),
                                        tuple(filter_data[k] for k in aggregation_keys))

    def group_by_props(self, aggregation_keys,
                           energy_units="Kilocalories/Mole",
                           force_units="Picojoules/Meters"):
        filter_data = self.get_filter_data(
            energy_units=energy_units,
            force_units=force_units
        )
        if isinstance(aggregation_keys, str): aggregation_keys = [aggregation_keys]
        mask_data = self.aggregate_by_groups(
            np.arange(len(self)),
            tuple(filter_data[k] for k in aggregation_keys)
        )
        return {k:self.filter_by_inds(i) for k,i in mask_data.items()}

    def plot(self, color=None, force_units="Picojoules/Meters", figure=None, plot_baseline=None, baseline=0,
             baseline_styles=None,
             direction_markers=None,
             sort_magnitudes=False,
             use_abs=False,
             **etc):
        if color is None and self.force_magnitudes is not None:
            force_units = force_units.replace("newtons", "Newtons").replace("Newtons", "joules/Meters")
            color = self.force_magnitudes * UnitsData.convert("Hartrees/BohrRadius", force_units)
            if use_abs:
                color = np.abs(color)

        if plot_baseline is None:
            plot_baseline = figure is None

        barr = self.barriers * UnitsData.convert("Hartrees", "Kilocalories/Mole")
        delt = self.deltas * UnitsData.convert("Hartrees", "Kilocalories/Mole")
        labs = [
            # r"$\Delta E^{\ddagger}({\vec{F}=0})$ (kcal mol$^{-1}$)",
            # r"$\Delta E^{\ddagger}_{\vec{F}=0}$ (kcal mol$^{-1}$)",
            r"$\Delta E^{\ddagger} \left[\vec{F}=0\right]$ (kcal mol$^{-1}$)",
            # r"$\Delta \Delta E^{\ddagger}_\text{mech.}$ (kcal mol$^{-1}$)"
            # r"$\Delta \Delta E^{\ddagger}_{\vec{F}=\vec{F}_\text{ext}}$ (kcal mol$^{-1}$)",
            r"$\Delta \Delta E^{\ddagger} \left[\vec{F}=\vec{F}_\text{ext}\right]$ (kcal mol$^{-1}$)"
        ]

        if direction_markers is None:
            if sort_magnitudes:
                ord = np.argsort(-np.abs(self.force_magnitudes))
                barr = barr[ord,]
                delt = delt[ord,]
                color = color[ord,]
            figure = plt.ScatterPlot(barr, delt,
                                     **(
                                             dict(
                                                 figure=figure,
                                                 color=color,
                                                 axes_labels=labs,
                                             ) | etc
                                     ))
        else:
            neg, pos = direction_markers
            vmin_opts = {}
            mask_negative = self.force_magnitudes < 0
            if nput.is_numeric(color[0]):
                vmin_opts['vmin'] = np.min(color)
                vmin_opts['vmax'] = np.max(color)
            mask_pos = np.where(mask_negative)
            figure = plt.ScatterPlot(barr[mask_negative], delt[mask_negative],
                                     **(
                                             dict(
                                                 figure=figure,
                                                 color=[color[i] for i in mask_pos],
                                                 axes_labels=labs,
                                                 marker=neg
                                             ) | vmin_opts | etc
                                     ))
            mask_positive = self.force_magnitudes >= 0
            mask_pos = np.where(mask_positive)
            figure = plt.ScatterPlot(barr[mask_positive], delt[mask_positive],
                                     **(
                                             dict(
                                                 figure=figure,
                                                 color=[color[i] for i in mask_pos],
                                                 axes_labels=labs,
                                                 marker=pos
                                             )  | vmin_opts | etc
                                     ))
        if plot_baseline:
            if nput.is_numeric(baseline):
                baseline = [baseline]
            if baseline_styles is None:
                baseline_styles = {'color':'gray'}
            if isinstance(baseline_styles, dict):
                baseline_styles = [baseline_styles] * len(baseline)
            for b, s in zip(baseline, baseline_styles):
                s = dict(figure=figure, linestyle='dashed') | s
                plt.Plot(figure.plot_range[0], [b, b], **s)
        return figure

    @classmethod
    def from_dataset_loader(cls,
                            loader,
                            field_map=None,
                            filter=None,
                            data_preprocessor=None,
                            fmrd_filter=None,
                            discarded_keys=None,
                            annotation_generator=None,
                            **etc):

        if field_map is None:
            field_map = {
                'vectors':{
                    'force_modified_transition_state_energies':'force_modified_transition_state_energies',
                    'force_modified_reactant_energies':'force_modified_reactant_energies',
                    'force_magnitudes':'force_magnitudes',
                    'force_vectors':'force_vectors',
                    'force_modified_transition_state_geometries':'force_modified_transition_state_geometries',
                    'force_modified_reactant_geometries':'force_modified_reactant_geometries',
                },
                'scalars':{
                    'atoms':'atoms',
                    'reactant_energies':'reactant_energy',
                    'transition_state_energies':'transition_state_energy',
                    'reactant_geometries':'reactant_geometry',
                    'transition_state_geometries':'transition_state_geometry'
                }
            }

        results = {}
        for f in field_map['vectors']:
            results[f] = []
        for f in field_map['scalars']:
            results[f] = []

        data_ids = []
        fmrd_ids = []
        direction_ids = []
        magnitude_ids = []
        for id,data in loader:
            if data_preprocessor is not None:
                data = data_preprocessor(data)
            check = field_map['vectors']['force_modified_transition_state_energies']
            fmres = data.get(check)
            if fmres is None: continue
            if filter is not None:
                test = filter(data)
                if not test: continue
            if discarded_keys is not None:
                needs_copy = True
                for k in discarded_keys:
                    if needs_copy and k in data:
                        data = data.copy()
                        needs_copy = False
                    data.pop(k, None)
            if fmrd_filter is not None:
                allowed_fmrds: list[int] = fmrd_filter(data)
                if len(allowed_fmrds) == 0: continue
            else:
                allowed_fmrds = None

            if allowed_fmrds is None:
                nterms = len(fmres)
            else:
                nterms = len(allowed_fmrds)
            for k,f in field_map['vectors'].items():
                subres = data[f]
                if allowed_fmrds is not None:
                    subres = [subres[i] for i in allowed_fmrds]
                results[k].extend(subres)
            for k,f in field_map['scalars'].items():
                results[k].extend([data[f]] * nterms)

            data_ids.extend([id] * nterms)
            subres = data['force_magnitudes']
            if allowed_fmrds is not None:
                subres =  [subres[i] for i in allowed_fmrds]
            group_values, group_indices = nput.group_by(np.arange(nterms), subres)[0]
            mag_ids = np.zeros(nterms, dtype=int)
            for i,f in enumerate(group_indices): mag_ids[f] = i
            magnitude_ids.extend(mag_ids)

            # directions swap whenever groups cycle
            d_ids = np.zeros(nterms, dtype=int)
            keys, splits = nput.group_by(np.arange(nterms), mag_ids)[0]
            if len(splits[0]) > 1:
                old = splits[0][1]
                i = 0
                for i,s in enumerate(splits[0][2:]):
                    d_ids[old:s] = i + 1
                    old = s
                d_ids[old:] = i + 1
            direction_ids.extend(d_ids)

            if allowed_fmrds is None:
                filt_ids = np.arange(nterms)
            else:
                filt_ids = allowed_fmrds
            fmrd_ids.extend(filt_ids)


            if annotation_generator is not None:
                annotation_data = annotation_generator(id, data)
                for k,v in annotation_data.items():
                    if dev.is_atomic(v) or len(v) < nterms:
                        v = [v] * nterms
                    if k not in results: results[k] = []
                    results[k].extend(v)


        reactant_energies = results.pop('reactant_energies')
        fm_reactant_energies = results.pop('force_modified_reactant_energies')
        transition_state_energies = results.pop('transition_state_energies')
        fm_transition_state_energies = results.pop('force_modified_transition_state_energies')
        return cls(
            reactant_energies,
            fm_reactant_energies,
            transition_state_energies,
            fm_transition_state_energies,
            data_ids=data_ids,
            direction_ids=direction_ids,
            fmrd_ids=fmrd_ids,
            magnitude_ids=magnitude_ids,
            **etc,
            **results
        )

    @classmethod
    def from_file_list(cls, files,
                       dataset=None,
                       discarded_keys=("initial_trajectory_hessians", "refined_trajectory_hessians"),
                       file_loader=None, **opts):
        if dataset is None:
            dataset = {}
        if file_loader is None:
            file_loader = dev.read_json
        def loader():
            for f in files:
                data = file_loader(f)
                if discarded_keys is not None:
                    needs_copy = True
                    for k in discarded_keys:
                        if needs_copy and k in data:
                            data = data.copy()
                            needs_copy = False
                        data.pop(k, None)
                dataset[f] = data
                yield f, dataset[f]
        return cls.from_dataset_loader(loader(), dataset=dataset, **opts)

    @classmethod
    def from_file_pattern(cls, top_dir, js_pattern='**/pipeline_data.json', recursive=True,
                          file_filter=None,
                          max_files=None,
                          **opts):
        files = glob.glob(os.path.join(top_dir, js_pattern), recursive=recursive)
        if file_filter is not None:
            files = file_filter(files)
        if max_files is not None:
            files = files[:max_files]
        return cls.from_file_list(
            files,
            **opts
        )

    @classmethod
    def from_tree(cls, tree, depth=None, target_key='smiles', **opts):
        def loader(tree, depth, prefix=None):
            for k, v in tree.items():
                if hasattr(v, '_asdict'):
                    v = v._asdict()
                if depth is None:
                    if not isinstance(v, dict):
                        return # break entire loop
                    elif target_key in v:
                        if prefix is None:
                            yield (k,), v
                        else:
                            yield prefix+(k,), v
                    else:
                        if prefix is None:
                            yield from loader(v, None, (k,))
                        else:
                            yield from loader(v, None, prefix=prefix + (k,))
                else:
                    if depth > 0:
                        if prefix is None:
                            yield from loader(v, depth-1, (k,))
                        else:
                            yield from loader(v, depth-1, prefix=prefix+(k,))
                    else:
                        if prefix is None:
                            yield (k,), v
                        else:
                            yield prefix+(k,), v
        return cls.from_dataset_loader(
            loader(tree, depth),
            dataset=tree,
            **opts
        )
    def save_meta(self, file, mode=None, **etc):
        ds = self.get_data_fields()
        return utils.write_tree(file, ds, mode=mode, **etc)
    def load_meta(self, file, mode=None, **etc):
        return self.add_aggregation_fields(
            **utils.read_tree(file, mode=mode, **etc)
        )
    def save_dataset(self, file, mode=None, **etc):
        ds = self.get_reduced_dataset()
        return pipeline.write_compressed_pipeline_data(file, ds, mode=mode, **etc)

# analyses
def parse_smiles(smiles, reorder_from_atom_map=True):
    rdkit_mol = RDMolecule.parse_smiles(smiles)
    if reorder_from_atom_map:
        base_map = [a.GetAtomMapNum() for a in rdkit_mol.GetAtoms()]
        base_map = [len(base_map) + 1 if a == 0 else a for a in base_map]
        # need to use a stable sort
        rdkit_mol = Chem.RenumberAtoms(rdkit_mol, np.argsort(base_map, kind='merge').tolist())
    return rdkit_mol


def fragment_mol(mol, inds):
    submol = Chem.EditableMol(Chem.Mol())
    submol.BeginBatchEdit()
    atom_list = list(mol.GetAtoms())
    for i in inds:
        submol.AddAtom(atom_list[i])
    for i, j in itertools.combinations(range(len(inds)), 2):
        b = mol.GetBondBetweenAtoms(inds[i], inds[j])
        if b is not None:
            submol.AddBond(i, j, b.GetBondType())
    submol.CommitBatchEdit()
    return submol.GetMol()


def break_bonds(mol, bonds):
    if len(bonds) == 0:
        return {tuple(i for i, a in enumerate(mol.GetAtoms())): mol}

    bond_indices = []
    no_map = {a.GetAtomMapNum(): i for i, a in enumerate(mol.GetAtoms())}
    no_map.pop(0, None)
    for i, j in bonds:
        i, j = no_map[i + 1], no_map[j + 1]
        bond_indices.append(mol.GetBondBetweenAtoms(i, j).GetIdx())
    broke_mol = Chem.FragmentOnBonds(mol, bond_indices, addDummies=False)
    for a in broke_mol.GetAtoms(): a.SetAtomMapNum(0)
    frags = Chem.GetMolFrags(broke_mol)
    new_mols = {}
    inv_map = {i: n for n, i in no_map.items()}
    for f in frags:
        submol = fragment_mol(broke_mol, f)
        for a, i in zip(submol.GetAtoms(), f):
            a.SetAtomMapNum(inv_map.get(i, 0))
        new_mols[f] = submol
    return new_mols


def resolve_bond_type(t):
    if abs(t - 1.5) < 1e-2:
        t = Chem.BondType.names["AROMATIC"]
    elif abs(t - 2.5) < 1e-2:
        t = Chem.BondType.names["TWOANDAHALF"]
    elif abs(t - 3.5) < 1e-2:
        t = Chem.BondType.names["TWOANDAHALF"]
    else:
        t = Chem.BondType.values[int(t)]
    return t


def adjust_bond_types(mol, bond_modifications):
    rw_mol = Chem.RWMol(mol)
    no_map = {a.GetAtomMapNum(): i for i, a in enumerate(mol.GetAtoms())}
    no_map.pop(0, None)
    for (i, j), t in bond_modifications.items():
        bond = rw_mol.GetBondBetweenAtoms(no_map[i + 1], no_map[j + 1])
        bond.SetBondType(resolve_bond_type(t))
    return rw_mol.GetMol()


def reset_implicit_hydrogens(rdkit_mol):
    for atom in rdkit_mol.GetAtoms():
        if atom.GetAtomMapNum() != 0:  # only fix mapped atoms
            atom.SetNoImplicit(False)  # allow implicit Hs again
            atom.SetNumExplicitHs(0)  # clear any explicit H count
    return rdkit_mol


def split_dieneophile(smiles):
    broke = break_bonds(parse_smiles(smiles), [(0, 2), (1, 3)])
    diene, dieneophile = list(broke.values())
    dieneophile = reset_implicit_hydrogens(adjust_bond_types(dieneophile, {(2, 3): 2}))
    diene = reset_implicit_hydrogens(adjust_bond_types(diene, {(0, 4): 2, (4, 5): 1, (1, 5): 2}))
    return diene, dieneophile


def split_functional_groups(mol, preserved_sites):
    no_map = {a.GetAtomMapNum(): a for a in mol.GetAtoms()}
    no_map.pop(0, None)

    bond_indices = []
    for site, atom in no_map.items():
        if site - 1 in preserved_sites: continue
        for b in atom.GetNeighbors():
            if b.GetAtomMapNum() - 1 in preserved_sites:
                bond_indices.append([site - 1, b.GetAtomMapNum() - 1])

    pres_idx = tuple(sorted([no_map[p + 1].GetIdx() for p in preserved_sites]))

    frags = break_bonds(mol, bond_indices)
    root_frag = frags.pop(pres_idx)

    return root_frag, frags

def get_diene_atoms(diene, start, end):
    # check for the paths connecting these two atoms
    no_map = {a.GetAtomMapNum(): a for a in diene.GetAtoms()}
    vals = list(no_map.items())
    no_map.pop(0, None)

    start = no_map[start + 1]
    end = no_map[end + 1].GetIdx()

    ats = []
    for l in [4, 3]:
        paths = Chem.FindAllPathsOfLengthN(diene, l, useBonds=False, rootedAtAtom=start.GetIdx())
        for p in paths:
            p = list(p)
            if p[-1] == end:
                ats.extend(i for i in p if i not in ats)

    return [diene.GetAtomWithIdx(i).GetAtomMapNum() - 1 for i in ats]

def get_functionalization(smiles):
    diene, dieneophile = split_dieneophile(smiles)
    dats = get_diene_atoms(diene, 0, 1)
    diene_core, diene_funcs = split_functional_groups(diene, dats)
    dioph_core, dioph_funcs = split_functional_groups(dieneophile, [2, 3])

    return (diene_core, dioph_core), (diene_funcs, dioph_funcs)

def get_canonical_smiles(mol):
    mol = Chem.Mol(mol)
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, 1)

fd_cache = {}
def functionalization_data(smiles):
    if smiles not in fd_cache:
        (diene_core, dioph_core), (diene_funcs, dioph_funcs) = get_functionalization(smiles)
        fd_cache[smiles] = (
            get_canonical_smiles(diene_core),
            get_canonical_smiles(dioph_core),
            tuple(
                get_canonical_smiles(v) for v in diene_funcs.values()
            ),
            tuple(
                get_canonical_smiles(v) for v in dioph_funcs.values()
            )
        )
    return fd_cache[smiles]
def functionalization_keys(smiles):
    diene, dioph, func1, func2 = functionalization_data(smiles)
    return {
        'diene': diene,
        'dienophile': dioph,
        'substitution_count': len(func1) + len(func2),
        'diene_functionalizations': func1,
        'dienophile_functionalizations': func2,
        'functional_group_types': itut.counts(func1 + func2)
    }

def fmrd_barrier(fmrd, return_bits=False):
    if hasattr(fmrd, 'fmrds'):
        fmrd = fmrd.fmrds[0]
    bits = np.array([
        fmrd.force_modified_transition_state_energy - fmrd.transition_state_energy,
        fmrd.force_modified_reactant_energy - fmrd.reactant_energy
    ]) * UnitsData.convert("Hartrees", "Kilocalories/Mole")
    if return_bits:
        return bits
    else:
        return bits[0] - bits[1]
def pre_barrier(fmrd, return_bits=False):
    if hasattr(fmrd, 'fmrds'):
        fmrd = fmrd.fmrds[0]
    return (
        fmrd.transition_state_energy - fmrd.reactant_energy
    ) * UnitsData.convert("Hartrees", "Kilocalories/Mole")

def prep_ds(ddd,
            annotation_generator=None,
            **etc):
    if annotation_generator is None:
        annotation_generator = lambda id, data: {'smiles': data['smiles']} | functionalization_keys(data['smiles'])
    return BarrierHeightDataset.from_tree(
        ddd,
        annotation_generator=annotation_generator,
        **etc
    )
def uncompress_dataset(file, target=None):
    base, ext = os.path.splitext(file)
    if target is None:
        target = base + "_expanded.npz"
    if os.path.exists(target): return target
    ds = np.load(file)
    arrays = {k: ds[k] for k in ds.files}
    np.savez(target, **arrays)
    return target
filter_cache = {}
def load_prep_filter(file, use_cache=True,
                     update_cache=False,
                     filter=None,
                     data_preprocessor=None,
                     annotation_generator=None,
                     fmrd_filter=None,
                     **reader_opts):
    if not os.path.exists(file):
        base, ext = os.path.splitext(file)
        if len(ext) == 0:
            if os.path.exists(file + "_expanded.npz"):
                file = file + "_expanded.npz"
            else:
                file = file + ".npz"
    if not use_cache or file not in filter_cache:
        ddd_reg = pipeline.read_compressed_pipeline_data(file, **reader_opts)
        ds_reg = prep_ds(ddd_reg, filter=filter,
                         data_preprocessor=data_preprocessor,
                         fmrd_filter=fmrd_filter,
                         annotation_generator=annotation_generator)
        filter_cache[file] = ds_reg
    else:
        ds_reg = filter_cache[file]
    d2_reg = filter_d2(ds_reg)
    return ds_reg, d2_reg

def filter_d2(ds, barrier_range=[5, 80], max_delta=50, ts_thresh=0, ts_max=25, rx_thresh=-.1, rx_max=25):
    return ds.filter_by_props([
        lambda d: d['delta_transition_state'] > ts_thresh,
        lambda d: d['delta_transition_state'] < ts_max,
        lambda d: d['delta_reactant'] > rx_thresh,
        lambda d: d['delta_reactant'] < rx_max,
        lambda d: d['barrier'] > barrier_range[0],
        lambda d: d['barrier'] < barrier_range[1],
        lambda d: np.abs(d['delta']) < max_delta
    ])

def animate_rx(opt, fmrd=0, **etc):
    return opt.animate_reactant_distortion(fmrd, **(dict(embedding_indices=[0, 1, 2, 3, 4]) | etc))
def animate_ts(opt, fmrd=0, **etc):
    return opt.animate_ts_distortion(fmrd, **(dict(embedding_indices=[0, 1, 2, 3, 4]) | etc))
def animate_fmrd(opt, fmrd=0, **etc):
    return opt.animate_fmrd_direction(fmrd, **(dict(embedding_indices=[0, 1, 2, 3, 4]) | etc))

def kbt_acceleration(factor, temp=298):
    return np.log(factor) * temp * UnitsData.convert("BoltzmannConstant", ("KiloCalories/Mole", "InverseKelvins"))

def kbT_mag(temp):
    return temp * UnitsData.convert("BoltzmannConstant", ("KiloCalories/Mole", "InverseKelvins"))

eh2kcal = UnitsData.convert("Hartrees", "Kilocalories/Mole")
def plot_dataset_histogram(ds, magnitudes=(50, 100, 200), use_abs=True,
                           color_generator=None,
                           bins=100,
                           figure=None,
                           property='deltas',
                           filter=None,
                           conv=None,
                           rx_max=100, ts_max=100,
                           barrier_range=[5, 80],
                           max_delta=50,
                           ts_thresh=0,
                           rx_thresh=-0.1,
                           scaling=1,
                           orientation='vertical',
                           density=False,
                           normalize=False,
                           labels=True,
                           plot_kde=False,
                           only_kde=False,
                           range=None,
                           kde_points=200,
                           kde_style=None,
                           return_histograms=False,
                           **etc):
    if color_generator is None:
        color_generator = lambda i: (
                                        plt.prep_color(palette='default', index=i)
                                            if i > 2 else
                                        COLOR_PALETTE[i]
                                    ) + "aa"
    if kde_style is None:
        kde_style = dict(linestyle='-', linewidth=2)
    figure = figure
    base_styles = (dict(
                # plot_label='rigid',
                plot_legend=True,
                legend_style={
                    'frameon':False,
                    'fontsize':13,
                    'loc':'upper left'
                },
                image_size=[440, 250],
                axes_labels=[
                    # r'$\Delta \Delta E^{\ddagger}_\text{mech.}$ (kcal mol$^{-1}$)',
                    r"$\Delta \Delta E^{\ddagger} \left[\vec{F}=\vec{F}_\text{ext}\right]$ (kcal mol$^{-1}$)",
                    r'N$_\text{occurence}$'
                ]
            ) | etc) if figure is None else etc
    if conv is None:
        conv = UnitsData.convert("Hartrees", "Kilocalories/Mole")
    if labels is True:
        labels = [f"{m} pN" for m in magnitudes]
    elif not labels:
        labels = [None for m in magnitudes]
    hists = {}
    image_size, padding = base_styles.pop('image_size', None), base_styles.pop('padding', None)
    filled = None
    base_kde_style = kde_style

    datasets = []
    for i,m in enumerate(magnitudes):
        subds = filter_d2(ds,
                         rx_max=rx_max, ts_max=ts_max,
                           barrier_range=barrier_range,
                           max_delta=max_delta,
                           ts_thresh=ts_thresh,
                           rx_thresh=rx_thresh,
                         )[
                lambda d: (np.abs(d['force_magnitudes']) if use_abs else d['force_magnitudes']) < m+1,
                lambda d: (np.abs(d['force_magnitudes']) if use_abs else d['force_magnitudes']) > m-1
            ]
        prop = getattr(subds, property) * conv
        if filter is not None:
            prop = filter(prop)

        datasets.append(prop)

    if range is None:
        range = [min(np.min(p) for p in datasets), max(np.max(p) for p in datasets)]

    for i,prop in enumerate(datasets):

        weights = None if scaling is None else np.full(len(prop), scaling)
        color = color_generator(i)

        if only_kde:
            plot_kde = True

        if not only_kde:
            f = plt.HistogramPlot(
                prop,
                bins=bins,
                figure=figure,
                color=color,
                weights=weights,
                range=range,
                invert=(density and scaling is not None and scaling < 1),
                normalize=normalize,
                label=labels[i],
                density=density,
                image_size=image_size,
                padding=padding,
                orientation=orientation,
                **(base_styles if i == 0 else {})
            )
            hists[i] = f.graphics
            if figure is None:
                figure = f
        else:
            kde_style = dict(
                label=labels[i],
                image_size=image_size,
                padding=padding
            ) | (base_styles if i == 0 else {}) | base_kde_style

        if plot_kde and len(prop) > 1:
            # figure out the bin geometry actually used so the KDE curve
            # can be rescaled onto the same axis as the histogram bars
            counts, edges = np.histogram(prop, bins=bins, weights=weights, density=density, range=range)
            bin_width = edges[1] - edges[0]

            kde = gaussian_kde(prop)
            xs = np.linspace(edges[0], edges[-1], kde_points)
            ys = kde(xs)

            scale_factor = 1 if scaling is None else scaling
            if density:
                ys = ys * scale_factor
            else:
                ys = ys * len(prop) * bin_width * scale_factor

            if normalize and counts.max() > 0:
                ys = ys / counts.max()
            if filled is None:
                filled = kde_style.pop('filled', False)
            if filled:
                if orientation == 'horizontal':
                    pt = plt.HorizontalFilledPlot
                else:
                    pt = plt.FilledPlot
                f = pt(
                    xs, ys,
                    **(
                            dict(
                                figure=figure,
                                color=color,
                                label=None
                            ) | kde_style
                    )
                )
                if figure is None: figure = f
            else:
                if orientation == 'horizontal':
                    xs, ys = ys, xs
                f = plt.Plot(
                    xs, ys,
                    **(
                            dict(
                                figure=figure,
                                color=color,
                                label=None
                            ) | kde_style
                    )
                )
                if figure is None: figure = f

    if return_histograms:
        return figure, hists
    else:
        return figure

def plot_dataset_density_comparison_histogram(
        ds_reg,
        property_1='delta_r',
        property_2='delta_t',
        line_style=None,
        panel_labels=["Reactant Complex", "Transition State"],
        panel_label_style=None,
        panel_label_anchors=[(-1, .3), (-1, -.3)],
        **etc
):
    fig, h1 = plot_dataset_histogram(ds_reg,
                                     property=property_1,
                                     return_histograms=True,
                                     **(
                                             dict(image_size=[440, 250], padding=[[100, 0], [50, 20]])
                                             | etc
                                     ))
    _, h2 = plot_dataset_histogram(ds_reg,
                                   property=property_2,
                                   scaling=-1,
                                   labels=None,
                                   return_histograms=True,
                                   figure=fig,
                                   **etc)
    offset_x = min(np.min(v[1]) for _, v in h1.items())
    offset_xp = max(np.max(v[1]) for _, v in h1.items())
    offset_y = min(
        max(np.max(v[0]) for _, v in h1.items()),
        abs(min(np.min(v[0]) for _, v in h2.items()))
    )
    if line_style is not False:
        if line_style is None:
            line_style = dict(
                color='black',
                linewidth=.5
            )
        plt.Plot([offset_x, offset_xp], [0, 0],
                 figure=fig,
                 **(dict(color='black', linewidth=.5, image_size=fig.image_size, padding=fig.padding) | line_style)
                 )
    if panel_label_style is None:
        panel_label_style = dict(color='black', size=13)
    if panel_labels[0]:
        ax, ay = panel_label_anchors[0]
        if ax < 0:
            x = offset_x * abs(ax)
        else:
            x = offset_xp * ax
        y = offset_y * ay
        plt.Text(panel_labels[0], [x, y], **panel_label_style).plot(fig)
    if panel_labels[1]:
        ax, ay = panel_label_anchors[1]
        if ax < 0:
            x = offset_x * abs(ax)
        else:
            x = offset_xp * ax
        y = offset_y * ay
        plt.Text(panel_labels[1], [x, y],
                 **(dict(va='bottom') | panel_label_style)
                 ).plot(fig)
    return fig

def get_dataset_sterodata(subd1, subd2, delta_thresh=10):
    subd1 = subd1[lambda d: np.abs(d['delta']) < delta_thresh]
    subd2 = subd2[lambda d: np.abs(d['delta']) < delta_thresh]
    min_e1, min_e2 = np.min(subd1.reactant_energies), np.min(subd2.reactant_energies)
    min_g1 = np.where(np.abs(subd1.reactant_energies - min_e1) < 1e-8)[0]
    min_g2 = np.where(np.abs(subd2.reactant_energies - min_e2) < 1e-8)[0]
    am1, am2 = np.argmin(subd1.barriers), np.argmin(subd2.barriers)
    af1, af2 = np.argmin(subd1.reactant_energies + subd1.delta_r), np.argmin(subd2.reactant_energies + subd2.delta_r)

    mb1, mb2 = np.min(subd1.barriers), np.min(subd2.barriers)
    mbf1, mbf2 = np.min(subd1.barriers + subd1.deltas), np.min(subd2.barriers + subd2.deltas)

    meb1, meb2 = subd1.barriers[min_g1[0]], subd2.barriers[min_g2[0]]
    mef1, mef2 = subd1.barriers[af1] + subd1.deltas[af1], subd2.barriers[af2] + subd2.deltas[af2]

    mebf1, mebf2 = (
        np.min(subd1.barriers[min_g1,] + subd1.deltas[min_g1,]),
        np.min(subd2.barriers[min_g2,] + subd2.deltas[min_g2,])
    )

    base_data = {
        "Min Barrier Solvo": [mb1, mb2, mb1 - mb2],
        "Min Barrier Force": [mbf1, mbf2, mbf1 - mbf2],
        # [subd1.barriers[am1] + subd1.deltas[am1], subd2.barriers[am2] + subd2.deltas[am2]],
        "Min Energy Solvo": [meb1, meb2, meb1 - meb2],
        "Min Energy Force": [mef1, mef2, mef1 - mef2],
        "Min Energy/Barrier": [mebf1, mebf2, mebf1 - mebf2]
    }
    return {
        k:np.array(d) * UnitsData.convert("Hartrees", "Kilocalories/Mole")
        for k,d in base_data.items()
    }

def plot_dataset_stereocomp(subd1, subd2, label1='', label2='', delta_thresh=10):
    dat = [
        [k+":"] + list(ds)
        for k,ds in get_dataset_sterodata(subd1, subd2, delta_thresh=delta_thresh).items()
    ]
    return mfmt.TableFormatter(".1f",
                               headers=[
                                   [label1, 'Endo', 'Exo', 'Delta'],
                                   [label2, "kcal/mol", "kcal/mol", "kcal/mol"]
                               ],
                               column_alignments=['>', '^', '^']
                               ).format(dat)

def extract_group_means(dp_groups2, filters=None):
    dist = []
    labs = []
    if filters is None:
        filters = [
                lambda d:d['delta'] > -20,
                lambda d:np.abs(d['force_magnitudes']) > 199
            ]
    for key,ds in dp_groups2.items():
        ds = ds.__getitem__(filters)
        if len(ds) > 0:
            dist.append([
                np.mean(ds.deltas * eh2kcal),
                np.std(ds.deltas * eh2kcal),
                len(ds.deltas)
            ])
            labs.append(key)
    return labs, dist

def format_group_table(labs, dists, return_formatter=False,
                       take_elems={0:'Mean', 1:'Std', 2:'Counts'},
                       **formatter_opts):
    if isinstance(dists, dict):
        keys = list(dists.keys())
        formatter = mfmt.TableFormatter('.2f',
                                        headers=[
                                            ['Diene Funcs', 'Diop Funcs.'] + list(take_elems.values()),
                                            ['', ''] + len(take_elems) * keys
                                        ],
                                        header_spans=[
                                            [1, 1] + [len(keys)] * len(take_elems),
                                            [1, 1] + [1] * (len(take_elems)*len(keys))
                                        ],
                                        **formatter_opts)
        dists = [
            sum(([v[i] for v in d] for i in take_elems.keys()), [])
            for d in zip(*dists.values())
        ]
        format_data = [
            list(k) + d
            for k, d in zip(labs, dists)
        ]
    else:
        formatter = mfmt.TableFormatter('.2f',
                                   headers=['Diene Funcs', 'Diop Funcs.'] + list(take_elems.values()),
                                   **formatter_opts)
        format_data = [
            list(k) + [d[i] for i in take_elems.keys()]
            for k, d in zip(labs, dists)
        ]
    if not return_formatter:
        return formatter.format(format_data)
    else:
        return formatter, format_data

def run_group_means(datasets, *, filters=None, merges=None, table_datasets=None,
                    fg_mapping=None, sort_key=None, **formatter_opts):
    """Format group means for named datasets and optional pooled dataset groups.

    ``datasets`` maps column names to datasets accepted by get_dienophile_groups.
    ``merges`` maps a table name to the dataset names to pool. ``table_datasets``
    selects which datasets appear in the per-dataset table (all by default).
    ``fg_mapping`` changes displayed functional-group labels; ``sort_key``
    receives each original (diene, dienophile) group key. Returns a dictionary
    with ``by_dataset`` and ``merged`` formatted tables.

    The default filters retain the previous delta and force cutoffs. Pass an
    empty list to use every observation. Counts and distinct d_path values are
    computed after filtering, for the same observations used for the means.
    """
    datasets = dict(datasets)
    if not datasets:
        raise ValueError('datasets must contain at least one named dataset')
    if filters is None:
        filters = [
            lambda d: d['delta'] > -20,
            lambda d: np.abs(d['force_magnitudes']) > 199
        ]
    if callable(filters):
        filters = [filters]
    merges = {} if merges is None else {name: list(names) for name, names in merges.items()}
    fg_mapping = {} if fg_mapping is None else dict(fg_mapping)
    table_datasets = list(datasets) if table_datasets is None else list(table_datasets)
    for names in [table_datasets, *merges.values()]:
        unknown = set(names) - datasets.keys()
        if unknown:
            raise KeyError(f'unknown datasets: {sorted(unknown)}')

    summaries = {}
    for name, dataset in datasets.items():
        grouped = get_dienophile_groups(dataset)[2]
        rows = {}
        for key, group in grouped.items():
            filtered = group if len(filters) == 0 else group[filters]
            if len(filtered) == 0:
                continue
            values = filtered.deltas * eh2kcal
            paths = set(filtered.group_by_props('d_path'))
            rows[key] = (np.mean(values), np.std(values), len(values), paths)
        summaries[name] = rows

    def display_key(key):
        parts = []
        for part in key:
            for original, label in fg_mapping.items():
                part = part.replace(original, label)
            parts.append(part.replace(' ', '+'))
        return tuple(parts)

    def ordered_keys(names):
        keys = {key for name in names for key in summaries[name]}
        return sorted(keys, key=sort_key if sort_key is not None else display_key)

    def table_row(row):
        return ['-'] * 4 if row is None else [row[0], row[1], str(row[2]), str(len(row[3]))]

    table_options = dict(column_join=' & ', row_join=r'\\' + '\n', separator=' ') | formatter_opts
    columns = {0: 'Mean', 1: 'Std', 2: 'Counts', 3: 'Conformers'}
    keys = ordered_keys(table_datasets)
    by_dataset = format_group_table(
        [display_key(key) for key in keys],
        {
            name: [table_row(summaries[name].get(key)) for key in keys]
            for name in table_datasets
        },
        take_elems=columns,
        **table_options
    )

    def pool_rows(rows):
        counts = np.array([row[2] for row in rows])
        means = np.array([row[0] for row in rows])
        stds = np.array([row[1] for row in rows])
        total = np.sum(counts)
        mean = np.sum(counts * means) / total
        # np.std above uses population variance, so pool with n rather than n - 1.
        variance = np.sum(counts * (stds ** 2 + (means - mean) ** 2)) / total
        paths = set().union(*(row[3] for row in rows))
        return mean, np.sqrt(variance), int(total), paths

    merged_tables = {}
    for label, names in merges.items():
        keys = ordered_keys(names)
        merged_rows = [
            pool_rows([summaries[name][key] for name in names if key in summaries[name]])
            for key in keys
        ]
        merged_tables[label] = format_group_table(
            [display_key(key) for key in keys],
            [table_row(row) for row in merged_rows],
            take_elems=columns,
            **table_options
        )
    return {'by_dataset': by_dataset, 'merged': merged_tables}


def plot_group_means(labs, dist):
    return plt.ScatterPlot(*np.array(dist).T,
                           axes_labels=[r'$\Delta\Delta E_a$ (kcal mol$^{-1}$)', ' Standard Deviation'])
def add_keys(d2_reg):
    d2_reg_keyed = d2_reg.add_aggregation_fields(
        diop_func=np.array([" ".join(d) for d in d2_reg.dienophile_functionalizations]),
        dien_func=np.array([" ".join(d) for d in d2_reg.diene_functionalizations]),
        d_path=np.array(["/".join(d) for d in d2_reg.data_ids]),
        m_path=np.array([d[0] for d in d2_reg.data_ids]),
        # pool=None
    )
    return d2_reg_keyed

def get_dienophile_groups(d2_reg):
    d2_reg_keyed = add_keys(d2_reg)
    dp_groups = {
        k: d.group_by_props('smiles')
        for k, d in d2_reg_keyed.group_by_props('diop_func').items()
    }
    dp_groups2 = d2_reg_keyed.group_by_props(['dien_func', 'diop_func'])
    return d2_reg_keyed, dp_groups, dp_groups2


import scipy


def kde_plot(data, filled=True, figure=None, color=None, plot_range=None, scaling=None, **opts):
    kde = scipy.stats.gaussian_kde(data, bw_method=.1)
    if plot_range is None:
        if figure is None:
            dm, DM = data.min(), data.max()
            r = DM - dm
            dm = dm - r * .2
            DM = DM + r * .2
        else:
            plot_range = figure.plot_range
            dm, DM = plot_range[0]
    else:
        dm, DM = plot_range[0]
    x_grid = np.linspace(dm, DM, 500)
    if scaling is None:
        scaling = len(data)
    y_density = kde(x_grid) * scaling
    if filled:
        if color is not None:
            acolor = plt.prep_color(color, alpha=.1)
        else:
            acolor = plt.prep_color(palette='default', index=0, alpha=.1)
        figure = plt.FilledPlot(x_grid, y_density, color=acolor, figure=figure,
                                plot_range=plot_range,
                                **(opts | dict(label=None)))
    return plt.Plot(x_grid, y_density, figure=figure, color=color,
                    plot_range=plot_range,
                    **opts)

def get_freqs(mol):
    return mol.get_normal_modes().freqs * UnitsData.hartrees_to_wavenumbers
def get_compliances(mol,
                    return_matrix=False,
                    return_singular_values=False,
                    return_mol=False,
                    distance_order=False,
                    include_covalent_data=False,
                    include_covalent_dihedrals=False,
                    use_zmatrix=False,
                    use_modes=False,
                    internals=None,
                    normalize=False,
                    return_expansion=False,
                    use_obliques=False,
                    nonzero_cutoff=1e-15,
                    relocalize=True,
                    use_full_hessian=True,
                    distance_units=None,
                    force_units=None,
                    inv_mode='new',
                    modes_filter=None):
    if inv_mode == 'classic':
        mol_int = mol.modify(
            internals={'primitives': [tuple(x) for x in nput.combination_indices(len(mol.atoms), 2)]}
        )
        mol_int.potential_derivatives = [0, mol.potential_derivatives[1]]
        H = mol_int.get_internal_potential_derivatives(order=2)[1]
        inv_H = nput.frac_powh(H, -1)
        J = mol_int.get_cartesians_by_internals(order=1, strip_embedding=True)[0]
    else:
        if not use_modes:
            if internals is not None:
                mol_int = mol.modify(internals=internals)
            elif use_zmatrix:
                mol_int = mol.modify(internals=mol.get_bond_zmatrix())
            else:
                if include_covalent_data:
                    base_internals = mol.get_bond_graph_internals(
                        include_fragments=False,
                        include_dihedrals=include_covalent_dihedrals
                    )
                else:
                    base_internals = []
                enum_internals = [tuple(x) for x in nput.combination_indices(len(mol.atoms), 2)]
                if distance_order:
                    dm = nput.distance_matrix(mol.coords)
                    bonds = {frozenset(b[:2]) for b in mol.bonds}
                    atoms = mol.atoms
                    enum_internals = sorted(enum_internals,
                                            key=lambda i: (
                                                i not in bonds,
                                                (atoms[i[0]] == "H" or atoms[i[1]] == "H"),
                                                dm[i[0], i[1]]
                                            ))

                base_internals = list(itut.delete_duplicates(
                    base_internals + enum_internals,
                    key=lambda x: coordops.canonicalize_internal(x)
                ))
                mol_int = mol.modify(
                    internals=(
                        {'primitives': base_internals}
                        | ({'relocalize':True} if relocalize else {})
                    )
                )
        else:
            mol_int = mol

        modes = mol.get_normal_modes(use_internals=False, project_transrot=True)
        if modes_filter is not None:
            mask = modes_filter(modes.freqs * UnitsData.hartrees_to_wavenumbers)
            modes = modes[np.where(mask)[0]]

        if use_modes:
            m2 = modes.make_mass_weighted()
            proj = mol.get_translation_rotation_projector(mass_weighted=True)
            # proj_i = mol.get_translation_rotation_projector(direction='inverse')
            # print(proj_i.shape)
            # print(modes.compute_gmatrix('coords').shape)
            J = modes.coords_by_modes #@ proj_i.T
            f2 = m2.compute_freqs()
            H = np.diag(np.sign(f2) * f2**2)
            Ji = proj.T @ m2.modes_by_coords
            G = Ji.T @ Ji
            if use_obliques:
                from Psience.Modes import ObliqueModeGenerator
                H, _, u, ui = ObliqueModeGenerator(H, G).run()
                if return_expansion:
                    mol.oblique_transformation = (u, ui)
                    J = ui @ J
        else:
            if use_full_hessian:
                H = mol_int.potential_derivatives[1]
                J = mol_int.get_cartesians_by_internals(order=1, strip_embedding=True)[0]
                if modes_filter is not None:
                    J = J @ (modes.modes_by_coords @ modes.coords_by_modes)
            else:
                H = modes.compute_hessian('coords')
                J = mol_int.get_cartesians_by_internals(order=1, strip_embedding=True)[0]
            H = J @ H @ J.T
            if use_obliques:
                from Psience.Modes import ObliqueModeGenerator
                H, _, u, ui = ObliqueModeGenerator(H, mol_int.get_gmatrix()).run()
                if return_expansion:
                    mol_int.internals['oblique_transformation'] = (u, ui)
                    J = ui @ J
        if normalize:
            norms = np.linalg.norm(J, axis=1)
            H = np.diag(1/norms) @ H @ np.diag(1/norms)
            J = np.diag(1/norms) @ J
        inv_H = nput.frac_powh(H, -1, nonzero_cutoff=nonzero_cutoff)
    if return_matrix:
        compliances = inv_H
    elif return_singular_values:
        compliances = np.linalg.svd(inv_H)[1]
    else:
        compliances = np.diag(inv_H)

    # print(np.linalg.eigvalsh(H))
    if distance_units is not None:
        compliances = compliances * UnitsData.convert("BohrRadius", distance_units)
    if force_units is not None:
        force_units = force_units.replace("Newtons", "newtons")
        force_units = force_units.replace("newtons", "Joules/Meters")
        if isinstance(force_units, str):
            force_units = force_units.split("/")
        compliances = compliances / (
            UnitsData.convert("Hartrees", force_units[0])
            / UnitsData.convert("BohrRadius", force_units[1])
        )

    res = (compliances,)
    if return_mol:
        res += (mol_int,)
    if return_expansion:
        res += (J,)
    if len(res) == 1:
        res = res[0]
    return res
_DEBUG_PRINT_KEYS = True
def freq_data(mol, freq_filter=None, freq_gen=None, fcache=None):
    if hasattr(mol, 'get_normal_modes'):
        mol = [mol]
    if fcache is None:
        fcache = {}
    freq_lists = []
    for k, m in enumerate(mol):
        ix = m.id if hasattr(m, 'id') else k
        if ix not in fcache:
            if _DEBUG_PRINT_KEYS:
                print(ix)
            if freq_gen is None:
                freq_gen = get_freqs
            fcache[ix] = freq_gen(m)
        freq_lists.append(fcache[ix])
    freqs = np.concatenate(freq_lists)
    if freq_filter is not None:
        freqs = freqs[freq_filter(freqs)]
    return freqs
def freq_plot(mol, freq_filter=None, freq_gen=None, **opts):
    return kde_plot(freq_data(mol, freq_filter, freq_gen), **opts)
def freq_comp_data(opt, freq_filter=None, freq_gen=None, fcache=None):
    if hasattr(opt, 'deltas'):
        ds = opt
        opt = list(iter(opt))
        for o, i in zip(opt, ds.data_ids):
            o.data_id = i
    if (
            hasattr(opt, 'optimizer')
            or hasattr(opt, 'rs')
    ): opt = [opt]
    if fcache is None:
        fcache = {}
    ids = [o.data_id if hasattr(o, 'data_id') else None for o in opt]
    opt = [o.optimizer if hasattr(o, 'optimizer') else o for o in opt]
    rs_mols = [o.rs for o in opt]
    for m, i in zip(rs_mols, ids): m.id = (i, "rs")
    ts_mols = [o.ts for o in opt]
    for m, i in zip(ts_mols, ids): m.id = (i, "ts")
    rs_data = freq_data(rs_mols,

                        freq_filter=freq_filter,
                        freq_gen=freq_gen,
                        fcache=fcache
                        )
    ts_data = freq_data(ts_mols,
                        freq_filter=freq_filter,
                        freq_gen=freq_gen,
                        fcache=fcache
                        )
    return rs_data, ts_data


def freq_comp_plot(opt, freq_filter=None, figure=None, **opts):
    if hasattr(opt, 'deltas'):
        ds = opt
        opt = list(iter(opt))
        for o, i in zip(opt, ds.data_ids):
            o.data_id = i
    if (
            hasattr(opt, 'optimizer')
            or hasattr(opt, 'rs')
    ): opt = [opt]
    ids = [o.data_id if hasattr(o, 'data_id') else None for o in opt]
    opt = [o.optimizer if hasattr(o, 'optimizer') else o for o in opt]
    rs_mols = [o.rs for o in opt]
    for m, i in zip(rs_mols, ids): m.id = (i, "rs")
    figure = freq_plot(rs_mols,
                       **dict(
                           freq_filter=freq_filter,
                           figure=figure,
                           label='reactant',
                           plot_legend=True,
                           legend_style={'frameon': False},
                           color=plt.prep_color(palette='default', index=0)
                       ) | opts
                       )
    ts_mols = [o.ts for o in opt]
    for m, i in zip(ts_mols, ids): m.id = (i, "ts")
    figure = freq_plot(ts_mols,
                       **dict(
                           freq_filter=freq_filter,
                           figure=figure,
                           label='ts',
                           color=plt.prep_color(palette='default', index=2)
                       ) | opts
                       )
    return figure
def plot_dataset_freq_comp(ds, wm=None, **etc):
    opts = list(iter(ds))
    for o, i in zip(opts, ds.data_ids):
        o.data_id = i
    return freq_comp_plot(
        opts,
        **(
                dict(
                    plot_label=(
                                   f"Mean: {wm[0]:.2f} kcal/mol Std: {wm[1]:.2f} kcal/mol"
                                   if wm is not None else None
                    ),
                    display_format='svg'
                ) | etc
        )
    )

def extract_group_compliances(groups, nmax=None, **compliance_options):
    fcache = {}
    return {
        ds.d_path[0]: freq_comp_data(ds, freq_gen=lambda *a,**b:get_compliances(*a, **(compliance_options|b)), fcache=fcache)
        for k, ds in (
            itertools.islice(groups.items(), nmax)
                if nmax is not None else
            groups.items()
        )
    }

def save_compliance_dataset(d2_reg, file, nmax=None, **compliance_options):
    wah = get_dienophile_groups(d2_reg)
    dp_wah = wah[0].group_by_props('d_path')
    data = extract_group_compliances(dp_wah, nmax, **compliance_options)
    return utils.write_tree(file, data)

def _flatten_weight_block(rs_blocks):
    blocks = []
    for r, w in rs_blocks.values():
        blocks.append(
            np.stack(
                [r, np.repeat(w, len(r))],
                axis=1
            )
        )
    if len(blocks) == 0:
        return None
    else:
        return np.concatenate(blocks, axis=0)
def _get_group_blocks(ds_paths, compliance_data, idx, flatten=True):
    subblocks = {}
    for p in ds_paths:
        if 'pipeline_data' in p:
            for tag in [
                'random',
                'internals',
                "useint",
                'rigid',
            ]:
                p = p.replace(f"pipeline_data_{tag}", "pipeline_data")
        if p not in subblocks:
            if p in compliance_data:
                    subblocks[p] = [compliance_data[p][idx], 1]
        else:
            subblocks[p][1] += 1
    if flatten:
        subblocks = _flatten_weight_block(subblocks)
    return subblocks
def get_compliance_groups(d2_groups, compliance_data, flatten=True):
    # if mode == 'aggregate':
    keys, mean_data = extract_group_means(d2_groups)

    rs_blocks = []
    subkeys = []
    mask = np.full(len(keys), False)
    for i,k in enumerate(keys):
        block = _get_group_blocks(d2_groups[k].d_path, compliance_data, 0, flatten=flatten)
        if block is not None:
            rs_blocks.append(block)
            mask[i] = True
            subkeys.append(k)
    ts_blocks = []
    for i,k in enumerate(keys):
        block = _get_group_blocks(d2_groups[k].d_path, compliance_data, 1, flatten=flatten)
        if block is not None:
            ts_blocks.append(block)
            mask[i] = True
            # subkeys.append(k)
    subkeys = np.array([s for i, s in enumerate(subkeys) if mask[i]])
    means = np.array([m[0] for i, m in enumerate(mean_data) if mask[i]])
    stds = np.array([m[1] for i, m in enumerate(mean_data) if mask[i]])
    return (subkeys, means, stds), rs_blocks, ts_blocks

def get_compliance_means(rs_blocks, ts_blocks, use_abs=True,
                         min_thresh=0,
                         thresh=2.5e4, mean_function=None):
    if use_abs:
        rs_blocks = [np.abs(x) for x in rs_blocks]
        ts_blocks = [np.abs(x) for x in ts_blocks]
        mask_r = [(r[:, 0] > min_thresh) & (r[:, 0] < thresh) for r in rs_blocks]
        mask_t = [(t[:, 0] > min_thresh) & (t[:, 0] < thresh) for t in ts_blocks]
    else:
        mask_r = [(r[:, 0] > min_thresh) & (r[:, 0] < thresh) for r in rs_blocks]
        mask_t = [(t[:, 0] > min_thresh) & (t[:, 0] < thresh) for t in ts_blocks]
    diff_blocks = [
        np.stack([
            x[:, 0] - y[:, 0],
            x[:, 1]
        ], axis=-1)
        for x, y in zip(rs_blocks, ts_blocks)
    ]
    mask_diff = [np.abs(t[:, 0]) < thresh for t in diff_blocks]

    if mean_function is None:
        mean_function = np.average
    rs_means2 = [
        mean_function(r[m][:, 0], weights=r[m][:, 1])
        for r,m in zip(rs_blocks, mask_r)
    ]
    ts_means2 = [
        mean_function(r[m][:, 0], weights=r[m][:, 1])
        for r, m in zip(ts_blocks, mask_t)
    ]
    dif_means2 = [
        mean_function(r[m][:, 0], weights=r[m][:, 1])
        for r, m in zip(diff_blocks, mask_diff)
    ]
    if nput.is_numeric(rs_means2[0]):
        return np.array(rs_means2), np.array(ts_means2), np.array(dif_means2)
    else:
        return np.concatenate(rs_means2), np.concatenate(ts_means2), np.concatenate(dif_means2)

def plot_compliance_means(
        means, rs_means2, ts_means2,
        rs_styles='auto',
        ts_styles='auto',
        figure=None,
        **styles
):
    if dev.str_is(rs_styles, 'auto'):
        rs_styles = {}
    if rs_styles is not None:
        rs_styles = rs_styles | styles
        figure = plt.ScatterPlot(
            rs_means2,
            means[1],
            figure=figure,
            **rs_styles
        )
    if dev.str_is(ts_styles, 'auto'):
        ts_styles = {'color':plt.prep_color(palette='default', alpha=.3, index=1)}
    if ts_styles is not None:
        ts_styles = ts_styles | styles
        figure = plt.ScatterPlot(
            ts_means2,
            means[1],
            figure=figure,
            **ts_styles
        )
    return figure

def get_compliance_data(d2_reg, compliance_data,
                        distance_units="Angstroms",
                        force_units=("PicoJoules", "Meters"),
                        mean_function=None,
                        mode='aggregate',
                        use_abs=True,
                        min_thresh=0.0,
                        thresh=0.15):
    wah = get_dienophile_groups(d2_reg)
    if mode == 'aggregate':
        dg = wah[2]
    elif mode == 'system':
        dg = {}
        for k, v in wah[2].items():
            if len(v) > 0:
                dg.update(v.group_by_props('m_path'))
    else:
        dg = {}
        for k,v in wah[2].items():
            if len(v) > 0:
                dg.update(v.group_by_props('d_path'))
    means, rs_groups, ts_groups = get_compliance_groups(
        dg,
        compliance_data
    )

    conv = UnitsData.convert("BohrRadius", distance_units) / (
        UnitsData.convert("Hartrees", force_units[0]) /
        UnitsData.convert("BohrRadius", force_units[1])
    )
    min_thresh = min_thresh / conv
    thresh = thresh / conv
    wop = get_compliance_means(rs_groups, ts_groups,
                               min_thresh=min_thresh,
                               thresh=thresh, mean_function=mean_function, use_abs=use_abs)
    return means, wop[0] * conv, wop[1] * conv, wop[2] * conv

def get_compliance_fit(compliances, barriers, include_intercept=True):
    if include_intercept:
        def model_func(slope, intercept, x):
            return slope * x + intercept
    else:
        def model_func(slope, x):
            return slope * x
    def residual_func(params, x, y):
        return model_func(*params, x) - y

    if include_intercept:
        initial_guess = np.array([-1000.0, 0])
    else:
        initial_guess = np.array([-1000.0])

    result = least_squares(residual_func, initial_guess, args=(compliances, barriers))

    optimized_params = result.x  # Array of best-fit [slope, intercept]
    residuals = residual_func(optimized_params, compliances, barriers)

    ss_res = np.sum(residuals ** 2)
    if include_intercept:
        ss_tot = np.sum((barriers - np.mean(barriers)) ** 2)
    else:
        ss_tot = np.sum((barriers) ** 2)
    r_squared = 1 - (ss_res / ss_tot)
    rmse = np.sqrt(np.mean(residuals))
    mae = np.average(np.abs(residuals))

    model = functools.partial(model_func, *optimized_params)
    return optimized_params, model, (mae, rmse, r_squared)

# just for cyclopd
def get_pointing_vector(mol):
    if isinstance(mol, np.ndarray):
        coords = mol
    elif isinstance(mol, tuple):
        coords = mol.product_geometry
    else:
        coords = mol.coords
    return nput.vec_normalize((coords[1] + coords[0]) - (coords[4] + coords[5]))
def get_stereo_orientation(mol):
    if isinstance(mol, tuple):
        coords = mol.product_geometry
    else:
        coords = mol.coords
    pv = get_pointing_vector(coords)
    i_conn = None
    j_conn = None
    for b in mol.bonds:
        i,j = sorted(b[:2])
        if i in (2, 3):
            if j == 7:
                i_conn = int(i)
            elif j == 8:
                j_conn = int(i)
    iv = coords[7] - coords[i_conn]
    jv = coords[8] - coords[j_conn]
    return (i_conn, int(np.sign(np.dot(pv, iv)))), (j_conn, int(np.sign(np.dot(pv, jv))))

def merge_stereo_datasets(ds_vals):
    d = ds_vals[0]
    for d2 in ds_vals[1:]:
        d = d.merge_datasets(d2)
    return d


def prep_stereo_subgroups(d2_groups, main_pair):
    subwoof = d2_groups[main_pair]
    submerge = merge_stereo_datasets(list(subwoof.values()))
    orients = [
        get_stereo_orientation(submerge.get_tree_data(i))
        for i in range(len(submerge))
    ]
    ds = submerge.add_aggregation_fields(
        orientations=orients,
        o_keys=[f"{i}@{r}/{j}@{s}" for (i, r), (j, s) in orients]
    )
    return ds.group_by_props('o_keys')


def get_real_sterodata(d2_groups, main_pair, return_data=False):
    subgroups = prep_stereo_subgroups(d2_groups, main_pair)
    l, r = main_pair.split(' ', 1)

    bits = []
    for ((s, b1), (s2, b2)) in [
        [('2@-1/2@1', '2(+)'), ('2@1/2@-1', '2(-)')],
        [('2@1/3@1', '2(+)'), ('2@-1/3@-1', '3(+)')],
        [('2@1/3@-1', '2(+)'), ('2@-1/3@1', '3(-)')],

    ]:
        if s not in subgroups or s2 not in subgroups: continue
        x = f"{l} | {b1}"
        y = f"{r} | {b2}"
        if return_data:
            bits.append(get_dataset_sterodata(subgroups[s], subgroups[s2]))
        else:
            bits.append(plot_dataset_stereocomp(subgroups[s], subgroups[s2], x, y))

    return bits

def format_all_stereo_tables(d2_groups, join="\n"):
    pairs = [k for k in d2_groups if ' ' in k]
    return join.join(
            "\n".join(get_real_sterodata(d2_groups, p))
            for p in pairs
        )

def plot_stereo_barrier_data(sd, key, solvo_key='Min Barrier Solvo',
                             solvo_exclude=.2,
                             mech_exclude=.5,
                             mask_excludes=None,
                             draw_mask=True,
                             draw_panels=True,
                             base_color=None,
                             panel_color=None,
                             panel_order='behind',
                             panel_border_style=None,
                             marker=None,
                             maskmarker=None,
                             **opts):
    diffl = lambda x: x[0] - x[1]
    diff_solv = np.array([diffl(d[solvo_key]) for d in sd])
    diff_mech = np.array([diffl(d[key]) for d in sd])

    s_M = np.max(np.abs(diff_solv))
    d_M = np.max(np.abs(diff_mech))

    if mask_excludes is not None:
        mask_solvo, mask_mech = mask_excludes
        mask = ~(
                (diff_mech > mask_mech) & (diff_solv < -mask_solvo) |
                (diff_mech < -mask_mech) & (diff_solv > mask_solvo)
        )
    else:
        mask = np.full(len(diff_solv), True)

    figure = plt.ScatterPlot(
        diff_solv[mask],
        # [diffl(d['Min Barrier Force']) for d in sd],
        diff_mech[mask],
        **(
                dict(
                    plot_range=[[-s_M * 1.05, s_M * 1.05], [-d_M * 1.05, d_M * 1.05]],
                    # color='white',
                    # ticks=[[-2, -1, 0, 1, 2], [-4, 0, 4]],
                    # zorder=1000,
                    image_size=[440, 300],
                    marker=marker,
                    style_list={'color':COLOR_PALETTE},
                    axes_labels=[
                        # r'$\Delta \Delta \Delta E^{\ddagger}_{\vec{F}=0}$ (kcal mol$^{-1}$)',
                        # r'$\Delta E^{\ddagger}_{\vec{F}=0,\text{endo}} - \Delta E^{\ddagger}_{\vec{F}=0,\text{exo}}$ (kcal mol$^{-1}$)',
                        # r'$\Delta \Delta E^{\ddagger}_{\vec{F}=0} [\text{endo} - \text{exo}]$ (kcal mol$^{-1}$)',
                        # r'$\Delta E^{\ddagger}_{\text{endo}} - \Delta E^{\ddagger}_{\text{exo}} \ \left[\vec{F}=0\right]$ (kcal mol$^{-1}$)',
                        r'$\Delta \Delta E^{\ddagger}_{\text{R/R} - \text{R/S}} \ \left[\vec{F}=0\right]$ (kcal mol$^{-1}$)',
                        # r'$\Delta E^{\ddagger}_{0,\text{endo}} - \Delta E^{\ddagger}_{0,\text{exo}}$ (kcal mol$^{-1}$)',
                        # r'$\Delta E^{\ddagger}(\vec{F}=0)_{\text{endo}} - \Delta E^{\ddagger}(\vec{F}=0)_{\text{exo}}$ (kcal mol$^{-1}$)',
                        # r'$\Delta E^{\ddagger}(\vec{F}=0)_{\text{endo}} - \Delta E^{\ddagger}(\vec{F}=0)_{\text{exo}}$ (kcal mol$^{-1}$)',
                        # r'$\Delta E^{\ddagger}_{\vec{F},\text{endo}} - \Delta E^{\ddagger}_{\vec{F},\text{exo}}$ (kcal mol$^{-1}$)',
                        # r'$\Delta E^{\ddagger}_{\text{mech.},\text{endo}} - \Delta E^{\ddagger}_{\text{mech.},\text{exo}}$ (kcal mol$^{-1}$)',
                        # r'$\Delta \Delta E^{\ddagger}_\text{mech.}$ (kcal mol$^{-1}$)'
                        r'$\Delta \Delta E^{\ddagger}_{\text{R/R} - \text{R/S}} \ \left[\vec{F}=\vec{F}_\text{ext}\right]$ (kcal mol$^{-1}$)',
                    ]
                ) | opts
        ),
    )

    (x, X), (y, Y) = figure.plot_range
    # plt.Plot(
    #     [0, 0],
    #     [-10, 10],
    #     figure=figure,
    #     color='gray',
    #     linestyle='dashed'
    # )
    # plt.Plot(
    #     [-10, 10],
    #     [0, 0],
    #     figure=figure,
    #     color='gray',
    #     linestyle='dashed'
    # )

    # plt.FilledPlot(
    #     [x, X],
    #     [y, y],
    #     [Y, Y],
    #     figure=figure,
    #     color=plt.prep_color('#AAAAAA', alpha=.2)
    # )
    # plt.FilledPlot(
    #     [solvo_exclude, X],
    #     [y, y],
    #     [-mech_exclude, -mech_exclude],
    #     figure=figure,
    #     color='white'
    # )
    # plt.FilledPlot(
    #     [x, -solvo_exclude],
    #     [mech_exclude, mech_exclude],
    #     [Y, Y],
    #     figure=figure,
    #     color='white'
    # )
    if draw_panels:
        if base_color is not None:
            plt.Rectangle(
                [
                    [x, mech_exclude],
                    [-solvo_exclude, Y]
                ],
                color=base_color,
                zorder=-1000 if panel_order == 'behind' else 1000
            ).plot(figure)

            plt.Rectangle(
                [
                    [solvo_exclude, y],
                    [X, -mech_exclude]
                ],
                color=base_color,
                zorder=-1000 if panel_order == 'behind' else 1000
            ).plot(figure)

        if panel_color is None:
            panel_color = plt.prep_color('#EEEEEE', alpha=.5)
        plt.Polygon(
            [
                [x, y], [x, mech_exclude],
                [-solvo_exclude, mech_exclude],
                [-solvo_exclude, Y],
                [X, Y],
                [X, -mech_exclude],
                [solvo_exclude, -mech_exclude],
                [solvo_exclude, y],
            ],
            color=panel_color,
            zorder=-1000 if panel_order == 'behind' else 1000
        ).plot(figure)

        if panel_border_style is None:
            panel_border_style = {'linestyle':'dashed',
                                  'color':plt.prep_color('#0000FF', saturate=-.3)}
            # edgecolor = plt.prep_color('#0000FF', saturate=-.3),
            # facecolor = 'none'
        for pts in [
            [
                [x, -solvo_exclude],
                [mech_exclude, mech_exclude]
            ],
            [
                [-solvo_exclude, -solvo_exclude],
                [mech_exclude, Y]
            ],
            [
                [solvo_exclude, solvo_exclude],
                [y, -mech_exclude],
            ],
            [
                [solvo_exclude, X],
                [-mech_exclude, -mech_exclude],
            ]
        ]:
            plt.Plot(
                *pts,
                figure=figure,
                **panel_border_style
            )

        #
        # plt.Rectangle(
        #     [
        #         [solvo_exclude, y],
        #         [X, -mech_exclude]
        #     ],
        #     edgecolor=plt.prep_color('#0000FF', saturate=-.3),
        #     facecolor='none'
        # ).plot(figure)

    if draw_mask:
        if maskmarker is None:
            maskmarker = marker
        if mask_excludes is not None:
            solvo_exclude, mech_exclude = mask_excludes
        mask = (
                (diff_mech > mech_exclude) & (diff_solv < -solvo_exclude) |
                (diff_mech < -mech_exclude) & (diff_solv > solvo_exclude)
        )
        plt.ScatterPlot(
            diff_solv[mask],
            # [diffl(d['Min Barrier Force']) for d in sd],
            diff_mech[mask],
            figure=figure,
            marker=maskmarker
        )

    # plt.FilledPlot(
    #     [x, X],
    #     [-mech_exclude, -mech_exclude],
    #     [mech_exclude, mech_exclude],
    #     figure=figure,
    #     color=plt.prep_color('#CCC', alpha=.025)
    # )
    # plt.FilledPlot(
    #     [-mech_exclude, X],
    #     [solvo_exclude, solvo_exclude],
    #     [Y, Y],
    #     figure=figure,
    #     # color=plt.prep_color('#AAAAAA', alpha=.025)
    # )

    # plt.Plot(
    #     [-10, 10],
    #     [-1, -1],
    #     figure=figure,
    #     color='#eee',
    #     # linestyle='dashed'
    # )
    # plt.Plot(
    #     [-10, 10],
    #     [1, 1],
    #     figure=figure,
    #     color='#eee',
    #     # linestyle='dashed'
    # )
    # figure.savefig('figs/stereodiffs.svg')
    return figure

def convex_polygon(points):
    """Return the convex hull vertices in counterclockwise order."""
    points = sorted(set(points))

    if len(points) <= 1:
        return points

    def cross(o, a, b):
        return (
            (a[0] - o[0]) * (b[1] - o[1])
            - (a[1] - o[1]) * (b[0] - o[0])
        )

    lower = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)

    upper = []
    for point in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)

    return lower[:-1] + upper[:-1]

def plot_compliance_fit(samples, fit_max, which=1, include_intercept=False, figure=None,
                        plot_fit=True,
                        model_bounds=None,
                        return_fit=False,
                        text_anchor=(.5, .1),
                        text_background=None,
                        **opts
                        ):
    w = which
    if isinstance(samples, dict):
        labels = list(samples.keys())
        samples = list(samples.values())
    else:
        labels = [None] * len(samples)
    barriers = np.concatenate([cc[0][1] for cc in samples])
    compliances = np.concatenate([cc[w] for cc in samples])
    mask = (compliances > 0) & (compliances < fit_max)  # & (barriers > -4)
    params, model, fit = get_compliance_fit(compliances[mask], barriers[mask], include_intercept=include_intercept)
    (mae, rmse, r2) = fit


    fig = figure
    plot_legend = any(x is not None for x in labels)
    first_opts = dict(
        plot_legend=plot_legend,
        legend_style={
            'frameon': False,
            'fontsize': 12,
            'ncol': 3,
            'loc': 'upper left',
            'bbox_to_anchor': [-.02, 1.115]
        },
        axes_labels=[
            r'Mean Absolute Compliance ($\mathrm{\AA} / pN$)',
            r"$\Delta \Delta E^{\ddagger} \left[\vec{F}=\vec{F}_\text{ext}\right]$ (kcal mol$^{-1}$)"
        ]
    )
    for i,(s,l) in enumerate(zip(samples, labels)):
        f = plot_compliance_means(s[0], s[w], None,
                                    ts_styles=None,
                                    label=l,
                                    figure=fig,
                                    **((first_opts if i == 0 else {}) | opts)
                                    )
        if fig is None:
            fig = f


    def fit_bounds(fig, slope, cutoff=None, min_val=None, max_val=None,
                   min_cutoff=None
                   ):
        return np.array([
            max(
                np.min(compliances) if min_cutoff is None else min_cutoff,
                fig.plot_range[0][0],
                (np.max(barriers) if min_val is None else min_val) / slope,
                fig.plot_range[1][1] / slope
            ),
            min(
                np.max(compliances) if cutoff is None else cutoff,
                fig.plot_range[0][1],
                (np.min(barriers) if max_val is None else max_val) / slope,
                fig.plot_range[1][0] / slope
            )
        ])

    def model_scaling(x, mag=100):
        return -(
                        mag * UnitsData.convert("PicoJoules", "Hartrees") /
                        UnitsData.convert("Meters", "BohrRadius")
                ) ** 2 * (
                x * UnitsData.convert("Angstroms", "BohrRadius")
                / (UnitsData.convert("PicoJoules", "Hartrees") / UnitsData.convert("Meters", "BohrRadius"))
        ) * UnitsData.convert("Hartrees", "Kilocalories/Mole")

    def model_mag(slope, mag=100):
        conv = (
                       UnitsData.convert("Angstroms", "BohrRadius")
                       / (UnitsData.convert("PicoJoules", "Hartrees") / UnitsData.convert("Meters", "BohrRadius"))
               ) * UnitsData.convert("Hartrees", "Kilocalories/Mole")
        s = slope / conv
        return np.sqrt(-s) * UnitsData.convert("Hartrees", "PicoJoules") / UnitsData.convert("BohrRadius", "Meters")

    if plot_fit:

        rr = fit_bounds(fig, params[0])
        plt.Plot(rr, model(rr),
                 figure=fig,
                 linestyle='dashed',
                 color='gray',
                 )

        eff_force = model_mag(params[0])
        x_min, x_max = fig.plot_range[0]
        x_r = x_max - x_min
        y_min, y_max = fig.plot_range[1]
        y_r = y_max - y_min
        if text_background is not None:
            x0 = x_min + x_r * (text_anchor[0] - .02)
            x1 = x0 + x_r * .4

            y0 = y_min + y_r * (text_anchor[1] - .07)
            y1 = y0 + y_r * .3

            eb = text_background
            if eb.startswith("#"):
                eb = eb[:6]

            plt.Rectangle(
                [
                    [x0, y0],
                    [x1, y1]
                ],
                color=text_background,
                edgecolor=plt.prep_color(eb, lighten=-.2, modification_space='hsl'),
                zorder=1000
            ).plot(fig)

        plt.Text(fr'$F_\text{{eff}}$ = {eff_force:.0f} pN',
                 [(x_min + (text_anchor[0] + .043) * x_r, y_min + y_r * (text_anchor[1] + .1))],
                 font_size=13,
                zorder=1001
                 ).plot(fig)
        plt.Text([fr'RMSE = {rmse:.3f} $\dfrac{{\text{{kcal}}}}{{\text{{mol}}}}$'],
                 [(x_min + (text_anchor[0]) * x_r, y_min + y_r * text_anchor[1])],
                 font_size=13,
                zorder=1001
                 ).plot(fig)

    def model_line(fig, mag, cutoff=None, return_bounds=False, **sty):
        rr = fit_bounds(fig, model_scaling(1, mag),
                        min_val=-.3,
                        min_cutoff=0,
                        max_val=-8,
                        cutoff=cutoff)
        yy = model_scaling(rr, mag)
        plt.Plot(
            rr,
            yy,
            **(
                    dict(
                        linestyle='dotted', color='red',
                        figure=fig,
                        adjust_limits=False
                    ) | sty)
        )
        if return_bounds:
            return list(zip(rr, yy))

    fig.axes.set_autoscale_on(False)

    if model_bounds is not None:
        bpoints = []#(0, 0)]
        for mag in model_bounds:
            if not nput.is_numeric(mag):
                mag, cutoff = mag
                pts = model_line(fig, mag, cutoff, return_bounds=True)
            else:
                pts = model_line(fig, mag, return_bounds=True)
            bpoints.extend(pts)
            plt.Polygon(
                convex_polygon(bpoints),
                color='#eee',
                zorder=-1000,
                adjust_limits=False
            ).plot(fig)
            # model_line(fig, 300)

    # plt.Text([fr'$\rho^{2}$ = {r2:.3f}'], [(.0205 - .005, -1.7)],
    #         font_size = 13
    #         ).plot(fig)
    # fig.savefig('figs/compliance_treatment_comp.svg')
    if return_fit:
        return fig, fit
    else:
        return fig

def force_conv(distance_units="Angstroms", force_units="PicoNewtons"):
    if isinstance(force_units, str):
        force_units = force_units.replace("Newtons", "newtons")
        force_units = force_units.replace("newtons", "Joules/Meters")
        force_units = force_units.split("/")
    return UnitsData.convert("BohrRadius", distance_units) / (
            UnitsData.convert("Hartrees", force_units[0]) /
            UnitsData.convert("BohrRadius", force_units[1])
    )

def plot_compliance_data_distributions(tt, mean_cutoff=.2, plot_threshold=0.02, ts_styles=None,
                                       mean_function=None,
                                       means_styles=None,
                                       **styles):
    # tt = utils.read_tree('product_library_cyclop_b97_compliances_normalized_cov.npz')
    conv = force_conv()
    rrr = np.abs(np.concatenate([v[0] for v in tt.values()])) * conv
    tsr = np.abs(np.concatenate([v[1] for v in tt.values()])) * conv
    thresh = mean_cutoff / conv
    if mean_function is None:
        mean_function = np.mean
    all_rs_means = np.array([mean_function(np.abs(r)[np.abs(r) < thresh]) for r, t in tt.values()]) * conv
    all_ts_means = np.array([mean_function(np.abs(t)[np.abs(t) < thresh]) for r, t in tt.values()]) * conv
    if ts_styles is None:
        ts_styles = {}
    ts_styles = dict(color=plt.prep_color(palette='default', index=1, alpha=.5)) | ts_styles

    styles = dict(
        plot_legend=True,
        legend_style={
            'frameon': False,
            'fontsize': 13,
            'loc': 'upper right',
            # 'bbox_to_anchor':(-.025, 1.04)
        }

    )

    f = plt.HistogramPlot(
        rrr[rrr < plot_threshold],
        **(dict(
            bins=250,
            label='Reactant Complex',
            axes_labels=[r'Mean Absolute Compliance ($\mathrm{\AA} / pN$)', r'N$_\text{occurence}$']
        ) | styles)
    )
    plt.HistogramPlot(
        tsr[tsr < plot_threshold],
        figure=f,
        **(dict(bins=250, label='Transition State') | styles | ts_styles)
    )

    if means_styles is None:
        means_styles = {}
    styles = styles | means_styles
    f2 = plt.HistogramPlot(
        all_rs_means[all_rs_means < plot_threshold],
        **(dict(
            bins=150,
            axes_labels=[r'Mean Absolute Compliance ($\mathrm{\AA} / pN$)', r'N$_\text{occurence}$'],
            # plot_range=[[-.001, .02], None],
            ticks=[None, []],
            padding=[[65, 0], [50, 25]],
            image_size=[440, 250],
            label='Reactant Complex'
        ) | styles)
    )
    plt.HistogramPlot(
        all_ts_means[all_ts_means < plot_threshold],
        figure=f2,
        **(dict(bins=150, label='Transition State') | styles | ts_styles)
    )
    return f, f2

def get_aggregate_compliances(datasets,
                              compliance_data,
                              **mean_options
                              ):

    if isinstance(datasets, dict):
        labels = list(datasets.keys())
        datasets = list(datasets.values())
    else:
        labels = None

    samples = [
        get_compliance_data(d2_reg, compliance_data, **mean_options)
        for d2_reg in datasets
        ]

    if labels is not None:
        return dict(zip(labels, samples))
    else:
        return samples
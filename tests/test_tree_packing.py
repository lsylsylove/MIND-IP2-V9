import unittest
from unittest.mock import Mock

import numpy as np
from scripts.fast_tree import pack


def one_split(threshold, decision='<='):
    model=Mock()
    model.feature_name.return_value=['a']
    split={'decision_type':decision,'missing_type':'None','threshold':threshold,
           'split_feature':0,'left_child':{'leaf_value':-0.123456789012},
           'right_child':{'leaf_value':0.125}}
    model.dump_model.return_value={'num_class':1,'average_output':False,
                                   'tree_info':[{'tree_structure':split}]}
    return model


class TreePackingTests(unittest.TestCase):
    def test_remap_and_threshold_rounding(self):
        for threshold in (0.1,-0.1,0.,1.,1.0000001,-1e-46,1e-46):
            nodes,roots,leaves=pack(one_split(threshold),['unused','a'])
            self.assertEqual(roots.tolist(),[0])
            feature,bits,left,right=nodes[0]
            self.assertEqual((feature,left,right),(1,-1,-2))
            self.assertEqual(leaves.dtype,np.float64)
            self.assertEqual(leaves.tolist(),[-0.123456789012,0.125])
            pivot=bits.view(np.float32)
            self.assertLessEqual(float(pivot),threshold)
            self.assertGreater(float(np.nextafter(pivot,np.float32(np.inf))),threshold)

    def test_unsupported_split_rejected(self):
        with self.assertRaises(ValueError):
            pack(one_split(1.,'=='),['a'])
        with self.assertRaises(ValueError):
            pack(one_split(1.),['unknown'])

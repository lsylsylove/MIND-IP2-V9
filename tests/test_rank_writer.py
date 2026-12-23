import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.rank_writer import write_hidden_ranks
from src.submission import validate_prediction


class RankWriterTest(unittest.TestCase):
    def test_parallel_rank_order_ties_and_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            raw=d/'behaviors.tsv'
            txt=d/'ranks.txt'
            np.save(d/'ctx.npy',np.array([[7],[8],[10]]))
            np.save(d/'ptr.npy',np.array([0,3,4,6]))
            np.save(d/'cand.npy',np.array([21,22,23,15,31,32]))
            scores=np.array([0.,1.,1.,7.,-2.,2.])
            raw.write_text('7\tu\tt\t\tN21 N22 N23\n8\tu\tt\tN5\tN15\n10\tu\tt\t\tN31 N32\n')
            write_hidden_ranks(d,raw,scores,txt,workers=2)
            self.assertEqual(txt.read_text(),'7 [3,1,2]\n8 [1]\n10 [2,1]\n')
            self.assertEqual(validate_prediction(txt,raw),3)
            raw.write_text(raw.read_text().replace('N31 N32','N32 N31'))
            with self.assertRaises(ValueError):
                write_hidden_ranks(d,raw,scores,txt,workers=2)

    def test_labeled_dev_requires_explicit_mode_and_binary_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            raw,txt=d/'behaviors.tsv',d/'prediction.txt'
            np.save(d/'ctx.npy',np.array([[8]]))
            np.save(d/'ptr.npy',np.array([0,2]))
            np.save(d/'cand.npy',np.array([10,20]))
            scores=np.array([1.,2.])
            raw.write_text('8\tu\tt\t\tN10-1 N20-0\n')
            write_hidden_ranks(d,raw,scores,txt,workers=1,labeled=True)
            self.assertEqual(txt.read_text(),'8 [2,1]\n')
            with self.assertRaises(ValueError):
                write_hidden_ranks(d,raw,scores,txt,workers=1)
            raw.write_text('8\tu\tt\t\tN10-2 N20-0\n')
            with self.assertRaises(ValueError):
                write_hidden_ranks(d,raw,scores,txt,workers=1,labeled=True)

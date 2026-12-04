import tempfile
import unittest
from pathlib import Path
from course_benchmark import parse,history,transitions,rank_user,serial

class CourseTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse('1\t3\t5\t10','\t'),(1,3,10))
        self.assertIsNone(parse('1\t3\t9\t10','\t'))
    def test_history(self):
        self.assertEqual(history([(2,1),(2,4),(3,4),(1,3)]),(1,2,3))
    def test_no_holdout_in_mining(self):
        self.assertEqual(list(transitions((1,2,3,4,5))),[(1,2),(2,3)])
    def test_rank(self):
        self.assertEqual(rank_user((1,2,3,4,5),[3,5,6],[1,6,5,7],2),(5,2,1,[6,5],[5,6]))
    def test_serial_counts(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'input'; p.write_text(''.join(f'{u}\t{i}\t5\t{n}\n' for u,seq in [(1,[1,2,3,4,5]),(2,[5,4,3,2,1])] for n,i in enumerate(seq)))
            r=serial(p,'\t',10)
            self.assertEqual(r['train_interactions'],6); self.assertEqual(r['transition_pairs'],4); self.assertEqual(r['test_users'],2)
            self.assertEqual(r['cold_targets'],0)
if __name__=='__main__':unittest.main()

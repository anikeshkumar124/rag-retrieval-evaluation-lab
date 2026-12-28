import unittest
from evaluate import Index, fuse, metrics, paired_interval

class RetrievalTests(unittest.TestCase):
    def test_exact_match(self):
        idx=Index({"b":"federated learning model","a":"database recovery log"})
        for method in ("bm25","tfidf","rrf"):
            self.assertEqual(idx.rank("database",method),["a"])

    def test_unknown_term(self):
        idx=Index({"a":"database"})
        self.assertEqual(idx.rank("unknown","bm25"),[])
        self.assertEqual(idx.rank("unknown","tfidf"),[])

    def test_perfect_metrics(self):
        self.assertEqual(metrics(["a","b"],{"a":3,"b":1},2),
                         {"precision":1.0,"recall":1.0,"mrr":1.0,"ndcg":1.0})

    def test_graded_order(self):
        self.assertLess(metrics(["b","a"],{"a":3,"b":1},2)["ndcg"],1)

    def test_missing_results(self):
        self.assertEqual(metrics([],{"a":3},5),dict(precision=0,recall=0,mrr=0,ndcg=0))

    def test_fusion(self):
        self.assertEqual(fuse([["a","b"],["b","c"]])[0],"b")

    def test_paired_bootstrap(self):
        self.assertEqual(paired_interval([1,2],[0,1]),dict(difference=1.,lower=1.,upper=1.))

if __name__=="__main__":
    unittest.main()

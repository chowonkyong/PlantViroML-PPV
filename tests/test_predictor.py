import os,sys
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from predictor import MODEL,predict,predict_records
def test_examples():
    for lab,ex in MODEL["examples"].items():
        r=predict(ex["sequence"])
        assert r["prediction"]==lab,(lab,r["prediction"])
        assert r["nearest_references"][0]["accession"]==ex["accession"]
def test_fragment_and_short():
    ex=MODEL["examples"]["D"]["sequence"]
    assert predict(ex[:1000])["prediction"]=="D"
    assert "error" in predict("ACGT"*10)
def test_multi():
    text=open(os.path.join(os.path.dirname(__file__),"..","examples","example_sequences.fasta")).read()
    assert len(predict_records(text))==5
if __name__=="__main__":
    test_examples();test_fragment_and_short();test_multi();print("ALL TESTS PASSED")

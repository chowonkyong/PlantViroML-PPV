"""PPV strain predictor core. Standard library only.
Canonical 6-mer centroid model trained on 581 high-confidence PPV ORF
sequences (D 336, M 139, T 58, C 28, W 20). Host and country outputs are
auxiliary archive-similarity scores, not origin or host determination.
"""
import csv, gzip, json, math, os
BASE=os.path.dirname(os.path.abspath(__file__))
MODEL=json.load(open(os.path.join(BASE,"model.json")))
IDX={k:i for i,k in enumerate(MODEL["kmers"])}
COMP=str.maketrans("ACGT","TGCA")
def clean(text):
    s="".join(l for l in text.splitlines() if not l.startswith(">")).upper().replace("U","T")
    return "".join(c for c in s if c in "ACGTN")
def _canon(k):
    r=k.translate(COMP)[::-1]; return k if k<r else r
def feats(s):
    v=[0.0]*len(MODEL["kmers"]); n=0
    for i in range(len(s)-5):
        k=s[i:i+6]
        if "N" in k: continue
        j=IDX.get(_canon(k))
        if j is not None: v[j]+=1; n+=1
    if not n: return v
    v=[math.sqrt(x/n) for x in v]; norm=math.sqrt(sum(x*x for x in v)) or 1.0
    return [x/norm for x in v]
def scores(s,centroids):
    v=feats(s)
    return {lab:sum(a*b for a,b in zip(v,c)) for lab,c in centroids.items()}
def softmax(sc,temp=0.02):
    m=max(sc.values()); e={k:math.exp((v-m)/temp) for k,v in sc.items()}; t=sum(e.values())
    return {k:v/t for k,v in e.items()}
def ancestry(s,windows=12):
    w=len(s)//windows; pat=[]; detail=[]
    for i in range(windows):
        sc=scores(s[i*w:(i+1)*w],MODEL["strain_centroids"])
        lab=max(sc,key=sc.get); pat.append(lab); detail.append(round(sc[lab],3))
    return pat,detail
def _rc(s): return s.translate(COMP)[::-1]
def primer_check(s,primer):
    best,pos=99,-1
    for t in (s,_rc(s)):
        for i in range(len(t)-len(primer)+1):
            mm=sum(1 for a,b in zip(t[i:i+len(primer)],primer) if a!=b)
            if mm<best: best,pos=mm,i+1
    return {"mismatches":best,"position":pos}
_REFS=None
_VECS=None
def references():
    global _REFS,_VECS
    if _REFS is None:
        _REFS=[]; name=None; buf=[]
        with gzip.open(os.path.join(BASE,"references.fasta.gz"),"rt") as f:
            for line in f:
                line=line.strip()
                if line.startswith(">"):
                    if name: _REFS.append((name,"".join(buf)))
                    name,buf=line[1:],[] 
                else: buf.append(line)
            if name: _REFS.append((name,"".join(buf)))
        with gzip.open(os.path.join(BASE,"reference_vectors.json.gz"),"rt") as f:
            _VECS=json.load(f)
    return _REFS
def _identity_offset(s,ref):
    best=0.0
    for off in range(-60,61):
        a=s[max(0,off):]; b=ref[max(0,-off):]; n=min(len(a),len(b))
        if n<1000: continue
        ident=sum(1 for x,y in zip(a[:n],b[:n]) if x==y)/n
        if ident>best: best=ident
    return best
def nearest(s,top=5):
    references(); v=feats(s); scored=[]
    for (name,ref),rv in zip(_REFS,_VECS):
        cos=sum(a*b for a,b in zip(v,rv)); parts=name.split("|")
        scored.append((cos,parts,ref))
    scored.sort(key=lambda x:-x[0])
    return [{"accession":p[0],"strain":p[1],"host_group":p[2],"country":p[3],
             "kmer_cosine":round(cos,4),"identity_best_offset":round(_identity_offset(s,ref),4)}
            for cos,p,ref in scored[:top]]
def predict(text):
    s=clean(text)
    if len(s)<200:
        return {"error":"Sequence too short: at least 200 nt are required.","length":len(s)}
    cs=scores(s,MODEL["strain_centroids"]); ranked=sorted(cs,key=cs.get,reverse=True)
    hs=scores(s,MODEL["host_centroids"]); ks=scores(s,MODEL["country_centroids"])
    r={"length":len(s),"prediction":ranked[0],"centroid_cosine":cs,
       "margin":cs[ranked[0]]-cs[ranked[1]],
       "low_similarity_warning":cs[ranked[0]]<0.55,
       "reliability":("full-length range" if len(s)>=6000 else
                      "fragment, provisional" if len(s)>=700 else "short fragment, provisional"),
       "host_auxiliary":{"scores":hs,"softmax_uncalibrated":softmax(hs),
           "warning":"Archive similarity only. Country-held-out balanced accuracy was 0.509 (centroid) and 0.265 (1NN); do not use as host determination."},
       "country_auxiliary":{"scores":ks,"softmax_uncalibrated":softmax(ks),
           "warning":"Archive similarity only. Period holdout balanced accuracy was about 0.70; do not use as origin determination."},
       "primer_forward":primer_check(s,MODEL["primers"]["forward"]),
       "primer_reverse":primer_check(s,_rc(MODEL["primers"]["reverse"]))}
    if len(s)>=6000:
        pat,detail=ancestry(s)
        r["ancestry_pattern_12win"]=pat; r["ancestry_cosine"]=detail
        minority=len(pat)-max(pat.count(x) for x in set(pat))
        r["mosaic_candidate"]=minority>=3
        r["nearest_references"]=nearest(s)
    return r
def parse_fasta(text):
    records=[];name=None;buf=[]
    for line in text.splitlines():
        line=line.strip()
        if line.startswith(">"):
            if name is not None or buf: records.append((name or "query","\n".join(buf)))
            name,buf=line[1:].strip() or "query",[]
        elif line: buf.append(line)
    if name is not None or buf: records.append((name or "query","\n".join(buf)))
    return records or [("query","")]
def predict_records(text):
    return [{"name":name,**predict(seq)} for name,seq in parse_fasta(text)]
if __name__=="__main__":
    import sys
    text=open(sys.argv[1]).read() if len(sys.argv)>1 else sys.stdin.read()
    res=predict_records(text)
    print(json.dumps(res[0] if len(res)==1 else res,indent=2))

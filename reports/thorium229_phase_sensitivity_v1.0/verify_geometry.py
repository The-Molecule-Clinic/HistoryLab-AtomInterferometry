"""Independent exact floating-mean design geometry. MIT license."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy import signal,stats
from scipy.optimize import brentq
p=argparse.ArgumentParser();p.add_argument("--data-dir",required=True,type=Path);p.add_argument("--output",default="GEOMETRY_RESULTS.json",type=Path)
args=p.parse_args()
EXPECTED={'center_beat_frequencies.csv': 'ffd6cfb9ec19c23976c225c793909ddfa1c3d2e2f40a3b9a7c0ef2c12c3626e0', 'extracted_amplitudes.csv': 'cf7ea06980ed8b06293a286d02db1353d508417086309e59f4334add7a5e7477'}
EXPECTED['95_confidence_level.csv']='b255d3fc2039bd31a00641c715d44990f2ac16f557c56fb2d2cc037dbf1fbe9b'
EXPECTED['detection_threshold_MC.csv']='6d90ba0b0c53e22204d13de026c0184cd0fbb272905fccc4c5b3a24f95aaf5a7'
for name,digest in EXPECTED.items(): assert hashlib.sha256((args.data_dir/name).read_bytes()).hexdigest()==digest
t,y=np.loadtxt(args.data_dir/"center_beat_frequencies.csv",delimiter=",").T
f,a=np.loadtxt(args.data_dir/"extracted_amplitudes.csv",delimiter=",").T
N=len(t); lo=[];hi=[]
for start in range(0,len(f),256):
    X=2*np.pi*f[start:start+256,None]*t
    c=np.cos(X);s=np.sin(X);c-=c.mean(1,keepdims=True);s-=s.mean(1,keepdims=True)
    cc=(c*c).sum(1);ss=(s*s).sum(1);cs=(c*s).sum(1)
    delta=np.hypot(cc-ss,2*cs)
    lo.extend(np.sqrt(np.maximum((cc+ss-delta)/N,0)));hi.extend(np.sqrt((cc+ss+delta)/N))
lo=np.array(lo);hi=np.array(hi)
out={"N":N,"grid_count":len(f),"linear_fit_cadence_s":float(np.polyfit(np.arange(N),t,1)[0]),"mean_interval_s":float(np.diff(t).mean()),"min_lt_0.8":int(sum(lo<.8)),"min_lt_0.5":int(sum(lo<.5)),"affected":[{"frequency_hz":float(f[i]),"min_response":float(lo[i]),"max_response":float(hi[i])} for i in np.flatnonzero(lo<.8)]}
# Independent exact periodogram and Gaussian coverage; fixed noise scale.
g,band=np.loadtxt(args.data_dir/"95_confidence_level.csv",delimiter=",").T
g2,thr=np.loadtxt(args.data_dir/"detection_threshold_MC.csv",delimiter=",").T
assert np.array_equal(g,f)
F0=2.020407384335e15
power=np.concatenate([signal.lombscargle(t,y*1000,2*np.pi*f[i:i+256],floating_mean=True) for i in range(0,len(f),256)])
exact=np.sqrt(4*power/N)/F0
supported=f<=g2[-1]
out["exact_spectrum_correlation"]=float(np.corrcoef(exact,a)[0,1])
out["max_archived_peak_over_threshold"]=float(np.max(a[supported]/np.interp(f[supported],g2,thr)))
out["uncovered_bins"]=int(sum(~supported))
out["cases"]={}
sigma=y.std();q=sigma*1000/F0*np.sqrt(2/N)
ph=np.linspace(0,2*np.pi,360,endpoint=False);u=np.stack([np.cos(ph),np.sin(ph)])
for label,target in [("half_sampling",.023605041),("sampling",.047212480),("control",.013)]:
    i=int(np.argmin(abs(f-target)));ff=f[i]
    B=np.column_stack((np.cos(2*np.pi*ff*t),np.sin(2*np.pi*ff*t)));B-=B.mean(0)
    G=B.T@B;v=np.linalg.eigvalsh(G)
    A=band[i]*2; target=(A/q)**2
    critical=0 if stats.ncx2.cdf(target,2,0)<=.95 else brentq(lambda z:stats.ncx2.cdf(target,2,z)-.95,0,max(100,target*4))
    lam=np.sum(u*(G@u),axis=0)*(A*F0/1000/sigma)**2
    coverage=stats.ncx2.sf(critical,2,lam) if critical else np.ones_like(lam)
    out["cases"][label]={"frequency_hz":float(ff),"phase_average_exact_coverage":float(coverage.mean()),
      "half_min_response":[float(np.linalg.svd(np.column_stack((np.cos(2*np.pi*ff*tt),np.sin(2*np.pi*ff*tt)))-np.column_stack((np.cos(2*np.pi*ff*tt),np.sin(2*np.pi*ff*tt))).mean(0),compute_uv=False)[-1]*np.sqrt(2/len(tt))) for tt in np.array_split(t,2)]}
args.output.write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))

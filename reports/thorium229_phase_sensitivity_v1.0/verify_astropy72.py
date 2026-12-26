"""Replay published Astropy FFT approximation and phase-dependent response."""
import pathlib,json,hashlib,argparse
import numpy as np
import astropy
from astropy.timeseries import LombScargle
from scipy.stats import binomtest
parser=argparse.ArgumentParser(description='Verify the published Th-229 sampling audit against the cited Zenodo CSVs')
parser.add_argument('--data-dir',required=True,type=pathlib.Path)
parser.add_argument('--output',default='ASTROPY72_RESULTS.json',type=pathlib.Path)
args=parser.parse_args()
D=args.data_dir
EXPECTED={'center_beat_frequencies.csv': 'ffd6cfb9ec19c23976c225c793909ddfa1c3d2e2f40a3b9a7c0ef2c12c3626e0', 'extracted_amplitudes.csv': 'cf7ea06980ed8b06293a286d02db1353d508417086309e59f4334add7a5e7477', '95_confidence_level.csv': 'b255d3fc2039bd31a00641c715d44990f2ac16f557c56fb2d2cc037dbf1fbe9b', 'detection_threshold_MC.csv': '6d90ba0b0c53e22204d13de026c0184cd0fbb272905fccc4c5b3a24f95aaf5a7'}
for name,digest in EXPECTED.items():
    assert hashlib.sha256((D/name).read_bytes()).hexdigest()==digest, name+' input checksum mismatch'
assert astropy.__version__=='7.2.0', 'Use Astropy 7.2.0 for the archived fast implementation'
t,x=np.loadtxt(D/'center_beat_frequencies.csv',delimiter=',').T
f,a=np.loadtxt(D/'extracted_amplitudes.csv',delimiter=',').T
g,b=np.loadtxt(D/'95_confidence_level.csv',delimiter=',').T
assert np.array_equal(f,g)
N=len(t); f0=2.020407384335e15
freqstep=f[1]-f[0]; size=len(f)
p=LombScargle(t,x*1000,normalization='psd').power(f,method='fast',assume_regular_frequency=True)
amp=np.sqrt(4*p/N)/f0
scale=np.median(amp/a)
F0=f0*scale # denominator inferred from reproduced curve, only for scale consistency
assert np.max(np.abs(amp/scale-a))<1e-24
rng=np.random.default_rng(2026122703)
# Reconstruct each selected row of the approximate Fourier linear functional
# from 4-neighbor Lagrange weights; cross-check against the genuine public API.
def trig_vector(i,factor=1):
    nfft=1<<(int(size*5)-1).bit_length()
    t0=t.min()
    xx=((t-t0)*nfft*freqstep*factor)%nfft
    lo=np.clip((xx-2).astype(int),0,nfft-4)
    jj=lo[:,None]+np.arange(4)[None,:]
    dif=xx[:,None]-jj
    W=np.ones_like(dif)
    for k in range(4):
        for l in range(4):
            if k!=l:W[:,k]*=dif[:,l]/(k-l)
    weight=(W*np.exp(2j*np.pi*i*jj/nfft)).sum(1)
    return weight*np.exp(2j*np.pi*f[0]*factor*(t-t0))*np.exp(2j*np.pi*t0*f[i]*factor)
def rows(i):
    z=trig_vector(i); z2=trig_vector(i,2)
    S,C=z.imag.mean(),z.real.mean(); S2,C2=z2.imag.mean(),z2.real.mean()
    q=(S2-2*S*C)/(C2-(C*C-S*S))
    s2=q/np.sqrt(1+q*q); c2=1/np.sqrt(1+q*q)
    c=np.sqrt(.5)*np.sqrt(1+c2);s=np.sqrt(.5)*np.sign(s2)*np.sqrt(1-c2)
    cc=.5*(1+C2*c2+S2*s2)-(C*c+S*s)**2
    ss=.5*(1-C2*c2-S2*s2)-(S*c-C*s)**2
    U=np.vstack((z.real*c+z.imag*s,z.imag*c-z.real*s))
    U-=U.mean(1,keepdims=True)
    return U/np.sqrt(np.array([cc,ss])[:,None]*N)
out={'astropy_version':astropy.__version__,'archive_reproduction_correlation':float(np.corrcoef(amp,a)[0,1]),
     'uniform_ratio':float(scale),'max_abs_difference_after_uniform_scale':float(np.max(abs(amp/scale-a))),
     'reference_frequency_inferred_hz':float(F0),'cases':{}}
sigma=x.std()
K=4096;I=1024
for name,target in [('half_sampling',.023605041),('sampling',.047212480),('control',.013)]:
    i=int(np.argmin(abs(f-target)));ff=f[i]
    U=rows(i); B=np.column_stack((np.cos(2*np.pi*ff*t),np.sin(2*np.pi*ff*t)))
    L=U@B
    left,s,Vh=np.linalg.svd(L,full_matrices=False)
    true_response=np.sqrt(2/N)*s
    # Reference actual library powers for random data and both least-sensitive phases.
    check=[]
    cases=[x,rng.normal(0,sigma,N),B@Vh[-1],B@Vh[0]]
    for y in cases:
        exact=LombScargle(t,y*1000,normalization='psd').power(f,method='fast',assume_regular_frequency=True)[i]
        pred=np.dot(U@y,U@y)*1e6/2
        check.append(float(abs(pred-exact)/max(abs(exact),1e-12)))
    assert max(check)<1e-6
    noise_cov=sigma**2*(U@U.T)
    noise=rng.multivariate_normal([0,0],noise_cov,K)
    add=rng.multivariate_normal([0,0],noise_cov,I)
    amp_scale=np.sqrt(2/N)*1000/F0
    # Observed limit predicted by actual 7.2 projected addback procedure.
    inner=rng.multivariate_normal([0,0],noise_cov,100000)
    obs0=U@x
    band_pred=np.quantile(np.linalg.norm(obs0+inner,axis=1)*amp_scale,.95)
    cov={}
    for mode,v in [('worst_phase',Vh[-1]),('best_phase',Vh[0])]:
        for mult in (1.,2.):
            injected=b[i]*mult
            mean=L@v*injected*F0/1000
            obs=noise+mean
            upper=np.concatenate([np.quantile(np.linalg.norm(obs[k:k+128,None,:]+add[None,:,:],axis=2),.95,axis=1)*amp_scale for k in range(0,K,128)])
            count=int(np.sum(upper>=injected)); ci=binomtest(count,K).proportion_ci(.95)
            cov[f'{mode}/{mult}']={'coverage':count/K,'count':count,'trials':K,'ci95':[ci.low,ci.high]}
    # uniform phase with the same projected noise and independent phases
    phase=rng.uniform(0,2*np.pi,K)
    injected=2*b[i]; mean=(L@np.vstack((np.cos(phase),np.sin(phase)))).T*injected*F0/1000
    obs=noise+mean
    upper=np.concatenate([np.quantile(np.linalg.norm(obs[k:k+128,None,:]+add[None,:,:],axis=2),.95,axis=1)*amp_scale for k in range(0,K,128)])
    count=int(np.sum(upper>=injected)); ci=binomtest(count,K).proportion_ci(.95)
    cov['uniform_phase/2.0']={'coverage':count/K,'count':count,'trials':K,'ci95':[ci.low,ci.high]}
    out['cases'][name]={'frequency_hz':float(ff),'min_response':float(true_response[-1]),'max_response':float(true_response[0]),
                         'max_astropy_api_relative_discrepancy':max(check),
                         'archived_band':float(b[i]),'predicted_band_fast':float(band_pred),
                         'band_ratio':float(band_pred/b[i]),'coverage':cov}
args.output.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))

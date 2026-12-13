"""ETpathfinder | Run with python monitor.py after pip install numpy matplotlib.
One simulated probe after ideal downconversion. All levels are relative.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

THRESHOLD_DB = 9.0
FC = 21.2e6
FS = 2.5e6  # complex IQ samples/s
N = 2500
AVG = 4
CAL = 64  # blocks of 4 ms
BLOCKS = 250
DT = 1000*N*AVG/FS
# start ms, stop ms, RF MHz, nominal peak bin power over noise (dB)
TONES = [(100,180,20.650,5),(300,380,21.3503,14),(600,632,20.920,18),
         (740,820,22.300,25)]
w = np.hanning(N)
f = np.fft.fftshift(np.fft.fftfreq(N,1/FS))
band = abs(f)<=1e6
rf = (FC+f[band])/1e6

def simulate(tones,seed=42):
    rng = np.random.default_rng(seed)
    spectra = []
    for k in range(-CAL,BLOCKS):
        t = (np.arange(N*AVG)+k*N*AVG)/FS
        x = (rng.normal(size=t.size)+1j*rng.normal(size=t.size))/np.sqrt(2)
        # Stable pickup at the modulation frequency, also present in calibration.
        for start,end,mhz,level in [(-1e6,1e6,FC/1e6,30),*tones]:
            if k*DT>=end or (k+1)*DT<=start: continue
            active = (1000*t>=start)&(1000*t<end)
            amp = np.linalg.norm(w)/w.sum()*10**(level/20)
            x[active] += amp*np.exp(2j*np.pi*(mhz*1e6-FC)*t[active])
        X = np.fft.fft(x.reshape(AVG,N)*w,axis=1)
        spectra.append(np.fft.fftshift(np.mean(abs(X)**2,axis=0))[band])
    p = np.array(spectra)
    return 10*np.log10(p[CAL:]/p[:CAL].mean(axis=0))

def detect(db):
    above = db>THRESHOLD_DB
    confirmed = above[1:] & above[:-1]
    # Merge consecutive confirmed blocks into one time event.
    flags = np.r_[False,confirmed.any(axis=1),False]
    edges = np.flatnonzero(flags[1:]!=flags[:-1])
    for a,b in edges.reshape(-1,2):
        peak = np.where(confirmed[a:b],db[a+1:b+1],-np.inf)
        i,j = np.unravel_index(peak.argmax(),peak.shape)
        yield a*DT,(a+2)*DT,(b+1)*DT,round(rf[j],5),round(float(peak[i,j]),2)

if __name__=='__main__':
    db = simulate(TONES)
    events = list(detect(db))
    print('Events',events,'Background events',len(list(detect(simulate([],43)))))
    with open('events.csv','w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['start_ms','trigger_ms','end_ms','peak_MHz','peak_dB_over_baseline'])
        writer.writerows(events)
    fig,(ax,bx)=plt.subplots(2,1,figsize=(11,6),sharex=True,
        gridspec_kw={'height_ratios':[1.6,1]},layout='constrained')
    # Max pooling only for display to preserve narrow peaks.
    img=db[:,:2000].reshape(BLOCKS,250,8).max(axis=2)
    im=ax.imshow(img.T,origin='lower',extent=(0,BLOCKS*DT,rf[0],rf[-1]),
        aspect='auto',cmap='magma',vmin=1,vmax=18,interpolation='nearest')
    fig.colorbar(im,ax=[ax,bx],label='dB boven referentie')
    ax.set(title='ETpathfinder   /   EMI rond 21,2 MHz    •    gesimuleerde probe',ylabel='Frequentie (MHz)')
    for a,tr,b,mhz,level in events:
        bx.axvspan(a,b,color='#a3e3d3',alpha=.6)
        ax.text((a+b)/2,mhz+.09,f'{mhz:.3f} MHz',ha='center',color='white',weight='bold')
    bx.plot((np.arange(BLOCKS)+.5)*DT,db.max(axis=1),color='#134569',lw=1.2,label='Hoogste bin per blok')
    bx.axhline(THRESHOLD_DB,color='#cf4b27',ls='--',label=f'Drempel +{THRESHOLD_DB:g} dB')
    bx.set(xlabel='Tijd na kalibratie (ms)',ylabel='Piek (dB)',ylim=(0,max(24,db.max()+4)))
    bx.legend(ncol=2,loc='upper right',frameon=False)
    fig.savefig('monitor.png',dpi=155)

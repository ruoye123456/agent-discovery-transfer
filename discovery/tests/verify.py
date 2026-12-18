"""Check the compiled table entries and mechanically recompute fixed action outcomes."""
from pathlib import Path
import csv,json,re,subprocess
import numpy as np
from discovery.inference.engine import RUNS
from discovery.experiments.data import TASKS,OUT,ROOT

def main():
    text=subprocess.check_output(['pdftotext','-layout',ROOT/'paper/main.pdf','-'],text=True)
    assert '??' not in text and 'Serving measurements' in text
    records={}
    for name in TASKS:
        d=np.load(OUT/(name+'.npz'))
        s=d['states'][1400:]
        g=d['gold'][1400:]
        assert np.array_equal(np.sum(1<<d['path'].astype('i'),axis=-1),d['states'][:,1:])
        h=((s&g[:,None])==g[:,None])
        for method,actions in np.load(OUT/(name+'-actions.npz')).items():
            ok=h[np.arange(len(g))[:,None],RUNS[actions]]
            records[name,method]=np.array([ok[:,0].mean(),ok[:,1:].mean(),ok.all(1).mean()])*100
    scores=list(csv.DictReader((OUT/'scores.csv').open()))
    for r in scores:
        k=(r['dataset'],r['method'])
        if k in records:
            assert abs(records[k]-np.array([r['clean'],r['mean_deletion'],r['robust']],float)).max() <= .005001
    lookup={(r['dataset'],r['method']):r for r in scores}
    labels={'Best fixed':'Fixed','Minimum':'Worst','Action tree':'Tree','REINFORCE':'reinforce17','Hybrid':'hybrid17','Released':'Release'}
    checks=[]
    for tab in ['scores','seeds']:
        for line in (ROOT/'paper'/(tab+'.tex')).read_text().splitlines():
            method=line.split('&')[0].strip()
            nums=re.findall(r'\d+\.\d\d',line)
            if tab=='seeds':
                k=method.lower()+line.split('&')[1].strip()
                metrics=['robust']
            else:
                k=labels.get(method,method)
                metrics=['clean','mean_deletion','robust']
            expected=[float(lookup[t,k][m]) for t in TASKS+['All'] for m in metrics]
            assert expected==list(map(float,nums))
            assert re.search(r'\s+'.join(map(re.escape,nums)),text),(tab,k,nums)
            for i,value in enumerate(expected):
                checks.append(dict(id=f'{tab} {k} {i}',value=f'{value:.2f}',source='discovery/research/numbers.txt'))
    (ROOT/'research/numbers.txt').write_text(''.join(r['id']+' = '+r['value']+'\n' for r in checks))
    (ROOT/'research/claims.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(len(checks),'table entries verified')
if __name__=='__main__':
    main()

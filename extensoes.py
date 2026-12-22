import pandas as pd, numpy as np, pyfixest as pf, warnings; warnings.filterwarnings('ignore')
from calendario_completo import CAL, MUDA
exec(open('estima.py').read().split('out=[]')[0])
base=prep(p)
# (a) execução do planejado: log(realizado/planejado)
x=base[base.plan_r>0].copy(); x['y']=np.log(x.real_r/x.plan_r)
x=x[x.y.abs()<np.log(5)]
t,r=est(x); print('execução realizado/planejado:',r.loc[['km1','k0','kp1'],['Estimate','Std. Error','Pr(>|t|)']].round(3).values.tolist(),len(x),x.sigla.nunique())
# (b) permutação: desloca cada calendário 1 ou 2 anos (sinal aleatório)
F=pd.get_dummies(base[['spell']].assign(ano=base.ano.astype(str)),drop_first=True).astype(float).values
F=np.column_stack([np.ones(len(base)),F]); P=F@np.linalg.pinv(F); ry=base.y.values-P@base.y.values
def coef(k):
    X=np.column_stack([(k==-1),(k==0),(k==1)]).astype(float); rX=X-P@X; return np.linalg.lstsq(rX,ry,rcond=None)[0][0]
obs=coef(base.k.values); rng=np.random.default_rng(7); sims=[]
for _ in range(2000):
    sh={s:rng.choice([-2,-1,1,2]) for s in CAL}
    k=np.array([min([a-(rv+sh[s]) for rv in CAL[s]],key=lambda z:(abs(z),z)) for s,a in zip(base.sigla,base.ano)])
    sims.append(coef(k))
sims=np.array(sims); print('permutação: obs',round(obs,3),'média',round(sims.mean(),3),'p95',round(np.quantile(sims,.95),3),'p',(sims>=obs).mean())
pd.DataFrame({'coef_placebo':sims}).to_csv('permutacao_BR.csv',sep=';',decimal=',',index=False)
# leave-one-out
lo=[est(base[base.sigla!=s])[0]['Estimate'] for s in base.sigla.unique()]; print('LOO min/max',round(min(lo),3),round(max(lo),3))

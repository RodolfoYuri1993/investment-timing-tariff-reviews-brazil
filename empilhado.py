"""Estimador empilhado (stacked): cada revisão vira um experimento com controles 'limpos' (sem revisão própria em ±2 anos)."""
import pandas as pd, numpy as np, pyfixest as pf, warnings; warnings.filterwarnings('ignore')
from calendario_completo import CAL
b=pd.read_csv('base_estimacao_BR.csv',sep=';',decimal=',')
stk=[]
for R in range(2020,2025):           # revisões com janela [R-2, R+1] dentro de 2019–2025
    tr=[s for s in CAL if R in CAL[s]]
    ctl=[s for s in CAL if all(abs(R-a)>=2 and not (R-2<=a<=R+1) for a in CAL[s])]
    for s in tr+ctl:
        x=b[(b.sigla==s)&b.ano.between(R-2,R+1)].copy()
        if len(x)<3: continue
        x['ev']=R; x['tr']=int(s in tr); x['rel']=x.ano-R; stk.append(x)
S=pd.concat(stk); S['cell']=S.spell+'_'+S.ev.astype(str); S['ye']=S.ano.astype(str)+'_'+S.ev.astype(str)
for n,v in [('m1',-1),('z0',0),('p1',1)]: S[n]=((S.rel==v)&(S.tr==1)).astype(int)
r=pf.feols('y ~ m1 + z0 + p1 | cell + ye',data=S,vcov={'CRV1':'sigla'}).tidy()
print(r[['Estimate','Std. Error','Pr(>|t|)']].round(4)); print('eventos tratados',S[S.tr==1].groupby('ev').sigla.nunique().to_dict(),'controles',S[S.tr==0].groupby('ev').sigla.nunique().to_dict(),'N',len(S))
r.to_csv('empilhado_resultados_BR.csv',sep=';',decimal=',',encoding='utf-8-sig')

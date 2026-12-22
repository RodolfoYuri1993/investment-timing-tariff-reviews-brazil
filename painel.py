import pandas as pd, numpy as np
from calendario_completo import CAL, CONTROLE, MUDA, EST_ANTES
src=open('inputs/evento_revisao.py').read(); ns={}
exec(src[src.index('ipca_m='):src.index('base=pd')],ns)
b=pd.read_csv('inputs/capex_anual_distribuidoras_BR.csv',sep=';',decimal=',')
ipca=dict(b.groupby('ano').ipca_medio.first()); ipca.update({a:sum(v)/12 for a,v in ns['ipca_m'].items()})
d=pd.read_excel('inputs/PDD_base_PowerBI.xlsx'); d.columns=['id','sigla','outorga','grupo','uf','reg','ano','tipo','classe','real','plan']
d=d[(d.outorga=='Concessão')&d.sigla.isin(CAL)&d.ano.between(2016,2025)]
d['tipo3']=d.tipo.where(d.tipo.isin(['Expansão','Melhoria','Renovação']),'Expansão')
tot=d.groupby(['sigla','ano'])[['real','plan']].sum().reset_index()
typ=d.groupby(['sigla','ano','tipo3']).real.sum().unstack(fill_value=0).reset_index()
p=tot.merge(typ,on=['sigla','ano'])
idx=pd.MultiIndex.from_product([sorted(CAL),range(2016,2026)],names=['sigla','ano'])
p=p.set_index(['sigla','ano']).reindex(idx).fillna(0).reset_index()
p['defl']=ipca[2025]/p.ano.map(ipca)
for c in ['real','plan','Expansão','Melhoria','Renovação']: p[c+'_r']=p[c]*p.defl/1e6
def kk(r): return min([r.ano-a for a in CAL[r.sigla]],key=lambda z:(abs(z),z))
p['k']=p.apply(kk,axis=1)
p['fonte_rev']=p.apply(lambda r: CAL[r.sigla][r.ano-r.k],axis=1)
p['spell']=p.apply(lambda r: r.sigla+('_novo' if r.sigla in MUDA and r.ano>=MUDA[r.sigla] else ''),axis=1)
def ctrl(r):
    if r.sigla in EST_ANTES and r.ano<MUDA[r.sigla]: return 'est'
    if r.sigla=='Copel-Dis': return 'est' if r.ano<2024 else 'priv'
    return CONTROLE.get(r.sigla,'priv')
p['controle']=p.apply(ctrl,axis=1)
p.to_csv('painel_pdd_completo_BR.csv',sep=';',decimal=',',index=False,encoding='utf-8-sig')
print(p.groupby('sigla').real_r.mean().sort_values().round(1).to_string())

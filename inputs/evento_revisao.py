"""Teste de evento: investimento real em torno das revisões tarifárias, com revisões em anos diferentes."""
import pandas as pd, numpy as np, statsmodels.formula.api as smf
ipca_m={2016:[1172.6560,1183.2099,1188.2977,1195.5463,1204.8715,1209.0886,1215.3759,1220.7235,1221.7001,1224.8765,1227.0813,1230.7625],
2017:[1235.4394,1239.5164,1242.6152,1244.3548,1248.2123,1245.3414,1248.3303,1250.7021,1252.7032,1257.9646,1261.4869,1267.0374],
2018:[1270.7118,1274.7781,1275.9254,1278.7324,1283.8474,1300.0238,1304.3139,1303.1400,1309.3951,1315.2874,1312.5253,1314.4941]}
base=pd.read_csv('capex_anual_distribuidoras_BR.csv',sep=';',decimal=',')
ipca=dict(base.groupby('ano').ipca_medio.first()); ipca.update({a:sum(v)/12 for a,v in ipca_m.items()})
novos=[('Copel D',a,v,'Copel Distribuição (2026), apresentação ao Senado, valores nominais') for a,v in
       zip(range(2016,2026),[777,630,695,920,1280,1623,1848,1967,2197,2959])]
novos+=[('Celesc D',2017,473.2,'Celesc (2019), Relatório de Sustentabilidade 2018 (Celesc D)'),
        ('Celesc D',2018,487.0,'Idem'),('Celesc D',2019,588.6,'Celesc, release 4T19 (Celesc D)'),
        ('Celesc D',2020,629.8,'Celesc, release de resultados 4T21 (Celesc D)'),('Celesc D',2021,753.1,'Celesc, release 4T22 (Celesc D)'),
        ('Celesc D',2022,1292.8,'Celesc, release 4T23 (Celesc D)'),('Celesc D',2023,1263.7,'Celesc, release 4T23 (Celesc D)'),
        ('Celesc D',2024,1230.5,'Celesc, relatório 2025 (Celesc D)'),('Celesc D',2025,1457.0,'Celesc, relatório 2025 (Celesc D)')]
novos+=[('Equatorial MA',2019,409.5,'Equatorial MA, RA 2020 (2020 = 561, +37% sobre 2019)'),('Equatorial MA',2020,561.0,'Equatorial MA, RA 2020'),('Equatorial MA',2021,544.0,'Equatorial Distribuição/MA, RA 2021 (total, inclui PLPT)')]
n=pd.DataFrame(novos,columns=['distribuidora','ano','capex_nominal_mi','fonte'])
d=pd.concat([base[['distribuidora','ano','capex_nominal_mi','fonte']],n],ignore_index=True)
d['capex_real_2025_mi']=d.capex_nominal_mi*ipca[2025]/d.ano.map(ipca)
rev={'Enel SP':[2019,2023,2027],'Enel RJ':[2018,2023,2028],'Enel CE':[2019,2023,2027],'CPFL Paulista':[2018,2023,2028],
     'Copel D':[2016,2021,2026],'Equatorial MA':[2017,2021,2026],'Celesc D':[2016,2021,2026]}
def k(r):
    rs=rev[r.distribuidora]; diffs=[r.ano-x for x in rs]
    # tempo relativo à revisão mais próxima; empate -> revisão anterior
    return sorted(diffs,key=lambda z:(abs(z),-z))[0]
d['k']=d.apply(k,axis=1); d['ly']=np.log(d.capex_real_2025_mi); d['t']=d.ano-2016
d['grupo']=np.where(d.distribuidora.isin(['Copel D','Celesc D']),'estatal (até 2023)','privada')
for kk in [-1,0,1]: d[f'k{"m" if kk<0 else "p"}{abs(kk)}']=(d.k==kk).astype(int)
print(d.groupby('distribuidora').ano.agg(['min','max','count']))
m1=smf.ols('ly ~ C(distribuidora)+C(distribuidora):t + km1 + kp0 + kp1',d).fit(cov_type='cluster',cov_kwds={'groups':d.distribuidora})
m2=smf.ols('ly ~ C(distribuidora)+C(distribuidora):t + km1 + kp0 + kp1 + C(ano)',d).fit(cov_type='cluster',cov_kwds={'groups':d.distribuidora})
for nm,m in [('tendência por empresa',m1),('+ efeitos fixos de ano',m2)]:
    print('\n',nm); print(m.params[['km1','kp0','kp1']].round(3).to_string()); print(m.bse[['km1','kp0','kp1']].round(3).to_string()); print(m.pvalues[['km1','kp0','kp1']].round(3).to_string())
# resíduo de tendência por empresa, média por k
d['res']=smf.ols('ly ~ C(distribuidora)+C(distribuidora):t',d).fit().resid
tab=d[d.k.between(-2,2)].groupby(['grupo','k']).res.agg(['mean','count']).round(3); print(tab)
# variação real no ano da revisão e no ano seguinte vs ano anterior, por evento
ev=[]
for f,rs in rev.items():
    s=d[d.distribuidora==f].set_index('ano').capex_real_2025_mi
    for r in rs:
        if r-1 in s and r in s:
            ev.append(dict(distribuidora=f,revisao=r,pre=round(s[r-1]),ano_rev=round(s[r]),pos=round(s[r+1]) if r+1 in s else None,
                var_rev_pct=round((s[r]/s[r-1]-1)*100,1),var_pos_pct=round((s[r+1]/s[r-1]-1)*100,1) if r+1 in s else None))
ev=pd.DataFrame(ev); print(ev.to_string(index=False))
d.to_csv('capex_painel_evento_BR.csv',sep=';',decimal=',',index=False,encoding='utf-8-sig')
ev.to_csv('capex_eventos_revisao_BR.csv',sep=';',decimal=',',index=False,encoding='utf-8-sig')

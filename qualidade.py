"""Consequência para a qualidade: o investimento antecipado antes da revisão reduz a duração das interrupções?"""
import pandas as pd, numpy as np, pyfixest as pf, warnings; warnings.filterwarnings('ignore')
MAP={'Enel SP':'ELETROPAULO','Enel RJ':'ENEL RJ','Enel CE':'ENEL CE','Enel GO':'EQUATORIAL GO','CPFL Paulista':'CPFL-PAULISTA',
'CPFL Piratininga':'CPFL-PIRATINING','CPFL Santa Cruz':'CPFL JAGUARI','RGE':'RGE SUL','Cemig-D':'CEMIG-D','Light':'LIGHT SESA',
'EDP ES':'EDP ES','EDP SP':'EDP SP','Energisa MT':'EMT','Energisa MS':'EMS','Energisa SE':'ESE','Energisa TO':'ETO','Energisa PB':'EPB',
'Energisa MG':'EMR','Energisa Sul-Sudeste':'ESS','Energisa AC':'EAC','Energisa RO':'ERO','Equatorial MA':'EQUATORIAL MA',
'Equatorial PA':'EQUATORIAL PA','Equatorial PI':'EQUATORIAL PI','Equatorial AL':'EQUATORIAL AL','CEEE Equatorial':'CEEE-D',
'CEA Equatorial':'CEA','Neoenergia Coelba':'COELBA','Neoenergia Cosern':'COSERN','Neoenergia Elektro':'ELEKTRO',
'Neoenergia Pernambuc':'Neoenergia PE','Neoenergia Brasília':'Neoenergia Brasília','Amazonas Energia':'Âmbar Amazonas',
'Roraima Energia':'Âmbar Roraima','Copel-Dis':'COPEL-DIS','Celesc-Dis':'CELESC','Chesp':'CHESP','Cocel':'COCEL',
'Cooperaliança':'COOPERALIANÇA','Dcelt':'DCELT','Demei':'DEMEI','Dmed':'DMED','Eletrocar':'ELETROCAR','Hidropan':'HIDROPAN',
'Santa Maria':'ELFSM','Sulgipe':'SULGIPE'}
a=pd.read_csv('inputs/dec_anual_x_limite_todas_BR.csv',sep=';',decimal=',')
p=pd.read_csv('painel_pdd_completo_BR.csv',sep=';',decimal=',')
p['dist']=p.sigla.map(MAP); p=p.dropna(subset=['dist'])
p=p.merge(a[['distribuidora','ano','dec','total','dec_limite','cons']],left_on=['dist','ano'],right_on=['distribuidora','ano'],how='left')
p=p.sort_values(['sigla','ano'])
med=p.groupby('sigla').real_r.transform('median'); p['ok']=(p.real_r>0.25*med)&(p.real_r>0)
p['linv']=np.log(p.real_r.where(p.ok)); p['linv_pc']=np.log((p.real_r/p.cons*1e6).where(p.ok))   # R$ por consumidor
p['lmel']=np.log(p.Melhoria_r.where(p.Melhoria_r>0))
for c in ['linv','linv_pc','lmel']:
    p[c+'_l1']=p.groupby('sigla')[c].shift(1); p[c+'_l2']=p.groupby('sigla')[c].shift(2)
p['km1_l1']=p.groupby('sigla').k.shift(1).eq(-1).astype(int)
p['km1_l2']=p.groupby('sigla').k.shift(2).eq(-1).astype(int)
p['ldec']=np.log(p.dec); p['ltot']=np.log(p.total)
for n,v in [('km1',-1),('k0',0),('kp1',1),('kp2',2)]: p[n]=(p.k==v).astype(int)
x=p[p.ano.between(2019,2025)&p.dec.notna()].copy()
out=[]
def rec(nome,f,d,c):
    r=pf.feols(f,data=d,vcov={'CRV1':'sigla'}); t=r.tidy()
    for cc in c: out.append(dict(modelo=nome,termo=cc,coef=round(t.loc[cc,'Estimate'],3),ep=round(t.loc[cc,'Std. Error'],3),p=round(t.loc[cc,'Pr(>|t|)'],4),N=r._N))
    return r
# 1) Relação investimento -> DEC nos anos seguintes (EF empresa e ano)
for y in ['ltot','ldec']:
    rec(f'{y}: defasagens do investimento',f'{y} ~ linv_l1 + linv_l2 | spell + ano',x.dropna(subset=['linv_l1','linv_l2']),['linv_l1','linv_l2'])
    rec(f'{y}: defasagens das obras de melhoria',f'{y} ~ lmel_l1 + lmel_l2 | spell + ano',x.dropna(subset=['lmel_l1','lmel_l2']),['lmel_l1','lmel_l2'])
# 2) Forma reduzida: anos depois do pico de calendário têm menos DEC?
for y in ['ltot','ldec']:
    rec(f'{y}: forma reduzida (pico um/dois anos antes)',f'{y} ~ km1_l1 + km1_l2 | spell + ano',x,['km1_l1','km1_l2'])
# 3) VI: investimento defasado instrumentado pelo calendário
xi=x.dropna(subset=['linv_l1']).copy()
for y in ['ltot','ldec']:
    r=pf.feols(f'{y} ~ 1 | spell + ano | linv_l1 ~ km1_l1',data=xi,vcov={'CRV1':'sigla'}); t=r.tidy()
    fs=pf.feols('linv_l1 ~ km1_l1 | spell + ano',data=xi,vcov={'CRV1':'sigla'}).tidy()
    out.append(dict(modelo=f'{y}: VI (calendário → investimento defasado)',termo='linv_l1',coef=round(t.loc['linv_l1','Estimate'],3),ep=round(t.loc['linv_l1','Std. Error'],3),p=round(t.loc['linv_l1','Pr(>|t|)'],4),N=r._N))
    out.append(dict(modelo='   1º estágio',termo='km1_l1',coef=round(fs.loc['km1_l1','Estimate'],3),ep=round(fs.loc['km1_l1','Std. Error'],3),p=round(fs.loc['km1_l1','Pr(>|t|)'],4),N=r._N))
R=pd.DataFrame(out); R.to_csv('qualidade_resultados_BR.csv',sep=';',decimal=',',index=False,encoding='utf-8-sig')
pd.set_option('display.width',200); print(R.to_string(index=False)); print('empresas',x.sigla.nunique())
p.to_csv('painel_pdd_dec_BR.csv',sep=';',decimal=',',index=False,encoding='utf-8-sig')

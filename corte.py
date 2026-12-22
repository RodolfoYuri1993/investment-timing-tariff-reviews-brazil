"""Teste do mecanismo pela data-base do laudo (último dia do 6º mês anterior ao mês da revisão)."""
import pandas as pd, numpy as np, pyfixest as pf, warnings; warnings.filterwarnings('ignore')
MES={'Enel SP':7,'Enel RJ':3,'Enel CE':4,'Enel GO':10,'CPFL Paulista':4,'CPFL Piratininga':10,'CPFL Santa Cruz':3,'RGE':6,
'Cemig-D':5,'Light':3,'EDP ES':8,'EDP SP':10,'Energisa MT':4,'Energisa MS':4,'Energisa SE':4,'Energisa TO':7,'Energisa PB':8,
'Energisa MG':6,'Energisa Sul-Sudeste':7,'Energisa AC':12,'Energisa RO':12,'Equatorial MA':8,'Equatorial PA':8,'Equatorial PI':12,
'Equatorial AL':5,'CEEE Equatorial':11,'CEA Equatorial':12,'Neoenergia Coelba':4,'Neoenergia Cosern':4,'Neoenergia Elektro':8,
'Neoenergia Pernambuc':4,'Neoenergia Brasília':10,'Amazonas Energia':11,'Roraima Energia':11,'Copel-Dis':6,'Celesc-Dis':8,
'Chesp':11,'Cocel':6,'Cooperaliança':8,'Dcelt':8,'Demei':7,'Dmed':11,'Eflul':8,'Eletrocar':7,'Hidropan':7,'João Cesa':8,
'Mux Energia':7,'Nova Palma':7,'Santa Maria':9,'Sulgipe':5}
b=pd.read_csv('base_estimacao_BR.csv',sep=';',decimal=',')
b['mes']=b.sigla.map(MES); b['tarde']=(b.mes>=7).astype(int)
# fração do ano da revisão que ainda entra na base: meses de jan até o mês da data-base
b['frac0']=np.where(b.mes>=7,(b.mes-6)/12,0.0)
out=[]
def rec(nome,f,x,terms):
    t=pf.feols(f,data=x,vcov={'CRV1':'sigla'}).tidy()
    for c in terms: out.append(dict(modelo=nome,termo=c,coef=round(t.loc[c,'Estimate'],3),ep=round(t.loc[c,'Std. Error'],3),p=round(t.loc[c,'Pr(>|t|)'],4),N=len(x)))
b['k0_t']=b.k0*b.tarde; b['km1_t']=b.km1*b.tarde; b['kp1_t']=b.kp1*b.tarde
rec('A: interação com revisão no 2º semestre','y ~ km1 + k0 + kp1 + km1_t + k0_t + kp1_t | spell + ano',b,['km1','k0','kp1','km1_t','k0_t','kp1_t'])
b['k0_frac']=b.k0*b.frac0
rec('B: ano da revisão × fração do ano que entra na base','y ~ km1 + k0 + kp1 + k0_frac | spell + ano',b,['km1','k0','k0_frac'])
# separadamente
for g,n in [(0,'revisões jan–jun (corte no ano anterior)'),(1,'revisões jul–dez (corte no próprio ano)')]:
    rec(f'C: {n}','y ~ km1 + k0 + kp1 | spell + ano',b[(b.tarde==g)|(b.k.abs()>=2)].assign(),['km1','k0','kp1'])
R=pd.DataFrame(out); R.to_csv('corte_resultados_BR.csv',sep=';',decimal=',',index=False,encoding='utf-8-sig')
pd.set_option('display.width',200); print(R.to_string(index=False)); print(b.groupby('tarde').sigla.nunique())
b.to_csv('base_estimacao_BR.csv',sep=';',decimal=',',index=False,encoding='utf-8-sig')

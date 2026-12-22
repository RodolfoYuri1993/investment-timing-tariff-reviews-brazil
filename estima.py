import pandas as pd, numpy as np, pyfixest as pf, warnings; warnings.filterwarnings('ignore')
p=pd.read_csv('painel_pdd_completo_BR.csv',sep=';',decimal=',')
def prep(x,var='real_r',a=2019,b=2025,minsize=0):
    x=x[x.ano.between(a,b)].copy()
    size=x.groupby('sigla').real_r.transform('mean'); x=x[size>=minsize]
    med=x.groupby('sigla')[var].transform('median'); x=x[(x[var]>0.25*med)&(x[var]>0)]
    x=x[~((x.sigla=='Neoenergia Elektro')&(x.ano==2017))]
    x['y']=np.log(x[var]); 
    for n,v in [('km2',-2),('km1',-1),('k0',0),('kp1',1)]: x[n]=(x.k==v).astype(int)
    x['w']=x.groupby('sigla').real_r.transform('mean')
    return x
def est(x,f='y ~ km1 + k0 + kp1 | spell + ano',w=None):
    r=pf.feols(f,data=x,vcov={'CRV1':'sigla'},weights=w).tidy()
    return r.loc['km1'],r
out=[]
def rec(nome,x,**kw):
    t,_=est(x,**kw); out.append(dict(teste=nome,coef=round(t['Estimate'],3),ep=round(t['Std. Error'],3),p=round(t['Pr(>|t|)'],4),N=len(x),empresas=x.sigla.nunique()))
base=prep(p)
rec('Todas as concessionárias, 2019–2025',base)
rec('Investimento médio ≥ R$ 10 mi/ano',prep(p,minsize=10))
rec('Investimento médio ≥ R$ 100 mi/ano',prep(p,minsize=100))
rec('Ponderado pelo porte',base,w='w')
rec('Com tendência por empresa',base,f='y ~ km1 + k0 + kp1 + i(spell, ano) | spell + ano') if False else None
x=base.copy(); x['t']=x.ano-2019
rec('Com tendência linear por empresa',x,f='y ~ km1 + k0 + kp1 | spell + ano + spell[t]')
rec('2016–2025',prep(p,a=2016))
rec('Sem o ano de 2022',base[base.ano!=2022])
rec('Só datas de revisão do MME ou verificadas',base[base.fonte_rev!='I'])
c23=base.groupby('sigla').apply(lambda g:(g.ano-g.k==2023).any()); c23=c23[c23].index
rec('Sem a coorte de 2023',base[~base.sigla.isin(c23)])
rec('Só privadas (controle no ano)',base[base.controle=='priv'])
rec('Só não privadas (estatais, municipais, cooperativa)',base[base.controle!='priv'])
rec('Incluindo k = −2',base,f='y ~ km2 + km1 + k0 + kp1 | spell + ano')
for v in ['Expansão_r','Melhoria_r','Renovação_r']:
    rec(f'Tipo de obra: {v[:-2]}',prep(p,var=v))
R=pd.DataFrame(out); R.to_csv('resultados_principais_BR.csv',sep=';',decimal=',',index=False,encoding='utf-8-sig')
pd.set_option('display.width',200); print(R.to_string(index=False))
# perfil k
t,r=est(base,f='y ~ km2 + km1 + k0 + kp1 | spell + ano'); print(r[['Estimate','Std. Error','Pr(>|t|)']].round(3))
base.to_csv('base_estimacao_BR.csv',sep=';',decimal=',',index=False,encoding='utf-8-sig')

"""Ajustes pedidos pelo orientador (e-mail de 21/12/2026) para o artigo do investimento.
A) observações por k e anos de referência por empresa
B) perfil de evento com a mesma categoria de referência do modelo principal (k = -2 e k = +2)
C) estimador empilhado com janela [R-2, R+2] e a mesma referência
D) H3: teste formal da diferença entre tipos de obra
E) robustez sem o corte de 1/4 da mediana
F) poder do teste de qualidade
G) exclusão do VI: limites de continuidade revistos junto com a revisão tarifária
"""
import pandas as pd, numpy as np, pyfixest as pf, warnings; warnings.filterwarnings('ignore')
from scipy.stats import norm
from calendario_completo import CAL
exec(open('estima.py').read().split('out=[]')[0])          # traz prep() e est()
p = pd.read_csv('painel_pdd_completo_BR.csv', sep=';', decimal=',')
base = prep(p)
res = {}

# ---------- A) N por k
nk = base.groupby('k').agg(obs=('y', 'size'), empresas=('sigla', 'nunique')).reset_index()
print('A) observações por k\n', nk.to_string(index=False))
ref = base[base.k.isin([-2, 2])].groupby('sigla').size().reindex(base.sigla.unique(), fill_value=0)
print('anos de referência por empresa: distribuição', ref.value_counts().sort_index().to_dict())
print('empresas com 0 ou 1 ano de referência:', ref[ref <= 1].to_dict())
nk.to_csv('obs_por_k_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')
ref.rename('anos_ref').reset_index().rename(columns={'index': 'sigla'}).to_csv('anos_referencia_por_empresa_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')

# ---------- B) perfil
def perfil(x, ref_omit):
    ks = [k for k in [-2, -1, 0, 1, 2] if k not in ref_omit]
    nomes = {-2: 'km2', -1: 'km1', 0: 'k0', 1: 'kp1', 2: 'kp2'}
    x = x.copy(); x['kp2'] = (x.k == 2).astype(int)
    f = 'y ~ ' + ' + '.join(nomes[k] for k in ks) + ' | spell + ano'
    t = pf.feols(f, data=x, vcov={'CRV1': 'sigla'}).tidy()
    return pd.DataFrame([dict(k=k, coef=t.loc[nomes[k], 'Estimate'], ep=t.loc[nomes[k], 'Std. Error'],
                              p=t.loc[nomes[k], 'Pr(>|t|)']) for k in ks])
P = {}
for nome, om in [('ref_-2_e_+2', [-2, 2]), ('ref_+2', [2]), ('ref_-2', [-2])]:
    P[nome] = perfil(base, om); P[nome]['referencia'] = nome
    print('B)', nome, '\n', P[nome].round(3).to_string(index=False))
pd.concat(P.values()).round(4).to_csv('perfil_referencias_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')

# ---------- C) empilhado [R-2, R+2]
stk = []
for R in range(2021, 2024):
    tr = [s for s in CAL if R in CAL[s]]
    ctl = [s for s in CAL if all(not (R - 2 <= a <= R + 2) for a in CAL[s])]
    for s in tr + ctl:
        x = base[(base.sigla == s) & base.ano.between(R - 2, R + 2)].copy()
        if len(x) < 4: continue
        x['ev'] = R; x['tr'] = int(s in tr); x['rel'] = x.ano - R; stk.append(x)
S = pd.concat(stk); S['cell'] = S.spell + '_' + S.ev.astype(str); S['ye'] = S.ano.astype(str) + '_' + S.ev.astype(str)
for n, v in [('m1', -1), ('z0', 0), ('p1', 1)]: S[n] = ((S.rel == v) & (S.tr == 1)).astype(int)
t = pf.feols('y ~ m1 + z0 + p1 | cell + ye', data=S, vcov={'CRV1': 'sigla'}).tidy()
print('C) empilhado [R-2,R+2], referência k=-2 e k=+2\n', t[['Estimate', 'Std. Error', 'Pr(>|t|)']].round(3))
print('   tratadas', S[S.tr == 1].groupby('ev').sigla.nunique().to_dict(), 'controles', S[S.tr == 0].groupby('ev').sigla.nunique().to_dict())
res['empilhado_2'] = t

# ---------- D) H3: diferença entre tipos (mesma amostra, coeficientes por tipo empilhados)
L = []
for v, rot in [('Expansão_r', 'exp'), ('Melhoria_r', 'mel'), ('Renovação_r', 'ren')]:
    x = prep(p, var=v); x['tipo'] = rot; L.append(x)
T = pd.concat(L)
T['st'] = T.spell + '_' + T.tipo; T['at'] = T.ano.astype(str) + '_' + T.tipo
for rot in ['exp', 'mel', 'ren']:
    for n in ['km1', 'k0', 'kp1']: T[f'{n}_{rot}'] = T[n] * (T.tipo == rot)
f = 'y ~ ' + ' + '.join(f'{n}_{r}' for r in ['exp', 'mel', 'ren'] for n in ['km1', 'k0', 'kp1']) + ' | st + at'
m = pf.feols(f, data=T, vcov={'CRV1': 'sigla'})
tt = m.tidy(); V = m._vcov; nm = list(m._coefnames)
def dif(a, b):
    i, j = nm.index(a), nm.index(b); d = tt.loc[a, 'Estimate'] - tt.loc[b, 'Estimate']
    se = np.sqrt(V[i, i] + V[j, j] - 2 * V[i, j]); return d, se, 2 * (1 - norm.cdf(abs(d / se)))
H3 = []
for a, b in [('km1_mel', 'km1_exp'), ('km1_mel', 'km1_ren'), ('km1_exp', 'km1_ren')]:
    d, se, pv = dif(a, b); H3.append(dict(comparacao=f'{a} − {b}', diferenca=round(d, 3), ep=round(se, 3), p=round(pv, 3)))
for r in ['exp', 'mel', 'ren']:
    H3.append(dict(comparacao=f'coef km1_{r}', diferenca=round(tt.loc[f'km1_{r}', 'Estimate'], 3), ep=round(tt.loc[f'km1_{r}', 'Std. Error'], 3), p=round(tt.loc[f'km1_{r}', 'Pr(>|t|)'], 4)))
H3 = pd.DataFrame(H3); print('D) H3\n', H3.to_string(index=False))
H3.to_csv('h3_diferenca_tipos_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')

# ---------- E) sem o corte de 1/4 da mediana
def prep_semcorte(x, a=2019, b=2025):
    x = x[x.ano.between(a, b) & (x.real_r > 0)].copy()
    x = x[~((x.sigla == 'Neoenergia Elektro') & (x.ano == 2017))]
    x['y'] = np.log(x.real_r)
    for n, v in [('km2', -2), ('km1', -1), ('k0', 0), ('kp1', 1)]: x[n] = (x.k == v).astype(int)
    return x
E = []
for nome, x in [('com corte (principal)', base), ('sem corte', prep_semcorte(p))]:
    t, _ = est(x); E.append(dict(amostra=nome, coef=round(t['Estimate'], 3), ep=round(t['Std. Error'], 3), p=round(t['Pr(>|t|)'], 4), N=len(x)))
xi = prep_semcorte(p); xi['y'] = np.arcsinh(xi.real_r)
xa = p[p.ano.between(2019, 2025)].copy(); xa['y'] = np.arcsinh(xa.real_r)
for n, v in [('km1', -1), ('k0', 0), ('kp1', 1)]: xa[n] = (xa.k == v).astype(int)
t, _ = est(xa); E.append(dict(amostra='todas as obs., inclusive zeros (arcsinh)', coef=round(t['Estimate'], 3), ep=round(t['Std. Error'], 3), p=round(t['Pr(>|t|)'], 4), N=len(xa)))
E = pd.DataFrame(E); print('E) corte\n', E.to_string(index=False))
E.to_csv('robustez_sem_corte_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')

# ---------- F) poder do teste de qualidade
q = pd.read_csv('qualidade_resultados_BR.csv', sep=';', decimal=',')
el = q[(q.modelo == 'ltot: defasagens do investimento') & (q.termo == 'linv_l2')].coef.iloc[0]
fs = q[q.modelo == '   1º estágio'].coef.iloc[0]
rf = q[(q.modelo.str.startswith('ltot: forma reduzida')) & (q.termo == 'km1_l2')]
b_rf, se_rf = rf.coef.iloc[0], rf.ep.iloc[0]
esperado = el * fs
poder = norm.cdf(abs(esperado) / se_rf - 1.96) + norm.cdf(-abs(esperado) / se_rf - 1.96)
mde = (1.96 + 0.84) * se_rf
F = pd.DataFrame([dict(elasticidade_DEC_total=el, primeiro_estagio=fs, efeito_esperado_forma_reduzida=round(esperado, 4),
                       forma_reduzida=b_rf, ep=se_rf, ic95_lo=round(b_rf - 1.96 * se_rf, 3), ic95_hi=round(b_rf + 1.96 * se_rf, 3),
                       poder_5pct=round(poder, 3), efeito_minimo_detectavel_80pct=round(mde, 3))])
print('F) poder\n', F.T.to_string())
F.to_csv('poder_qualidade_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')

# ---------- G) exclusão do VI: os limites mudam junto com a revisão?
d = pd.read_csv('painel_pdd_dec_BR.csv', sep=';', decimal=',').sort_values(['sigla', 'ano'])
d['llim'] = np.log(d.dec_limite); d['dlim'] = d.groupby('sigla').llim.diff()
g = d[d.ano.between(2017, 2025) & d.dlim.notna()]
print('G) variação média do log do limite do DEC por k\n', g.groupby('k').dlim.agg(['mean', 'std', 'size']).round(3))
r = pf.feols('dlim ~ i(k, ref=2) | spell + ano', data=g[g.k.between(-2, 2)], vcov={'CRV1': 'sigla'}).tidy()
print(r[['Estimate', 'Std. Error', 'Pr(>|t|)']].round(3))
# forma reduzida e VI controlando o limite do próprio ano (e a sua variação)
x = d[d.ano.between(2019, 2025) & d.dec.notna()].copy()
G = []
for ctrl in ['', ' + llim', ' + llim + dlim']:
    xx = x.dropna(subset=['llim', 'dlim']) if ctrl else x
    rr = pf.feols(f'ltot ~ km1_l1 + km1_l2{ctrl} | spell + ano', data=xx, vcov={'CRV1': 'sigla'}).tidy()
    G.append(dict(controle=ctrl or 'nenhum', km1_l2=round(rr.loc['km1_l2', 'Estimate'], 3), ep=round(rr.loc['km1_l2', 'Std. Error'], 3),
                  p=round(rr.loc['km1_l2', 'Pr(>|t|)'], 3), km1_l1=round(rr.loc['km1_l1', 'Estimate'], 3), N=len(xx)))
    xi = xx.dropna(subset=['linv_l1'])
    ri = pf.feols(f'ltot ~ 1{ctrl} | spell + ano | linv_l1 ~ km1_l1', data=xi, vcov={'CRV1': 'sigla'}).tidy()
    G[-1].update(VI=round(ri.loc['linv_l1', 'Estimate'], 3), VI_ep=round(ri.loc['linv_l1', 'Std. Error'], 3))
G = pd.DataFrame(G); print('G) forma reduzida e VI com controle do limite\n', G.to_string(index=False))
G.to_csv('exclusao_vi_limites_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')

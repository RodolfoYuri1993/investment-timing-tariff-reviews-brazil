"""Item 1: o pico antes da revisão aparece também na contabilidade regulatória (BMP)?
Investimento anual = entradas no imobilizado em curso (gasto com obras) e saídas (unitização), 2017–2025,
15 distribuidoras, a preços de 2025 (IPCA). Mesmo desenho do artigo: ln(y) em k=−1,0,+1 (referência |k|≥2),
EF de empresa e de ano, erros agrupados por empresa; mais o desenho pelo ano civil da data de corte e permutação."""
import sys, pandas as pd, numpy as np, pyfixest as pf, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '..')
from calendario_completo import CAL
src = open('../inputs/evento_revisao.py').read(); ns = {}
exec(src[src.index('ipca_m='):src.index('base=pd')], ns)
b = pd.read_csv('../inputs/capex_anual_distribuidoras_BR.csv', sep=';', decimal=',')
ipca = dict(b.groupby('ano').ipca_medio.first()); ipca.update({a: sum(v) / 12 for a, v in ns['ipca_m'].items()})
from limpa_bmp import carrega
w = carrega()
NOME = {'CELESC': 'Celesc-Dis', 'CEARA': 'Enel CE', 'PAULISTA DE FORCA': 'CPFL Paulista', 'COPEL': 'Copel-Dis',
        'ELETROPAULO': 'Enel SP', 'AMPLA': 'Enel RJ', 'CEMIG': 'Cemig-D', 'BAHIA': 'Neoenergia Coelba',
        'PERNAMBUCO': 'Neoenergia Pernambuc', 'ELEKTRO': 'Neoenergia Elektro', 'GOIAS': 'Enel GO',
        'PARA DISTRIB': 'Equatorial PA', 'PIAUI': 'Equatorial PI', 'LIGHT': 'Light', 'EDP SAO PAULO': 'EDP SP'}
w['sigla'] = w.empresa.map(lambda e: next(v for k, v in NOME.items() if k in e)); w['ano'] = w.data.dt.year
a = w.groupby(['sigla', 'ano'])[['debito_em_curso', 'credito_em_curso']].sum().reset_index()
a['defl'] = ipca[2025] / a.ano.map(ipca)
a['gasto'] = a.debito_em_curso * a.defl / 1e6; a['unit'] = a.credito_em_curso * a.defl / 1e6
# mês da revisão (para o ano civil do corte): data-base = 6 meses antes
MES = {'Enel SP': 7, 'Enel RJ': 3, 'Enel CE': 4, 'Enel GO': 10, 'CPFL Paulista': 4, 'Cemig-D': 5, 'Light': 3,
       'EDP SP': 10, 'Equatorial PA': 8, 'Equatorial PI': 12, 'Neoenergia Coelba': 4, 'Neoenergia Elektro': 8,
       'Neoenergia Pernambuc': 4, 'Copel-Dis': 6, 'Celesc-Dis': 8}
def kk(s, y):
    rs = sorted(CAL[s]); d = [y - r for r in rs]; return min(d, key=abs)
a['k'] = [kk(s, y) for s, y in zip(a.sigla, a.ano)]
# Equatorial PI: só há revisão de 2023 no calendário; anos < 2019 sem revisão conhecida ficam como referência
cort = {s: [((pd.Period(f'{r}-{MES[s]:02d}', 'M') - 6).year) for r in CAL[s]] for s in CAL if s in MES}
a['corte'] = [int(y in cort[s]) for s, y in zip(a.sigla, a.ano)]
for n, v in [('km1', -1), ('k0', 0), ('kp1', 1)]: a[n] = (a.k == v).astype(int)
a['ln_gasto'] = np.log(a.gasto); a['ln_unit'] = np.log(a.unit)
R = []
def rec(nome, f, y, d=a, termo='km1'):
    m = pf.feols(f.format(y=y), data=d, vcov={'CRV1': 'sigla'}); t = m.tidy()
    R.append(dict(especificacao=nome, desfecho=y, termo=termo, coef=t.loc[termo, 'Estimate'], ep=t.loc[termo, 'Std. Error'],
                  p=t.loc[termo, 'Pr(>|t|)'], efeito_pct=100 * (np.exp(t.loc[termo, 'Estimate']) - 1), N=m._N))
    return t
for y in ['ln_gasto', 'ln_unit']:
    rec('k relativo à revisão (igual ao artigo)', '{y} ~ km1 + k0 + kp1 | sigla + ano', y)
    rec('ano civil da data de corte', '{y} ~ corte | sigla + ano', y, termo='corte')
    rec('k, só 2019–2025 (janela do PDD)', '{y} ~ km1 + k0 + kp1 | sigla + ano', y, d=a[a.ano >= 2019])
# permutação para o ano do corte: sorteia, por empresa, anos-de-corte falsos mantendo o número de cortes
rng = np.random.default_rng(2026); perm = {y: [] for y in ['ln_gasto', 'ln_unit']}
obs = {r['desfecho']: r['coef'] for r in R if r['termo'] == 'corte'}
for _ in range(1000):
    d = a.copy(); d['corte'] = 0
    for s, g in d.groupby('sigla'):
        n = int(a[a.sigla == s].corte.sum())
        if n: d.loc[rng.choice(g.index, n, replace=False), 'corte'] = 1
    for y in perm: perm[y].append(pf.feols(f'{y} ~ corte | sigla + ano', data=d).coef()['corte'])
for r in R:
    if r['termo'] == 'corte': r['p_permutacao'] = float((np.abs(perm[r['desfecho']]) >= abs(r['coef'])).mean())
R = pd.DataFrame(R).round(4); print(R.to_string())
R.to_csv('bmp_anual_resultados_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')
a.round(4).to_csv('bmp_anual_painel_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')
# comparação com o PDD nas mesmas empresas e anos
p = pd.read_csv('../base_estimacao_BR.csv', sep=';', decimal=',')[['sigla', 'ano', 'real_r']]
c = a.merge(p, on=['sigla', 'ano'])
c['dg'] = np.log(c.gasto) - c.groupby('sigla').gasto.transform(lambda v: np.log(v).mean())
c['dp'] = np.log(c.real_r) - c.groupby('sigla').real_r.transform(lambda v: np.log(v).mean())
print('corr intra-empresa ln gasto BMP x ln PDD:', round(c[['dg', 'dp']].corr().iloc[0, 1], 2), 'N', len(c))
print('nível: gasto BMP / PDD (mediana):', round((c.gasto / c.real_r).median(), 2))

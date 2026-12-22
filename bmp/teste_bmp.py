"""Teste formal com o BMP (15 distribuidoras, 2017–2025): o estoque de obras em curso é esvaziado no mês da
data-base do laudo (último dia do 6º mês antes da revisão)?
Desfechos: (1) variação % do saldo em curso no mês; (2) taxa de unitização = saída do em curso / saldo anterior;
(3) ln do gasto (entrada no em curso). Efeitos fixos empresa×mês-do-ano e empresa×ano. Inferência: robusta (HC1)
e por permutação (corte falso no mesmo mês do ano, em outro ano da mesma empresa)."""
import pandas as pd, numpy as np, pyfixest as pf, itertools, warnings; warnings.filterwarnings('ignore')
from limpa_bmp import carrega
w = carrega()  # sinal da EDP e lançamentos de reclassificação (ver limpa_bmp.py)
NOME = {'CELESC': 'Celesc D', 'CEARA': 'Enel CE', 'PAULISTA DE FORCA': 'CPFL Paulista', 'COPEL': 'Copel D', 'ELETROPAULO': 'Enel SP',
        'AMPLA': 'Enel RJ', 'CEMIG': 'Cemig D', 'BAHIA': 'Coelba', 'PERNAMBUCO': 'Neoenergia PE', 'ELEKTRO': 'Elektro',
        'GOIAS': 'Equatorial GO', 'PARA DISTRIB': 'Equatorial PA', 'PIAUI': 'Equatorial PI', 'LIGHT': 'Light', 'EDP SAO PAULO': 'EDP SP'}
w['emp'] = w.empresa.map(lambda e: next(v for k, v in NOME.items() if k in e))
# datas-base (mês do corte) dentro de 2017–2025, pela regra do PRORET 2.3 e pelas datas de revisão do calendário
CORTES = {'Enel CE': ['2018-10', '2022-10'], 'CPFL Paulista': ['2017-10', '2022-10'], 'Enel SP': ['2019-01', '2023-01'],
          'Copel D': ['2020-12', '2025-12'], 'Celesc D': ['2021-02'],
          'Cemig D': ['2017-11', '2022-11'], 'Equatorial GO': ['2017-04', '2023-04'], 'Enel RJ': ['2017-09', '2022-09'],
          'Equatorial PI': ['2023-06'], 'Light': ['2021-09'], 'Coelba': ['2017-10', '2022-10'],
          'Equatorial PA': ['2019-02', '2023-02'], 'Elektro': ['2019-02', '2023-02'], 'Neoenergia PE': ['2020-10', '2024-10'], 'EDP SP': ['2019-04', '2023-04']}
w = w.sort_values(['emp', 'data']); w['ym'] = w.data.dt.strftime('%Y-%m'); w['ano'] = w.data.dt.year; w['mes'] = w.data.dt.month
w['saldo_ant'] = w.groupby('emp').saldo_em_curso.shift(1)
w['dsaldo_pct'] = 100 * (w.saldo_em_curso / w.saldo_ant - 1)
w['unit_taxa'] = 100 * w.credito_em_curso / w.saldo_ant
w['ln_gasto'] = np.log(w.debito_em_curso)
w = w.dropna(subset=['saldo_ant'])
def marca(d, cortes):
    d = d.copy()
    for n, lag in [('c0', 0), ('cm1', -1), ('cp1', 1)]:
        alvo = {e: [(pd.Period(c) + lag).strftime('%Y-%m') for c in cs] for e, cs in cortes.items()}
        d[n] = [int(ym in alvo.get(e, [])) for e, ym in zip(d.emp, d.ym)]
    return d
w = marca(w, CORTES)
w['em'] = w.emp + '_' + w.mes.astype(str); w['ea'] = w.emp + '_' + w.ano.astype(str)
# limita valores extremos de reclassificações contábeis (1% em cada cauda) nas taxas
for c in ['dsaldo_pct', 'unit_taxa']:
    lo, hi = w[c].quantile([.01, .99]); w[c + '_w'] = w[c].clip(lo, hi)
res = []
for y, rot in [('dsaldo_pct_w', 'variação % do saldo em curso'), ('unit_taxa_w', 'unitização (% do saldo anterior)'), ('ln_gasto', 'ln gasto em obras')]:
    m = pf.feols(f'{y} ~ cm1 + c0 + cp1 | em + ea', data=w, vcov='hetero'); t = m.tidy()
    # permutação: para cada empresa, troca o ano de cada corte por outro ano sem corte, mantendo o mês do ano
    obs = t.loc['c0', 'Estimate']; anos = range(2017, 2026); perm = []
    rng = np.random.default_rng(2026)
    for _ in range(1000):
        falsos = {}
        for e, cs in CORTES.items():
            reais = {int(c[:4]) for c in cs}
            livres = [a for a in anos if a not in reais and f'{a}-{c[5:]}' >= '2017-02']
            falsos[e] = [f'{rng.choice(livres)}-{c[5:]}' for c in cs]
        d = marca(w, falsos)
        try: perm.append(pf.feols(f'{y} ~ cm1 + c0 + cp1 | em + ea', data=d, vcov='hetero').tidy().loc['c0', 'Estimate'])
        except Exception: pass
    perm = np.array(perm)
    p_perm = (np.abs(perm) >= abs(obs)).mean()
    for k in ['cm1', 'c0', 'cp1']:
        res.append(dict(desfecho=rot, termo={'cm1': 'mês anterior ao corte', 'c0': 'mês do corte', 'cp1': 'mês seguinte'}[k],
                        coef=round(t.loc[k, 'Estimate'], 2), ep=round(t.loc[k, 'Std. Error'], 2), p=round(t.loc[k, 'Pr(>|t|)'], 4),
                        p_permutacao=round(p_perm, 4) if k == 'c0' else None, N=m._N))
R = pd.DataFrame(res); print(R.to_string(index=False))
R.to_csv('teste_bmp_resultados_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')
# tabela descritiva: variação do saldo em curso no mês do corte vs mesmo mês nos demais anos
D = []
for e, cs in CORTES.items():
    for c in cs:
        mm = int(c[5:]); x = w[(w.emp == e) & (w.mes == mm)]
        D.append(dict(empresa=e, corte=c, var_pct_no_corte=round(x[x.ym == c].dsaldo_pct.iloc[0], 1),
                      media_mesmo_mes_outros_anos=round(x[~x.ym.isin(cs)].dsaldo_pct.mean(), 1)))
D = pd.DataFrame(D); print(D.to_string(index=False))
D.to_csv('teste_bmp_descritivo_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')

w['lav_c0'] = w.lavagem & (w.c0 == 1)
print('lavagens no mês do corte:', int(w.lav_c0.sum()), 'de', int(w.c0.sum()), '| demais meses:', int((w.lavagem & (w.c0 == 0)).sum()), 'de', int((w.c0 == 0).sum()))

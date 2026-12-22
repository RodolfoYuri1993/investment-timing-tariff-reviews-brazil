"""(A) Tamanho econômico do efeito; (B) estimador por imputação (Borusyak, Jaravel & Spiess, 2024)
adaptado a eventos recorrentes. Rodar depois de estima.py."""
import pandas as pd, numpy as np, pyfixest as pf, warnings; warnings.filterwarnings('ignore')
from calendario_completo import CAL
b = pd.read_csv('base_estimacao_BR.csv', sep=';', decimal=',')
rng = np.random.default_rng(2026)

# ---------------- (A) tamanho econômico
beta, se = 0.211, 0.082
RHO, DELTA = 0.081, 0.04            # WACC real após impostos (distribuição, 2026) e depreciação média suposta
ref = b[b.k.abs() >= 2].groupby('sigla').real_r.mean()          # R$ mi de 2025 por ano, anos de referência
ciclo = {s: np.mean(np.diff(sorted(v))) for s, v in CAL.items() if len(v) > 1}
T = pd.Series(ciclo).reindex(ref.index)
efeito = np.exp(beta) - 1
dI = efeito * ref                                                # investimento adicional no ano anterior à revisão
tot_ciclo = ref * T                                              # investimento de um ciclo, aproximado pelo nível de referência
lin = []
for nome, b_ in [('central', beta), ('IC 95% inferior', beta - 1.96 * se), ('IC 95% superior', beta + 1.96 * se)]:
    e = np.exp(b_) - 1; d = (e * ref).sum()
    lin.append(dict(cenario=nome, efeito_pct=round(100 * e, 1), investimento_adicional_por_ciclo_Rmi=round(d, 0),
                    por_ano_Rmi=round(d / T.mean(), 0), pct_do_investimento_do_ciclo=round(100 * d / tot_ciclo.sum(), 1),
                    ganho_1_ano_Rmi=round((RHO + DELTA) * d * 1, 0),
                    ganho_ciclo_inteiro_Rmi=round(((RHO + DELTA) * e * ref * T).sum(), 0)))
A = pd.DataFrame(lin)
print('(A) tamanho econômico (R$ milhões de 2025)\n', A.to_string(index=False))
print('   investimento de referência total (R$ mi/ano):', round(ref.sum(), 0), ' ciclo médio (anos):', round(T.mean(), 2))
sens = pd.DataFrame([dict(delta=dl, ganho_1_ano=round((RHO + dl) * dI.sum(), 0),
                          ganho_ciclo=round(((RHO + dl) * dI * T).sum(), 0)) for dl in [0.03, 0.04, 0.05]])
print('   sensibilidade à depreciação\n', sens.to_string(index=False))
A.to_csv('tamanho_economico_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')
sens.to_csv('tamanho_economico_sens_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')

# ---------------- (B) imputação (BJS) com eventos recorrentes
# "não tratadas" = obs. com |k| >= 2. Ajusta-se y = a_spell + g_ano nelas, imputa-se o contrafactual em k = -1, 0, +1
# e o efeito é a média dos resíduos imputados (pesos iguais por observação). EP: bootstrap por empresa (999).
def imput(d):
    nt = d[d.k.abs() >= 2]
    X = pd.get_dummies(nt[['spell', 'ano']].astype(str), drop_first=False).astype(float)
    coef = np.linalg.lstsq(X.values, nt.y.values, rcond=None)[0]; c = dict(zip(X.columns, coef))
    tr = d[d.k.isin([-1, 0, 1])].copy()
    ks = 'spell_' + tr.spell.astype(str); ka = 'ano_' + tr.ano.astype(str)
    tr = tr[ks.isin(c.keys()) & ka.isin(c.keys())]
    tr['y0'] = ('spell_' + tr.spell.astype(str)).map(c) + ('ano_' + tr.ano.astype(str)).map(c)
    tr['tau'] = tr.y - tr.y0
    return tr.groupby('k').tau.mean(), tr
est, tr = imput(b)
grupos = {s: g for s, g in b.groupby('sigla')}; nomes = list(grupos)
bs = []
for _ in range(999):
    amostra = rng.choice(nomes, len(nomes))
    d = pd.concat([grupos[s].assign(spell=grupos[s].spell + f'_{i}') for i, s in enumerate(amostra)])
    try: bs.append(imput(d)[0])
    except Exception: pass
BS = pd.DataFrame(bs)
B = pd.DataFrame({'k': est.index, 'efeito': est.values.round(3), 'ep_bootstrap': BS.std().reindex(est.index).values.round(3),
                  'ic95_lo': BS.quantile(.025).reindex(est.index).values.round(3), 'ic95_hi': BS.quantile(.975).reindex(est.index).values.round(3),
                  'N_tratadas': tr.groupby('k').size().reindex(est.index).values})
print('(B) imputação BJS\n', B.to_string(index=False), '\nreplicações válidas', len(BS))
# heterogeneidade por coorte de revisão (ano da revisão mais próxima), k = -1
tr['coorte'] = tr.ano - tr.k
C = tr[tr.k == -1].groupby('coorte').tau.agg(['mean', 'size']).round(3)
print('   efeito em k = -1 por ano da revisão\n', C.to_string())
B.to_csv('imputacao_bjs_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')
C.reset_index().to_csv('imputacao_bjs_coortes_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')

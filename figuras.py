"""Figuras 1 e 2 do artigo do investimento (PT e EN), a partir dos resultados salvos.
Rodar depois de estima.py, empilhado.py e ajustes_orientador.py."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
rd = lambda f: pd.read_csv(f, sep=';', decimal=',', encoding='utf-8-sig')
P = rd('perfil_referencias_BR.csv')
R = rd('resultados_principais_BR.csv').set_index('teste')
E = rd('empilhado_resultados_BR.csv').set_index('Coefficient')
S = rd('robustez_sem_corte_BR.csv').set_index('amostra')
z = 1.96
LANG = {
 'pt': dict(ref1='Referência: k = −2 e k = +2 (modelo principal)', ref2='Referência: k = +2',
            xl='Anos em relação à revisão (k)', yl='Diferença no ln do investimento real',
            fmt=lambda v: f'{v:.1f}'.replace('.', ','),
            rows=['Principal (50 empresas, 2019–2025)', 'Ponderada pelo porte', 'Investimento médio ≥ R$ 100 mi/ano (35)',
                  'Tendências lineares por empresa', 'Janela 2016–2025', 'Sem 2022', 'Só datas oficiais ou verificadas',
                  'Sem o corte de 1/4 da mediana', 'Sem a coorte de 2023 (28)', 'Desenho empilhado (ref. k = −2)',
                  'Só controle privado (43)', 'Estatal, municipal ou cooperativa (10)', 'Obras de expansão', 'Obras de melhoria',
                  'Obras de renovação'],
            x2='Coeficiente do ano anterior à revisão (em log), IC 95%', out1='fig_evento_50_pt.png', out2='fig_robustez_pt.png'),
 'en': dict(ref1='Reference: k = −2 and k = +2 (main model)', ref2='Reference: k = +2',
            xl='Years relative to the review (k)', yl='Difference in log real investment', fmt=lambda v: f'{v:.1f}',
            rows=['Main (50 utilities, 2019–2025)', 'Weighted by size', 'Mean investment ≥ R$100m/yr (35)',
                  'Utility-specific linear trends', 'Window 2016–2025', 'Excluding 2022', 'Official or verified dates only',
                  'Without the 1/4-median cut', 'Excluding the 2023 cohort (28)', 'Stacked design (ref. k = −2)',
                  'Private ownership only (43)', 'State, municipal or cooperative (10)', 'Expansion works', 'Improvement works',
                  'Renewal works'],
            x2='Coefficient for the year before the review (log points), 95% CI', out1='fig_event_study_50.png', out2='fig_robustness.png'),
}
keys = ['Todas as concessionárias, 2019–2025', 'Ponderado pelo porte', 'Investimento médio ≥ R$ 100 mi/ano',
        'Com tendência linear por empresa', '2016–2025', 'Sem o ano de 2022', 'Só datas de revisão do MME ou verificadas',
        None, 'Sem a coorte de 2023', 'EMP', 'Só privadas (controle no ano)', 'Só não privadas (estatais, municipais, cooperativa)',
        'Tipo de obra: Expansão', 'Tipo de obra: Melhoria', 'Tipo de obra: Renovação']
vals = []
for k in keys:
    if k is None: vals.append((S.loc['sem corte', 'coef'], S.loc['sem corte', 'ep']))
    elif k == 'EMP': vals.append((E.loc['m1', 'Estimate'], E.loc['m1', 'Std. Error']))
    else: vals.append((R.loc[k, 'coef'], R.loc[k, 'ep']))
for lg, L in LANG.items():
    # Figura 1: barras de erro, sem título
    fig, ax = plt.subplots(figsize=(7, 4))
    for nome, cor, dx, lab, mk in [('ref_-2_e_+2', '#B5651D', -0.08, L['ref1'], 'o'), ('ref_+2', '#2F6DB5', 0.08, L['ref2'], 's')]:
        d = P[P.referencia == nome]
        ax.errorbar(d.k + dx, d.coef, yerr=z * d.ep, fmt=mk, color=cor, capsize=3, lw=1.4, ms=6, label=lab)
    ax.axhline(0, color='#555', lw=0.8); ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_xlabel(L['xl']); ax.set_ylabel(L['yl']); ax.grid(axis='y', alpha=.25)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: L['fmt'](v)))
    ax.legend(frameon=False, fontsize=8.5, loc='upper right')
    plt.tight_layout(); plt.savefig(L['out1'], dpi=200); plt.close()
    # Figura 2: robustez, sem título
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    y = np.arange(len(vals))[::-1]
    for i, ((b, se), yy) in enumerate(zip(vals, y)):
        c = '#2F6DB5' if i >= 12 else '#B5651D'
        ax.errorbar(b, yy, xerr=z * se, fmt='o', color=c, capsize=2.5, lw=1.4, ms=5)
    ax.axvline(0, color='#555', lw=0.8); ax.axhline(y[11] - 0.5, color='#bbb', lw=0.7, ls='--')
    ax.set_yticks(y); ax.set_yticklabels(L['rows']); ax.set_xlabel(L['x2']); ax.grid(axis='x', alpha=.25)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: L['fmt'](v)))
    plt.tight_layout(); plt.savefig(L['out2'], dpi=200); plt.close()
print('ok')

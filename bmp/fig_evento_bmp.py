"""Perfil de evento (±6 meses) do BMP e heterogeneidade Neoenergia; gera CSV e figuras PT/EN."""
import pandas as pd, numpy as np, pyfixest as pf, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings('ignore')
exec(open('teste_bmp.py').read().split('def marca')[0])  # reaproveita leitura, NOME, CORTES e variáveis
w['dev'] = w.dsaldo_pct - w.groupby(['emp', 'mes']).dsaldo_pct.transform('median')
L = []
for e, cs in CORTES.items():
    for c in cs:
        p0 = pd.Period(c)
        for r in range(-6, 7):
            x = w[(w.emp == e) & (w.ym == (p0 + r).strftime('%Y-%m'))]
            if len(x): L.append(dict(emp=e, corte=c, rel=r, dev=x.dev.iloc[0]))
L = pd.DataFrame(L)
lo, hi = L.dev.quantile([.01, .99]); L['dev'] = L.dev.clip(lo, hi)
E = L.groupby('rel').dev.agg(['mean', 'std', 'count']).reset_index()
E['ic'] = 1.96 * E['std'] / np.sqrt(E['count'])
E.round(2).to_csv('teste_bmp_evento_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig'); print(E.round(2))
# heterogeneidade: grupo Neoenergia (Coelba, Elektro, Neoenergia PE) vs demais
exec('def marca' + open('teste_bmp.py').read().split('def marca')[1].split('res = []')[0])
w['neo'] = w.emp.isin(['Coelba', 'Elektro', 'Neoenergia PE']).astype(int)
for v in ['cm1', 'c0', 'cp1']: w[v + '_neo'] = w[v] * w.neo
H = []
for y in ['dsaldo_pct_w', 'unit_taxa_w', 'ln_gasto']:
    t = pf.feols(f'{y} ~ cm1 + c0 + cp1 + cm1_neo + c0_neo + cp1_neo | em + ea', data=w, vcov='hetero').tidy()
    H.append(dict(desfecho=y, demais_c0=t.loc['c0', 'Estimate'], ep=t.loc['c0', 'Std. Error'],
                  dif_neo=t.loc['c0_neo', 'Estimate'], ep_dif=t.loc['c0_neo', 'Std. Error'], p_dif=t.loc['c0_neo', 'Pr(>|t|)'],
                  neo_total=t.loc['c0', 'Estimate'] + t.loc['c0_neo', 'Estimate']))
    t2 = pf.feols(f'{y} ~ cm1 + c0 + cp1 | em + ea', data=w[w.neo == 0], vcov='hetero').tidy()
    H[-1]['sem_neo_c0'] = t2.loc['c0', 'Estimate']; H[-1]['sem_neo_p'] = t2.loc['c0', 'Pr(>|t|)']
H = pd.DataFrame(H).round(3); print(H.to_string())
H.to_csv('teste_bmp_heterogeneidade_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')
plt.rcParams.update({'font.family': 'Inter' if any('Inter' in f.name for f in matplotlib.font_manager.fontManager.ttflist) else 'DejaVu Sans', 'font.size': 11})
for lang, yl, xl, out in [('pt', 'Variação mensal do saldo de obras em curso\n(p.p. em relação ao mesmo mês de outros anos)',
                           'Meses em relação à data-base do laudo', '../fig_bmp_pt.png'),
                          ('en', 'Monthly change in works in progress\n(p.p. relative to the same month of other years)',
                           'Months relative to the asset-base cut-off', '../fig_bmp_en.png')]:
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=200)
    cols = ['#B5651D' if r == 0 else '#2F6EB5' for r in E.rel]
    ax.bar(E.rel, E['mean'], color=cols, width=0.8)
    ax.errorbar(E.rel, E['mean'], yerr=E.ic, fmt='none', ecolor='#444', capsize=3, lw=1.2)
    ax.axhline(0, color='#555', lw=0.8); ax.set_xticks(E.rel)
    ax.set_ylabel(yl, fontsize=9); ax.set_xlabel(xl, fontsize=10)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    ax.yaxis.grid(True, color='#e6e6e6'); ax.set_axisbelow(True)
    if lang == 'pt': ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.0f}'.replace('-', '−')))
    fig.tight_layout(); fig.savefig(out); plt.close(fig)

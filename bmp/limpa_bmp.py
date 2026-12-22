"""Limpeza comum do painel mensal do BMP.
1) EDP São Paulo registra os créditos do imobilizado em curso com sinal negativo até 2023: usa-se o valor absoluto.
2) Lançamentos de reclassificação ('lavagens'): meses em que entrada e saída do em curso são, ambas, mais de 5 vezes
   a mediana mensal da empresa. Não são gasto com obras; a entrada é substituída pela mediana da empresa e a saída é
   recalculada pela identidade saída = entrada − variação do saldo, que preserva o saldo contábil."""
import pandas as pd, numpy as np
def carrega(arq='bmp_imobilizado_mensal_BR.csv', limpa=True):
    w = pd.read_csv(arq, sep=';', decimal=',', parse_dates=['data']).sort_values(['empresa', 'data'])
    edp = w.empresa.str.contains('EDP'); w.loc[edp, 'credito_em_curso'] = w.loc[edp, 'credito_em_curso'].abs()
    md = w.groupby('empresa').debito_em_curso.transform('median'); mc = w.groupby('empresa').credito_em_curso.transform('median')
    w['lavagem'] = (w.debito_em_curso > 5 * md) & (w.credito_em_curso > 5 * mc)
    if limpa:
        ds = w.groupby('empresa').saldo_em_curso.diff()
        w.loc[w.lavagem, 'debito_em_curso'] = md[w.lavagem]
        w.loc[w.lavagem, 'credito_em_curso'] = (md - ds)[w.lavagem].clip(lower=0)
    return w

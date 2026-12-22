"""Lê os arquivos do BMP (HTML salvo como .xls) baixados do site da ANEEL e monta a série mensal do
imobilizado de distribuição: em serviço (1232.3.01), em curso (1232.3.03) e seus débitos/créditos do mês.
Uso: python3 le_bmp.py arquivo1.xls arquivo2.xls ...  -> bmp_imobilizado_mensal_BR.csv"""
import pandas as pd, re, io, sys, glob
def num(x):
    s = str(x).strip()
    if s in ('', 'nan'): return float('nan')
    neg = s.startswith('-'); s = s.lstrip('-')
    v = float(s.replace('.', '').replace(',', '.')) if ',' in s else int(s.replace('.', '')) / 100
    return -v if neg else v
CONTAS = {'1232.3': 'imob_distribuicao', '1232.3.01': 'em_servico', '1232.3.02': 'deprec_acum', '1232.3.03': 'em_curso'}
linhas = []
arqs = sys.argv[1:] or sorted(glob.glob('raw_bmp/*.xls'))
for f in arqs:
    h = open(f, encoding='latin-1').read()
    for bloco in h.split('BALANCETE MENSAL PADRONIZADO')[1:]:
        emp = re.search(r'Empresa: </b></td>\s*<td[^>]*>([^<]*)<', bloco)
        comp = re.search(r'Compet[^<]*</b></td>\s*<td[^>]*>([^<]*)<', bloco)
        if not comp: continue
        try: t = max(pd.read_html(io.StringIO('<table>' + bloco.split('<table', 1)[1])), key=len)
        except Exception: continue
        t.columns = ['conta', 'descricao', 'saldo_ant', 'debito', 'credito', 'variacao', 'var_pct', 'saldo'][:t.shape[1]]
        t['conta'] = t.conta.astype(str).str.strip()
        for c, nome in CONTAS.items():
            r = t[t.conta == c]
            if len(r):
                r = r.iloc[0]
                linhas.append(dict(empresa=emp.group(1).strip() if emp else '', competencia=comp.group(1).strip(), item=nome,
                                   saldo_anterior=num(r.saldo_ant), debito=num(r.debito), credito=num(r.credito), saldo=num(r.saldo)))
d = pd.DataFrame(linhas).drop_duplicates(['empresa', 'competencia', 'item'])
d['data'] = pd.to_datetime('01/' + d.competencia, format='%d/%m/%Y')
w = d.pivot_table(index=['empresa', 'data'], columns='item', values=['saldo', 'debito', 'credito']).sort_index()
w.columns = [f'{a}_{b}' for a, b in w.columns]
w = w.reset_index()
w.to_csv('bmp_imobilizado_mensal_BR.csv', sep=';', decimal=',', index=False, encoding='utf-8-sig')
print(w.groupby('empresa').data.agg(['min', 'max', 'count']))
print(w[['data', 'saldo_em_servico', 'saldo_em_curso', 'debito_em_servico', 'debito_em_curso', 'credito_em_curso']].head(15).round(-3).to_string())
